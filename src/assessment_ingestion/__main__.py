"""Command-line interface for dataset OCR ingestion."""

import argparse
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import logging
import os
import re
import sys
from pathlib import Path
from typing import NamedTuple

from pydantic import ValidationError

from dotenv import load_dotenv

from .dataset import load_question_catalog, validate_student_mapping
from .errors import ConfigurationError, IngestionError
from .models import DocumentExtraction, ProcessingStatus, QuestionDefinition
from .pipeline import enhance_existing_extraction, extract_document, sha256_file
from .export import write_llm_outputs
from .generalized_segmentation import load_segmentation_profile
from .llm import GeminiClient, LLMClient
from .llm_postprocessing import (
    assign_document_with_llm,
    attach_deterministic_evidence_ids,
)
from .preprocessing import PREPROCESSING_VARIANTS, load_preprocessing_mode
from .storage import write_extraction
from .vision import VisionOCRClient

LOGGER = logging.getLogger(__name__)
STUDENT_ID_PATTERN = re.compile(r"^Student_[1-9]\d*$")


class ProcessResult(NamedTuple):
    status: ProcessingStatus | None
    error_codes: list[str]
    failed: bool


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _process_document(
    student_id: str,
    document_path: Path,
    questions: list[QuestionDefinition],
    client: VisionOCRClient,
    output_directory: Path,
    dpi: int,
    preprocessing_mode: str,
    llm_client: LLMClient | None = None,
    llm_output_directory: Path | None = None,
    llm_batch_pages: int = 2,
) -> ProcessResult:
    try:
        result = extract_document(
            path=document_path,
            student_id=student_id,
            questions=questions,
            vision_client=client,
            dpi=dpi,
            preprocessing_mode=preprocessing_mode,
        )
        write_extraction(result, output_directory)
        if llm_client is not None and llm_output_directory is not None:
            llm_result, review_report = assign_document_with_llm(
                result,
                questions,
                llm_client,
                batch_page_count=llm_batch_pages,
                cache_directory=(
                    Path(__file__).resolve().parents[2]
                    / "data"
                    / "processed"
                    / "llm_cache"
                ),
            )
            write_llm_outputs(
                llm_result,
                review_report,
                llm_output_directory / student_id,
            )
    except IngestionError as error:
        LOGGER.error("Document processing failed; error_code=%s", error.code)
        return ProcessResult(None, [error.code], True)
    except (OSError, ValidationError, ValueError):
        LOGGER.error("Document processing failed; error_code=invalid_document_result")
        return ProcessResult(None, ["invalid_document_result"], True)

    return ProcessResult(
        result.processing_status,
        result.error_codes,
        result.processing_status in (ProcessingStatus.FAILED, ProcessingStatus.PARTIAL),
    )


def _matches_existing_record(
    path: Path,
    student_id: str,
    document_path: Path,
) -> bool:
    try:
        existing = DocumentExtraction.model_validate_json(path.read_bytes())
        return (
            existing.student_id == student_id
            and existing.source_document_id == document_path.stem
            and existing.input_sha256 == sha256_file(document_path)
        )
    except (OSError, ValidationError, IngestionError):
        return False


def main() -> int:
    project_root = _project_root()
    parser = argparse.ArgumentParser(
        description="Extract question-wise OCR from student answer-sheet documents."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=project_root / "Dataset",
        help="Dataset directory (default: project Dataset directory).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "processed" / "ocr",
        help="Private output directory (default: data/processed/ocr).",
    )
    parser.add_argument(
        "--student-id",
        help="Process one verified pseudonymous ID, for example Student_1.",
    )
    parser.add_argument(
        "--input-document",
        type=Path,
        help="Process one PDF or supported image independently of the bundled dataset mapping.",
    )
    parser.add_argument(
        "--question-file",
        type=Path,
        help="Question catalog for --input-document (numbered text or validated JSON).",
    )
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Maximum concurrent student documents (default: 4).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip valid extraction files whose source document hash is unchanged.",
    )
    parser.add_argument(
        "--enhance-from-ocr-json",
        type=Path,
        help="Enhance one existing OCR JSON without calling the Vision API.",
    )
    parser.add_argument(
        "--profile-config",
        type=Path,
        default=project_root / "config" / "document_profiles.json",
        help="Generalized document profile configuration JSON.",
    )
    parser.add_argument(
        "--generalized-output-dir",
        type=Path,
        default=project_root / "data" / "processed" / "generalized",
        help="Destination directory for enhanced JSON output.",
    )
    parser.add_argument(
        "--text-output-dir",
        type=Path,
        default=project_root / "data" / "processed" / "generalized",
        help="Destination directory for readable TXT output.",
    )
    parser.add_argument(
        "--compare-preprocessing",
        action="store_true",
        help="Record first-page preprocessing-variant image metrics; do not call OCR.",
    )
    parser.add_argument(
        "--llm-mode",
        choices=("off", "gemini"),
        default="off",
        help="Use deterministic segmentation or Gemini-assisted OCR assignment.",
    )
    parser.add_argument(
        "--llm-batch-pages",
        type=int,
        default=2,
        help="Pages per Gemini request batch (1-6; default 2).",
    )
    parser.add_argument(
        "--llm-output-dir",
        type=Path,
        default=project_root / "data" / "processed" / "llm",
        help="Parent directory for per-student LLM extraction outputs.",
    )
    parser.add_argument(
        "--preprocessing-mode",
        choices=PREPROCESSING_VARIANTS,
        help="Selected image variant for live OCR (defaults to profile configuration).",
    )
    arguments = parser.parse_args()

    if arguments.student_id and not STUDENT_ID_PATTERN.fullmatch(arguments.student_id):
        parser.error("--student-id must use the pseudonymous Student_N format.")
    if arguments.enhance_from_ocr_json and not arguments.student_id:
        parser.error("--enhance-from-ocr-json requires --student-id.")
    if arguments.input_document and not arguments.student_id:
        parser.error("--input-document requires a pseudonymous --student-id.")
    if arguments.input_document and arguments.enhance_from_ocr_json:
        parser.error("--input-document cannot be combined with --enhance-from-ocr-json.")
    if arguments.workers < 1 or arguments.workers > 8:
        parser.error("--workers must be between 1 and 8.")
    if arguments.llm_batch_pages < 1 or arguments.llm_batch_pages > 6:
        parser.error("--llm-batch-pages must be between 1 and 6.")
    if arguments.llm_mode == "gemini" and not arguments.student_id:
        parser.error(
            "Gemini mode requires --student-id so the request remains single-student."
        )
    load_dotenv(project_root / ".env", override=False)

    if arguments.enhance_from_ocr_json:
        source_pdf = (
            arguments.dataset_dir
            / "Student_Pdf"
            / f"{arguments.student_id}.pdf"
        )
        try:
            questions = load_question_catalog(arguments.dataset_dir / "Question.txt")
            profile = load_segmentation_profile(arguments.profile_config)
            result = enhance_existing_extraction(
                source_pdf=source_pdf,
                existing_ocr_json=arguments.enhance_from_ocr_json,
                student_id=arguments.student_id,
                questions=questions,
                segmentation_profile=profile,
                compare_preprocessing_variants=arguments.compare_preprocessing,
            )
            if arguments.llm_mode == "gemini":
                llm_result, review_report = assign_document_with_llm(
                    result,
                    questions,
                    GeminiClient.from_environment(),
                    batch_page_count=arguments.llm_batch_pages,
                    cache_directory=(
                        project_root / "data" / "processed" / "llm_cache"
                    ),
                )
            else:
                llm_result = attach_deterministic_evidence_ids(result)
                review_report = {
                    "schema_version": "1.0",
                    "source_document_id": result.source_document_id,
                    "input_sha256": result.input_sha256,
                    "provider": "none",
                    "model": None,
                    "status": "deterministic_only",
                    "api_calls": 0,
                    "llm_confidence_calibrated": False,
                    "answers_requiring_review": [
                        {
                            "question_id": answer.question_id,
                            "page_start": answer.page_start,
                            "page_end": answer.page_end,
                            "source_evidence_ids": answer.source_evidence_ids,
                            "review_reasons": [
                                flag.value for flag in answer.review_flags
                            ],
                        }
                        for answer in llm_result.answers
                        if answer.review_flags
                    ],
                    "unmapped_regions": [
                        {
                            "page_start": region.page_start,
                            "page_end": region.page_end,
                            "source_evidence_ids": region.source_evidence_ids,
                            "review_reasons": [
                                flag.value for flag in region.review_flags
                            ],
                        }
                        for region in llm_result.unmapped_segments
                    ],
                }
            output_directory = arguments.llm_output_dir / arguments.student_id
            json_path, text_path, review_path = write_llm_outputs(
                llm_result,
                review_report,
                output_directory,
            )
        except (IngestionError, ValueError, OSError) as error:
            code = error.code if isinstance(error, IngestionError) else "enhancement_failed"
            LOGGER.error("Enhancement failed; error_code=%s", code)
            return 2
        flag_counts = Counter(
            flag.value
            for answer in llm_result.answers
            for flag in answer.review_flags
        )
        print(
            f"student={llm_result.student_id} pages={llm_result.page_count} "
            f"answers={len(llm_result.answers)} "
            f"nonempty_answers={sum(bool(answer.normalized_text) for answer in llm_result.answers)} "
            f"unmapped={len(llm_result.unmapped_segments)} "
            f"method={llm_result.extraction_method} "
            f"review_flags={dict(flag_counts)} "
            f"json_output={json_path} text_output={text_path} review_output={review_path}"
        )
        return 0

    if arguments.input_document:
        question_file = arguments.question_file or (
            arguments.dataset_dir / "Question.txt"
        )
        try:
            questions = load_question_catalog(question_file)
            preprocessing_mode = (
                arguments.preprocessing_mode
                or load_preprocessing_mode(arguments.profile_config)
            )
            client = VisionOCRClient.from_environment()
            llm_client = (
                GeminiClient.from_environment()
                if arguments.llm_mode == "gemini"
                else None
            )
        except IngestionError as error:
            LOGGER.error("Input-document setup failed; error_code=%s", error.code)
            return 2
        external_output_directory = arguments.output_dir / "external"
        result = _process_document(
            arguments.student_id,
            arguments.input_document,
            questions,
            client,
            external_output_directory,
            arguments.dpi,
            preprocessing_mode,
            llm_client,
            arguments.llm_output_dir / "external",
            arguments.llm_batch_pages,
        )
        if result.failed:
            return 1
        print(
            f"student={arguments.student_id} status={result.status.value if result.status else 'failed'} "
            f"output={external_output_directory / (arguments.student_id + '.json')}"
        )
        return 0

    try:
        questions = load_question_catalog(
            arguments.question_file or arguments.dataset_dir / "Question.txt"
        )
        preprocessing_mode = (
            arguments.preprocessing_mode
            or load_preprocessing_mode(arguments.profile_config)
        )
        student_documents = validate_student_mapping(
            arguments.dataset_dir / "Student_Pdf",
            arguments.dataset_dir / "Teacher_manual_marks_Anonymized.csv",
        )
        if arguments.student_id:
            document_path = student_documents.get(arguments.student_id)
            if document_path is None:
                raise ConfigurationError(
                    "student_not_found",
                    "Requested pseudonymous student ID is not in the validated dataset.",
                )
            student_documents = {arguments.student_id: document_path}
        client = VisionOCRClient.from_environment()
        llm_client = (
            GeminiClient.from_environment()
            if arguments.llm_mode == "gemini"
            else None
        )
    except IngestionError as error:
        LOGGER.error("Ingestion setup failed; error_code=%s", error.code)
        return 2

    processed = 0
    failed = 0
    needs_review = 0
    skipped = 0
    page_errors: Counter[str] = Counter()
    output_directory = arguments.output_dir
    pending_documents: list[tuple[str, Path]] = []
    for student_id, document_path in student_documents.items():
        existing_path = output_directory / f"{student_id}.json"
        if arguments.skip_existing and _matches_existing_record(
            existing_path,
            student_id,
            document_path,
        ):
            skipped += 1
        else:
            pending_documents.append((student_id, document_path))

    with ThreadPoolExecutor(max_workers=arguments.workers) as executor:
        futures: dict[Future[ProcessResult], str] = {
            executor.submit(
                _process_document,
                student_id,
                document_path,
                questions,
                client,
                output_directory,
                arguments.dpi,
                preprocessing_mode,
                llm_client,
                arguments.llm_output_dir,
                arguments.llm_batch_pages,
            ): student_id
            for student_id, document_path in pending_documents
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            processed += int(result.status is not None)
            failed += int(result.failed)
            needs_review += int(
                result.status is not None
                and result.status != ProcessingStatus.COMPLETE
            )
            page_errors.update(result.error_codes)
            if completed % 5 == 0 or completed == len(pending_documents):
                print(
                    f"completed={completed}/{len(pending_documents)}",
                    flush=True,
                )

    print(
        f"processed={processed} failed={failed} needs_review={needs_review} "
        f"skipped={skipped} output_count={processed + skipped} "
        f"page_errors={dict(page_errors)}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    sys.exit(main())
