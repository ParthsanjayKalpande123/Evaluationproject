"""End-to-end read-only document ingestion and question-wise extraction."""

import hashlib
import logging
from pathlib import Path
from typing import Protocol

from .preprocessing import apply_preprocessing
from .documents import render_document_pages
from .errors import DocumentIngestionError, VisionAPIError
from .classification import classify_answers
from .generalized_segmentation import (
    SegmentationProfile,
    segment_document,
)
from .models import (
    DocumentExtraction,
    MCQLayoutEvidence,
    OCRPage,
    ProcessingStatus,
    QuestionDefinition,
    ReviewFlag,
)
from .mcq_layout import decode_layout_mcq_choices
from .profiling import profile_document

LOGGER = logging.getLogger(__name__)


class OCRProvider(Protocol):
    def recognize(
        self,
        image_bytes: bytes,
        page_number: int,
        width: int,
        height: int,
    ) -> OCRPage: ...


def _decode_mcq_layout(
    pages: list[OCRPage],
    questions: list[QuestionDefinition],
) -> list[MCQLayoutEvidence]:
    decoded = decode_layout_mcq_choices(pages, questions)
    evidence: list[MCQLayoutEvidence] = []
    for choices, review_only in (
        (decoded.choices, False),
        (decoded.interpolation_suggestions, True),
    ):
        for choice in choices.values():
            evidence.append(
                MCQLayoutEvidence(
                    question_id=choice.question_id,
                    option=choice.option,
                    page_number=choice.page_number,
                    evidence_source=choice.evidence_source,
                    review_only=review_only,
                    marker_text=choice.marker_text,
                    marker_box=choice.marker_box,
                    option_box=choice.option_box,
                    vertical_alignment_fraction=choice.vertical_alignment_fraction,
                    marker_ocr_confidence=choice.marker_ocr_confidence,
                    option_ocr_confidence=choice.option_ocr_confidence,
                    supporting_question_ids=list(choice.supporting_question_ids),
                )
            )
    return sorted(
        evidence,
        key=lambda item: (item.question_id, item.review_only),
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        raise DocumentIngestionError(
            "input_read_failed",
            "Input document could not be read.",
        ) from None
    return digest.hexdigest()


def extract_document(
    path: Path,
    student_id: str,
    questions: list[QuestionDefinition],
    vision_client: OCRProvider,
    dpi: int = 200,
    segmentation_profile: SegmentationProfile | None = None,
    compare_preprocessing_variants: bool = False,
    preprocessing_mode: str = "original",
) -> DocumentExtraction:
    input_sha256 = sha256_file(path)
    rendered_pages = render_document_pages(path, dpi=dpi)
    pages: list[OCRPage] = []
    error_codes: list[str] = []
    for rendered in rendered_pages:
        try:
            page = vision_client.recognize(
                apply_preprocessing(rendered.image_bytes, preprocessing_mode),
                page_number=rendered.page_number,
                width=rendered.width,
                height=rendered.height,
            ).model_copy(update={"render_dpi": rendered.render_dpi})
        except VisionAPIError as error:
            LOGGER.warning(
                "OCR page failed; error_code=%s",
                error.code,
            )
            error_codes.append(error.code)
            page = OCRPage(
                page_number=rendered.page_number,
                render_dpi=rendered.render_dpi,
                width=rendered.width,
                height=rendered.height,
                raw_text="",
                review_flags=[ReviewFlag.UNREADABLE_TEXT],
                error_code=error.code,
            )
        pages.append(page)

    page_profiles, preprocessing_metrics = profile_document(
        path,
        pages,
        compare_variants=compare_preprocessing_variants,
    )
    segmentation = segment_document(
        student_id=student_id,
        source_document_id=path.stem,
        pages=pages,
        questions=questions,
        page_profiles=page_profiles,
        profile=segmentation_profile,
    )
    answers = classify_answers(segmentation.answers, page_profiles)
    mcq_layout_evidence = _decode_mcq_layout(pages, questions)
    if len(error_codes) == len(rendered_pages):
        status = ProcessingStatus.FAILED
    elif error_codes:
        status = ProcessingStatus.PARTIAL
    elif (
        segmentation.unmapped_segments
        or any(answer.processing_status != ProcessingStatus.COMPLETE for answer in answers)
    ):
        status = ProcessingStatus.NEEDS_REVIEW
    else:
        status = ProcessingStatus.COMPLETE
    return DocumentExtraction(
        student_id=student_id,
        source_document_id=path.stem,
        input_sha256=input_sha256,
        page_count=len(rendered_pages),
        pages=pages,
        page_profiles=page_profiles,
        preprocessing_metrics=preprocessing_metrics,
        preprocessing_mode=preprocessing_mode,
        processing_profile=(
            segmentation_profile.name if segmentation_profile else "automatic"
        ),
        answers=answers,
        mcq_layout_evidence=mcq_layout_evidence,
        unmapped_segments=segmentation.unmapped_segments,
        processing_status=status,
        error_codes=error_codes,
    )


def enhance_existing_extraction(
    source_pdf: Path,
    existing_ocr_json: Path,
    student_id: str,
    questions: list[QuestionDefinition],
    segmentation_profile: SegmentationProfile | None = None,
    compare_preprocessing_variants: bool = False,
) -> DocumentExtraction:
    try:
        result = DocumentExtraction.model_validate_json(existing_ocr_json.read_bytes())
    except (OSError, ValueError):
        raise DocumentIngestionError(
            "existing_ocr_invalid",
            "Existing OCR JSON could not be read or validated.",
        ) from None
    if (
        result.student_id != student_id
        or source_pdf.stem != result.source_document_id
        or result.input_sha256 != sha256_file(source_pdf)
    ):
        raise DocumentIngestionError(
            "source_mapping_mismatch",
            "Existing OCR result does not match the selected source document.",
        )

    page_profiles, preprocessing_metrics = profile_document(
        source_pdf,
        result.pages,
        compare_variants=compare_preprocessing_variants,
    )
    segmentation = segment_document(
        student_id=student_id,
        source_document_id=source_pdf.stem,
        pages=result.pages,
        questions=questions,
        page_profiles=page_profiles,
        profile=segmentation_profile,
    )
    answers = classify_answers(segmentation.answers, page_profiles)
    mcq_layout_evidence = _decode_mcq_layout(result.pages, questions)
    has_ocr_failures = bool(result.error_codes)
    status = (
        ProcessingStatus.FAILED
        if has_ocr_failures and all(not page.raw_text for page in result.pages)
        else ProcessingStatus.PARTIAL
        if has_ocr_failures
        else ProcessingStatus.NEEDS_REVIEW
        if segmentation.unmapped_segments
        or any(answer.processing_status != ProcessingStatus.COMPLETE for answer in answers)
        else ProcessingStatus.COMPLETE
    )
    updated_data = result.model_dump(mode="python")
    updated_data.update(
        {
            "schema_version": "2.1",
            "page_profiles": page_profiles,
            "preprocessing_metrics": preprocessing_metrics,
            "preprocessing_mode": result.preprocessing_mode,
            "processing_profile": (
                segmentation_profile.name if segmentation_profile else "automatic"
            ),
            "answers": answers,
            "mcq_layout_evidence": mcq_layout_evidence,
            "unmapped_segments": segmentation.unmapped_segments,
            "processing_status": status,
        }
    )
    try:
        return DocumentExtraction.model_validate(updated_data)
    except ValueError:
        raise DocumentIngestionError(
            "enhanced_result_invalid",
            "Enhanced extraction result failed schema validation.",
        ) from None
