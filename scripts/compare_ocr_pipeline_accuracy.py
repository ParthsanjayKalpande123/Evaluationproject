"""Compare OCR and extraction outputs against the supplied transcription workbook."""

import argparse
import re
import sys
import unicodedata
from collections.abc import Mapping
from pathlib import Path

from openpyxl import load_workbook
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from assessment_ingestion.models import DocumentExtraction

STUDENT_ID_PATTERN = re.compile(r"^Student_[1-9]\d*$")
ANSWER_TYPES = {"mcq", "short answer", "long answer"}
EMPTY_REFERENCE_VALUES = {"no answer", "not found", "question only"}


def normalize(text: str | None) -> str:
    return re.sub(
        r"\s+",
        " ",
        unicodedata.normalize("NFKC", text or ""),
    ).strip()


def edit_distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for row_number, left_item in enumerate(left, start=1):
        current = [row_number]
        for column_number, right_item in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column_number] + 1,
                    previous[column_number - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def read_references(workbook_path: Path, student_id: str) -> dict[str, str]:
    student_number = int(student_id.removeprefix("Student_"))
    sheet_name = f"Student {student_number} Answers"
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        if sheet_name not in workbook.sheetnames:
            raise ValueError(f"Reference sheet not found: {sheet_name}")
        worksheet = workbook[sheet_name]
        rows = worksheet.iter_rows(values_only=True)
        header = next(rows, None)
        if header is None:
            raise ValueError(f"Reference sheet is empty: {sheet_name}")
        columns = {
            str(value).strip(): index
            for index, value in enumerate(header)
            if value is not None
        }
        required = {
            "Question No.",
            "Answer Type",
            "Exact Visible Transcription",
        }
        missing = required - columns.keys()
        if missing:
            raise ValueError(
                "Reference sheet is missing columns: "
                + ", ".join(sorted(missing))
            )

        references: dict[str, str] = {}
        duplicates: set[str] = set()
        for row in rows:
            if not row or not any(value is not None for value in row):
                continue
            answer_type = str(row[columns["Answer Type"]] or "").strip().casefold()
            if answer_type not in ANSWER_TYPES:
                continue
            label = str(row[columns["Question No."]] or "").strip()
            match = re.fullmatch(r"Q(\d+)", label, re.IGNORECASE)
            transcription = str(
                row[columns["Exact Visible Transcription"]] or ""
            ).strip()
            if (
                match is None
                or not transcription
                or transcription.casefold() in EMPTY_REFERENCE_VALUES
            ):
                continue
            question_id = f"Q{int(match.group(1))}"
            if question_id in references:
                duplicates.add(question_id)
            references[question_id] = transcription
        for question_id in duplicates:
            references.pop(question_id, None)
        if not references:
            raise ValueError(f"No unique transcription references for {student_id}.")
        return references
    except (OSError, ValueError):
        raise
    finally:
        workbook.close()


def read_extraction(path: Path, student_id: str) -> DocumentExtraction:
    try:
        extraction = DocumentExtraction.model_validate_json(path.read_bytes())
    except (OSError, ValidationError, ValueError):
        raise ValueError(f"Could not read a valid extraction record: {path}") from None
    if extraction.student_id != student_id:
        raise ValueError(
            f"Extraction student ID does not match {student_id}: {path}"
        )
    return extraction


def score_predictions(
    references: Mapping[str, str],
    predictions: Mapping[str, str],
) -> dict[str, int | float]:
    reference_characters = 0
    reference_words = 0
    character_edits = 0
    word_edits = 0
    normalized_edit_denominator = 0
    exact_matches = 0
    covered = 0

    for question_id, raw_reference in references.items():
        reference = normalize(raw_reference)
        prediction = normalize(predictions.get(question_id, ""))
        reference_characters += len(reference)
        reference_words += len(reference.split())
        character_edits += edit_distance(list(reference), list(prediction))
        word_edits += edit_distance(reference.split(), prediction.split())
        normalized_edit_denominator += max(len(reference), len(prediction))
        exact_matches += prediction == reference
        covered += bool(prediction)

    return {
        "sample_size": len(references),
        "reference_characters": reference_characters,
        "reference_words": reference_words,
        "coverage_percent": round(100 * covered / len(references), 2),
        "exact_matches": exact_matches,
        "character_accuracy_percent": round(
            100 * (1 - character_edits / reference_characters),
            2,
        )
        if reference_characters
        else 0.0,
        "word_accuracy_percent": round(
            100 * (1 - word_edits / reference_words),
            2,
        )
        if reference_words
        else 0.0,
        "normalized_edit_similarity_percent": round(
            100 * (1 - character_edits / normalized_edit_denominator),
            2,
        )
        if normalized_edit_denominator
        else 0.0,
    }


def answer_predictions(extraction: DocumentExtraction) -> dict[str, str]:
    return {
        answer.question_id: answer.normalized_text
        for answer in extraction.answers
    }


def layout_predictions(
    extraction: DocumentExtraction,
) -> dict[str, str]:
    predictions = answer_predictions(extraction)
    for evidence in extraction.mcq_layout_evidence:
        if not evidence.review_only:
            predictions[evidence.question_id] = evidence.option
    return predictions


def format_percent(value: object) -> str:
    return "—" if value is None else f"{value}%"


def print_table(
    rows: list[tuple[str, dict[str, int | float] | None, str | None]],
    student_id: str,
) -> None:
    headers: tuple[str, ...] = (
        "Method",
        "Character Accuracy",
        "Word Accuracy",
        "NES (NED similarity)",
        "Samples",
        "Reference chars / words",
        "Coverage",
    )
    rendered: list[list[str]] = [list(headers)]
    for label, metrics, unavailable_reason in rows:
        if metrics is None:
            rendered.append(
                [
                    label,
                    "N/A",
                    "N/A",
                    "N/A",
                    "N/A",
                    "",
                    unavailable_reason or "Not run",
                ]
            )
            continue
        rendered.append(
            [
                label,
                format_percent(metrics["character_accuracy_percent"]),
                format_percent(metrics["word_accuracy_percent"]),
                format_percent(metrics["normalized_edit_similarity_percent"]),
                str(metrics["sample_size"]),
                (
                    f"{metrics['reference_characters']} / "
                    f"{metrics['reference_words']}"
                ),
                format_percent(metrics["coverage_percent"]),
            ]
        )

    widths = [
        max(len(row[index]) for row in rendered)
        for index in range(len(headers))
    ]
    print(f"\nOCR and extraction comparison for {student_id}")
    print("Scores are against the supplied workbook transcription references.")
    print("Abstentions count as empty predictions; accuracy is not clipped at 0%.")
    print("A preprocessing score is valid only for OCR run on a transformed image.")
    print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(headers)))
    print("-+-".join("-" * width for width in widths))
    for row in rendered[1:]:
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Print a paired accuracy table for original OCR, an optional "
            "preprocessed OCR run, and the generalized assessment pipeline."
        )
    )
    parser.add_argument("--student-id", default="Student_10")
    parser.add_argument(
        "--original-ocr-json",
        type=Path,
        help="Original Vision OCR extraction JSON.",
    )
    parser.add_argument(
        "--preprocessed-ocr-json",
        type=Path,
        help=(
            "Extraction JSON produced by OCR on preprocessed page images. "
            "Omit if no preprocessing OCR run has been performed."
        ),
    )
    parser.add_argument(
        "--pipeline-json",
        type=Path,
        help="Generalized pipeline JSON containing mcq_layout_evidence.",
    )
    parser.add_argument(
        "--transcriptions-xlsx",
        type=Path,
        default=PROJECT_ROOT / "Dataset" / "Students_1_to_50_Extracted_Answers.xlsx",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        help="Optional path to save the printed table as CSV.",
    )
    args = parser.parse_args()

    if not STUDENT_ID_PATTERN.fullmatch(args.student_id):
        parser.error("--student-id must use the pseudonymous Student_N format.")

    default_run = PROJECT_ROOT / "data" / "processed" / "runs"
    original_path = args.original_ocr_json or (
        default_run / "all50-20261009" / "ocr" / f"{args.student_id}.json"
    )
    pipeline_path = args.pipeline_json or (
        default_run
        / "mcq-layout-10fresh-20261015"
        / "generalized50"
        / args.student_id
        / "extracted_answers.json"
    )

    try:
        references = read_references(args.transcriptions_xlsx, args.student_id)
        original = read_extraction(original_path, args.student_id)
        pipeline = read_extraction(pipeline_path, args.student_id)
        if original.input_sha256 != pipeline.input_sha256:
            raise ValueError(
                "Original OCR and generalized pipeline records refer to "
                "different source PDFs."
            )
        rows: list[tuple[str, dict[str, int | float] | None, str | None]] = [
            (
                "Google Vision OCR + source segmentation",
                score_predictions(references, answer_predictions(original)),
                None,
            )
        ]
        if args.preprocessed_ocr_json is None:
            rows.append(
                (
                    "Google Vision OCR + preprocessing",
                    None,
                    "Not run",
                )
            )
        else:
            preprocessed = read_extraction(
                args.preprocessed_ocr_json,
                args.student_id,
            )
            if original.input_sha256 != preprocessed.input_sha256:
                raise ValueError(
                    "Preprocessed OCR and original OCR records refer to "
                    "different source PDFs."
                )
            if preprocessed.preprocessing_mode == "original":
                raise ValueError(
                    "The supplied preprocessing result records "
                    "preprocessing_mode='original'; run OCR with an explicit "
                    "non-original --preprocessing-mode."
                )
            rows.append(
                (
                    "Google Vision OCR + preprocessing",
                    score_predictions(
                        references,
                        answer_predictions(preprocessed),
                    ),
                    None,
                )
            )
        rows.append(
            (
                "Trustworthy Assessment Ingestion (generalized + MCQ layout)",
                score_predictions(references, layout_predictions(pipeline)),
                None,
            )
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print_table(rows, args.student_id)
    if args.output_csv:
        import csv

        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(
                (
                    "method",
                    "character_accuracy_percent",
                    "word_accuracy_percent",
                    "normalized_edit_similarity_percent",
                    "sample_size",
                    "reference_characters",
                    "reference_words",
                    "coverage_percent",
                )
            )
            for label, metrics, unavailable_reason in rows:
                writer.writerow(
                    (
                        label,
                        metrics["character_accuracy_percent"] if metrics else "",
                        metrics["word_accuracy_percent"] if metrics else "",
                        metrics["normalized_edit_similarity_percent"] if metrics else "",
                        metrics["sample_size"] if metrics else "",
                        metrics["reference_characters"] if metrics else "",
                        metrics["reference_words"] if metrics else "",
                        metrics["coverage_percent"]
                        if metrics
                        else unavailable_reason,
                    )
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
