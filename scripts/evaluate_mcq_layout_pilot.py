"""Evaluate experimental MCQ layout decoding for one pseudonymous student."""

import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

from openpyxl import load_workbook

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from assessment_ingestion.mcq_layout import decode_layout_mcq_choices
from assessment_ingestion.models import (
    DocumentExtraction,
    QuestionDefinition,
    QuestionType,
)

STUDENT_ID = re.compile(r"^Student_[1-9]\d*$")


def _normalize(text: str | None, uppercase: bool = True) -> str:
    normalized = re.sub(
        r"\s+",
        " ",
        unicodedata.normalize("NFKC", str(text or "")),
    ).strip()
    return normalized.upper() if uppercase else normalized


def _edit_distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for row, left_item in enumerate(left, start=1):
        current = [row]
        for column, right_item in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def _score(
    references: dict[str, str],
    predictions: dict[str, str],
    uppercase: bool = True,
) -> dict[str, int | float]:
    character_errors = 0
    word_errors = 0
    reference_characters = 0
    reference_words = 0
    normalized_denominator = 0
    exact = 0
    nonempty = 0
    predicted_characters = 0
    for question_id, reference in references.items():
        prediction = _normalize(predictions.get(question_id, ""), uppercase)
        reference = _normalize(reference, uppercase)
        character_errors += _edit_distance(list(reference), list(prediction))
        word_errors += _edit_distance(reference.split(), prediction.split())
        reference_characters += len(reference)
        reference_words += len(reference.split())
        normalized_denominator += max(len(reference), len(prediction))
        exact += prediction == reference
        nonempty += bool(prediction)
        predicted_characters += len(prediction)
    count = len(references)
    return {
        "question_count": count,
        "nonempty_predictions": nonempty,
        "coverage_percent": round(100 * nonempty / count, 2) if count else 0.0,
        "exact_matches": exact,
        "exact_match_percent": round(100 * exact / count, 2) if count else 0.0,
        "character_accuracy_percent": round(
            100 * (1 - character_errors / reference_characters),
            2,
        )
        if reference_characters
        else 0.0,
        "word_accuracy_percent": round(
            100 * (1 - word_errors / reference_words),
            2,
        )
        if reference_words
        else 0.0,
        "normalized_edit_similarity_percent": round(
            100 * (1 - character_errors / normalized_denominator),
            2,
        )
        if normalized_denominator
        else 0.0,
        "reference_characters": reference_characters,
        "predicted_characters": predicted_characters,
    }


def _read_reference(path: Path, student_id: str) -> dict[str, str]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as csv_file:
            rows = [
                row
                for row in csv.DictReader(csv_file)
                if row.get("Student_ID", "").strip() == student_id
            ]
    except (OSError, UnicodeError, csv.Error):
        raise ValueError("Teacher marks CSV could not be read.") from None
    if len(rows) != 1:
        raise ValueError("Student ID must match exactly one marks row.")
    row = rows[0]
    references = {
        f"Q{number}": _normalize(row.get(str(number), ""))
        for number in range(1, 21)
        if _normalize(row.get(str(number), "")) in set("ABCD")
    }
    if not references:
        raise ValueError("No valid A-D MCQ references were found for this student.")
    return references


def _read_transcription_references(
    path: Path,
    student_id: str,
) -> dict[str, str]:
    student_number = int(student_id.removeprefix("Student_"))
    sheet_name = f"Student {student_number} Answers"
    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
        if sheet_name not in workbook.sheetnames:
            raise ValueError("Student transcription sheet was not found.")
        worksheet = workbook[sheet_name]
        rows = worksheet.iter_rows(values_only=True)
        header = next(rows, None)
        if header is None:
            raise ValueError("Student transcription sheet is empty.")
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
        if not required.issubset(columns):
            raise ValueError("Transcription sheet is missing required columns.")
        references: dict[str, str] = {}
        duplicates: set[str] = set()
        for row in rows:
            if not row or not any(value is not None for value in row):
                continue
            answer_type = str(row[columns["Answer Type"]] or "").strip().casefold()
            if answer_type not in {"mcq", "short answer", "long answer"}:
                continue
            label = str(row[columns["Question No."]] or "").strip()
            match = re.fullmatch(r"Q(\d+)", label, re.IGNORECASE)
            text = str(row[columns["Exact Visible Transcription"]] or "").strip()
            if match is None or not text or text.casefold() in {
                "no answer",
                "not found",
                "question only",
            }:
                continue
            question_id = f"Q{int(match.group(1))}"
            if question_id in references:
                duplicates.add(question_id)
            references[question_id] = text
        for question_id in duplicates:
            references.pop(question_id, None)
        return references
    except (OSError, ValueError):
        raise ValueError("Transcription workbook could not be read or matched.") from None


def evaluate_student(
    student_id: str,
    extraction_path: Path,
    marks_path: Path,
    pdf_path: Path,
    transcriptions_path: Path,
) -> dict[str, object]:
    if not STUDENT_ID.fullmatch(student_id):
        raise ValueError("Student ID must use the pseudonymous Student_N format.")
    if pdf_path.stem != student_id or not pdf_path.is_file():
        raise ValueError("Student PDF mapping does not match the requested ID.")
    extraction = DocumentExtraction.model_validate_json(
        extraction_path.read_bytes()
    )
    if extraction.student_id != student_id or extraction.source_document_id != student_id:
        raise ValueError("Saved OCR record does not match the requested student.")
    references = _read_reference(marks_path, student_id)
    questions = [
        QuestionDefinition(
            question_id=f"Q{number}",
            number=number,
            question_type=QuestionType.MULTIPLE_CHOICE,
        )
        for number in range(1, 21)
    ]
    answers = {answer.question_id: answer for answer in extraction.answers}
    raw_predictions = {
        question_id: _normalize(
            answers[question_id].normalized_text if question_id in answers else ""
        )
        for question_id in references
    }
    layout_result = decode_layout_mcq_choices(extraction.pages, questions)
    layout_predictions = {
        question_id: layout_result.choices[question_id].option
        if question_id in layout_result.choices
        else ""
        for question_id in references
    }
    transcription_references = _read_transcription_references(
        transcriptions_path,
        student_id,
    )
    document_baseline = {
        question_id: (
            answers[question_id].normalized_text
            if question_id in answers
            else ""
        )
        for question_id in transcription_references
    }

    method_scores = {
        "current_question_segment_text": _score(references, raw_predictions),
        "page_geometry_with_abstention": _score(
            references,
            layout_predictions,
        ),
    }
    selected = layout_result.choices
    document_experiment = dict(document_baseline)
    for question_id, prediction in layout_predictions.items():
        document_experiment[question_id] = prediction
    return {
        "schema_version": "1.0",
        "experiment": "single_student_mcq_layout_pilot",
        "student_id": student_id,
        "source_document_id": extraction.source_document_id,
        "input_sha256": extraction.input_sha256,
        "ocr_json": str(extraction_path),
        "reference_csv": str(marks_path),
        "transcription_workbook": str(transcriptions_path),
        "reference_mapping": (
            "exact Student_ID-to-PDF-stem match; Q1-Q20 values from the same marks row"
        ),
        "reference_questions_scored": len(references),
        "qualifying_layout_pages": list(layout_result.qualifying_pages),
        "ambiguous_question_ids": list(layout_result.ambiguous_question_ids),
        "geometry_ambiguous_question_ids": list(
            layout_result.geometry_ambiguous_question_ids
        ),
        "metrics_by_method": method_scores,
        "whole_document_text_metrics": {
            "sample_pairs": len(transcription_references),
            "current_question_segment_text": _score(
                transcription_references,
                document_baseline,
                uppercase=False,
            ),
            "mcq_layout_decoding_descriptive_text_unchanged": _score(
                transcription_references,
                document_experiment,
                uppercase=False,
            ),
        },
        "decoded_choices": [
            {
                "question_id": question_id,
                "option": evidence.option,
                "evidence_source": evidence.evidence_source,
                "marker_text": evidence.marker_text,
                "supporting_question_ids": list(
                    evidence.supporting_question_ids
                ),
                "page_number": evidence.page_number,
                "marker_box": (
                    evidence.marker_box.model_dump()
                    if evidence.marker_box is not None
                    else None
                ),
                "option_box": evidence.option_box.model_dump(),
                "vertical_alignment_fraction": evidence.vertical_alignment_fraction,
                "marker_ocr_confidence": evidence.marker_ocr_confidence,
                "option_ocr_confidence": evidence.option_ocr_confidence,
                "ocr_confidence_calibrated": False,
            }
            for question_id, evidence in sorted(
                selected.items(),
                key=lambda item: int(item[0][1:]),
            )
        ],
        "interpolation_suggestions_for_human_review": [
            {
                "question_id": question_id,
                "suggested_option": evidence.option,
                "evidence_source": evidence.evidence_source,
                "page_number": evidence.page_number,
                "option_box": evidence.option_box.model_dump(),
                "supporting_question_ids": list(
                    evidence.supporting_question_ids
                ),
                "vertical_alignment_fraction": evidence.vertical_alignment_fraction,
            }
            for question_id, evidence in sorted(
                layout_result.interpolation_suggestions.items(),
                key=lambda item: int(item[0][1:]),
            )
        ],
        "abstained_question_ids": sorted(
            set(references) - set(selected),
            key=lambda question_id: int(question_id[1:]),
        ),
        "parameters": {
            "maximum_horizontal_gap_fraction": 0.15,
            "minimum_marker_option_gap_fraction": -0.01,
            "minimum_aligned_rows_per_page": 3,
            "minimum_vertical_sequence_fraction": 0.8,
            "vertical_tolerance": "max(0.004 * page_height, 0.75 * median OCR word height)",
            "single_missing_question_interpolation_suggestion": True,
            "unresolved_or_conflicting_rows": "abstain for human review",
            "no_external_ocr_calls": True,
        },
        "limitations": [
            "One inspected student only; exploratory and not a held-out estimate.",
            "Teacher-recorded selected options are the target, not answer-key correctness.",
            "The layout rule improves answer assignment/decoding, not handwriting recognition.",
            "Uncalibrated Vision word confidence is retained only as source metadata.",
            "All non-MCQ extracted text remains unchanged; unresolved MCQs are left blank in the experiment metric.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate experimental MCQ layout decoding on one student."
    )
    parser.add_argument("--student-id", default="Student_1")
    parser.add_argument(
        "--ocr-json",
        type=Path,
        help="Saved OCR JSON; defaults to the all50-20261009 OCR record.",
    )
    parser.add_argument(
        "--marks-csv",
        type=Path,
        default=PROJECT_ROOT / "Dataset" / "Teacher_manual_marks_Anonymized.csv",
    )
    parser.add_argument(
        "--transcriptions-xlsx",
        type=Path,
        default=PROJECT_ROOT / "Dataset" / "Students_1_to_50_Extracted_Answers.xlsx",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        help="Source PDF; defaults to Dataset/Student_Pdf/<student-id>.pdf.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON; defaults to a separate pilot run directory.",
    )
    arguments = parser.parse_args()
    extraction_path = arguments.ocr_json or (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "runs"
        / "all50-20261009"
        / "ocr"
        / f"{arguments.student_id}.json"
    )
    pdf_path = arguments.pdf or (
        PROJECT_ROOT
        / "Dataset"
        / "Student_Pdf"
        / f"{arguments.student_id}.pdf"
    )
    output_path = arguments.output or (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "runs"
        / "mcq-layout-pilot-20261015"
        / arguments.student_id
        / "mcq_layout_pilot.json"
    )
    try:
        report = evaluate_student(
            arguments.student_id,
            extraction_path,
            arguments.marks_csv,
            pdf_path,
            arguments.transcriptions_xlsx,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(
        f"student={arguments.student_id} "
        f"questions={report['reference_questions_scored']} "
        f"output={output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
