"""Validated question catalog and pseudonymous PDF-to-mark-record mapping."""

import csv
import json
import re
from pathlib import Path

from pydantic import ValidationError

from .errors import DatasetMappingError
from .models import QuestionDefinition, QuestionType

QUESTION_LINE = re.compile(r"^\s*(\d{1,3})[.)]\s+\S")
STUDENT_ID = re.compile(r"^Student_[1-9]\d*$")


def load_question_catalog(path: Path) -> list[QuestionDefinition]:
    if not path.is_file():
        raise DatasetMappingError("question_file_missing", "Question file was not found.")
    if path.suffix.casefold() == ".json":
        return _load_question_catalog_json(path)
    definitions: list[QuestionDefinition] = []
    question_type = QuestionType.UNKNOWN
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        raise DatasetMappingError("question_file_unreadable", "Question file could not be read.") from None

    for line in lines:
        lowered = line.casefold()
        if "multiple choice" in lowered:
            question_type = QuestionType.MULTIPLE_CHOICE
        elif "short answer" in lowered:
            question_type = QuestionType.SHORT_ANSWER
        match = QUESTION_LINE.match(line)
        if match:
            number = int(match.group(1))
            definitions.append(
                QuestionDefinition(
                    question_id=f"Q{number}",
                    number=number,
                    question_type=question_type,
                )
            )
    numbers = [definition.number for definition in definitions]
    if not numbers or len(numbers) != len(set(numbers)):
        raise DatasetMappingError(
            "invalid_question_catalog",
            "Question file must contain unique numbered questions.",
        )
    if numbers != sorted(numbers):
        raise DatasetMappingError(
            "invalid_question_order",
            "Question numbers must appear in increasing order.",
        )
    return definitions


def _load_question_catalog_json(path: Path) -> list[QuestionDefinition]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, dict):
            payload = payload.get("questions")
        if not isinstance(payload, list):
            raise ValueError("Question catalog must be a JSON array.")
        definitions = [
            QuestionDefinition.model_validate(item)
            for item in payload
        ]
    except (OSError, UnicodeError, json.JSONDecodeError, ValidationError, ValueError):
        raise DatasetMappingError(
            "invalid_question_catalog",
            "JSON question catalog must contain valid question definitions.",
        ) from None
    question_ids = [item.question_id for item in definitions]
    labels = [item.label or str(item.number) for item in definitions]
    if (
        not definitions
        or len(question_ids) != len(set(question_ids))
        or len(labels) != len(set(label.casefold() for label in labels))
    ):
        raise DatasetMappingError(
            "invalid_question_catalog",
            "JSON question catalog must contain unique question IDs and labels.",
        )
    return definitions


def validate_student_mapping(
    pdf_directory: Path,
    marks_csv_path: Path,
) -> dict[str, Path]:
    """Require one-to-one equality between PDF stems and anonymized Student_IDs."""
    if not pdf_directory.is_dir() or not marks_csv_path.is_file():
        raise DatasetMappingError(
            "mapping_inputs_missing",
            "Student PDF directory or marks CSV was not found.",
        )
    pdfs = sorted(
        path
        for path in pdf_directory.iterdir()
        if path.is_file() and path.suffix.casefold() == ".pdf"
    )
    pdf_ids = [path.stem for path in pdfs]
    if not pdfs or any(STUDENT_ID.fullmatch(student_id) is None for student_id in pdf_ids):
        raise DatasetMappingError(
            "invalid_pdf_identifiers",
            "Student PDFs must use unique Student_N basenames.",
        )
    if len(pdf_ids) != len(set(pdf_ids)):
        raise DatasetMappingError(
            "duplicate_pdf_identifiers",
            "Student PDF basenames must be unique.",
        )

    try:
        with marks_csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            if not reader.fieldnames or "Student_ID" not in reader.fieldnames:
                raise DatasetMappingError(
                    "student_id_column_missing",
                    "Marks CSV must contain the Student_ID column.",
                )
            mark_ids = [
                (row.get("Student_ID") or "").strip()
                for row in reader
            ]
    except DatasetMappingError:
        raise
    except (OSError, UnicodeError, csv.Error):
        raise DatasetMappingError(
            "marks_csv_unreadable",
            "Marks CSV could not be read.",
        ) from None

    if any(STUDENT_ID.fullmatch(student_id) is None for student_id in mark_ids):
        raise DatasetMappingError(
            "invalid_marks_identifiers",
            "Marks CSV Student_ID values must use the anonymized Student_N format.",
        )
    if len(mark_ids) != len(set(mark_ids)):
        raise DatasetMappingError(
            "duplicate_marks_identifiers",
            "Marks CSV Student_ID values must be unique.",
        )
    if set(mark_ids) != set(pdf_ids):
        raise DatasetMappingError(
            "mapping_mismatch",
            "PDF basenames and marks CSV Student_ID values do not match exactly.",
        )
    by_id = {path.stem: path for path in pdfs}
    return {student_id: by_id[student_id] for student_id in sorted(by_id, key=_student_number)}


def _student_number(student_id: str) -> int:
    return int(student_id.removeprefix("Student_"))
