"""Stable question-answer text export."""

import json
import os
from pathlib import Path
import tempfile

from .errors import DocumentIngestionError
from .models import DocumentExtraction
from .storage import write_extraction


def render_question_answer_text(result: DocumentExtraction) -> str:
    lines: list[str] = []
    for answer in result.answers:
        text = " ".join(answer.normalized_text.split())
        if not text:
            text = "[MISSING — REVIEW REQUIRED]"
        lines.append(f"{answer.question_id} - {text}")
    return "\n".join(lines) + ("\n" if lines else "")


def write_text_output(result: DocumentExtraction, output_directory: Path) -> Path:
    destination = output_directory / f"{result.student_id}.txt"
    temporary_path: Path | None = None
    try:
        output_directory.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{result.student_id}.",
            suffix=".tmp",
            dir=output_directory,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(render_question_answer_text(result))
        os.replace(temporary_path, destination)
    except OSError:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                raise DocumentIngestionError(
                    "text_output_cleanup_failed",
                    "Temporary TXT output could not be removed.",
                ) from None
        raise DocumentIngestionError(
            "text_output_write_failed",
            "TXT output could not be written.",
        ) from None
    return destination


def write_standardized_outputs(
    result: DocumentExtraction,
    json_directory: Path,
    text_directory: Path,
) -> tuple[Path, Path]:
    return (
        write_extraction(result, json_directory),
        write_text_output(result, text_directory),
    )


def write_llm_outputs(
    result: DocumentExtraction,
    review_report: dict[str, object],
    output_directory: Path,
) -> tuple[Path, Path, Path]:
    json_path = output_directory / "extracted_answers.json"
    text_path = output_directory / "extracted_answers.txt"
    review_path = output_directory / "extraction_review_report.json"
    _atomic_write_text(
        json_path,
        result.model_dump_json(indent=2),
        "llm_json_output_failed",
    )
    _atomic_write_text(
        text_path,
        render_question_answer_text(result),
        "llm_text_output_failed",
    )
    _atomic_write_text(
        review_path,
        json.dumps(review_report, ensure_ascii=False, indent=2) + "\n",
        "llm_review_output_failed",
    )
    return json_path, text_path, review_path


def _atomic_write_text(destination: Path, contents: str, error_code: str) -> None:
    temporary_path: Path | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.stem}.",
            suffix=".tmp",
            dir=destination.parent,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(contents)
            if destination.suffix == ".json":
                json.loads(contents)
        os.replace(temporary_path, destination)
    except (OSError, ValueError):
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                raise DocumentIngestionError(
                    "llm_output_cleanup_failed",
                    "Temporary output could not be removed.",
                ) from None
        raise DocumentIngestionError(
            error_code,
            "LLM extraction output could not be written.",
        ) from None
