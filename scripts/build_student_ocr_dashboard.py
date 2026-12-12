"""Build a private, static dashboard data file from one OCR run and its reference."""

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDENT_ID_PATTERN = re.compile(r"^Student_[1-9]\d*$")
UNAVAILABLE_REFERENCE_VALUES = {
    "no answer",
    "not found",
    "question only",
}


def _normalize(text: str | None) -> str:
    return re.sub(
        r"\s+",
        " ",
        unicodedata.normalize("NFKC", text or ""),
    ).strip()


def _edit_distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for row_index, left_item in enumerate(left, start=1):
        current = [row_index]
        for column_index, right_item in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column_index] + 1,
                    previous[column_index - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def _read_references(workbook_path: Path, student_id: str) -> dict[str, dict[str, str]]:
    student_number = int(student_id.removeprefix("Student_"))
    sheet_name = f"Student {student_number} Answers"
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        if sheet_name not in workbook.sheetnames:
            raise ValueError(f"Ground-truth worksheet not found: {sheet_name}")
        worksheet = workbook[sheet_name]
        rows = worksheet.iter_rows(values_only=True)
        header = next(rows, None)
        if header is None:
            raise ValueError(f"Ground-truth worksheet is empty: {sheet_name}")
        columns = {
            str(value).strip(): index
            for index, value in enumerate(header)
            if value is not None
        }
        required = {
            "Question No.",
            "Answer Type",
            "Exact Visible Transcription",
            "Status / Notes",
        }
        missing = required - columns.keys()
        if missing:
            raise ValueError(
                "Ground-truth worksheet is missing columns: "
                + ", ".join(sorted(missing))
            )

        references: dict[str, dict[str, str]] = {}
        for row in rows:
            if not row or not any(value is not None for value in row):
                continue
            question_id = str(row[columns["Question No."]] or "").strip().upper()
            if not re.fullmatch(r"Q\d+", question_id):
                continue
            answer_type = str(row[columns["Answer Type"]] or "").strip()
            if question_id in references:
                raise ValueError(f"Duplicate ground-truth question: {question_id}")
            references[question_id] = {
                "answer_type": answer_type,
                "text": str(
                    row[columns["Exact Visible Transcription"]] or ""
                ).strip(),
                "note": str(row[columns["Status / Notes"]] or "").strip(),
            }
        if not references:
            raise ValueError(f"No ground-truth answers found for {student_id}.")
        return references
    finally:
        workbook.close()


def _reference_status(reference: dict[str, str]) -> str:
    text = _normalize(reference["text"])
    note = reference["note"].casefold()
    if not text:
        return "unavailable"
    if text.casefold() in UNAVAILABLE_REFERENCE_VALUES or text.startswith("[No "):
        return "unavailable"
    if "uncertain" in note or "partly cut off" in note:
        return "uncertain"
    return "confirmed"


def _score(records: list[dict[str, Any]], include_uncertain: bool) -> dict[str, Any]:
    eligible = [
        record
        for record in records
        if record["reference_status"] == "confirmed"
        or (include_uncertain and record["reference_status"] == "uncertain")
    ]
    if not eligible:
        return {
            "sample_size": 0,
            "reference_characters": 0,
            "reference_words": 0,
            "coverage_percent": None,
            "exact_matches": 0,
            "exact_match_percent": None,
            "character_accuracy_percent": None,
            "word_accuracy_percent": None,
            "normalized_edit_similarity_percent": None,
        }

    reference_characters = 0
    reference_words = 0
    character_edits = 0
    word_edits = 0
    similarity_denominator = 0
    exact_matches = 0
    covered = 0

    for record in eligible:
        reference = _normalize(record["reference_text"])
        prediction = _normalize(record["prediction"])
        reference_words_list = reference.split()
        prediction_words = prediction.split()
        reference_characters += len(reference)
        reference_words += len(reference_words_list)
        character_edits += _edit_distance(list(reference), list(prediction))
        word_edits += _edit_distance(reference_words_list, prediction_words)
        similarity_denominator += max(len(reference), len(prediction))
        exact_matches += prediction == reference
        covered += bool(prediction)

    return {
        "sample_size": len(eligible),
        "reference_characters": reference_characters,
        "reference_words": reference_words,
        "coverage_percent": round(100 * covered / len(eligible), 2),
        "exact_matches": exact_matches,
        "exact_match_percent": round(100 * exact_matches / len(eligible), 2),
        "character_accuracy_percent": round(
            100 * (1 - character_edits / reference_characters),
            2,
        )
        if reference_characters
        else None,
        "word_accuracy_percent": round(
            100 * (1 - word_edits / reference_words),
            2,
        )
        if reference_words
        else None,
        "normalized_edit_similarity_percent": round(
            100 * (1 - character_edits / similarity_denominator),
            2,
        )
        if similarity_denominator
        else None,
    }


def _score_mcq(records: list[dict[str, Any]], include_uncertain: bool) -> dict[str, Any]:
    eligible = [
        record
        for record in records
        if record["answer_type"].casefold() == "mcq"
        and (
            record["reference_status"] == "confirmed"
            or (include_uncertain and record["reference_status"] == "uncertain")
        )
    ]
    correct = sum(
        _normalize(record["prediction"]).upper()
        == _normalize(record["reference_text"]).upper()
        for record in eligible
    )
    return {
        "sample_size": len(eligible),
        "correct": correct,
        "accuracy_percent": round(100 * correct / len(eligible), 2)
        if eligible
        else None,
    }


def _mean_vision_word_confidence(ocr_directory: Path, student_numbers: range) -> float:
    confidences: list[float] = []
    for student_number in student_numbers:
        path = ocr_directory / f"Student_{student_number}.json"
        try:
            extraction = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read saved Vision OCR result: {path}") from error
        for page in extraction.get("pages", []):
            for word in page.get("words", []):
                confidence = word.get("confidence")
                if isinstance(confidence, (int, float)):
                    confidences.append(float(confidence))
    if not confidences:
        raise ValueError(f"No Vision word confidences found in {ocr_directory}.")
    return round(sum(confidences) / len(confidences), 6)


def _mcq_phase_metrics(
    total_items: int,
    source_metrics: dict[str, Any],
    mean_vision_confidence: float,
) -> dict[str, Any]:
    emitted = round(total_items * float(source_metrics["coverage_percent"]) / 100)
    correct = int(source_metrics["exact_matches"])
    if emitted > total_items or correct > emitted:
        raise ValueError("Cohort summary contains inconsistent MCQ counts.")
    return {
        "total_items": total_items,
        "emitted": emitted,
        "correct": correct,
        "abstentions": total_items - emitted,
        "coverage_percent": round(100 * emitted / total_items, 2),
        "selective_accuracy_percent": round(100 * correct / emitted, 2)
        if emitted
        else None,
        "all_item_accuracy_percent": round(100 * correct / total_items, 2),
        "mean_vision_word_confidence": mean_vision_confidence,
    }


def _build_cohort_results(
    summary_path: Path,
    vision_ocr_directory: Path,
) -> dict[str, Any]:
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read cohort run summary: {summary_path}") from error

    definitions = [
        (
            "development_students_1_10",
            "Students 1–10",
            "Decoder development cohort",
            range(1, 11),
        ),
        (
            "not_used_to_tune_layout_decoder_students_11_50",
            "Students 11–50",
            "Decoder-untuned cohort",
            range(11, 51),
        ),
        (
            "all_50",
            "All 50 students",
            "Full evaluation cohort",
            range(1, 51),
        ),
    ]
    source_cohorts = summary.get("cohort_results")
    if not isinstance(source_cohorts, dict):
        raise ValueError("Cohort run summary has no cohort_results object.")

    cohorts: list[dict[str, Any]] = []
    for key, label, description, student_numbers in definitions:
        source = source_cohorts.get(key)
        if not isinstance(source, dict):
            raise ValueError(f"Cohort run summary is missing {key}.")
        mcq = source.get("mcq")
        whole_document = source.get("whole_document")
        if not isinstance(mcq, dict) or not isinstance(whole_document, dict):
            raise ValueError(f"Cohort run summary has incomplete results for {key}.")
        baseline = mcq.get("baseline_segment_text")
        layout = mcq.get("layout_direct_only_abstaining")
        baseline_text = whole_document.get("baseline_segment_text")
        layout_text = whole_document.get("direct_layout_choices_with_abstention")
        if not all(
            isinstance(value, dict)
            for value in (baseline, layout, baseline_text, layout_text)
        ):
            raise ValueError(f"Cohort run summary has incomplete metrics for {key}.")

        mean_confidence = _mean_vision_word_confidence(
            vision_ocr_directory,
            student_numbers,
        )
        total_items = int(baseline["matched_answers"])
        if total_items != int(layout["matched_answers"]):
            raise ValueError(f"Before/after MCQ denominators differ for {key}.")

        cohorts.append(
            {
                "id": key,
                "label": label,
                "description": description,
                "mcq": {
                    "before": _mcq_phase_metrics(
                        total_items,
                        baseline,
                        mean_confidence,
                    ),
                    "after": _mcq_phase_metrics(
                        total_items,
                        layout,
                        mean_confidence,
                    ),
                },
                "whole_document": {
                    "matched_answers": int(baseline_text["matched_answers"]),
                    "before": {
                        "character_accuracy_percent": baseline_text[
                            "character_accuracy_percent"
                        ],
                        "word_accuracy_percent": baseline_text[
                            "word_accuracy_percent"
                        ],
                        "normalized_edit_similarity_percent": baseline_text[
                            "normalized_edit_similarity_percent"
                        ],
                    },
                    "after": {
                        "character_accuracy_percent": layout_text[
                            "character_accuracy_percent"
                        ],
                        "word_accuracy_percent": layout_text[
                            "word_accuracy_percent"
                        ],
                        "normalized_edit_similarity_percent": layout_text[
                            "normalized_edit_similarity_percent"
                        ],
                    },
                },
            }
        )

    return {
        "source_run": summary_path.parent.name,
        "before_label": "Before post-OCR layout processing",
        "after_label": "After post-OCR layout processing",
        "method_note": (
            "The post-OCR decoder reuses saved Google Vision words and their "
            "bounding boxes; it makes no new Vision or Gemini calls. Before "
            "processing, E counts non-empty baseline MCQ answer predictions; "
            "after processing, E counts direct A–D layout choices. Review-only "
            "interpolation suggestions are excluded."
        ),
        "confidence_note": (
            "Mean Vision word confidence is calculated from the original "
            "saved Vision word records. It is the same before and after "
            "post-OCR processing and is not a recognition-accuracy score."
        ),
        "cohorts": cohorts,
    }


def build_dashboard_data(
    student_id: str,
    comparison_path: Path,
    workbook_path: Path,
    cohort_summary_path: Path,
    vision_ocr_directory: Path,
) -> dict[str, Any]:
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    if comparison.get("student_id") != student_id:
        raise ValueError("Student ID does not match the TrOCR comparison file.")
    if comparison.get("comparison_provider") != "huggingface_trocr":
        raise ValueError("Input file is not a TrOCR comparison result.")
    answers = comparison.get("answers")
    if not isinstance(answers, list):
        raise ValueError("TrOCR comparison file has no answers array.")

    references = _read_references(workbook_path, student_id)
    predictions: dict[str, dict[str, Any]] = {}
    for answer in answers:
        question_id = str(answer.get("question_id") or "").upper()
        if not re.fullmatch(r"Q\d+", question_id):
            continue
        if question_id in predictions:
            raise ValueError(f"Duplicate OCR answer: {question_id}")
        predictions[question_id] = answer

    records: list[dict[str, Any]] = []
    for question_id, reference in references.items():
        answer = predictions.get(question_id, {})
        original_text = str(answer.get("original_extracted_text") or "")
        normalized_original = str(
            answer.get("original_normalized_text")
            if answer.get("original_normalized_text") is not None
            else original_text
        )
        trocr_text = str(answer.get("trocr_text") or "")
        record = {
            "question_id": question_id,
            "answer_type": reference["answer_type"],
            "reference_text": reference["text"],
            "reference_note": reference["note"],
            "reference_status": _reference_status(reference),
            "google_vision_text": original_text,
            "google_vision_prediction": normalized_original,
            "trocr_text": trocr_text,
            "trocr_prediction": trocr_text,
            "line_count": len(answer.get("lines") or []),
            "comparison_status": answer.get("status", "missing_prediction"),
        }
        records.append(record)

    confirmed_metrics = {
        "google_vision": _score(
            [
                {**record, "prediction": record["google_vision_prediction"]}
                for record in records
            ],
            include_uncertain=False,
        ),
        "trocr": _score(
            [
                {**record, "prediction": record["trocr_prediction"]}
                for record in records
            ],
            include_uncertain=False,
        ),
    }

    sensitivity_metrics = {
        "google_vision": _score(
            [
                {**record, "prediction": record["google_vision_prediction"]}
                for record in records
            ],
            include_uncertain=True,
        ),
        "trocr": _score(
            [
                {**record, "prediction": record["trocr_prediction"]}
                for record in records
            ],
            include_uncertain=True,
        ),
    }
    mcq_metrics = {
        "google_vision": _score_mcq(
            [
                {**record, "prediction": record["google_vision_prediction"]}
                for record in records
            ],
            include_uncertain=False,
        ),
        "trocr": _score_mcq(
            [
                {**record, "prediction": record["trocr_prediction"]}
                for record in records
            ],
            include_uncertain=False,
        ),
    }

    return {
        "schema_version": "1.0",
        "student_id": student_id,
        "source_document_id": comparison.get("source_document_id"),
        "model": comparison.get("model"),
        "baseline_provider": comparison.get("original_provider"),
        "comparison_provider": comparison.get("comparison_provider"),
        "device": comparison.get("device"),
        "method_note": comparison.get("note", ""),
        "scope_note": (
            "Single-student pilot. TrOCR read line crops grouped from existing "
            "Google Vision word boxes; this is not a standalone full-page "
            "TrOCR run. The workbook transcription is a reference, not an "
            "independently adjudicated ground truth. Results should not be "
            "generalized to other students."
        ),
        "reference_source": "Students_1_to_50_Extracted_Answers.xlsx",
        "scoring": {
            "normalization": "Unicode NFKC and collapsed whitespace; spelling and punctuation preserved.",
            "character_accuracy": "100 × (1 − pooled character edit distance / reference characters); not clipped at zero.",
            "word_accuracy": "100 × (1 − pooled token edit distance / reference words); whitespace tokenization.",
            "normalized_edit_similarity": "100 × (1 − pooled character edits / sum of max(reference length, prediction length)).",
            "exact_match": "Full normalized answer equality; case-sensitive.",
            "mcq_accuracy": "Choice comparison after whitespace normalization and case folding.",
            "uncertain_handling": "Q20 is marked partly cut off and is excluded from primary metrics; sensitivity metrics include it.",
        },
        "metrics": confirmed_metrics,
        "sensitivity_metrics_including_uncertain": sensitivity_metrics,
        "mcq_metrics": mcq_metrics,
        "cohort_results": _build_cohort_results(
            cohort_summary_path,
            vision_ocr_directory,
        ),
        "answers": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the private data snapshot for the single-student OCR dashboard."
    )
    parser.add_argument("--student-id", default="Student_10")
    parser.add_argument(
        "--comparison-json",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "runs"
        / "student10-trocr-comparison"
        / "Student_10.json",
    )
    parser.add_argument(
        "--ground-truth-xlsx",
        type=Path,
        default=PROJECT_ROOT
        / "Dataset"
        / "Students_1_to_50_Extracted_Answers.xlsx",
    )
    parser.add_argument(
        "--cohort-summary",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "runs"
        / "mcq-layout-10fresh-20261015"
        / "50_student_generalized_summary.json",
    )
    parser.add_argument(
        "--vision-ocr-dir",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "runs"
        / "all50-20261009"
        / "ocr",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "frontend"
        / "data"
        / "student10.json",
    )
    args = parser.parse_args()
    if not STUDENT_ID_PATTERN.fullmatch(args.student_id):
        parser.error("--student-id must be a pseudonymous Student_N ID.")
    for label, path in (
        ("comparison JSON", args.comparison_json),
        ("ground-truth workbook", args.ground_truth_xlsx),
    ):
        if not path.is_file():
            parser.error(f"{label} not found: {path}")

    try:
        data = build_dashboard_data(
            args.student_id,
            args.comparison_json,
            args.ground_truth_xlsx,
            args.cohort_summary,
            args.vision_ocr_dir,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Dashboard data generation failed: {error}", file=sys.stderr)
        return 1
    print(f"Dashboard data written to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
