"""Print before/after post-OCR results for each saved evaluation cohort."""

import argparse
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "runs"
    / "mcq-layout-10fresh-20261015"
    / "50_student_generalized_summary.json"
)
DEFAULT_VISION_OCR_DIR = (
    PROJECT_ROOT / "data" / "processed" / "runs" / "all50-20261009" / "ocr"
)
COHORTS = (
    ("development_students_1_10", "Students 1-10", range(1, 11)),
    (
        "not_used_to_tune_layout_decoder_students_11_50",
        "Students 11-50",
        range(11, 51),
    ),
    ("all_50", "All 50 students", range(1, 51)),
)


def mean_vision_confidence(ocr_directory: Path, student_numbers: range) -> float:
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
        raise ValueError(f"No Vision word confidence values found in {ocr_directory}.")
    return sum(confidences) / len(confidences)


def _phase_metrics(total: int, values: dict[str, Any]) -> dict[str, int | float]:
    emitted = round(total * float(values["coverage_percent"]) / 100)
    correct = int(values["exact_matches"])
    if emitted > total or correct > emitted:
        raise ValueError("Run summary has inconsistent emission and correctness counts.")
    return {
        "total": total,
        "emitted": emitted,
        "correct": correct,
        "abstentions": total - emitted,
        "coverage": 100 * emitted / total,
        "selective_accuracy": 100 * correct / emitted if emitted else 0.0,
        "all_item_accuracy": 100 * correct / total,
    }


def print_results(summary_path: Path, vision_ocr_directory: Path) -> None:
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read cohort run summary: {summary_path}") from error
    cohort_results = summary.get("cohort_results")
    if not isinstance(cohort_results, dict):
        raise ValueError("Run summary has no cohort_results object.")

    print(f"Post-OCR cohort evaluation: {summary_path.parent.name}")
    print("Teacher-selected MCQ options; abstentions count as incorrect in all-item accuracy.")
    print()
    print(
        f"{'Cohort':<23} {'Stage':<23} {'N':>5} {'E':>5} {'C':>5} {'A':>5} "
        f"{'Coverage':>10} {'Selective':>11} {'All-item':>10} {'Vision conf.':>13}"
    )
    print("-" * 119)

    for key, label, student_numbers in COHORTS:
        result = cohort_results.get(key)
        if not isinstance(result, dict):
            raise ValueError(f"Run summary is missing cohort {key}.")
        mcq = result.get("mcq", {})
        baseline = mcq.get("baseline_segment_text")
        post_ocr = mcq.get("layout_direct_only_abstaining")
        if not isinstance(baseline, dict) or not isinstance(post_ocr, dict):
            raise ValueError(f"Run summary has incomplete MCQ results for {label}.")
        total = int(baseline["matched_answers"])
        if total != int(post_ocr["matched_answers"]):
            raise ValueError(f"Before/after denominators differ for {label}.")
        confidence = mean_vision_confidence(vision_ocr_directory, student_numbers)

        for stage, source in (
            ("Before post-OCR", baseline),
            ("After post-OCR", post_ocr),
        ):
            metrics = _phase_metrics(total, source)
            print(
                f"{label:<23} {stage:<23} "
                f"{metrics['total']:>5} {metrics['emitted']:>5} "
                f"{metrics['correct']:>5} {metrics['abstentions']:>5} "
                f"{metrics['coverage']:>9.2f}% {metrics['selective_accuracy']:>10.2f}% "
                f"{metrics['all_item_accuracy']:>9.2f}% {confidence:>13.4f}"
            )

    print()
    print("Whole-document transcription agreement (supplied workbook reference)")
    print(
        f"{'Cohort':<23} {'Stage':<18} {'Answers':>8} "
        f"{'Character acc.':>16} {'Word acc.':>12} {'Edit similarity':>17}"
    )
    print("-" * 98)
    for key, label, _ in COHORTS:
        result = cohort_results[key]["whole_document"]
        before = result["baseline_segment_text"]
        after = result["direct_layout_choices_with_abstention"]
        for stage, values in (
            ("Before post-OCR", before),
            ("After post-OCR", after),
        ):
            print(
                f"{label:<23} {stage:<18} {int(values['matched_answers']):>8} "
                f"{float(values['character_accuracy_percent']):>15.2f}% "
                f"{float(values['word_accuracy_percent']):>11.2f}% "
                f"{float(values['normalized_edit_similarity_percent']):>16.2f}%"
            )

    print()
    print(
        "Vision word confidence is unchanged by the post-OCR stage and is an "
        "uncalibrated confidence signal, not OCR accuracy."
    )
    print(
        "The post-OCR stage reuses saved Vision text/geometry; review-only "
        "interpolation suggestions are excluded."
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Print before/after post-OCR metrics for all saved cohorts."
    )
    parser.add_argument("--summary", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--vision-ocr-dir", type=Path, default=DEFAULT_VISION_OCR_DIR)
    args = parser.parse_args()
    try:
        print_results(args.summary, args.vision_ocr_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not report post-OCR results: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
