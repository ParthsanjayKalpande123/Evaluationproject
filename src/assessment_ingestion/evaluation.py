"""Evaluation metrics for manually verified extraction benchmarks."""

import re
import unicodedata

from .models import AnswerRecord


def transcription_error_rates(reference: str, hypothesis: str) -> dict[str, float | None]:
    reference = _evaluation_text(reference)
    hypothesis = _evaluation_text(hypothesis)
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    return {
        "character_error_rate": (
            _edit_distance(reference, hypothesis) / len(reference)
            if reference
            else (0.0 if not hypothesis else None)
        ),
        "word_error_rate": (
            _edit_distance(reference_words, hypothesis_words) / len(reference_words)
            if reference_words
            else (0.0 if not hypothesis_words else None)
        ),
    }


def boundary_metrics(
    reference_boundaries: set[tuple[int, str]],
    predicted_boundaries: set[tuple[int, str]],
) -> dict[str, float]:
    true_positives = len(reference_boundaries & predicted_boundaries)
    precision = (
        true_positives / len(predicted_boundaries)
        if predicted_boundaries
        else (1.0 if not reference_boundaries else 0.0)
    )
    recall = (
        true_positives / len(reference_boundaries)
        if reference_boundaries
        else (1.0 if not predicted_boundaries else 0.0)
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def question_assignment_accuracy(
    reference: dict[str, str],
    predicted: dict[str, str],
) -> float | None:
    if not reference:
        return None
    correct = sum(
        _evaluation_text(predicted.get(question_id, ""))
        == _evaluation_text(reference_text)
        for question_id, reference_text in reference.items()
    )
    return correct / len(reference)


def mcq_accuracy(reference: dict[str, str], predicted: dict[str, str]) -> float | None:
    if not reference:
        return None
    correct = sum(
        _evaluation_text(predicted.get(question_id, "")).upper()
        == _evaluation_text(answer).upper()
        for question_id, answer in reference.items()
    )
    return correct / len(reference)


def review_rate(answers: list[AnswerRecord]) -> float | None:
    if not answers:
        return None
    flagged = sum(bool(answer.review_flags) for answer in answers)
    return flagged / len(answers)


def _evaluation_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _edit_distance(reference: str | list[str], hypothesis: str | list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, reference_item in enumerate(reference, start=1):
        current = [row]
        for column, hypothesis_item in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (reference_item != hypothesis_item),
                )
            )
        previous = current
    return previous[-1]
