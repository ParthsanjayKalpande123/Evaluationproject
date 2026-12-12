"""Experimental geometry-based decoding for vertically listed MCQ responses."""

import re
from dataclasses import dataclass
from statistics import median
from typing import Literal

from .models import BoundingBox, OCRPage, OCRWord, QuestionDefinition, QuestionType

QUESTION_MARKER = re.compile(r"^\s*(?:Q\s*)?(\d{1,3})\s*[.)]?\s*$", re.IGNORECASE)
OPTION_TOKEN = re.compile(r"^\s*[\[(]?([A-D])[\]).,]?\s*$", re.IGNORECASE)
MAX_HORIZONTAL_GAP_FRACTION = 0.15
MIN_MARKER_OPTION_GAP_FRACTION = -0.01
MIN_LAYOUT_ROWS = 3
MIN_SEQUENCE_FRACTION = 0.8
MAX_INTERPOLATED_MARKER_GAP = 2


@dataclass(frozen=True)
class MCQChoiceEvidence:
    question_id: str
    option: str
    page_number: int
    evidence_source: Literal["layout_alignment", "sequence_interpolation"]
    marker_text: str | None
    marker_box: BoundingBox | None
    option_box: BoundingBox
    vertical_alignment_fraction: float | None
    marker_ocr_confidence: float | None
    option_ocr_confidence: float | None
    supporting_question_ids: tuple[str, ...]


@dataclass(frozen=True)
class MCQLayoutDecode:
    choices: dict[str, MCQChoiceEvidence]
    interpolation_suggestions: dict[str, MCQChoiceEvidence]
    qualifying_pages: tuple[int, ...]
    ambiguous_question_ids: tuple[str, ...]
    geometry_ambiguous_question_ids: tuple[str, ...]


@dataclass(frozen=True)
class _RowCandidate:
    question_id: str
    question_number: int
    marker: OCRWord
    option: OCRWord
    option_label: str
    alignment_fraction: float
    horizontal_gap: float
    supporting_question_ids: tuple[str, ...]
    interpolated: bool = False


def decode_layout_mcq_choices(
    pages: list[OCRPage],
    questions: list[QuestionDefinition],
) -> MCQLayoutDecode:
    """Decode isolated choices aligned with a numbered vertical answer list.

    A page is considered a numbered-answer layout only when at least three
    question/choice rows align and their question numbers follow a consistent
    vertical sequence. The returned OCR evidence is not calibrated confidence.
    """
    mcq_questions = {
        question.number: question
        for question in questions
        if question.question_type == QuestionType.MULTIPLE_CHOICE
    }
    page_rows: dict[int, list[_RowCandidate]] = {}
    ambiguous: set[str] = set()

    for page in pages:
        if page.width is None or page.height is None:
            continue
        marker_rows, ambiguous_rows = _page_row_candidates(
            page,
            mcq_questions,
        )
        ambiguous.update(ambiguous_rows)
        if (
            len(marker_rows) >= MIN_LAYOUT_ROWS
            and _has_consistent_vertical_sequence(marker_rows)
        ):
            page_rows[page.page_number] = marker_rows

    choices_by_question: dict[str, list[_RowCandidate]] = {}
    suggestions_by_question: dict[str, list[_RowCandidate]] = {}
    for page in pages:
        rows = page_rows.get(page.page_number)
        if rows is None:
            continue
        suggestions, page_ambiguous = _interpolate_single_missing_row(
            page,
            rows,
            mcq_questions,
        )
        ambiguous.update(page_ambiguous)
        for row in rows:
            choices_by_question.setdefault(row.question_id, []).append(row)
        for suggestion in suggestions:
            suggestions_by_question.setdefault(
                suggestion.question_id,
                [],
            ).append(suggestion)

    choices: dict[str, MCQChoiceEvidence] = {}
    for question_id, candidates in choices_by_question.items():
        labels = {candidate.option_label for candidate in candidates}
        if len(labels) != 1 or question_id in ambiguous:
            ambiguous.add(question_id)
            continue
        selected = min(
            candidates,
            key=lambda candidate: (
                candidate.alignment_fraction,
                candidate.horizontal_gap,
                candidate.marker.page_number,
            ),
        )
        if selected.marker.bounding_box is None or selected.option.bounding_box is None:
            continue
        choices[question_id] = MCQChoiceEvidence(
            question_id=question_id,
            option=selected.option_label,
            page_number=selected.marker.page_number,
            evidence_source=(
                "sequence_interpolation"
                if selected.interpolated
                else "layout_alignment"
            ),
            marker_text=None if selected.interpolated else selected.marker.text,
            marker_box=None if selected.interpolated else selected.marker.bounding_box,
            option_box=selected.option.bounding_box,
            vertical_alignment_fraction=round(selected.alignment_fraction, 4),
            marker_ocr_confidence=(
                selected.marker.confidence
            ),
            option_ocr_confidence=selected.option.confidence,
            supporting_question_ids=selected.supporting_question_ids,
        )

    interpolation_suggestions: dict[str, MCQChoiceEvidence] = {}
    for question_id, candidates in suggestions_by_question.items():
        labels = {candidate.option_label for candidate in candidates}
        if (
            len(labels) != 1
            or question_id in ambiguous
            or question_id in choices
        ):
            ambiguous.add(question_id)
            continue
        selected = min(
            candidates,
            key=lambda candidate: (
                candidate.alignment_fraction,
                candidate.horizontal_gap,
                candidate.marker.page_number,
            ),
        )
        if selected.option.bounding_box is None:
            continue
        interpolation_suggestions[question_id] = MCQChoiceEvidence(
            question_id=question_id,
            option=selected.option_label,
            page_number=selected.marker.page_number,
            evidence_source="sequence_interpolation",
            marker_text=None,
            marker_box=None,
            option_box=selected.option.bounding_box,
            vertical_alignment_fraction=round(
                selected.alignment_fraction,
                4,
            ),
            marker_ocr_confidence=None,
            option_ocr_confidence=selected.option.confidence,
            supporting_question_ids=selected.supporting_question_ids,
        )

    return MCQLayoutDecode(
        choices=choices,
        interpolation_suggestions=interpolation_suggestions,
        qualifying_pages=tuple(sorted(page_rows)),
        ambiguous_question_ids=tuple(sorted(ambiguous)),
        geometry_ambiguous_question_ids=tuple(sorted(ambiguous)),
    )


def _page_row_candidates(
    page: OCRPage,
    mcq_questions: dict[int, QuestionDefinition],
) -> tuple[list[_RowCandidate], set[str]]:
    words = [
        word
        for word in page.words
        if word.bounding_box is not None and word.bounding_box.height > 0
    ]
    if not words:
        return [], set()
    median_height = median(word.bounding_box.height for word in words if word.bounding_box)
    if page.width is None or page.height is None:
        return [], set()
    page_width = page.width
    page_height = page.height
    vertical_tolerance = max(page_height * 0.004, median_height * 0.75)
    markers: list[tuple[int, QuestionDefinition, OCRWord]] = []
    options: list[tuple[str, OCRWord]] = []
    for word in words:
        marker_match = QUESTION_MARKER.fullmatch(word.text)
        if marker_match:
            question_number = int(marker_match.group(1))
            question = mcq_questions.get(question_number)
            if question is not None:
                markers.append((question_number, question, word))
        option_match = OPTION_TOKEN.fullmatch(word.text)
        if option_match:
            options.append((option_match.group(1).upper(), word))

    rows: list[_RowCandidate] = []
    ambiguous: set[str] = set()
    rows_by_question: dict[str, list[_RowCandidate]] = {}
    for question_number, question, marker in markers:
        marker_box = marker.bounding_box
        assert marker_box is not None
        marker_center_y = marker_box.y + marker_box.height / 2
        candidates: list[_RowCandidate] = []
        for option_label, option in options:
            option_box = option.bounding_box
            assert option_box is not None
            horizontal_gap = option_box.x - (marker_box.x + marker_box.width)
            if not (
                page_width * MIN_MARKER_OPTION_GAP_FRACTION
                <= horizontal_gap
                <= page_width * MAX_HORIZONTAL_GAP_FRACTION
            ):
                continue
            vertical_error = abs(
                marker_center_y - (option_box.y + option_box.height / 2)
            )
            if vertical_error > vertical_tolerance:
                continue
            candidates.append(
                _RowCandidate(
                    question_id=question.question_id,
                    question_number=question_number,
                    marker=marker,
                    option=option,
                    option_label=option_label,
                    alignment_fraction=vertical_error / vertical_tolerance,
                    horizontal_gap=horizontal_gap,
                    supporting_question_ids=(question.question_id,),
                )
            )

        if not candidates:
            continue
        labels = {candidate.option_label for candidate in candidates}
        if len(labels) != 1:
            ambiguous.add(question.question_id)
            continue
        selected = min(
            candidates,
            key=lambda candidate: (
                candidate.alignment_fraction,
                candidate.horizontal_gap,
                -(candidate.option.confidence or 0.0),
            ),
        )
        rows_by_question.setdefault(question.question_id, []).append(selected)

    for question_id, question_rows in rows_by_question.items():
        labels = {row.option_label for row in question_rows}
        if len(labels) != 1:
            ambiguous.add(question_id)
            continue
        rows.append(
            min(
                question_rows,
                key=lambda row: (
                    row.alignment_fraction,
                    row.horizontal_gap,
                    -(row.marker.confidence or 0.0),
                ),
            )
        )
    return rows, ambiguous


def _interpolate_single_missing_row(
    page: OCRPage,
    rows: list[_RowCandidate],
    mcq_questions: dict[int, QuestionDefinition],
) -> tuple[list[_RowCandidate], set[str]]:
    if page.width is None or page.height is None:
        return rows, set()
    by_number = sorted(rows, key=lambda row: row.question_number)
    word_heights = [
        word.bounding_box.height
        for word in page.words
        if word.bounding_box is not None and word.bounding_box.height > 0
    ]
    if not word_heights:
        return rows, set()
    vertical_tolerance = max(page.height * 0.004, median(word_heights) * 0.75)
    inferred: list[_RowCandidate] = []
    ambiguous: set[str] = set()
    for left, right in zip(by_number, by_number[1:]):
        gap = right.question_number - left.question_number
        if gap != MAX_INTERPOLATED_MARKER_GAP:
            continue
        inferred_question = mcq_questions.get(left.question_number + 1)
        if inferred_question is None:
            continue
        marker_left = left.marker.bounding_box
        marker_right = right.marker.bounding_box
        option_left = left.option.bounding_box
        option_right = right.option.bounding_box
        if (
            marker_left is None
            or marker_right is None
            or option_left is None
            or option_right is None
        ):
            continue
        expected_y = (
            marker_left.y
            + marker_left.height / 2
            + marker_right.y
            + marker_right.height / 2
        ) / 2
        expected_x = (option_left.x + option_right.x) / 2
        candidates: list[tuple[float, OCRWord, str]] = []
        for word in page.words:
            match = OPTION_TOKEN.fullmatch(word.text)
            box = word.bounding_box
            if match is None or box is None:
                continue
            center_y = box.y + box.height / 2
            alignment_error = abs(center_y - expected_y)
            if alignment_error > vertical_tolerance:
                continue
            if abs(box.x - expected_x) > page.width * 0.08:
                continue
            if any(word is row.option for row in rows):
                continue
            candidates.append(
                (alignment_error, word, match.group(1).upper())
            )
        if not candidates:
            continue
        labels = {option for _, _, option in candidates}
        question_id = inferred_question.question_id
        if len(labels) != 1:
            ambiguous.add(question_id)
            continue
        alignment_error, selected_word, option = min(
            candidates,
            key=lambda item: (
                item[0],
                abs(item[1].bounding_box.x - expected_x)
                if item[1].bounding_box is not None
                else float("inf"),
                -(item[1].confidence or 0.0),
            ),
        )
        selected_box = selected_word.bounding_box
        left_box = left.marker.bounding_box
        if selected_box is None or left_box is None:
            continue
        inferred.append(
            _RowCandidate(
                question_id=inferred_question.question_id,
                question_number=left.question_number + 1,
                marker=left.marker,
                option=selected_word,
                option_label=option,
                alignment_fraction=alignment_error / vertical_tolerance,
                horizontal_gap=selected_box.x - (left_box.x + left_box.width),
                supporting_question_ids=(
                    left.question_id,
                    right.question_id,
                ),
                interpolated=True,
            )
        )
    return inferred, ambiguous


def _has_consistent_vertical_sequence(rows: list[_RowCandidate]) -> bool:
    ordered = sorted(rows, key=lambda row: row.question_number)
    if len(ordered) < MIN_LAYOUT_ROWS:
        return False
    centers = [
        row.marker.bounding_box.y + row.marker.bounding_box.height / 2
        for row in ordered
        if row.marker.bounding_box is not None
    ]
    if len(centers) < MIN_LAYOUT_ROWS:
        return False
    differences = [
        right - left
        for left, right in zip(centers, centers[1:])
        if right != left
    ]
    if len(differences) < MIN_LAYOUT_ROWS - 1:
        return False
    increasing_fraction = sum(value > 0 for value in differences) / len(differences)
    decreasing_fraction = sum(value < 0 for value in differences) / len(differences)
    return max(increasing_fraction, decreasing_fraction) >= MIN_SEQUENCE_FRACTION
