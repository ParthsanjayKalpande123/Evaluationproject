"""Question-number segmentation for line-oriented OCR output."""

import re
import unicodedata
from dataclasses import dataclass, field
from statistics import mean, median

from .models import (
    AnswerRecord,
    OCRPage,
    OCRWord,
    ProcessingStatus,
    QuestionDefinition,
    ReviewFlag,
)

QUESTION_PREFIX = re.compile(
    r"^\s*\(?\s*(?:q(?:uestion)?[.)]?\s*)?(\d{1,2})\s*\)?(?:[.):]\s*|\s+|$)(?P<rest>.*)$",
    re.IGNORECASE,
)


@dataclass
class OCRLine:
    page_number: int
    text: str
    words: list[OCRWord]
    question_text: str | None = None
    marker_confidence: float | None = None


@dataclass
class QuestionSegment:
    number: int
    lines: list[OCRLine] = field(default_factory=list)
    marker_confidence: float | None = None
    sequence_confidence: float = 1.0
    flags: set[ReviewFlag] = field(default_factory=set)


def segment_answers(
    student_id: str,
    source_document_id: str,
    pages: list[OCRPage],
    questions: list[QuestionDefinition],
) -> list[AnswerRecord]:
    question_by_number = {question.number: question for question in questions}
    if not question_by_number:
        return []

    lines = [line for page in pages for line in _page_lines(page)]
    page_by_number = {page.page_number: page for page in pages}
    segments: list[QuestionSegment] = []
    orphan_number_candidates: list[int] = []
    ambiguous_question_numbers: set[int] = set()
    last_number: int | None = None
    for line in lines:
        marker = _question_marker(line, page_by_number=page_by_number)
        if marker is None:
            if segments:
                segments[-1].lines.append(line)
            continue

        number, answer_text, marker_confidence = marker
        if number not in question_by_number:
            orphan_number_candidates.append(number)
            if marker_confidence is not None and marker_confidence < 0.4:
                ambiguous_question_numbers.update(
                    question_number
                    for question_number in question_by_number
                    if _one_digit_edit_apart(number, question_number)
                )
            continue
        if marker_confidence is not None and marker_confidence < 0.4:
            orphan_number_candidates.append(number)
            ambiguous_question_numbers.add(number)
            continue

        if last_number is None:
            sequence_confidence = 1.0 if number == min(question_by_number) else 0.5
        else:
            sequence_confidence = 1.0 if number == last_number + 1 else 0.5
        flags: set[ReviewFlag] = set()
        if last_number is None and number != min(question_by_number):
            sequence_confidence = 0.5
            flags.add(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
        elif last_number is not None and number < last_number:
            flags.add(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
            segments[-1].flags.add(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
        if number in ambiguous_question_numbers:
            flags.add(ReviewFlag.POSSIBLE_OCR_ERROR)
            flags.add(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
        if marker_confidence is None or marker_confidence < 0.65:
            flags.add(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
        if marker_confidence is not None and marker_confidence < 0.4:
            flags.add(ReviewFlag.POSSIBLE_OCR_ERROR)
        line.question_text = answer_text
        line.marker_confidence = marker_confidence
        if segments and segments[-1].number == number:
            segments[-1].flags.add(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
            segments[-1].lines.append(line)
            segments[-1].marker_confidence = min(
                value
                for value in (segments[-1].marker_confidence, marker_confidence)
                if value is not None
            ) if segments[-1].marker_confidence is not None and marker_confidence is not None else None
            last_number = number
            continue
        segments.append(
            QuestionSegment(
                number=number,
                lines=[line],
                marker_confidence=marker_confidence,
                sequence_confidence=sequence_confidence,
                flags=flags,
            )
        )
        last_number = number

    by_number: dict[int, list[QuestionSegment]] = {}
    for segment in segments:
        by_number.setdefault(segment.number, []).append(segment)

    records: list[AnswerRecord] = []
    all_pages_unreadable = bool(pages) and all(
        ReviewFlag.UNREADABLE_TEXT in page.review_flags for page in pages
    )
    for question in questions:
        occurrences = by_number.get(question.number, [])
        if not occurrences:
            missing_flags = [
                ReviewFlag.MISSING_ANSWER,
                ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY,
            ]
            if all_pages_unreadable:
                missing_flags.append(ReviewFlag.UNREADABLE_TEXT)
            if any(
                _one_digit_edit_apart(candidate, question.number)
                for candidate in orphan_number_candidates
            ):
                missing_flags.append(ReviewFlag.POSSIBLE_OCR_ERROR)
            records.append(
                AnswerRecord(
                    student_id=student_id,
                    source_document_id=source_document_id,
                    question_id=question.question_id,
                    question_type=question.question_type,
                    extracted_text="",
                    normalized_text="",
                    segmentation_confidence=0.0,
                    review_flags=missing_flags,
                    processing_status=ProcessingStatus.MISSING,
                )
            )
            continue

        answer_lines: list[str] = []
        evidence: list[OCRWord] = []
        flags: set[ReviewFlag] = set()
        if question.number in ambiguous_question_numbers:
            flags.add(ReviewFlag.POSSIBLE_OCR_ERROR)
            flags.add(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
        page_numbers: set[int] = set()
        marker_confidences: list[float] = []
        sequence_confidences: list[float] = []
        for occurrence in occurrences:
            flags.update(occurrence.flags)
            if occurrence.marker_confidence is not None:
                marker_confidences.append(occurrence.marker_confidence)
            sequence_confidences.append(occurrence.sequence_confidence)
            for line in occurrence.lines:
                page = page_by_number.get(line.page_number)
                if page is not None:
                    flags.update(page.review_flags)
                text = line.question_text if line.question_text is not None else line.text
                if text.strip():
                    answer_lines.append(text.strip())
                if line.words and text == line.text:
                    evidence.extend(line.words)
                elif text.strip():
                    evidence.extend(_words_for_remainder(line, text))
                page_numbers.add(line.page_number)

        extracted_text = "\n".join(answer_lines)
        normalized_text = normalize_ocr_text(extracted_text)
        confidences = [word.confidence for word in evidence if word.confidence is not None]
        ocr_confidence = mean(confidences) if confidences else None
        if not normalized_text:
            flags.add(ReviewFlag.MISSING_ANSWER)
        if ocr_confidence is not None and ocr_confidence < 0.65:
            flags.add(ReviewFlag.LOW_OCR_CONFIDENCE)
        if any(
            word.confidence is not None and word.confidence < 0.4
            for word in evidence
        ):
            flags.add(ReviewFlag.POSSIBLE_OCR_ERROR)
        segmentation_confidence = _segmentation_confidence(
            marker_confidences,
            sequence_confidences,
            question.number == max(question_by_number),
        )
        if ReviewFlag.MISSING_ANSWER in flags:
            status = ProcessingStatus.MISSING
        elif flags:
            status = ProcessingStatus.NEEDS_REVIEW
        else:
            status = ProcessingStatus.COMPLETE
        records.append(
            AnswerRecord(
                student_id=student_id,
                source_document_id=source_document_id,
                question_id=question.question_id,
                question_type=question.question_type,
                extracted_text=extracted_text,
                normalized_text=normalized_text,
                page_start=min(page_numbers) if page_numbers else None,
                page_end=max(page_numbers) if page_numbers else None,
                ocr_confidence=ocr_confidence,
                word_evidence=evidence,
                segmentation_confidence=segmentation_confidence,
                review_flags=sorted(flags, key=lambda flag: flag.value),
                processing_status=status,
            )
        )
    return records


def normalize_ocr_text(text: str) -> str:
    """Normalize Unicode compatibility forms and whitespace only."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _page_lines(page: OCRPage) -> list[OCRLine]:
    if not page.words:
        lines = [
            OCRLine(page_number=page.page_number, text=line, words=[])
            for line in page.raw_text.splitlines()
            if line.strip()
        ]
        return lines or [OCRLine(page_number=page.page_number, text="", words=[])]

    word_heights = [
        word.bounding_box.height
        for word in page.words
        if word.bounding_box is not None and word.bounding_box.height > 0
    ]
    tolerance = max(4.0, median(word_heights) * 0.65) if word_heights else 8.0
    sorted_words = sorted(
        page.words,
        key=lambda word: (
            _word_center_y(word),
            _word_left(word),
        ),
    )
    grouped: list[list[OCRWord]] = []
    centers: list[float] = []
    for word in sorted_words:
        center_y = _word_center_y(word)
        candidates = [
            index
            for index, center in enumerate(centers)
            if abs(center_y - center) <= tolerance
        ]
        if candidates:
            index = min(candidates, key=lambda candidate: abs(center_y - centers[candidate]))
            grouped[index].append(word)
            centers[index] = mean(_word_center_y(item) for item in grouped[index])
        else:
            grouped.append([word])
            centers.append(center_y)

    lines = []
    for words in grouped:
        line_words = sorted(words, key=_word_left)
        lines.append(
            OCRLine(
                page_number=page.page_number,
                text=" ".join(word.text for word in line_words),
                words=line_words,
            )
        )
    return sorted(lines, key=lambda line: (_word_center_y(line.words[0]), _word_left(line.words[0])))


def _question_marker(
    line: OCRLine,
    page_by_number: dict[int, OCRPage],
) -> tuple[int, str, float | None] | None:
    if not line.text:
        return None
    page = page_by_number.get(line.page_number)
    if page and page.width and line.words and line.words[0].bounding_box:
        if line.words[0].bounding_box.x > page.width * 0.3:
            return None
    match = QUESTION_PREFIX.match(line.text)
    if not match:
        return None
    number = int(match.group(1))
    rest = match.group("rest").strip()
    marker_end = match.start("rest")
    prefix_words = _words_before_offset(line, marker_end)
    confidences = [
        word.confidence for word in prefix_words if word.confidence is not None
    ]
    marker_confidence = mean(confidences) if confidences else None
    return number, rest, marker_confidence


def _words_before_offset(line: OCRLine, offset: int) -> list[OCRWord]:
    selected: list[OCRWord] = []
    position = 0
    for word in line.words:
        end = position + len(word.text)
        if position < offset:
            selected.append(word)
        if end >= offset:
            break
        position = end + 1
    return selected


def _words_for_remainder(line: OCRLine, remainder: str) -> list[OCRWord]:
    start = len(line.text) - len(line.text.lstrip())
    if remainder and line.text.endswith(remainder):
        start = len(line.text) - len(remainder)
    selected: list[OCRWord] = []
    position = 0
    for word in line.words:
        end = position + len(word.text)
        if end > start:
            selected.append(word)
        position = end + 1
    return selected


def _segmentation_confidence(
    marker_confidences: list[float],
    sequence_confidences: list[float],
    is_last_question: bool,
) -> float:
    marker_confidence = mean(marker_confidences) if marker_confidences else 0.5
    sequence_confidence = mean(sequence_confidences) if sequence_confidences else 0.0
    end_confidence = 0.85 if is_last_question else 0.75
    return round(min(marker_confidence, sequence_confidence, end_confidence), 3)


def _word_center_y(word: OCRWord) -> float:
    box = word.bounding_box
    return float(box.y + box.height / 2) if box else 0.0


def _word_left(word: OCRWord) -> int:
    return word.bounding_box.x if word.bounding_box else 0


def _one_digit_edit_apart(left: int, right: int) -> bool:
    first, second = str(left), str(right)
    if abs(len(first) - len(second)) > 1:
        return False
    previous = list(range(len(second) + 1))
    for row, first_digit in enumerate(first, start=1):
        current = [row]
        for column, second_digit in enumerate(second, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (first_digit != second_digit),
                )
            )
        previous = current
    return previous[-1] <= 1
