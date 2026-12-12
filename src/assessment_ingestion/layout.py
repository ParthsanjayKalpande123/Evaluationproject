"""Geometry-aware OCR reading-order reconstruction."""

from dataclasses import dataclass
from statistics import mean, median

from .models import OCRPage, OCRWord, PageProfile


@dataclass
class OCRLine:
    page_number: int
    text: str
    words: list[OCRWord]
    question_text: str | None = None
    marker_confidence: float | None = None
    section_context: str | None = None


def reconstruct_reading_order(
    page: OCRPage,
    profile: PageProfile | None = None,
    strategy: str = "auto",
) -> list[OCRLine]:
    if strategy not in {"auto", "row_major", "column_major"}:
        raise ValueError("Reading order must be auto, row_major, or column_major.")
    if not page.words:
        lines = [
            OCRLine(page_number=page.page_number, text=line, words=[])
            for line in page.raw_text.splitlines()
            if line.strip()
        ]
        return lines or [OCRLine(page_number=page.page_number, text="", words=[])]

    grouped = _group_words_into_lines(page.words)
    use_columns = strategy == "column_major" or (
        strategy == "auto" and profile is not None and profile.column_count > 1
    )
    if use_columns:
        centers = _column_centers(grouped, page.width or 0)
        return sorted(
            (_line_from_words(page.page_number, words) for words in grouped),
            key=lambda line: (
                _column_for_line(line, centers),
                _line_y(line),
                _line_x(line),
            ),
        )
    return [
        _line_from_words(page.page_number, words)
        for words in sorted(grouped, key=lambda words: (_word_center_y(words[0]), _word_left(words[0])))
    ]


def _group_words_into_lines(words: list[OCRWord]) -> list[list[OCRWord]]:
    heights = [
        word.bounding_box.height
        for word in words
        if word.bounding_box is not None and word.bounding_box.height > 0
    ]
    tolerance = max(4.0, median(heights) * 0.65) if heights else 8.0
    sorted_words = sorted(words, key=lambda word: (_word_center_y(word), _word_left(word)))
    grouped: list[list[OCRWord]] = []
    centers: list[float] = []
    for word in sorted_words:
        center_y = _word_center_y(word)
        candidates = [
            index for index, center in enumerate(centers)
            if abs(center_y - center) <= tolerance
        ]
        candidates = [
            index
            for index in candidates
            if _horizontal_gap(grouped[index], word) <= max(24.0, tolerance * 4)
        ]
        if candidates:
            index = min(
                candidates,
                key=lambda candidate: abs(center_y - centers[candidate]),
            )
            grouped[index].append(word)
            centers[index] = mean(_word_center_y(item) for item in grouped[index])
        else:
            grouped.append([word])
            centers.append(center_y)
    return grouped


def _horizontal_gap(line_words: list[OCRWord], word: OCRWord) -> float:
    left = _word_left(word)
    previous_right = max(
        _word_left(item) + (item.bounding_box.width if item.bounding_box else 0)
        for item in line_words
    )
    return max(0.0, left - previous_right)


def _line_from_words(page_number: int, words: list[OCRWord]) -> OCRLine:
    ordered_words = sorted(words, key=_word_left)
    return OCRLine(
        page_number=page_number,
        text=" ".join(word.text for word in ordered_words),
        words=ordered_words,
    )


def _column_centers(grouped: list[list[OCRWord]], page_width: int) -> list[float]:
    if page_width <= 0:
        return [0.0]
    starts = sorted(_word_left(words[0]) for words in grouped)
    if len(starts) < 4:
        return [0.0]
    gaps = [(right - left, left, right) for left, right in zip(starts, starts[1:])]
    gap, left, right = max(gaps, default=(0, 0, 0))
    if gap < page_width * 0.08:
        return [0.0]
    return [(starts[0] + left) / 2, (right + starts[-1]) / 2]


def _column_for_line(line: OCRLine, centers: list[float]) -> int:
    if len(centers) < 2:
        return 0
    return min(range(len(centers)), key=lambda index: abs(_line_x(line) - centers[index]))


def _line_y(line: OCRLine) -> float:
    return _word_center_y(line.words[0]) if line.words else 0.0


def _line_x(line: OCRLine) -> int:
    return _word_left(line.words[0]) if line.words else 0


def _word_center_y(word: OCRWord) -> float:
    box = word.bounding_box
    return float(box.y + box.height / 2) if box else 0.0


def _word_left(word: OCRWord) -> int:
    return word.bounding_box.x if word.bounding_box else 0
