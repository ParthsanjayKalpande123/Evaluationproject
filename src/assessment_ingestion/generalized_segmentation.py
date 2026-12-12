"""Configurable, evidence-scored question segmentation."""

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .layout import OCRLine, reconstruct_reading_order
from .models import (
    AnswerRecord,
    OCRPage,
    OCRWord,
    PageProfile,
    ProcessingStatus,
    QuestionDefinition,
    ReviewFlag,
    SegmentationEvidence,
    UnmappedSegment,
)


class MarkerPattern(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    expression: str


class SegmentationProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "automatic"
    reading_order: str = "auto"
    left_region_fraction: float = Field(default=0.35, gt=0.0, le=1.0)
    minimum_evidence_score: float = Field(default=0.52, ge=0.0, le=1.0)
    maximum_ocr_marker_confidence: float = Field(default=0.2, ge=0.0, le=1.0)
    question_patterns: list[MarkerPattern]
    section_pattern: str = (
        r"^\s*(?:part|section|unit)\s+(?P<section>[A-Za-z0-9IVXivx]+)"
        r"(?:\s*[:.)-]\s*|\s+|$)(?P<rest>.*)$"
    )


class SegmentationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answers: list[AnswerRecord]
    unmapped_segments: list[UnmappedSegment] = Field(default_factory=list)
    section_headings: list[str] = Field(default_factory=list)


@dataclass
class _Marker:
    label: str
    answer_text: str
    pattern_name: str
    marker_end: int
    marker_confidence: float | None


@dataclass
class _MappedRegion:
    question: QuestionDefinition
    lines: list[OCRLine] = field(default_factory=list)
    evidence: list[SegmentationEvidence] = field(default_factory=list)
    flags: set[ReviewFlag] = field(default_factory=set)


@dataclass
class _UnmappedRegion:
    label: str | None
    lines: list[OCRLine] = field(default_factory=list)
    flags: set[ReviewFlag] = field(default_factory=set)


DEFAULT_PATTERNS = [
    MarkerPattern(
        name="question_prefix",
        expression=(
            r"^\s*(?:question|q)\s*(?P<label>\d+(?:\.\d+)*(?:\([A-Za-z0-9ivxIVX]+\))?)"
            r"\s*[:.)-]?\s*(?P<rest>.*)$"
        ),
    ),
    MarkerPattern(
        name="hierarchical_label",
        expression=(
            r"^\s*(?P<label>\d+(?:\.\d+)*\([A-Za-z0-9ivxIVX]+\))"
            r"\s*[.):\-]?\s*(?P<rest>.*)$"
        ),
    ),
    MarkerPattern(
        name="numbered_label",
        expression=(
            r"^\s*(?P<label>\d+(?:\.\d+)*)"
            r"(?:[.):\-]\s*|\s+|$)(?P<rest>.*)$"
        ),
    ),
]


def load_segmentation_profile(path: Path | None = None) -> SegmentationProfile:
    if path is None:
        return SegmentationProfile(question_patterns=DEFAULT_PATTERNS)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "segmentation" in payload:
            payload = payload["segmentation"]
        return SegmentationProfile.model_validate(payload)
    except (OSError, UnicodeError, json.JSONDecodeError, ValidationError):
        raise ValueError("Segmentation profile is missing or invalid.") from None


def segment_document(
    student_id: str,
    source_document_id: str,
    pages: list[OCRPage],
    questions: list[QuestionDefinition],
    page_profiles: list[PageProfile] | None = None,
    profile: SegmentationProfile | None = None,
) -> SegmentationResult:
    profile = profile or load_segmentation_profile()
    page_profile_map = {item.page_number: item for item in page_profiles or []}
    page_map = {page.page_number: page for page in pages}
    question_by_label = {
        _normalize_label(question.label or str(question.number)): question
        for question in questions
    }
    if len(question_by_label) != len(questions):
        raise ValueError("Question catalog labels must be unique.")
    question_order = {
        _normalize_label(question.label or str(question.number)): index
        for index, question in enumerate(questions)
    }
    pattern_expressions = [
        (pattern.name, re.compile(pattern.expression, re.IGNORECASE))
        for pattern in profile.question_patterns
    ]
    section_expression = re.compile(profile.section_pattern, re.IGNORECASE)

    mapped_regions: list[_MappedRegion] = []
    unmapped_regions: list[_UnmappedRegion] = []
    section_headings: list[str] = []
    current_mapped: _MappedRegion | None = None
    current_unmapped: _UnmappedRegion | None = None
    current_section: str | None = None
    previous_order: int | None = None
    orphan_labels: list[str] = []
    seen_labels: set[str] = set()
    duplicate_labels: set[str] = set()

    for page in pages:
        lines = reconstruct_reading_order(
            page,
            page_profile_map.get(page.page_number),
            strategy=profile.reading_order,
        )
        for line in lines:
            section_match = section_expression.match(line.text)
            if section_match:
                current_section = section_match.group("section")
                section_headings.append(line.text.strip())
                current_mapped = None
                current_unmapped = None
                continue

            marker = _find_marker(line, pattern_expressions)
            if marker is None:
                if current_mapped is not None:
                    current_mapped.lines.append(line)
                elif current_unmapped is not None:
                    current_unmapped.lines.append(line)
                continue

            normalized_label = _normalize_label(marker.label)
            question = question_by_label.get(normalized_label)
            spatial_score = _spatial_score(line, page_map.get(page.page_number), profile)
            ocr_score = (
                marker.marker_confidence
                if marker.marker_confidence is not None
                else 0.5
            )
            metadata_match = question is not None
            order = question_order.get(normalized_label)
            if order is None or previous_order is None:
                numbering_score = 0.5
            else:
                numbering_score = 1.0 if order == previous_order + 1 else 0.25
            evidence_score = round(
                0.42 * float(metadata_match)
                + 0.28 * spatial_score
                + 0.20 * ocr_score
                + 0.10 * numbering_score,
                3,
            )
            marker_box = _marker_box(line, marker.marker_end)
            evidence = SegmentationEvidence(
                observed_label=marker.label,
                pattern_name=marker.pattern_name,
                page_number=line.page_number,
                bounding_box=marker_box,
                vision_marker_confidence=marker.marker_confidence,
                spatial_score=round(spatial_score, 3),
                numbering_score=numbering_score,
                metadata_match=metadata_match,
                section_context=current_section,
                evidence_score=evidence_score,
            )

            if not metadata_match or evidence_score < profile.minimum_evidence_score:
                flags = {ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY}
                if not metadata_match:
                    flags.add(ReviewFlag.POSSIBLE_OCR_ERROR)
                    orphan_labels.append(marker.label)
                unknown_region = _UnmappedRegion(
                    label=marker.label,
                    lines=[_line_with_answer(line, marker, current_section)],
                    flags=flags,
                )
                unmapped_regions.append(unknown_region)
                current_unmapped = unknown_region
                current_mapped = None
                continue

            assert question is not None
            if marker.marker_confidence is not None and (
                marker.marker_confidence < profile.maximum_ocr_marker_confidence
            ):
                flags = {
                    ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY,
                    ReviewFlag.POSSIBLE_OCR_ERROR,
                }
            else:
                flags = set()
            if evidence_score < 0.7:
                flags.add(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
            if previous_order is not None and order is not None and order < previous_order:
                flags.add(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
                if mapped_regions:
                    mapped_regions[-1].flags.add(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
            if normalized_label in seen_labels:
                duplicate_labels.add(normalized_label)
                flags.add(ReviewFlag.DUPLICATE_QUESTION_NUMBER)
                for old_region in mapped_regions:
                    if _normalize_label(old_region.question.label or str(old_region.question.number)) == normalized_label:
                        old_region.flags.add(ReviewFlag.DUPLICATE_QUESTION_NUMBER)
            seen_labels.add(normalized_label)
            region = _MappedRegion(
                question=question,
                lines=[_line_with_answer(line, marker, current_section)],
                evidence=[evidence],
                flags=flags,
            )
            mapped_regions.append(region)
            current_mapped = region
            current_unmapped = None
            previous_order = order if order is not None else previous_order

    answers = _build_answers(
        student_id,
        source_document_id,
        questions,
        mapped_regions,
        page_map,
        orphan_labels,
    )
    unmapped_segments = [
        _build_unmapped(region)
        for region in unmapped_regions
        if region.lines
    ]
    return SegmentationResult(
        answers=answers,
        unmapped_segments=unmapped_segments,
        section_headings=section_headings,
    )


def _find_marker(
    line: OCRLine,
    patterns: list[tuple[str, re.Pattern[str]]],
) -> _Marker | None:
    if not line.text.strip():
        return None
    for name, expression in patterns:
        match = expression.match(line.text)
        if match is None:
            continue
        label = match.groupdict().get("label")
        if not label:
            continue
        rest = match.groupdict().get("rest") or ""
        marker_end = match.start("rest") if "rest" in match.groupdict() else len(line.text) - len(rest)
        marker_words = _words_before_offset(line, marker_end)
        confidences = [
            word.confidence
            for word in marker_words
            if word.confidence is not None
        ]
        return _Marker(
            label=label.strip(),
            answer_text=rest.strip(),
            pattern_name=name,
            marker_end=marker_end,
            marker_confidence=mean(confidences) if confidences else None,
        )
    return None


def _line_with_answer(line: OCRLine, marker: _Marker, section: str | None) -> OCRLine:
    return OCRLine(
        page_number=line.page_number,
        text=line.text,
        words=_words_after_offset(line, marker.marker_end),
        question_text=marker.answer_text,
        marker_confidence=marker.marker_confidence,
        section_context=section,
    )


def _build_answers(
    student_id: str,
    source_document_id: str,
    questions: list[QuestionDefinition],
    regions: list[_MappedRegion],
    pages: dict[int, OCRPage],
    orphan_labels: list[str],
) -> list[AnswerRecord]:
    region_map: dict[str, list[_MappedRegion]] = {}
    for region in regions:
        label = _normalize_label(region.question.label or str(region.question.number))
        region_map.setdefault(label, []).append(region)
    answers: list[AnswerRecord] = []
    for question in questions:
        label = _normalize_label(question.label or str(question.number))
        occurrences = region_map.get(label, [])
        if not occurrences:
            flags = {
                ReviewFlag.MISSING_ANSWER,
                ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY,
            }
            if any(_edit_distance_at_most_one(label, orphan) for orphan in orphan_labels):
                flags.add(ReviewFlag.POSSIBLE_OCR_ERROR)
            answers.append(
                AnswerRecord(
                    student_id=student_id,
                    source_document_id=source_document_id,
                    question_id=question.question_id,
                    question_type=question.question_type,
                    extracted_text="",
                    normalized_text="",
                    segmentation_confidence=0.0,
                    review_flags=sorted(flags, key=lambda flag: flag.value),
                    processing_status=ProcessingStatus.MISSING,
                )
            )
            continue

        lines: list[str] = []
        evidence_words: list[OCRWord] = []
        segmentation_evidence: list[SegmentationEvidence] = []
        flags: set[ReviewFlag] = set()
        for occurrence in occurrences:
            lines.extend(
                line.question_text if line.question_text is not None else line.text
                for line in occurrence.lines
                if (line.question_text if line.question_text is not None else line.text).strip()
            )
            evidence_words.extend(
                word for line in occurrence.lines for word in line.words
            )
            segmentation_evidence.extend(occurrence.evidence)
            flags.update(occurrence.flags)
            for line in occurrence.lines:
                page = pages.get(line.page_number)
                if page is not None:
                    flags.update(page.review_flags)

        raw_text = "\n".join(lines)
        normalized_text = normalize_ocr_text(raw_text)
        page_numbers = {
            line.page_number
            for occurrence in occurrences
            for line in occurrence.lines
        }
        word_confidences = [
            word.confidence
            for word in evidence_words
            if word.confidence is not None
        ]
        ocr_confidence = mean(word_confidences) if word_confidences else None
        if not normalized_text:
            flags.add(ReviewFlag.MISSING_ANSWER)
        if ocr_confidence is not None and ocr_confidence < 0.65:
            flags.add(ReviewFlag.LOW_OCR_CONFIDENCE)
        if any(
            word.confidence is not None and word.confidence < 0.4
            for word in evidence_words
        ):
            flags.add(ReviewFlag.POSSIBLE_OCR_ERROR)
        segmentation_confidence = min(
            (item.evidence_score for item in segmentation_evidence),
            default=0.0,
        )
        status = (
            ProcessingStatus.MISSING
            if ReviewFlag.MISSING_ANSWER in flags
            else ProcessingStatus.NEEDS_REVIEW
            if flags
            else ProcessingStatus.COMPLETE
        )
        answers.append(
            AnswerRecord(
                student_id=student_id,
                source_document_id=source_document_id,
                question_id=question.question_id,
                question_type=question.question_type,
                extracted_text=raw_text,
                normalized_text=normalized_text,
                page_start=min(page_numbers) if page_numbers else None,
                page_end=max(page_numbers) if page_numbers else None,
                ocr_confidence=ocr_confidence,
                word_evidence=evidence_words,
                segmentation_evidence=segmentation_evidence,
                segmentation_confidence=segmentation_confidence,
                review_flags=sorted(flags, key=lambda flag: flag.value),
                processing_status=status,
            )
        )
    return answers


def _build_unmapped(region: _UnmappedRegion) -> UnmappedSegment:
    lines = [
        line.question_text if line.question_text is not None else line.text
        for line in region.lines
        if (line.question_text if line.question_text is not None else line.text).strip()
    ]
    page_numbers = [line.page_number for line in region.lines]
    words = [word for line in region.lines for word in line.words]
    return UnmappedSegment(
        observed_label=region.label,
        page_start=min(page_numbers),
        page_end=max(page_numbers),
        raw_ocr_text="\n".join(lines),
        normalized_text=normalize_ocr_text("\n".join(lines)),
        word_evidence=words,
        review_flags=sorted(region.flags, key=lambda flag: flag.value),
    )


def _spatial_score(
    line: OCRLine,
    page: OCRPage | None,
    profile: SegmentationProfile,
) -> float:
    if page is None or not page.width or not line.words or not line.words[0].bounding_box:
        return 0.5
    relative_x = line.words[0].bounding_box.x / page.width
    return max(0.0, min(1.0, 1.0 - relative_x / profile.left_region_fraction))


def _marker_box(line: OCRLine, marker_end: int):
    words = _words_before_offset(line, marker_end)
    boxes = [word.bounding_box for word in words if word.bounding_box is not None]
    if not boxes:
        return None
    left = min(box.x for box in boxes)
    top = min(box.y for box in boxes)
    right = max(box.x + box.width for box in boxes)
    bottom = max(box.y + box.height for box in boxes)
    from .models import BoundingBox

    return BoundingBox(x=left, y=top, width=right - left, height=bottom - top)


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


def _words_after_offset(line: OCRLine, offset: int) -> list[OCRWord]:
    selected: list[OCRWord] = []
    position = 0
    for word in line.words:
        end = position + len(word.text)
        if end > offset:
            selected.append(word)
        position = end + 1
    return selected


def _normalize_label(label: str) -> str:
    normalized = unicodedata.normalize("NFKC", label).casefold()
    normalized = re.sub(r"^(?:question|q)\s*", "", normalized)
    normalized = re.sub(r"\s+", "", normalized)
    normalized = normalized.rstrip(".):-")
    return normalized


def normalize_ocr_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _edit_distance_at_most_one(left: str, right: str) -> bool:
    if left == right:
        return True
    if abs(len(left) - len(right)) > 1:
        return False
    previous = list(range(len(right) + 1))
    for row, first in enumerate(left, start=1):
        current = [row]
        for column, second in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (first != second),
                )
            )
        previous = current
    return previous[-1] <= 1
