"""Evidence-preserving LLM assignment of OCR lines to question labels."""

import hashlib
import json
import logging
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .classification import classify_answers
from .errors import DocumentIngestionError
from .generalized_segmentation import normalize_ocr_text
from .layout import reconstruct_reading_order
from .llm import (
    LLMAPIError,
    LLMClient,
    PROMPT_VERSION,
    ProposedAssignment,
    ProposedSegment,
)
from .models import (
    AnswerRecord,
    AnswerType,
    DocumentExtraction,
    OCRPage,
    OCRWord,
    ProcessingStatus,
    QuestionDefinition,
    ReviewFlag,
    UnmappedSegment,
)

LOGGER = logging.getLogger(__name__)
MARKER_PATTERN = re.compile(
    r"^\s*(?:(?:question|q)\s*)?(?P<label>\d+(?:\.\d+)*(?:\([A-Za-z0-9ivxIVX]+\))?)"
    r"\s*[.):\-]?"
)
FLAG_BY_REASON = {
    "ambiguous_boundary": ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY,
    "uncertain_mcq": ReviewFlag.ANSWER_TYPE_UNCERTAIN,
    "continuation_uncertain": ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY,
    "possible_header_footer": ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY,
    "low_ocr_confidence": ReviewFlag.LOW_OCR_CONFIDENCE,
    "other": ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY,
}


class OCRTokenEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    page_number: int = Field(ge=1)
    line_number: int = Field(ge=1)
    word_number: int = Field(ge=1)
    text: str
    bounding_box: dict[str, int] | None = None
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    candidate_question_label: str | None = None


class _Line:
    def __init__(self, page_number: int, line_number: int, text: str, words: list[OCRWord]) -> None:
        self.page_number = page_number
        self.line_number = line_number
        self.text = text
        self.words = words


def assign_document_with_llm(
    extraction: DocumentExtraction,
    questions: list[QuestionDefinition],
    client: LLMClient,
    batch_page_count: int = 2,
    cache_directory: Path | None = None,
) -> tuple[DocumentExtraction, dict[str, Any]]:
    if batch_page_count < 1 or batch_page_count > 6:
        raise ValueError("batch_page_count must be between 1 and 6.")

    tokens, lines, page_payloads, line_word_ids = _make_evidence(extraction.pages)
    questions_by_label = {
        _normalise_label(question.label or str(question.number)): question
        for question in questions
    }
    if len(questions_by_label) != len(questions):
        raise DocumentIngestionError(
            "question_catalog_duplicate",
            "Question catalog contains duplicate labels.",
        )
    deterministic_baseline = attach_deterministic_evidence_ids(extraction)
    deterministic_label_by_evidence: dict[str, str] = {}
    label_by_question_id = {
        question.question_id: question.label or str(question.number)
        for question in questions
    }
    for answer in deterministic_baseline.answers:
        label = label_by_question_id.get(answer.question_id)
        if label is not None:
            for evidence_id in answer.source_evidence_ids:
                deterministic_label_by_evidence[evidence_id] = label
    for region in deterministic_baseline.unmapped_segments:
        for evidence_id in region.source_evidence_ids:
            deterministic_label_by_evidence[evidence_id] = "UNMAPPED"
    allowed_labels = [question.label or str(question.number) for question in questions]
    label_by_normalized = {
        _normalise_label(label): label for label in allowed_labels
    }
    questions_payload = [
        {
            "label": question.label or str(question.number),
            "type": question.question_type.value,
        }
        for question in questions
    ]

    assignments: dict[str, ProposedSegment] = {}
    batch_reports: list[dict[str, Any]] = []
    total_prompt_tokens = 0
    total_output_tokens = 0
    call_count = 0
    fallback_evidence_ids: set[str] = set()
    page_numbers = sorted(page_payloads)
    for batch_start in range(0, len(page_numbers), batch_page_count):
        batch_pages = page_numbers[batch_start : batch_start + batch_page_count]
        batch_call_count = 0
        batch_ids = [
            str(line["evidence_id"])
            for page_number in batch_pages
            for line in page_payloads[page_number]
        ]
        batch_set = set(batch_ids)
        if not batch_ids:
            batch_reports.append(
                {
                    "pages": batch_pages,
                    "status": "no_ocr_evidence",
                    "error_code": None,
                    "cache_hit": False,
                    "api_calls": 0,
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                }
            )
            continue
        previous_context = [
            line
            for line in page_payloads.get(batch_pages[0] - 1, [])
        ][-20:]
        next_context = [
            line
            for line in page_payloads.get(batch_pages[-1] + 1, [])
        ][:20]
        payload: dict[str, object] = {
            "prompt_version": PROMPT_VERSION,
            "source_text_origin": "Google Vision OCR; not human verified",
            "document_id": "anonymous-document",
            "question_catalog": questions_payload,
            "batch_pages": batch_pages,
            "evidence": [
                line
                for page_number in batch_pages
                for line in page_payloads[page_number]
            ],
            "previous_page_tail_context_only": previous_context,
            "next_page_head_context_only": next_context,
        }
        cache_path = _cache_path(cache_directory, client.model, payload)
        cached_assignment = _read_cache(cache_path) if cache_path else None
        cache_hit = cached_assignment is not None
        failure_code: str | None = None
        batch_usage: dict[str, int] = {}
        valid = False
        if cached_assignment is not None:
            valid, failure_code = _validate_partition(
                cached_assignment,
                batch_set,
                label_by_normalized,
            )
            if not valid:
                cached_assignment = None
                cache_hit = False
        if cached_assignment is None:
            for validation_attempt in range(2):
                request_payload = dict(payload)
                if validation_attempt:
                    request_payload["validation_feedback"] = (
                        f"Prior response failed validation ({failure_code}). "
                        "Return a corrected complete partition with each batch "
                        "evidence ID exactly once and only catalog labels or UNMAPPED."
                    )
                try:
                    proposed, usage = client.assign(request_payload, allowed_labels)
                    batch_usage = _sum_usage(batch_usage, usage)
                    attempts = usage.get("http_attempts", 1)
                    call_count += attempts
                    batch_call_count += attempts
                    total_prompt_tokens += usage.get("prompt_tokens", 0)
                    total_output_tokens += usage.get("output_tokens", 0)
                except LLMAPIError as error:
                    call_count += error.attempts
                    batch_call_count += error.attempts
                    failure_code = error.code
                    if error.code == "llm_response_invalid" and validation_attempt == 0:
                        continue
                    break
                valid, failure_code = _validate_partition(
                    proposed,
                    batch_set,
                    label_by_normalized,
                )
                if valid:
                    failure_code = None
                    cached_assignment = proposed
                    break
                if validation_attempt == 1:
                    cached_assignment = proposed
            if valid and cached_assignment is not None and cache_path:
                _write_cache(cache_path, cached_assignment)

        if valid and cached_assignment is not None:
            for segment in cached_assignment.segments:
                normalized_label = _normalise_label(segment.question_label)
                label = (
                    "UNMAPPED"
                    if normalized_label == "unmapped"
                    else label_by_normalized[normalized_label]
                )
                normalized_segment = segment.model_copy(
                    update={"question_label": label}
                )
                for line_id in segment.evidence_ids:
                    for word_id in line_word_ids[line_id]:
                        assignments[word_id] = normalized_segment
            batch_status = "cached" if cache_hit else "complete"
        else:
            failure_code = failure_code or "llm_assignment_invalid"
            fallback_evidence_ids.update(
                word_id
                for line_id in batch_ids
                for word_id in line_word_ids[line_id]
            )
            for line_id in batch_ids:
                word_ids = line_word_ids[line_id]
                line_labels = Counter(
                    deterministic_label_by_evidence[evidence_id]
                    for evidence_id in word_ids
                    if evidence_id in deterministic_label_by_evidence
                )
                fallback_assignment = ProposedSegment(
                    question_label=(
                        line_labels.most_common(1)[0][0]
                        if line_labels
                        else "UNMAPPED"
                    ),
                    evidence_ids=[line_id],
                    review_reasons=["other"],
                )
                for word_id in word_ids:
                    assignments[word_id] = fallback_assignment
            batch_status = "deterministic_fallback_unmapped"
            LOGGER.warning(
                "LLM assignment batch fell back to review; error_code=%s pages=%s",
                failure_code,
                batch_pages,
            )
        batch_reports.append(
            {
                "pages": batch_pages,
                "status": batch_status,
                "error_code": failure_code,
                "cache_hit": cache_hit,
                "api_calls": (
                    0
                    if cache_hit
                    else batch_call_count
                ),
                "prompt_tokens": batch_usage.get("prompt_tokens", 0),
                "output_tokens": batch_usage.get("output_tokens", 0),
            }
        )

    if set(assignments) != {token.evidence_id for token in tokens}:
        raise DocumentIngestionError(
            "llm_assignment_accounting_failed",
            "Not all OCR evidence received exactly one assignment.",
        )
    updated = _build_extraction(
        extraction,
        questions,
        tokens,
        lines,
        assignments,
        fallback_evidence_ids,
    )
    report = _build_review_report(
        extraction,
        updated,
        client.model,
        batch_reports,
        call_count,
        total_prompt_tokens,
        total_output_tokens,
        fallback_evidence_ids,
        batch_page_count,
        len(tokens),
    )
    return updated, report


def attach_deterministic_evidence_ids(
    extraction: DocumentExtraction,
) -> DocumentExtraction:
    """Attach stable source IDs to existing deterministic OCR word references."""
    tokens, _, _, _ = _make_evidence(extraction.pages)
    token_ids_by_word: dict[tuple[object, ...], list[str]] = defaultdict(list)
    for token in tokens:
        box = token.bounding_box or {}
        key = (
            token.page_number,
            token.text,
            box.get("x"),
            box.get("y"),
            box.get("width"),
            box.get("height"),
        )
        token_ids_by_word[key].append(token.evidence_id)
    used: set[str] = set()

    def ids_for(words: list[OCRWord]) -> list[str]:
        evidence_ids: list[str] = []
        for word in words:
            box = word.bounding_box
            key = (
                word.page_number,
                word.text,
                box.x if box else None,
                box.y if box else None,
                box.width if box else None,
                box.height if box else None,
            )
            for evidence_id in token_ids_by_word.get(key, []):
                if evidence_id not in used:
                    used.add(evidence_id)
                    evidence_ids.append(evidence_id)
                    break
        return evidence_ids

    data = extraction.model_dump(mode="python")
    data["answers"] = [
        answer.model_copy(
            update={"source_evidence_ids": ids_for(answer.word_evidence)}
        )
        for answer in extraction.answers
    ]
    data["unmapped_segments"] = [
        segment.model_copy(
            update={"source_evidence_ids": ids_for(segment.word_evidence)}
        )
        for segment in extraction.unmapped_segments
    ]
    return DocumentExtraction.model_validate(data)


def _make_evidence(
    pages: list[OCRPage],
) -> tuple[
    list[OCRTokenEvidence],
    list[_Line],
    dict[int, list[dict[str, object]]],
    dict[str, list[str]],
]:
    tokens: list[OCRTokenEvidence] = []
    lines: list[_Line] = []
    page_payloads: dict[int, list[dict[str, object]]] = {}
    line_word_ids: dict[str, list[str]] = {}
    for page in pages:
        reconstructed = reconstruct_reading_order(page)
        page_lines: list[dict[str, object]] = []
        for line_number, line in enumerate(reconstructed, start=1):
            evidence_line = _Line(page.page_number, line_number, line.text, line.words)
            lines.append(evidence_line)
            marker = MARKER_PATTERN.match(line.text)
            candidate_label = marker.group("label") if marker else None
            line_id = f"p{page.page_number:03d}-l{line_number:04d}"
            word_ids: list[str] = []
            if line.words:
                for word_number, word in enumerate(line.words, start=1):
                    evidence_id = f"{line_id}-w{word_number:04d}"
                    box = word.bounding_box
                    token = OCRTokenEvidence(
                        evidence_id=evidence_id,
                        page_number=page.page_number,
                        line_number=line_number,
                        word_number=word_number,
                        text=word.text,
                        bounding_box=(
                            {
                                "x": box.x,
                                "y": box.y,
                                "width": box.width,
                                "height": box.height,
                            }
                            if box
                            else None
                        ),
                        ocr_confidence=word.confidence,
                        candidate_question_label=candidate_label,
                    )
                    tokens.append(token)
                    word_ids.append(evidence_id)
            elif line.text:
                token = OCRTokenEvidence(
                    evidence_id=f"{line_id}-w0001",
                    page_number=page.page_number,
                    line_number=line_number,
                    word_number=1,
                    text=line.text,
                    candidate_question_label=candidate_label,
                )
                tokens.append(token)
                word_ids.append(token.evidence_id)
            if word_ids:
                line_word_ids[line_id] = word_ids
                page_lines.append(
                    {
                        "evidence_id": line_id,
                        "page_number": page.page_number,
                        "line_number": line_number,
                        "reading_order": line_number,
                        "text": line.text,
                        "bounding_box": _line_bounding_box(line.words),
                        "ocr_confidence": _mean_confidence(line.words),
                        "candidate_question_label": candidate_label,
                    }
                )
        page_payloads[page.page_number] = page_lines
    return tokens, lines, page_payloads, line_word_ids


def _line_bounding_box(words: list[OCRWord]) -> dict[str, int] | None:
    boxes = [word.bounding_box for word in words if word.bounding_box is not None]
    if not boxes:
        return None
    left = min(box.x for box in boxes)
    top = min(box.y for box in boxes)
    right = max(box.x + box.width for box in boxes)
    bottom = max(box.y + box.height for box in boxes)
    return {"x": left, "y": top, "width": right - left, "height": bottom - top}


def _mean_confidence(words: list[OCRWord]) -> float | None:
    values = [word.confidence for word in words if word.confidence is not None]
    return mean(values) if values else None


def _validate_partition(
    assignment: ProposedAssignment,
    expected_ids: set[str],
    labels: dict[str, str],
) -> tuple[bool, str | None]:
    observed_ids: list[str] = []
    for segment in assignment.segments:
        normalized_label = _normalise_label(segment.question_label)
        if normalized_label != "unmapped" and normalized_label not in labels:
            return False, "llm_unknown_question_label"
        if any(reason not in {
            "ambiguous_boundary",
            "uncertain_mcq",
            "continuation_uncertain",
            "possible_header_footer",
            "low_ocr_confidence",
            "other",
        } for reason in segment.review_reasons):
            return False, "llm_unknown_review_reason"
        observed_ids.extend(segment.evidence_ids)
    if len(observed_ids) != len(set(observed_ids)):
        return False, "llm_duplicate_evidence_reference"
    if set(observed_ids) != expected_ids:
        return False, "llm_evidence_partition_incomplete"
    return True, None


def _build_extraction(
    original: DocumentExtraction,
    questions: list[QuestionDefinition],
    tokens: list[OCRTokenEvidence],
    lines: list[_Line],
    assignments: dict[str, ProposedSegment],
    fallback_ids: set[str],
) -> DocumentExtraction:
    token_by_id = {token.evidence_id: token for token in tokens}
    line_by_key = {
        (line.page_number, line.line_number): line
        for line in lines
    }
    ids_by_label: dict[str, list[str]] = defaultdict(list)
    for token in tokens:
        segment = assignments[token.evidence_id]
        ids_by_label[segment.question_label].append(token.evidence_id)

    answers: list[AnswerRecord] = []
    unmapped: list[UnmappedSegment] = []
    for question in questions:
        label = question.label or str(question.number)
        evidence_ids = ids_by_label.get(label, [])
        grouped_lines = _group_ids_by_line(evidence_ids, token_by_id)
        extracted_text = "\n".join(
            _render_answer_line(ids, token_by_id, question.label or str(question.number))
            for ids in grouped_lines.values()
        ).strip()
        normalized_text = normalize_ocr_text(extracted_text)
        assigned_tokens = [token_by_id[evidence_id] for evidence_id in evidence_ids]
        words = [
            word
            for evidence_id in evidence_ids
            for word in _original_words_for_token(
                token_by_id[evidence_id],
                line_by_key,
            )
        ]
        flags: set[ReviewFlag] = set()
        for evidence_id in evidence_ids:
            candidate_label = token_by_id[evidence_id].candidate_question_label
            if (
                candidate_label is not None
                and _normalise_label(candidate_label)
                != _normalise_label(label)
            ):
                flags.add(ReviewFlag.POSSIBLE_OCR_ERROR)
                flags.add(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
            flags.update(
                FLAG_BY_REASON.get(reason, ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
                for reason in assignments[evidence_id].review_reasons
            )
        confidence_values = [
            token.ocr_confidence
            for token in assigned_tokens
            if token.ocr_confidence is not None
        ]
        confidence = mean(confidence_values) if confidence_values else None
        if confidence is not None and confidence < 0.65:
            flags.add(ReviewFlag.LOW_OCR_CONFIDENCE)
        fallback = any(evidence_id in fallback_ids for evidence_id in evidence_ids)
        if fallback:
            flags.add(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
        if not normalized_text:
            flags.add(ReviewFlag.MISSING_ANSWER)
        status = (
            ProcessingStatus.MISSING
            if not normalized_text
            else ProcessingStatus.NEEDS_REVIEW
            if flags
            else ProcessingStatus.COMPLETE
        )
        answers.append(
            AnswerRecord(
                student_id=original.student_id,
                source_document_id=original.source_document_id,
                question_id=question.question_id,
                question_type=question.question_type,
                answer_type=AnswerType.UNKNOWN,
                extracted_text=extracted_text,
                normalized_text=normalized_text,
                page_start=min((token.page_number for token in assigned_tokens), default=None),
                page_end=max((token.page_number for token in assigned_tokens), default=None),
                ocr_confidence=confidence,
                word_evidence=words,
                source_evidence_ids=evidence_ids,
                segmentation_confidence=None,
                assignment_confidence=None,
                answer_type_confidence=None,
                continuation_confidence=None,
                review_flags=sorted(flags, key=lambda flag: flag.value),
                processing_status=status,
            )
        )

    unmapped_ids = ids_by_label.get("UNMAPPED", [])
    for grouped in _group_ids_by_line(unmapped_ids, token_by_id).values():
        region_tokens = [token_by_id[evidence_id] for evidence_id in grouped]
        pages = [token.page_number for token in region_tokens]
        raw_text = _render_line_token_text(grouped, token_by_id)
        observed_label = next(
            (
                token.candidate_question_label
                for token in region_tokens
                if token.candidate_question_label is not None
            ),
            None,
        )
        flags = {ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY}
        for evidence_id in grouped:
            flags.update(
                FLAG_BY_REASON.get(reason, ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY)
                for reason in assignments[evidence_id].review_reasons
            )
        unmapped.append(
            UnmappedSegment(
                observed_label=observed_label,
                page_start=min(pages),
                page_end=max(pages),
                raw_ocr_text=raw_text,
                normalized_text=normalize_ocr_text(raw_text),
                word_evidence=[
                    word
                    for evidence_id in grouped
                    for word in _original_words_for_token(
                        token_by_id[evidence_id],
                        line_by_key,
                    )
                ],
                source_evidence_ids=grouped,
                review_flags=sorted(flags, key=lambda flag: flag.value),
            )
        )

    answers = classify_answers(answers, original.page_profiles)
    updated = original.model_dump(mode="python")
    updated.update(
        {
            "schema_version": "2.1",
            "answers": answers,
            "unmapped_segments": unmapped,
            "extraction_method": (
                "llm_assisted_with_fallback"
                if fallback_ids
                else "llm_assisted"
            ),
            "processing_status": (
                ProcessingStatus.NEEDS_REVIEW
                if unmapped or any(answer.review_flags for answer in answers)
                else ProcessingStatus.COMPLETE
            ),
        }
    )
    try:
        return DocumentExtraction.model_validate(updated)
    except ValidationError:
        raise DocumentIngestionError(
            "llm_result_schema_invalid",
            "LLM-assisted extraction failed output schema validation.",
        ) from None


def _group_ids_by_line(
    evidence_ids: list[str],
    token_by_id: dict[str, OCRTokenEvidence],
) -> dict[tuple[int, int], list[str]]:
    groups: dict[tuple[int, int], list[str]] = {}
    for evidence_id in evidence_ids:
        token = token_by_id[evidence_id]
        groups.setdefault((token.page_number, token.line_number), []).append(evidence_id)
    return dict(sorted(groups.items()))


def _render_line_token_text(
    evidence_ids: list[str],
    token_by_id: dict[str, OCRTokenEvidence],
) -> str:
    return " ".join(token_by_id[evidence_id].text for evidence_id in evidence_ids)


def _render_answer_line(
    evidence_ids: list[str],
    token_by_id: dict[str, OCRTokenEvidence],
    question_label: str,
) -> str:
    items = [token_by_id[evidence_id] for evidence_id in evidence_ids]
    line_text = " ".join(item.text for item in items)
    marker = MARKER_PATTERN.match(line_text)
    if marker is None or _normalise_label(marker.group("label")) != _normalise_label(question_label):
        return line_text
    marker_text = line_text[: marker.end()]
    words_to_skip = len(marker_text.split())
    return " ".join(item.text for item in items[words_to_skip:])


def _original_words_for_token(
    token: OCRTokenEvidence,
    line_by_key: dict[tuple[int, int], _Line],
) -> list[OCRWord]:
    line = line_by_key[(token.page_number, token.line_number)]
    if not line.words:
        return []
    index = token.word_number - 1
    return [line.words[index]] if index < len(line.words) else []


def _normalise_label(label: str) -> str:
    return re.sub(r"\s+", "", label).casefold().rstrip(".):-")


def _cache_path(
    cache_directory: Path | None,
    model: str,
    payload: dict[str, object],
) -> Path | None:
    if cache_directory is None:
        return None
    cache_key = hashlib.sha256(
        json.dumps(
            {"model": model, "payload": payload},
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    return cache_directory / f"{cache_key}.json"


def _read_cache(path: Path | None) -> ProposedAssignment | None:
    if path is None or not path.is_file():
        return None
    try:
        return ProposedAssignment.model_validate_json(path.read_bytes())
    except (OSError, ValidationError, ValueError):
        return None


def _write_cache(path: Path, assignment: ProposedAssignment) -> None:
    temporary_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".llm-assignment.",
            suffix=".tmp",
            dir=path.parent,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(assignment.model_dump_json())
            output.write("\n")
        os.replace(temporary_path, path)
    except OSError:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                LOGGER.warning("Could not clean temporary LLM cache file.")
        LOGGER.warning("Could not persist LLM assignment cache.")


def _sum_usage(first: dict[str, int], second: dict[str, int]) -> dict[str, int]:
    return {
        key: first.get(key, 0) + second.get(key, 0)
        for key in {"prompt_tokens", "output_tokens", "http_attempts"}
    }


def _build_review_report(
    original: DocumentExtraction,
    updated: DocumentExtraction,
    model: str,
    batches: list[dict[str, Any]],
    call_count: int,
    prompt_tokens: int,
    output_tokens: int,
    fallback_ids: set[str],
    batch_page_count: int,
    source_evidence_count: int,
) -> dict[str, Any]:
    records = [
        {
            "question_id": answer.question_id,
            "page_start": answer.page_start,
            "page_end": answer.page_end,
            "source_evidence_ids": answer.source_evidence_ids,
            "review_reasons": [flag.value for flag in answer.review_flags],
        }
        for answer in updated.answers
        if answer.review_flags
    ]
    failed_batches = sum(
        item["status"] == "deterministic_fallback_unmapped"
        for item in batches
    )
    deterministic_nonempty = {
        answer.question_id
        for answer in original.answers
        if answer.normalized_text
    }
    llm_nonempty = {
        answer.question_id
        for answer in updated.answers
        if answer.normalized_text
    }
    evidence_count = sum(
        len(token_ids)
        for token_ids in (
            [answer.source_evidence_ids for answer in updated.answers]
            + [region.source_evidence_ids for region in updated.unmapped_segments]
        )
    )
    return {
        "schema_version": "1.0",
        "source_document_id": original.source_document_id,
        "input_sha256": original.input_sha256,
        "provider": "google_gemini",
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "status": "complete_with_review" if not fallback_ids else "partial_fallback",
        "api_calls": call_count,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "batch_page_count": batch_page_count,
        "batch_count": len(batches),
        "failed_batch_count": failed_batches,
        "batch_failure_rate": (
            failed_batches / len(batches) if batches else 0.0
        ),
        "batches": batches,
        "fallback_evidence_count": len(fallback_ids),
        "llm_confidence_calibrated": False,
        "unscored_confidence_fields": [
            "segmentation_confidence",
            "assignment_confidence",
            "answer_type_confidence",
            "continuation_confidence",
        ],
        "source_evidence_count": source_evidence_count,
        "assigned_evidence_count": evidence_count,
        "evidence_traceability_complete": evidence_count == source_evidence_count,
        "deterministic_vs_llm_coverage": {
            "deterministic_nonempty_questions": len(deterministic_nonempty),
            "llm_nonempty_questions": len(llm_nonempty),
            "deterministic_only_question_ids": sorted(
                deterministic_nonempty - llm_nonempty
            ),
            "llm_only_question_ids": sorted(
                llm_nonempty - deterministic_nonempty
            ),
        },
        "answers_requiring_review": records,
        "unmapped_regions": [
            {
                "page_start": region.page_start,
                "page_end": region.page_end,
                "source_evidence_ids": region.source_evidence_ids,
                "review_reasons": [flag.value for flag in region.review_flags],
            }
            for region in updated.unmapped_segments
        ],
    }
