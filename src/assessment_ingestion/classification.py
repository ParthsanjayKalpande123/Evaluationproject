"""Conservative answer-type classification and content validation."""

import re

from .models import (
    AnswerRecord,
    AnswerType,
    PageProfile,
    ProcessingStatus,
    QuestionType,
    ReviewFlag,
)

MCQ_OPTION_MARKED = re.compile(
    r"^\s*[\[(•●▪*-]?\s*([A-D])\s*[\]).,]?\s*$",
    re.IGNORECASE,
)
MATH_OPERATOR = re.compile(r"(?:=|[+×÷√∑∫<>^]|\b(?:sin|cos|tan|log|lim)\b)", re.IGNORECASE)
NUMBER_TOKEN = re.compile(r"\d+(?:\.\d+)?")
BULLET_LINE = re.compile(r"^\s*(?:[-*•▪]|\d+[.)])\s+\S")
TABLE_SEPARATOR = re.compile(r"\s*\|\s*|\t+")


def _parse_mcq_option(text: str) -> str | None:
    match = MCQ_OPTION_MARKED.fullmatch(text)
    return match.group(1).upper() if match else None


def classify_answer(
    answer: AnswerRecord,
    page_profiles: dict[int, PageProfile],
) -> tuple[AnswerType, set[ReviewFlag]]:
    text = answer.normalized_text
    flags: set[ReviewFlag] = set()
    if not text:
        return AnswerType.UNKNOWN, flags

    if answer.question_type == QuestionType.MULTIPLE_CHOICE:
        if _parse_mcq_option(text) is not None:
            return AnswerType.MCQ, flags
        return AnswerType.UNKNOWN, {ReviewFlag.ANSWER_TYPE_UNCERTAIN}

    lines = [line.strip() for line in answer.extracted_text.splitlines() if line.strip()]
    if _looks_like_table(lines):
        return AnswerType.TABLE_OR_STRUCTURED, flags
    if _looks_like_equation(text):
        return AnswerType.EQUATION_OR_MATHEMATICAL, flags
    if sum(bool(BULLET_LINE.match(line)) for line in lines) >= 2:
        return AnswerType.TABLE_OR_STRUCTURED, flags

    page_numbers = range(
        answer.page_start or 1,
        (answer.page_end or answer.page_start or 1) + 1,
    )
    for page_number in page_numbers:
        page_profile = page_profiles.get(page_number)
        if (
            page_profile is not None
            and page_profile.word_count == 0
            and not page_profile.estimated_blank
        ):
            flags.add(ReviewFlag.VISUAL_CONTENT_NOT_REPRESENTED)
            flags.add(ReviewFlag.ANSWER_TYPE_UNCERTAIN)
            return AnswerType.UNKNOWN, flags

    if answer.question_type == QuestionType.SHORT_ANSWER:
        return (
            AnswerType.SHORT_ANSWER
            if len(text) <= 240
            else AnswerType.LONG_ANSWER,
            flags,
        )
    if len(text) >= 500 or len(lines) >= 8:
        return AnswerType.LONG_ANSWER, flags
    if len(lines) > 1:
        return AnswerType.SHORT_ANSWER, flags
    return AnswerType.UNKNOWN, {ReviewFlag.ANSWER_TYPE_UNCERTAIN}


def _looks_like_table(lines: list[str]) -> bool:
    if sum(bool(TABLE_SEPARATOR.search(line)) for line in lines) >= 2:
        return True
    if len(lines) < 3:
        return False
    row_shapes = [
        len(re.findall(r"\s{2,}", line)) + 1
        for line in lines
    ]
    structured_rows = sum(shape >= 3 for shape in row_shapes)
    return structured_rows >= 2 and len(set(row_shapes)) <= 2


def _looks_like_equation(text: str) -> bool:
    return bool(MATH_OPERATOR.search(text)) and len(NUMBER_TOKEN.findall(text)) >= 2


def classify_answers(
    answers: list[AnswerRecord],
    page_profiles: list[PageProfile],
) -> list[AnswerRecord]:
    profiles = {profile.page_number: profile for profile in page_profiles}
    classified: list[AnswerRecord] = []
    for answer in answers:
        answer_type, extra_flags = classify_answer(answer, profiles)
        flags = set(answer.review_flags)
        flags.update(extra_flags)
        status = answer.processing_status
        if extra_flags and status not in {
            ProcessingStatus.MISSING,
            ProcessingStatus.FAILED,
        }:
            status = ProcessingStatus.NEEDS_REVIEW
        normalized_text = answer.normalized_text
        if (
            answer.question_type == QuestionType.MULTIPLE_CHOICE
            and answer_type == AnswerType.MCQ
        ):
            option = _parse_mcq_option(answer.normalized_text)
            if option is not None:
                normalized_text = option
        classified.append(
            answer.model_copy(
                update={
                    "normalized_text": normalized_text,
                    "answer_type": answer_type,
                    "review_flags": sorted(flags, key=lambda flag: flag.value),
                    "processing_status": status,
                }
            )
        )
    return classified
