"""Validated output models for OCR ingestion."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ReviewFlag(str, Enum):
    MISSING_ANSWER = "missing_answer"
    LOW_OCR_CONFIDENCE = "low_ocr_confidence"
    UNREADABLE_TEXT = "unreadable_text"
    UNCERTAIN_QUESTION_BOUNDARY = "uncertain_question_boundary"
    POSSIBLE_OCR_ERROR = "possible_ocr_error"
    DUPLICATE_QUESTION_NUMBER = "duplicate_question_number"
    VISUAL_CONTENT_NOT_REPRESENTED = "visual_content_not_represented"
    ANSWER_TYPE_UNCERTAIN = "answer_type_uncertain"


class ProcessingStatus(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    NEEDS_REVIEW = "needs_review"
    MISSING = "missing"
    FAILED = "failed"


class QuestionType(str, Enum):
    MULTIPLE_CHOICE = "multiple_choice"
    SHORT_ANSWER = "short_answer"
    UNKNOWN = "unknown"


class AnswerType(str, Enum):
    MCQ = "mcq"
    SHORT_ANSWER = "short_answer"
    LONG_ANSWER = "long_answer"
    TABLE_OR_STRUCTURED = "table_or_structured"
    EQUATION_OR_MATHEMATICAL = "equation_or_mathematical"
    DIAGRAM_CONTAINING = "diagram_containing"
    UNKNOWN = "unknown"


class PageOrientation(str, Enum):
    PORTRAIT = "portrait"
    LANDSCAPE = "landscape"
    SQUARE = "square"
    UNKNOWN = "unknown"


class BoundingBox(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    coordinate_space: str = "pixel"


class OCRWord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    page_number: int = Field(ge=1)
    bounding_box: BoundingBox | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class OCRPage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(ge=1)
    render_dpi: int | None = Field(default=None, ge=72, le=400)
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    raw_text: str
    words: list[OCRWord] = Field(default_factory=list)
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    review_flags: list[ReviewFlag] = Field(default_factory=list)
    error_code: str | None = None


class PageProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(ge=1)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    orientation: PageOrientation
    rotation_degrees: int = Field(ge=0, lt=360)
    word_count: int = Field(ge=0)
    text_density_per_megapixel: float = Field(ge=0.0)
    estimated_blank: bool
    column_count: int = Field(ge=1)
    mean_luminance: float | None = Field(default=None, ge=0.0, le=255.0)
    contrast_std: float | None = Field(default=None, ge=0.0, le=128.0)
    ink_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    skew_degrees: float | None = Field(default=None, ge=-45.0, le=45.0)
    skew_assessment: str = "not_implemented"
    image_quality_flags: list[str] = Field(default_factory=list)


class PreprocessingVariantMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variant_name: str
    source_page_number: int = Field(ge=1)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    encoded_bytes: int = Field(ge=0)
    mean_luminance: float = Field(ge=0.0, le=255.0)
    contrast_std: float = Field(ge=0.0, le=128.0)
    ink_coverage: float = Field(ge=0.0, le=1.0)
    ocr_compared: bool = False


class MCQLayoutEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(pattern=r"^Q[A-Za-z0-9()._-]+$")
    option: str = Field(pattern=r"^[A-D]$")
    page_number: int = Field(ge=1)
    evidence_source: Literal["layout_alignment", "sequence_interpolation"]
    review_only: bool = False
    marker_text: str | None = None
    marker_box: BoundingBox | None = None
    option_box: BoundingBox
    vertical_alignment_fraction: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )
    marker_ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    option_ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    supporting_question_ids: list[str] = Field(default_factory=list)


class QuestionDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(pattern=r"^Q[A-Za-z0-9()._-]+$")
    number: int = Field(ge=1)
    question_type: QuestionType = QuestionType.UNKNOWN
    label: str | None = None

    @model_validator(mode="after")
    def question_id_matches_number(self) -> "QuestionDefinition":
        label = self.label or str(self.number)
        if not label.strip():
            raise ValueError("label cannot be empty.")
        object.__setattr__(self, "label", label.strip())
        if self.question_id != f"Q{label.strip()}":
            raise ValueError("question_id must match label.")
        return self


class SegmentationEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observed_label: str
    pattern_name: str
    page_number: int = Field(ge=1)
    bounding_box: BoundingBox | None = None
    vision_marker_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    spatial_score: float = Field(ge=0.0, le=1.0)
    numbering_score: float = Field(ge=0.0, le=1.0)
    metadata_match: bool
    section_context: str | None = None
    evidence_score: float = Field(ge=0.0, le=1.0)


class UnmappedSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observed_label: str | None = None
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    raw_ocr_text: str
    normalized_text: str
    word_evidence: list[OCRWord] = Field(default_factory=list)
    source_evidence_ids: list[str] = Field(default_factory=list)
    review_flags: list[ReviewFlag] = Field(default_factory=list)


class AnswerRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    student_id: str = Field(pattern=r"^Student_[1-9]\d*$")
    source_document_id: str
    question_id: str
    question_type: QuestionType
    answer_type: AnswerType = AnswerType.UNKNOWN
    extracted_text: str
    normalized_text: str
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    word_evidence: list[OCRWord] = Field(default_factory=list)
    source_evidence_ids: list[str] = Field(default_factory=list)
    segmentation_evidence: list[SegmentationEvidence] = Field(default_factory=list)
    segmentation_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    assignment_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    answer_type_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    continuation_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    review_flags: list[ReviewFlag] = Field(default_factory=list)
    processing_status: ProcessingStatus

    @model_validator(mode="after")
    def page_range_is_ordered(self) -> "AnswerRecord":
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError("page_end must be greater than or equal to page_start.")
        return self

    @model_validator(mode="after")
    def evidence_references_are_unique(self) -> "AnswerRecord":
        if len(self.source_evidence_ids) != len(set(self.source_evidence_ids)):
            raise ValueError("source_evidence_ids must be unique within an answer.")
        return self


class DocumentExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "2.1"
    student_id: str = Field(pattern=r"^Student_[1-9]\d*$")
    source_document_id: str
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider: str = "google_vision"
    page_count: int = Field(ge=0)
    pages: list[OCRPage]
    page_profiles: list[PageProfile] = Field(default_factory=list)
    preprocessing_metrics: list[PreprocessingVariantMetrics] = Field(default_factory=list)
    preprocessing_mode: str = "original"
    processing_profile: str = "automatic"
    extraction_method: str = "deterministic"
    answers: list[AnswerRecord]
    mcq_layout_evidence: list[MCQLayoutEvidence] = Field(default_factory=list)
    unmapped_segments: list[UnmappedSegment] = Field(default_factory=list)
    processing_status: ProcessingStatus
    error_codes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def document_records_are_consistent(self) -> "DocumentExtraction":
        page_numbers = [page.page_number for page in self.pages]
        if self.page_count != len(self.pages):
            raise ValueError("page_count must match the number of page records.")
        if page_numbers != list(range(1, self.page_count + 1)):
            raise ValueError("Page records must be unique and in document order.")
        profile_page_numbers = [profile.page_number for profile in self.page_profiles]
        if profile_page_numbers and profile_page_numbers != page_numbers:
            raise ValueError("Page profiles must match the document page order.")
        question_ids = [answer.question_id for answer in self.answers]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("Question records must be unique within a document.")
        layout_evidence_ids = [
            (evidence.question_id, evidence.review_only)
            for evidence in self.mcq_layout_evidence
        ]
        if len(layout_evidence_ids) != len(set(layout_evidence_ids)):
            raise ValueError("MCQ layout evidence must be unique per question and status.")
        if any(
            evidence.page_number > self.page_count
            for evidence in self.mcq_layout_evidence
        ):
            raise ValueError("MCQ layout evidence cannot reference a missing page.")
        if any(
            evidence.review_only
            != (evidence.evidence_source == "sequence_interpolation")
            for evidence in self.mcq_layout_evidence
        ):
            raise ValueError("Interpolated MCQ evidence must be review-only.")
        evidence_ids = [
            evidence_id
            for answer in self.answers
            for evidence_id in answer.source_evidence_ids
        ]
        evidence_ids.extend(
            evidence_id
            for segment in self.unmapped_segments
            for evidence_id in segment.source_evidence_ids
        )
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("Source evidence cannot be assigned more than once.")
        for segment in self.unmapped_segments:
            if segment.page_end < segment.page_start:
                raise ValueError("Unmapped segment page range is invalid.")
        if any(
            answer.student_id != self.student_id
            or answer.source_document_id != self.source_document_id
            for answer in self.answers
        ):
            raise ValueError("Answer records must belong to their parent document.")
        return self
