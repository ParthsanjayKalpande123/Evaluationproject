"""Tests for generalized OCR profiling, segmentation, typing, and evaluation."""

from email.message import Message
from io import BytesIO
import json
import tempfile
import unittest
from pathlib import Path
import urllib.error
from unittest.mock import patch

from PIL import Image, ImageDraw

from assessment_ingestion.classification import classify_answer, classify_answers
from assessment_ingestion.dataset import load_question_catalog
from assessment_ingestion.__main__ import ProcessResult, main
from assessment_ingestion.evaluation import (
    boundary_metrics,
    mcq_accuracy,
    question_assignment_accuracy,
    transcription_error_rates,
)
from assessment_ingestion.export import render_question_answer_text, write_text_output
from assessment_ingestion.generalized_segmentation import (
    load_segmentation_profile,
    segment_document,
)
from assessment_ingestion.layout import reconstruct_reading_order
from assessment_ingestion.llm import (
    GeminiClient,
    GeminiClient,
    LLMAPIError,
    ProposedAssignment,
    ProposedSegment,
)
from assessment_ingestion.llm_postprocessing import assign_document_with_llm
from assessment_ingestion.mcq_layout import decode_layout_mcq_choices
from assessment_ingestion.models import (
    AnswerRecord,
    AnswerType,
    BoundingBox,
    DocumentExtraction,
    OCRPage,
    OCRWord,
    PageOrientation,
    PageProfile,
    ProcessingStatus,
    QuestionDefinition,
    QuestionType,
    ReviewFlag,
)
from assessment_ingestion.preprocessing import (
    PREPROCESSING_VARIANTS,
    apply_preprocessing,
    create_preprocessing_variants,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _word(text: str, page: int, x: int, y: int) -> OCRWord:
    return OCRWord(
        text=text,
        page_number=page,
        bounding_box=BoundingBox(
            x=x,
            y=y,
            width=max(8, len(text) * 8),
            height=14,
        ),
        confidence=0.96,
    )


def _answer(
    text: str,
    question_type: QuestionType = QuestionType.UNKNOWN,
    question_id: str = "Q1",
) -> AnswerRecord:
    return AnswerRecord(
        student_id="Student_1",
        source_document_id="Student_1",
        question_id=question_id,
        question_type=question_type,
        extracted_text=text,
        normalized_text=" ".join(text.split()),
        page_start=1,
        page_end=1,
        segmentation_confidence=0.9,
        processing_status=ProcessingStatus.COMPLETE,
    )


class GeneralizedSegmentationTests(unittest.TestCase):
    def test_config_loads_the_nested_segmentation_profile(self) -> None:
        profile = load_segmentation_profile(
            PROJECT_ROOT / "config" / "document_profiles.json"
        )
        self.assertEqual(profile.name, "automatic")
        self.assertEqual(len(profile.question_patterns), 3)

    def test_json_question_catalog_supports_hierarchical_question_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            catalog_path = Path(temporary_directory) / "questions.json"
            catalog_path.write_text(
                json.dumps(
                    {
                        "questions": [
                            {
                                "question_id": "Q4(a)",
                                "number": 4,
                                "label": "4(a)",
                                "question_type": "short_answer",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            catalog = load_question_catalog(catalog_path)

        self.assertEqual(catalog[0].question_id, "Q4(a)")
        self.assertEqual(catalog[0].label, "4(a)")


class CustomDocumentCLITests(unittest.TestCase):
    def test_custom_document_cli_uses_pseudonymous_id_and_supplied_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            catalog_path = root / "questions.json"
            catalog_path.write_text(
                json.dumps(
                    [
                        {
                            "question_id": "Q2(b)",
                            "number": 2,
                            "label": "2(b)",
                            "question_type": "short_answer",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            input_path = root / "custom.png"
            with (
                patch(
                    "sys.argv",
                    [
                        "assessment_ingestion",
                        "--input-document",
                        str(input_path),
                        "--student-id",
                        "Student_999",
                        "--question-file",
                        str(catalog_path),
                        "--output-dir",
                        str(root / "output"),
                    ],
                ),
                patch(
                    "assessment_ingestion.__main__.VisionOCRClient.from_environment",
                    return_value=object(),
                ),
                patch(
                    "assessment_ingestion.__main__._process_document",
                    return_value=ProcessResult(
                        ProcessingStatus.NEEDS_REVIEW,
                        [],
                        False,
                    ),
                ) as process_document,
            ):
                exit_code = main()

        self.assertEqual(exit_code, 0)
        self.assertEqual(process_document.call_args.args[0], "Student_999")
        self.assertEqual(process_document.call_args.args[1], input_path)
        self.assertEqual(process_document.call_args.args[2][0].question_id, "Q2(b)")


class GeneralizedSegmentationBehaviorTests(unittest.TestCase):
    def test_hierarchical_labels_and_section_context_are_preserved(self) -> None:
        page = OCRPage(
            page_number=1,
            width=800,
            height=1000,
            raw_text="Section B: Mechanics\nQ2(a) first response",
            words=[
                _word("Section", 1, 20, 20),
                _word("B:", 1, 80, 20),
                _word("Mechanics", 1, 110, 20),
                _word("Q2(a)", 1, 20, 60),
                _word("first", 1, 90, 60),
                _word("response", 1, 140, 60),
            ],
        )
        question = QuestionDefinition(
            question_id="Q2(a)",
            number=2,
            label="2(a)",
            question_type=QuestionType.SHORT_ANSWER,
        )

        result = segment_document(
            "Student_1",
            "Student_1",
            [page],
            [question],
        )

        self.assertEqual(result.answers[0].question_id, "Q2(a)")
        self.assertEqual(result.answers[0].extracted_text, "first response")
        self.assertEqual(result.answers[0].segmentation_evidence[0].section_context, "B")
        self.assertFalse(result.unmapped_segments)

    def test_unmapped_number_is_preserved_for_review(self) -> None:
        page = OCRPage(
            page_number=1,
            width=800,
            height=1000,
            raw_text="1. known\n9. unmatched answer",
            words=[
                _word("1.", 1, 20, 20),
                _word("known", 1, 90, 20),
                _word("9.", 1, 20, 60),
                _word("unmatched", 1, 90, 60),
                _word("answer", 1, 180, 60),
            ],
        )
        questions = [QuestionDefinition(question_id="Q1", number=1)]

        result = segment_document("Student_1", "Student_1", [page], questions)

        self.assertEqual(result.unmapped_segments[0].observed_label, "9")
        self.assertEqual(result.unmapped_segments[0].normalized_text, "unmatched answer")
        self.assertIn(
            ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY,
            result.unmapped_segments[0].review_flags,
        )

    def test_reading_order_places_detected_left_column_first(self) -> None:
        page = OCRPage(
            page_number=1,
            width=1000,
            height=1200,
            raw_text="",
            words=[
                _word("left-one", 1, 30, 20),
                _word("left-two", 1, 30, 80),
                _word("left-three", 1, 30, 140),
                _word("left-four", 1, 30, 200),
                _word("right-one", 1, 550, 20),
                _word("right-two", 1, 550, 80),
                _word("right-three", 1, 550, 140),
                _word("right-four", 1, 550, 200),
            ],
        )
        profile = PageProfile(
            page_number=1,
            width=1000,
            height=1200,
            orientation=PageOrientation.PORTRAIT,
            rotation_degrees=0,
            word_count=8,
            text_density_per_megapixel=1,
            estimated_blank=False,
            column_count=2,
        )

        lines = reconstruct_reading_order(page, profile)

        self.assertEqual(
            [line.text for line in lines],
            [
                "left-one",
                "left-two",
                "left-three",
                "left-four",
                "right-one",
                "right-two",
                "right-three",
                "right-four",
            ],
        )


class AnswerClassificationTests(unittest.TestCase):
    def test_mcq_is_validated_and_invalid_option_is_flagged(self) -> None:
        page_profile = PageProfile(
            page_number=1,
            width=800,
            height=1000,
            orientation=PageOrientation.PORTRAIT,
            rotation_degrees=0,
            word_count=1,
            text_density_per_megapixel=1,
            estimated_blank=False,
            column_count=1,
        )
        valid_type, valid_flags = classify_answer(
            _answer(" (b) ", QuestionType.MULTIPLE_CHOICE),
            {1: page_profile},
        )
        invalid_type, invalid_flags = classify_answer(
            _answer("maybe B", QuestionType.MULTIPLE_CHOICE),
            {1: page_profile},
        )

        self.assertEqual(valid_type, AnswerType.MCQ)
        self.assertFalse(valid_flags)
        self.assertEqual(invalid_type, AnswerType.UNKNOWN)
        self.assertIn(ReviewFlag.ANSWER_TYPE_UNCERTAIN, invalid_flags)

    def test_mcq_normalizes_marked_choice_but_preserves_ocr_text(self) -> None:
        answer = _answer(
            "• c",
            QuestionType.MULTIPLE_CHOICE,
        )
        classified = classify_answers([answer], [])

        self.assertEqual(classified[0].normalized_text, "C")
        self.assertEqual(classified[0].extracted_text, "• c")
        self.assertEqual(classified[0].answer_type, AnswerType.MCQ)
        self.assertEqual(classified[0].processing_status, ProcessingStatus.COMPLETE)

    def test_mcq_does_not_strip_choice_token_from_other_text(self) -> None:
        answer = _answer("A continued", QuestionType.MULTIPLE_CHOICE)

        classified = classify_answers([answer], [])

        self.assertEqual(classified[0].normalized_text, "A continued")
        self.assertEqual(classified[0].answer_type, AnswerType.UNKNOWN)
        self.assertIn(
            ReviewFlag.ANSWER_TYPE_UNCERTAIN,
            classified[0].review_flags,
        )

    def test_decodes_choices_from_consistent_numbered_layout(self) -> None:
        questions = [
            QuestionDefinition(
                question_id=f"Q{number}",
                number=number,
                question_type=QuestionType.MULTIPLE_CHOICE,
            )
            for number in range(1, 5)
        ]
        words = []
        for number in range(1, 5):
            y = number * 100
            words.extend(
                [
                    _word(f"{number}.", 1, 100, y),
                    _word("C", 1, 180, y),
                ]
            )
        page = OCRPage(
            page_number=1,
            width=1000,
            height=1000,
            raw_text="",
            words=words,
        )

        result = decode_layout_mcq_choices([page], questions)

        self.assertEqual(
            {question_id: evidence.option for question_id, evidence in result.choices.items()},
            {"Q1": "C", "Q2": "C", "Q3": "C", "Q4": "C"},
        )
        self.assertEqual(result.qualifying_pages, (1,))
        self.assertEqual(result.ambiguous_question_ids, ())

    def test_ambiguous_choice_row_is_not_decoded(self) -> None:
        questions = [
            QuestionDefinition(
                question_id=f"Q{number}",
                number=number,
                question_type=QuestionType.MULTIPLE_CHOICE,
            )
            for number in range(1, 5)
        ]
        words = []
        for number in range(1, 5):
            y = number * 100
            words.extend(
                [
                    _word(f"{number}.", 1, 100, y),
                    _word("C", 1, 180, y),
                ]
            )
            if number == 2:
                words.append(_word("A", 1, 190, y))
        page = OCRPage(
            page_number=1,
            width=1000,
            height=1000,
            raw_text="",
            words=words,
        )

        result = decode_layout_mcq_choices([page], questions)

        self.assertNotIn("Q2", result.choices)
        self.assertIn("Q2", result.ambiguous_question_ids)
        self.assertEqual(len(result.choices), 3)

    def test_single_missing_number_is_interpolated_from_adjacent_rows(self) -> None:
        questions = [
            QuestionDefinition(
                question_id=f"Q{number}",
                number=number,
                question_type=QuestionType.MULTIPLE_CHOICE,
            )
            for number in range(1, 5)
        ]
        words = []
        for number in (1, 2, 4, 5):
            y = number * 100
            words.extend(
                [
                    _word(f"{number}.", 1, 100, y),
                    _word("C", 1, 180, y),
                ]
            )
        words.append(_word("B", 1, 180, 300))
        page = OCRPage(
            page_number=1,
            width=1000,
            height=1000,
            raw_text="",
            words=words,
        )

        result = decode_layout_mcq_choices([page], questions)

        self.assertNotIn("Q3", result.choices)
        self.assertEqual(result.interpolation_suggestions["Q3"].option, "B")
        self.assertEqual(
            result.interpolation_suggestions["Q3"].evidence_source,
            "sequence_interpolation",
        )
        self.assertEqual(
            result.interpolation_suggestions["Q3"].supporting_question_ids,
            ("Q2", "Q4"),
        )
        self.assertIsNone(result.interpolation_suggestions["Q3"].marker_box)

    def test_interpolation_does_not_create_non_catalog_question(self) -> None:
        questions = [
            QuestionDefinition(
                question_id=f"Q{number}",
                number=number,
                question_type=QuestionType.MULTIPLE_CHOICE,
            )
            for number in (1, 2, 4, 5)
        ]
        words = []
        for number in (1, 2, 4, 5):
            y = number * 100
            words.extend(
                [
                    _word(f"{number}.", 1, 100, y),
                    _word("C", 1, 180, y),
                ]
            )
        words.append(_word("B", 1, 180, 300))
        page = OCRPage(
            page_number=1,
            width=1000,
            height=1000,
            raw_text="",
            words=words,
        )

        result = decode_layout_mcq_choices([page], questions)

        self.assertNotIn("Q3", result.choices)

    def test_unordered_markers_do_not_qualify_as_answer_list(self) -> None:
        questions = [
            QuestionDefinition(
                question_id=f"Q{number}",
                number=number,
                question_type=QuestionType.MULTIPLE_CHOICE,
            )
            for number in range(1, 5)
        ]
        words = []
        for number in range(1, 5):
            y = number * 100
            if number == 2:
                y = 390
            elif number == 4:
                y = 200
            words.extend(
                [
                    _word(f"{number}.", 1, 100, y),
                    _word("C", 1, 180, y),
                ]
            )
        page = OCRPage(
            page_number=1,
            width=1000,
            height=1000,
            raw_text="",
            words=words,
        )

        result = decode_layout_mcq_choices([page], questions)

        self.assertEqual(result.choices, {})
        self.assertEqual(result.qualifying_pages, ())

    def test_unreadable_nonblank_page_is_not_mistaken_for_a_diagram(self) -> None:
        answer = _answer("response")
        profile = PageProfile(
            page_number=1,
            width=800,
            height=1000,
            orientation=PageOrientation.PORTRAIT,
            rotation_degrees=0,
            word_count=0,
            text_density_per_megapixel=0,
            estimated_blank=False,
            column_count=1,
            ink_coverage=0.08,
        )

        answer_type, flags = classify_answer(answer, {1: profile})

        self.assertEqual(answer_type, AnswerType.UNKNOWN)
        self.assertIn(ReviewFlag.VISUAL_CONTENT_NOT_REPRESENTED, flags)

    def test_text_export_contains_question_lines_and_review_flags(self) -> None:
        record = DocumentExtraction(
            student_id="Student_1",
            source_document_id="Student_1",
            input_sha256="a" * 64,
            page_count=0,
            pages=[],
            answers=[
                _answer("B", QuestionType.MULTIPLE_CHOICE),
            ],
            processing_status=ProcessingStatus.NEEDS_REVIEW,
        )
        record.answers[0].review_flags.append(ReviewFlag.ANSWER_TYPE_UNCERTAIN)

        rendered = render_question_answer_text(record)

        self.assertIn("Q1 - B", rendered)
        self.assertNotIn("answer_type_uncertain", rendered)

    def test_text_output_replaces_the_same_student_file(self) -> None:
        record = DocumentExtraction(
            student_id="Student_1",
            source_document_id="Student_1",
            input_sha256="a" * 64,
            page_count=0,
            pages=[],
            answers=[_answer("B", QuestionType.MULTIPLE_CHOICE)],
            processing_status=ProcessingStatus.COMPLETE,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = write_text_output(record, Path(temporary_directory))
            first_content = destination.read_text(encoding="utf-8")
            destination = write_text_output(record, Path(temporary_directory))
            self.assertEqual(destination.read_text(encoding="utf-8"), first_content)
            self.assertEqual(len(list(Path(temporary_directory).glob("*.txt"))), 1)


class PreprocessingTests(unittest.TestCase):
    def test_variants_are_measured_but_not_sent_to_ocr(self) -> None:
        image = Image.new("RGB", (40, 40), "white")
        drawing = ImageDraw.Draw(image)
        drawing.rectangle((10, 10, 30, 30), fill="black")
        buffer = BytesIO()
        image.save(buffer, format="PNG")

        variants = create_preprocessing_variants(buffer.getvalue(), page_number=1)
        selected = apply_preprocessing(buffer.getvalue(), "threshold_170")

        self.assertEqual(tuple(variant.name for variant in variants), PREPROCESSING_VARIANTS)
        self.assertTrue(all(not variant.metrics.ocr_compared for variant in variants))
        self.assertNotEqual(selected, buffer.getvalue())


class EvaluationTests(unittest.TestCase):
    def test_transcription_error_rates_use_reference_denominators(self) -> None:
        metrics = transcription_error_rates("cat dog", "cat dig")
        character_error_rate = metrics["character_error_rate"]
        self.assertIsNotNone(character_error_rate)
        assert character_error_rate is not None
        self.assertAlmostEqual(character_error_rate, 1 / 7)
        self.assertEqual(metrics["word_error_rate"], 0.5)

    def test_boundary_and_assignment_metrics(self) -> None:
        boundaries = boundary_metrics({(1, "1"), (3, "2")}, {(1, "1"), (4, "2")})
        self.assertEqual(boundaries, {"precision": 0.5, "recall": 0.5, "f1": 0.5})
        self.assertEqual(
            question_assignment_accuracy({"Q1": "yes"}, {"Q1": "yes", "Q2": "no"}),
            1.0,
        )
        self.assertEqual(mcq_accuracy({"Q1": "A"}, {"Q1": "a"}), 1.0)


class LLMAssignmentTests(unittest.TestCase):
    class StubClient:
        model = "stub-gemini"

        def __init__(self) -> None:
            self.payloads: list[dict[str, object]] = []

        def assign(
            self,
            payload: dict[str, object],
            allowed_labels: list[str],
        ) -> tuple[ProposedAssignment, dict[str, int]]:
            del allowed_labels
            self.payloads.append(payload)
            raw_evidence = payload["evidence"]
            assert isinstance(raw_evidence, list)
            evidence = [item for item in raw_evidence if isinstance(item, dict)]
            ids_by_label: dict[str, list[str]] = {"1": [], "2": []}
            for item in evidence:
                text = item["text"]
                evidence_id = item["evidence_id"]
                assert isinstance(evidence_id, str)
                if item["page_number"] == 1:
                    label = "1" if text.startswith("1.") else "2"
                else:
                    label = "2"
                ids_by_label[label].append(evidence_id)
            return (
                ProposedAssignment(
                    segments=[
                        ProposedSegment(
                            question_label=label,
                            evidence_ids=evidence_ids,
                            review_reasons=[],
                        )
                        for label, evidence_ids in ids_by_label.items()
                        if evidence_ids
                    ]
                ),
                {"prompt_tokens": 200, "output_tokens": 30},
            )

    class InvalidClient:
        model = "stub-gemini"

        def __init__(self) -> None:
            self.calls = 0

        def assign(
            self,
            payload: dict[str, object],
            allowed_labels: list[str],
        ) -> tuple[ProposedAssignment, dict[str, int]]:
            del allowed_labels
            self.calls += 1
            raw_evidence = payload["evidence"]
            assert isinstance(raw_evidence, list)
            evidence = [item for item in raw_evidence if isinstance(item, dict)]
            evidence_ids = [item["evidence_id"] for item in evidence]
            assert all(isinstance(evidence_id, str) for evidence_id in evidence_ids)
            return (
                ProposedAssignment(
                    segments=[
                        ProposedSegment(
                            question_label="999",
                            evidence_ids=evidence_ids,
                            review_reasons=[],
                        )
                    ]
                ),
                {},
            )

    def _source_extraction(self) -> tuple[DocumentExtraction, list[QuestionDefinition]]:
        pages = [
            OCRPage(
                page_number=1,
                width=800,
                height=1000,
                raw_text="1. D\n2. A",
                words=[
                    _word("1.", 1, 20, 20),
                    _word("D", 1, 70, 20),
                    _word("2.", 1, 20, 60),
                    _word("A", 1, 70, 60),
                ],
            ),
            OCRPage(
                page_number=2,
                width=800,
                height=1000,
                raw_text="continued",
                words=[_word("continued", 2, 70, 20)],
            ),
        ]
        questions = [
            QuestionDefinition(
                question_id=f"Q{number}",
                number=number,
                question_type=QuestionType.MULTIPLE_CHOICE,
            )
            for number in (1, 2)
        ]
        source = DocumentExtraction(
            student_id="Student_1",
            source_document_id="Student_1",
            input_sha256="b" * 64,
            page_count=2,
            pages=pages,
            answers=[],
            processing_status=ProcessingStatus.NEEDS_REVIEW,
        )
        return source, questions

    def test_llm_response_assigns_source_content_without_generating_text(self) -> None:
        source, questions = self._source_extraction()
        client = self.StubClient()

        result, report = assign_document_with_llm(
            source,
            questions,
            client,
            batch_page_count=1,
        )

        self.assertEqual(result.answers[0].normalized_text, "D")
        self.assertEqual(result.answers[1].normalized_text, "A continued")
        self.assertEqual(result.answers[0].page_start, 1)
        self.assertEqual((result.answers[1].page_start, result.answers[1].page_end), (1, 2))
        all_ids = [
            evidence_id
            for answer in result.answers
            for evidence_id in answer.source_evidence_ids
        ]
        self.assertEqual(len(all_ids), 5)
        self.assertEqual(len(set(all_ids)), 5)
        self.assertEqual(report["api_calls"], 2)
        self.assertNotIn("Student_1", str(client.payloads))
        self.assertNotIn("D", str(report))
        first_line = client.payloads[0]["evidence"][0]
        self.assertEqual(first_line["text"], "1. D")
        self.assertTrue(first_line["bounding_box"])
        self.assertNotIn("word_evidence", first_line)

    def test_invalid_label_retries_then_preserves_batch_as_unmapped(self) -> None:
        source, questions = self._source_extraction()
        source.answers = [
            AnswerRecord(
                student_id="Student_1",
                source_document_id="Student_1",
                question_id="Q1",
                question_type=QuestionType.MULTIPLE_CHOICE,
                extracted_text="D",
                normalized_text="D",
                page_start=1,
                page_end=1,
                word_evidence=[_word("D", 1, 70, 20)],
                segmentation_confidence=0.9,
                processing_status=ProcessingStatus.COMPLETE,
            ),
            AnswerRecord(
                student_id="Student_1",
                source_document_id="Student_1",
                question_id="Q2",
                question_type=QuestionType.MULTIPLE_CHOICE,
                extracted_text="A continued",
                normalized_text="A continued",
                page_start=1,
                page_end=2,
                word_evidence=[
                    _word("A", 1, 70, 60),
                    _word("continued", 2, 70, 20),
                ],
                segmentation_confidence=0.9,
                processing_status=ProcessingStatus.COMPLETE,
            ),
        ]
        client = self.InvalidClient()

        result, report = assign_document_with_llm(
            source,
            questions,
            client,
            batch_page_count=2,
        )

        self.assertEqual(client.calls, 2)
        self.assertEqual(result.extraction_method, "llm_assisted_with_fallback")
        self.assertEqual(result.answers[0].normalized_text, "D")
        self.assertEqual(result.answers[1].normalized_text, "A continued")
        self.assertEqual(report["fallback_evidence_count"], 5)
        self.assertTrue(all(answer.review_flags for answer in result.answers))
        self.assertTrue(report["evidence_traceability_complete"])

    def test_empty_ocr_pages_do_not_trigger_llm_requests(self) -> None:
        source, questions = self._source_extraction()
        source.page_count = 1
        source.pages = [
            OCRPage(
                page_number=1,
                width=800,
                height=1000,
                raw_text="",
            )
        ]
        client = self.StubClient()

        result, report = assign_document_with_llm(
            source,
            questions,
            client,
        )

        self.assertEqual(client.payloads, [])
        self.assertEqual(report["api_calls"], 0)
        self.assertEqual(report["batches"][0]["status"], "no_ocr_evidence")
        self.assertTrue(all(not answer.normalized_text for answer in result.answers))

    def test_mismatched_ocr_candidate_marker_forces_review(self) -> None:
        source, questions = self._source_extraction()

        class MarkerMismatchClient:
            model = "stub-gemini"

            def assign(
                self,
                payload: dict[str, object],
                allowed_labels: list[str],
            ) -> tuple[ProposedAssignment, dict[str, int]]:
                del allowed_labels
                raw_evidence = payload["evidence"]
                assert isinstance(raw_evidence, list)
                evidence = [item for item in raw_evidence if isinstance(item, dict)]
                return (
                    ProposedAssignment(
                        segments=[
                            ProposedSegment(
                                question_label="2",
                                evidence_ids=[
                                    item["evidence_id"] for item in evidence
                                ],
                                review_reasons=[],
                            )
                        ]
                    ),
                    {},
                )

        result, _ = assign_document_with_llm(
            source,
            questions,
            MarkerMismatchClient(),
            batch_page_count=6,
        )

        self.assertIn(
            ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY,
            result.answers[1].review_flags,
        )
        self.assertIn(
            ReviewFlag.POSSIBLE_OCR_ERROR,
            result.answers[1].review_flags,
        )


class GeminiClientTests(unittest.TestCase):
    def test_google_gemini_api_key_environment_alias_is_supported(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "GOOGLE_GEMINI_API_KEY": "configured-key",
                "GEMINI_API_KEY": "",
                "GOOGLE_API_KEY": "",
            },
            clear=True,
        ):
            client = GeminiClient.from_environment()

        self.assertEqual(client.api_key, "configured-key")

    def test_gemini_json_response_is_schema_validated_and_key_stays_in_header(self) -> None:
        body = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": (
                                    '{"segments":[{"question_label":"1",'
                                    '"evidence_ids":["e1"],"review_reasons":[]}]}'
                                )
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 4,
            },
        }
        client = GeminiClient(api_key="not-a-real-secret", max_retries=0)

        with patch(
            "assessment_ingestion.llm.urlopen",
            return_value=BytesIO(json.dumps(body).encode()),
        ) as mocked_urlopen:
            assignment, usage = client.assign({"evidence": []}, ["1"])

        request = mocked_urlopen.call_args.args[0]
        self.assertNotIn("not-a-real-secret", request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), "not-a-real-secret")
        self.assertEqual(assignment.segments[0].evidence_ids, ["e1"])
        self.assertEqual(
            usage,
            {"prompt_tokens": 10, "output_tokens": 4, "http_attempts": 1},
        )

    def test_gemini_http_error_is_sanitized(self) -> None:
        client = GeminiClient(api_key="not-a-real-secret", max_retries=0)
        error = urllib.error.HTTPError(
            url="https://generativelanguage.googleapis.com/v1beta/models/test",
            code=403,
            msg="secret response details",
            hdrs=Message(),
            fp=None,
        )

        with patch("assessment_ingestion.llm.urlopen", side_effect=error):
            with self.assertRaises(LLMAPIError) as raised:
                client.assign({"evidence": []}, ["1"])

        self.assertEqual(raised.exception.code, "llm_http_403")
        self.assertEqual(raised.exception.attempts, 1)
        self.assertNotIn("not-a-real-secret", str(raised.exception))
        self.assertNotIn("secret response details", str(raised.exception))
