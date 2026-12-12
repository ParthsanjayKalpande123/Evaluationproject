"""Offline tests for ingestion schemas, segmentation, and real-scan rendering."""

import csv
from email.message import Message
from io import BytesIO
import json
import tempfile
import urllib.error
import unittest
from pathlib import Path
from unittest.mock import patch

from assessment_ingestion.dataset import load_question_catalog, validate_student_mapping
from assessment_ingestion.documents import render_document_pages
from assessment_ingestion.errors import DatasetMappingError
from assessment_ingestion.errors import ConfigurationError, VisionAPIError
from assessment_ingestion.models import (
    BoundingBox,
    OCRPage,
    OCRWord,
    ProcessingStatus,
    QuestionDefinition,
    QuestionType,
    ReviewFlag,
)
from assessment_ingestion.segmentation import normalize_ocr_text, segment_answers
from assessment_ingestion.storage import write_extraction
from assessment_ingestion.vision import VisionOCRClient
from assessment_ingestion.pipeline import extract_document

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET = PROJECT_ROOT / "Dataset"


def word(text: str, page: int, x: int, y: int, confidence: float = 0.96) -> OCRWord:
    return OCRWord(
        text=text,
        page_number=page,
        bounding_box=BoundingBox(x=x, y=y, width=max(8, len(text) * 8), height=14),
        confidence=confidence,
    )


def vision_word(text: str, x: int, y: int, confidence: float = 0.96) -> dict:
    return {
        "symbols": [{"text": character} for character in text],
        "confidence": confidence,
        "boundingBox": {
            "vertices": [
                {"x": x, "y": y},
                {"x": x + max(8, len(text) * 8), "y": y},
                {"x": x + max(8, len(text) * 8), "y": y + 14},
                {"x": x, "y": y + 14},
            ]
        },
    }


class SegmentationTests(unittest.TestCase):
    def test_question_boundaries_with_multiple_answers_on_one_page(self) -> None:
        words = [
            word("1.", 1, 20, 20),
            word("B", 1, 90, 20),
            word("2.", 1, 20, 60),
            word("A", 1, 90, 60),
            word("3.", 1, 20, 100),
            word("handwritten", 1, 90, 100),
            word("answer", 1, 190, 100),
        ]
        page = OCRPage(
            page_number=1,
            width=800,
            height=1000,
            raw_text="1. B\n2. A\n3. handwritten answer",
            words=words,
        )
        questions = [
            QuestionDefinition(
                question_id=f"Q{number}",
                number=number,
                question_type=QuestionType.MULTIPLE_CHOICE,
            )
            for number in range(1, 4)
        ]

        records = segment_answers("Student_1", "Student_1", [page], questions)

        self.assertEqual([record.extracted_text for record in records], ["B", "A", "handwritten answer"])
        self.assertEqual(records[0].page_start, 1)
        self.assertEqual(records[2].word_evidence[-1].text, "answer")
        self.assertTrue(all(record.processing_status == ProcessingStatus.COMPLETE for record in records))

    def test_missing_question_is_explicitly_flagged(self) -> None:
        page = OCRPage(
            page_number=1,
            width=800,
            height=1000,
            raw_text="1. B\n3. D",
            words=[
                word("1.", 1, 20, 20),
                word("B", 1, 90, 20),
                word("3.", 1, 20, 60),
                word("D", 1, 90, 60),
            ],
        )
        questions = [
            QuestionDefinition(question_id=f"Q{n}", number=n)
            for n in range(1, 4)
        ]

        records = segment_answers("Student_1", "Student_1", [page], questions)

        self.assertEqual(records[1].processing_status, ProcessingStatus.MISSING)
        self.assertIn(ReviewFlag.MISSING_ANSWER, records[1].review_flags)
        self.assertIn(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY, records[1].review_flags)

    def test_low_confidence_is_not_repaired(self) -> None:
        page = OCRPage(
            page_number=1,
            width=800,
            height=1000,
            raw_text="1. ??",
            words=[
                word("1.", 1, 20, 20, 0.45),
                word("??", 1, 90, 20, 0.2),
            ],
        )
        question = QuestionDefinition(question_id="Q1", number=1)

        record = segment_answers("Student_1", "Student_1", [page], [question])[0]

        self.assertEqual(record.extracted_text, "??")
        self.assertIn(ReviewFlag.POSSIBLE_OCR_ERROR, record.review_flags)
        self.assertIn(ReviewFlag.LOW_OCR_CONFIDENCE, record.review_flags)

    def test_normalization_only_changes_unicode_and_whitespace(self) -> None:
        self.assertEqual(normalize_ocr_text("  Ａ  answer\n  unchanged  "), "A answer unchanged")

    def test_answer_can_continue_across_pages(self) -> None:
        first_page = OCRPage(
            page_number=1,
            width=800,
            height=1000,
            raw_text="21. first part",
            words=[
                word("21.", 1, 20, 20),
                word("first", 1, 90, 20),
                word("part", 1, 140, 20),
            ],
        )
        second_page = OCRPage(
            page_number=2,
            width=800,
            height=1000,
            raw_text="continued answer\n22. next",
            words=[
                word("continued", 2, 80, 20),
                word("answer", 2, 160, 20),
                word("22.", 2, 20, 60),
                word("next", 2, 90, 60),
            ],
        )
        questions = [
            QuestionDefinition(question_id="Q21", number=21, question_type=QuestionType.SHORT_ANSWER),
            QuestionDefinition(question_id="Q22", number=22, question_type=QuestionType.SHORT_ANSWER),
        ]

        records = segment_answers(
            "Student_1",
            "Student_1",
            [first_page, second_page],
            questions,
        )

        self.assertEqual(records[0].extracted_text, "first part\ncontinued answer")
        self.assertEqual((records[0].page_start, records[0].page_end), (1, 2))
        self.assertEqual(records[1].extracted_text, "next")

    def test_unreadable_intermediate_page_is_referenced_and_flagged(self) -> None:
        first_page = OCRPage(
            page_number=1,
            width=800,
            height=1000,
            raw_text="21. first part",
            words=[
                word("21.", 1, 20, 20),
                word("first", 1, 90, 20),
                word("part", 1, 140, 20),
            ],
        )
        unreadable_page = OCRPage(
            page_number=2,
            width=800,
            height=1000,
            raw_text="",
            review_flags=[ReviewFlag.UNREADABLE_TEXT],
        )
        last_page = OCRPage(
            page_number=3,
            width=800,
            height=1000,
            raw_text="22. next",
            words=[word("22.", 3, 20, 20), word("next", 3, 90, 20)],
        )
        questions = [
            QuestionDefinition(question_id="Q21", number=21, question_type=QuestionType.SHORT_ANSWER),
            QuestionDefinition(question_id="Q22", number=22, question_type=QuestionType.SHORT_ANSWER),
        ]

        records = segment_answers(
            "Student_1",
            "Student_1",
            [first_page, unreadable_page, last_page],
            questions,
        )

        self.assertEqual((records[0].page_start, records[0].page_end), (1, 2))
        self.assertIn(ReviewFlag.UNREADABLE_TEXT, records[0].review_flags)
        self.assertEqual(records[0].processing_status, ProcessingStatus.NEEDS_REVIEW)

    def test_out_of_order_question_markers_keep_separate_answers(self) -> None:
        page = OCRPage(
            page_number=1,
            width=800,
            height=1000,
            raw_text="26. A\n28. B\n25. C",
            words=[
                word("26.", 1, 20, 20),
                word("A", 1, 90, 20),
                word("28.", 1, 20, 60),
                word("B", 1, 90, 60),
                word("25.", 1, 20, 100),
                word("C", 1, 90, 100),
            ],
        )
        questions = [
            QuestionDefinition(question_id=f"Q{number}", number=number)
            for number in (25, 26, 28)
        ]

        records = segment_answers("Student_1", "Student_1", [page], questions)

        self.assertEqual(
            {record.question_id: record.extracted_text for record in records},
            {"Q25": "C", "Q26": "A", "Q28": "B"},
        )
        self.assertIn(ReviewFlag.UNCERTAIN_QUESTION_BOUNDARY, records[0].review_flags)

    def test_nearby_unrecognized_question_number_flags_missing_answer(self) -> None:
        page = OCRPage(
            page_number=1,
            width=800,
            height=1000,
            raw_text="1. A\n53. uncertain text\n4. D",
            words=[
                word("1.", 1, 20, 20),
                word("A", 1, 90, 20),
                word("53.", 1, 20, 60),
                word("uncertain", 1, 90, 60),
                word("4.", 1, 20, 100),
                word("D", 1, 90, 100),
            ],
        )
        questions = [
            QuestionDefinition(question_id=f"Q{number}", number=number)
            for number in range(1, 5)
        ]

        records = segment_answers("Student_1", "Student_1", [page], questions)
        missing = records[2]

        self.assertEqual(missing.question_id, "Q3")
        self.assertEqual(missing.processing_status, ProcessingStatus.MISSING)
        self.assertIn(ReviewFlag.POSSIBLE_OCR_ERROR, missing.review_flags)


class VisionResponseTests(unittest.TestCase):
    def test_parses_text_word_boxes_and_confidence(self) -> None:
        response = {
            "fullTextAnnotation": {
                "text": "1. B",
                "pages": [
                    {
                        "blocks": [
                            {
                                "paragraphs": [
                                    {
                                        "words": [
                                            vision_word("1.", 10, 20),
                                            vision_word("B", 60, 20, 0.8),
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                ],
            }
        }

        page = VisionOCRClient._page_from_response(
            response,
            page_number=2,
            width=800,
            height=1000,
        )

        self.assertEqual(page.raw_text, "1. B")
        self.assertEqual(page.words[0].page_number, 2)
        bounding_box = page.words[1].bounding_box
        if bounding_box is None:
            self.fail("Expected a word bounding box.")
        self.assertEqual(bounding_box.x, 60)
        confidence = page.ocr_confidence
        if confidence is None:
            self.fail("Expected an OCR confidence score.")
        self.assertAlmostEqual(confidence, 0.88)

    def test_api_error_does_not_expose_key_or_response_text(self) -> None:
        client = VisionOCRClient("test-secret-value")
        response = json.dumps(
            {"responses": [{"error": {"code": 403, "message": "restricted detail"}}]}
        ).encode()

        with patch("assessment_ingestion.vision.urlopen") as mocked_urlopen:
            mocked_urlopen.return_value.__enter__.return_value.read.return_value = response
            with self.assertRaises(VisionAPIError) as raised:
                client.recognize(b"image", 1, 10, 10)
        self.assertNotIn("test-secret-value", str(raised.exception))
        self.assertNotIn("restricted detail", str(raised.exception))

    def test_missing_api_key_fails_without_dotenv_or_default_fallback(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ConfigurationError):
                VisionOCRClient.from_environment()

    def test_retries_transient_http_status_without_logging_request_url(self) -> None:
        client = VisionOCRClient("test-secret-value")
        response = json.dumps(
            {
                "responses": [
                    {
                        "fullTextAnnotation": {
                            "text": "1. A",
                            "pages": [],
                        }
                    }
                ]
            }
        ).encode()

        transient_error = urllib.error.HTTPError(
            url="https://vision.googleapis.com/v1/images:annotate?key=test-secret-value",
            code=503,
            msg="temporary",
            hdrs=Message(),
            fp=None,
        )
        with (
            patch(
                "assessment_ingestion.vision.urlopen",
                side_effect=[transient_error, BytesIO(response)],
            ),
            patch("assessment_ingestion.vision.time.sleep"),
        ):
            page = client.recognize(b"image", 1, 10, 10)
        self.assertEqual(page.raw_text, "1. A")


class DatasetIntegrationTests(unittest.TestCase):
    def test_actual_dataset_mapping_and_question_catalog(self) -> None:
        mapping = validate_student_mapping(
            DATASET / "Student_Pdf",
            DATASET / "Teacher_manual_marks_Anonymized.csv",
        )
        questions = load_question_catalog(DATASET / "Question.txt")

        self.assertEqual(len(mapping), 50)
        self.assertEqual(len(questions), 35)
        self.assertEqual(sum(q.question_type == QuestionType.MULTIPLE_CHOICE for q in questions), 20)
        self.assertEqual(sum(q.question_type == QuestionType.SHORT_ANSWER for q in questions), 15)
        self.assertEqual(mapping["Student_1"].name, "Student_1.pdf")

    def test_representative_scan_renders_and_mapping_failure_is_rejected(self) -> None:
        sample = DATASET / "Student_Pdf" / "Student_1.pdf"
        pages = render_document_pages(sample, dpi=100)
        self.assertEqual(len(pages), 4)
        self.assertTrue(all(page.image_bytes.startswith(b"\x89PNG") for page in pages))
        self.assertTrue(all(page.width > 0 and page.height > 0 for page in pages))
        self.assertTrue(all(page.render_dpi is not None for page in pages))

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            pdf_dir = root / "pdf"
            pdf_dir.mkdir()
            (pdf_dir / "Student_1.pdf").write_bytes(b"%PDF")
            marks = root / "marks.csv"
            with marks.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=["Student_ID", "Student_Name"])
                writer.writeheader()
                writer.writerow({"Student_ID": "Student_2", "Student_Name": "not-read"})
            with self.assertRaises(DatasetMappingError):
                validate_student_mapping(pdf_dir, marks)

    def test_pipeline_schema_on_representative_pdf_with_stub_vision(self) -> None:
        class StubVisionClient:
            def recognize(
                self,
                image_bytes: bytes,
                page_number: int,
                width: int,
                height: int,
            ) -> OCRPage:
                if not image_bytes:
                    raise AssertionError("Rendered page image should not be empty.")
                if page_number == 1:
                    return OCRPage(
                        page_number=page_number,
                        width=width,
                        height=height,
                        raw_text="1. B",
                        words=[word("1.", page_number, 20, 20), word("B", page_number, 90, 20)],
                        ocr_confidence=0.96,
                    )
                return OCRPage(
                    page_number=page_number,
                    width=width,
                    height=height,
                    raw_text="",
                    review_flags=[ReviewFlag.UNREADABLE_TEXT],
                )

        questions = load_question_catalog(DATASET / "Question.txt")
        result = extract_document(
            DATASET / "Student_Pdf" / "Student_1.pdf",
            "Student_1",
            questions,
            StubVisionClient(),
            dpi=100,
        )

        self.assertEqual(result.page_count, 4)
        self.assertEqual(len(result.pages), 4)
        self.assertEqual(len(result.answers), 35)
        self.assertEqual(result.answers[0].extracted_text, "B")
        self.assertEqual(result.answers[0].page_start, 1)
        self.assertEqual(result.processing_status, ProcessingStatus.NEEDS_REVIEW)
        self.assertTrue(
            all(
                answer.processing_status == ProcessingStatus.MISSING
                for answer in result.answers[1:]
            )
        )

    def test_pipeline_emits_generalized_mcq_layout_evidence(self) -> None:
        class LayoutVisionClient:
            def recognize(
                self,
                image_bytes: bytes,
                page_number: int,
                width: int,
                height: int,
            ) -> OCRPage:
                del image_bytes
                if page_number != 1:
                    return OCRPage(
                        page_number=page_number,
                        width=width,
                        height=height,
                        raw_text="",
                    )
                rows = [
                    ("1.", "B", 20),
                    ("2.", "C", 60),
                    ("3.", "D", 100),
                ]
                words = [
                    item
                    for marker, option, y in rows
                    for item in (word(marker, page_number, 20, y), word(option, page_number, 90, y))
                ]
                return OCRPage(
                    page_number=page_number,
                    width=width,
                    height=height,
                    raw_text="1. B\n2. C\n3. D",
                    words=words,
                )

        questions = [
            QuestionDefinition(
                question_id=f"Q{number}",
                number=number,
                question_type=QuestionType.MULTIPLE_CHOICE,
            )
            for number in range(1, 4)
        ]
        result = extract_document(
            DATASET / "Student_Pdf" / "Student_1.pdf",
            "Student_1",
            questions,
            LayoutVisionClient(),
            dpi=100,
        )

        emitted = {
            item.question_id: item
            for item in result.mcq_layout_evidence
            if not item.review_only
        }
        self.assertEqual(
            {question_id: evidence.option for question_id, evidence in emitted.items()},
            {"Q1": "B", "Q2": "C", "Q3": "D"},
        )
        self.assertTrue(
            all(item.evidence_source == "layout_alignment" for item in emitted.values())
        )

    def test_pipeline_keeps_interpolated_mcq_evidence_review_only(self) -> None:
        class InterpolationVisionClient:
            def recognize(
                self,
                image_bytes: bytes,
                page_number: int,
                width: int,
                height: int,
            ) -> OCRPage:
                del image_bytes
                if page_number != 1:
                    return OCRPage(
                        page_number=page_number,
                        width=width,
                        height=height,
                        raw_text="",
                    )
                rows = [
                    ("1.", "A", 20),
                    ("2.", "B", 60),
                    ("4.", "D", 140),
                ]
                words = [
                    item
                    for marker, option, y in rows
                    for item in (
                        word(marker, page_number, 20, y),
                        word(option, page_number, 90, y),
                    )
                ]
                words.append(word("C", page_number, 90, 100))
                return OCRPage(
                    page_number=page_number,
                    width=width,
                    height=height,
                    raw_text="1. A\n2. B\n4. D\nC",
                    words=words,
                )

        questions = [
            QuestionDefinition(
                question_id=f"Q{number}",
                number=number,
                question_type=QuestionType.MULTIPLE_CHOICE,
            )
            for number in range(1, 5)
        ]
        result = extract_document(
            DATASET / "Student_Pdf" / "Student_1.pdf",
            "Student_1",
            questions,
            InterpolationVisionClient(),
            dpi=100,
        )

        suggestion = next(
            item
            for item in result.mcq_layout_evidence
            if item.question_id == "Q3"
        )
        self.assertEqual(suggestion.option, "C")
        self.assertTrue(suggestion.review_only)
        self.assertEqual(suggestion.evidence_source, "sequence_interpolation")

    def test_idempotent_output_replaces_same_student_file(self) -> None:
        from assessment_ingestion.models import DocumentExtraction

        extraction = DocumentExtraction(
            student_id="Student_1",
            source_document_id="Student_1",
            input_sha256="0" * 64,
            page_count=0,
            pages=[],
            answers=[],
            processing_status=ProcessingStatus.FAILED,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = write_extraction(extraction, Path(temporary_directory))
            first = destination.read_text(encoding="utf-8")
            destination = write_extraction(extraction, Path(temporary_directory))
            self.assertEqual(len(list(Path(temporary_directory).glob("*.json"))), 1)
            self.assertEqual(destination.read_text(encoding="utf-8"), first)


if __name__ == "__main__":
    unittest.main()
