"""Run TrOCR on answer-line crops from an existing OCR extraction."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from statistics import median
from typing import Any

import pymupdf
from PIL import Image


STUDENT_ID_PATTERN = re.compile(r"^Student_[1-9]\d*$")
MODEL_ID = "microsoft/trocr-base-handwritten"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _group_word_boxes(words: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    valid_words = [
        word
        for word in words
        if isinstance(word.get("text"), str)
        and isinstance(word.get("bounding_box"), dict)
        and all(
            isinstance(word["bounding_box"].get(key), (int, float))
            for key in ("x", "y", "width", "height")
        )
    ]
    valid_words.sort(
        key=lambda word: (
            word["bounding_box"]["y"] + word["bounding_box"]["height"] / 2,
            word["bounding_box"]["x"],
        )
    )
    if not valid_words:
        return []

    typical_height = median(word["bounding_box"]["height"] for word in valid_words)
    tolerance = max(8, typical_height * 0.65)
    lines: list[list[dict[str, Any]]] = []
    line_centers: list[float] = []
    for word in valid_words:
        box = word["bounding_box"]
        center = box["y"] + box["height"] / 2
        if not lines or abs(center - line_centers[-1]) > tolerance:
            lines.append([word])
            line_centers.append(center)
        else:
            lines[-1].append(word)
            line_centers[-1] = sum(
                item["bounding_box"]["y"] + item["bounding_box"]["height"] / 2
                for item in lines[-1]
            ) / len(lines[-1])
    for line in lines:
        line.sort(key=lambda word: word["bounding_box"]["x"])
    return lines


def _crop_line(
    page_image: Image.Image,
    words: list[dict[str, Any]],
) -> Image.Image:
    boxes = [word["bounding_box"] for word in words]
    left = min(box["x"] for box in boxes)
    top = min(box["y"] for box in boxes)
    right = max(box["x"] + box["width"] for box in boxes)
    bottom = max(box["y"] + box["height"] for box in boxes)
    padding_x = max(16, round((right - left) * 0.12))
    padding_y = max(16, round((bottom - top) * 0.35))
    return page_image.crop(
        (
            max(0, left - padding_x),
            max(0, top - padding_y),
            min(page_image.width, right + padding_x),
            min(page_image.height, bottom + padding_y),
        )
    ).convert("RGB")


def _load_pages(
    source_document: Path,
    page_records: list[dict[str, Any]],
) -> dict[int, Image.Image]:
    page_images: dict[int, Image.Image] = {}
    with pymupdf.open(source_document) as document:
        if len(document) != len(page_records):
            raise ValueError("Source PDF page count does not match the OCR JSON.")
        for page_record in page_records:
            page_number = page_record.get("page_number")
            dpi = page_record.get("render_dpi")
            width = page_record.get("width")
            height = page_record.get("height")
            dimensions = (page_number, dpi, width, height)
            if not all(isinstance(value, int) and value > 0 for value in dimensions):
                raise ValueError("OCR JSON contains invalid page dimensions or render DPI.")
            if page_number > len(document):
                raise ValueError("OCR JSON refers to a page missing from the source PDF.")
            pixmap = document[page_number - 1].get_pixmap(dpi=dpi, alpha=False)
            if (pixmap.width, pixmap.height) != (width, height):
                raise ValueError(
                    f"Rendered page {page_number} dimensions do not match the OCR JSON."
                )
            page_images[page_number] = Image.frombytes(
                "RGB",
                (pixmap.width, pixmap.height),
                pixmap.samples,
            )
    return page_images


def _run(
    student_id: str,
    ocr_json_path: Path,
    source_document: Path,
    output_path: Path,
    device: str,
) -> None:
    ocr_result = json.loads(ocr_json_path.read_text(encoding="utf-8"))
    if ocr_result.get("student_id") != student_id:
        raise ValueError("Student ID does not match the supplied OCR JSON.")
    if ocr_result.get("source_document_id") != source_document.stem:
        raise ValueError("Source document name does not match the OCR JSON.")
    source_hash = _sha256(source_document)
    if ocr_result.get("input_sha256") != source_hash:
        raise ValueError("Source PDF hash does not match the OCR JSON.")
    page_records = ocr_result.get("pages")
    answers = ocr_result.get("answers")
    if not isinstance(page_records, list) or not isinstance(answers, list):
        raise ValueError("OCR JSON is missing its pages or answers arrays.")

    page_images = _load_pages(source_document, page_records)

    try:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    except ImportError as error:
        raise RuntimeError(
            "Install the optional dependencies in the isolated TrOCR environment "
            "with `python -m pip install torch transformers`."
        ) from error

    if device == "auto":
        selected_device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA-enabled PyTorch device is available.")
    else:
        selected_device = device

    processor = TrOCRProcessor.from_pretrained(MODEL_ID)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID).to(selected_device)
    model.eval()

    answer_results: list[dict[str, Any]] = []
    for answer in answers:
        evidence = answer.get("word_evidence", [])
        by_page: dict[int, list[dict[str, Any]]] = {}
        for word in evidence if isinstance(evidence, list) else []:
            if isinstance(word, dict) and isinstance(word.get("page_number"), int):
                by_page.setdefault(word["page_number"], []).append(word)

        recognized_lines: list[dict[str, Any]] = []
        for page_number in sorted(by_page):
            page_image = page_images.get(page_number)
            if page_image is None:
                continue
            for line in _group_word_boxes(by_page[page_number]):
                crop = _crop_line(page_image, line)
                pixel_values = processor(images=crop, return_tensors="pt").pixel_values
                with torch.inference_mode():
                    generated_ids = model.generate(pixel_values.to(selected_device))
                text = processor.batch_decode(
                    generated_ids,
                    skip_special_tokens=True,
                )[0].strip()
                boxes = [word["bounding_box"] for word in line]
                recognized_lines.append(
                    {
                        "page_number": page_number,
                        "vision_text": " ".join(word["text"] for word in line),
                        "trocr_text": text,
                        "bounding_box": {
                            "x": min(box["x"] for box in boxes),
                            "y": min(box["y"] for box in boxes),
                            "width": max(box["x"] + box["width"] for box in boxes)
                            - min(box["x"] for box in boxes),
                            "height": max(box["y"] + box["height"] for box in boxes)
                            - min(box["y"] for box in boxes),
                        },
                    }
                )

        answer_results.append(
            {
                "question_id": answer.get("question_id"),
                "original_extracted_text": answer.get("extracted_text"),
                "original_normalized_text": answer.get("normalized_text"),
                "original_ocr_confidence": answer.get("ocr_confidence"),
                "trocr_text": "\n".join(
                    line["trocr_text"] for line in recognized_lines if line["trocr_text"]
                ),
                "lines": recognized_lines,
                "status": "complete" if recognized_lines else "no_usable_word_boxes",
            }
        )

    output = {
        "schema_version": "1.0",
        "student_id": student_id,
        "source_document_id": source_document.stem,
        "input_sha256": source_hash,
        "original_provider": ocr_result.get("provider"),
        "comparison_provider": "huggingface_trocr",
        "model": MODEL_ID,
        "device": selected_device,
        "note": (
            "TrOCR is run on answer-line crops formed from existing OCR word boxes. "
            "Text missed by the original OCR may therefore be absent from these crops."
        ),
        "answers": answer_results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Compare TrOCR line recognition with one existing OCR result."
    )
    parser.add_argument(
        "--student-id",
        required=True,
        help="Pseudonymous ID, e.g. Student_10.",
    )
    parser.add_argument(
        "--ocr-json",
        type=Path,
        required=True,
        help="Existing OCR result JSON.",
    )
    parser.add_argument(
        "--source-document",
        type=Path,
        required=True,
        help="Matching source PDF.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Separate comparison JSON output.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not STUDENT_ID_PATTERN.fullmatch(args.student_id):
        parser.error("--student-id must be a pseudonymous Student_N ID.")

    paths = {
        "ocr JSON": (
            args.ocr_json
            if args.ocr_json.is_absolute()
            else project_root / args.ocr_json
        ),
        "source PDF": (
            args.source_document
            if args.source_document.is_absolute()
            else project_root / args.source_document
        ),
        "output": (
            args.output
            if args.output.is_absolute()
            else project_root / args.output
        ),
    }
    for label in ("ocr JSON", "source PDF"):
        if not paths[label].is_file():
            parser.error(f"{label} not found: {paths[label]}")
    output_path = paths["output"].resolve()
    if output_path in {paths["ocr JSON"].resolve(), paths["source PDF"].resolve()}:
        parser.error("Output path must not overwrite the OCR JSON or source PDF.")

    try:
        _run(
            args.student_id,
            paths["ocr JSON"],
            paths["source PDF"],
            paths["output"],
            args.device,
        )
    except (OSError, json.JSONDecodeError, ValueError, RuntimeError) as error:
        print(f"TrOCR comparison failed: {error}", file=sys.stderr)
        return 1
    print(f"TrOCR comparison written to: {paths['output']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
