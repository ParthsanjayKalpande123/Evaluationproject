"""Run TrOCR directly on text-line crops detected from a scanned PDF."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from PIL import Image


MODEL_ID = "microsoft/trocr-base-handwritten"


def _line_crops(page_image: Image.Image) -> list[Image.Image]:
    grayscale = np.asarray(page_image.convert("L"))
    ink = grayscale < 180
    row_threshold = max(5, int(page_image.width * 0.01))
    active_rows = np.flatnonzero(ink.sum(axis=1) >= row_threshold)
    if active_rows.size == 0:
        return []

    gap_limit = max(2, round(page_image.height * 0.0015))
    groups: list[tuple[int, int]] = []
    start = previous = int(active_rows[0])
    for row_value in active_rows[1:]:
        row = int(row_value)
        if row - previous > gap_limit + 1:
            groups.append((start, previous + 1))
            start = row
        previous = row
    groups.append((start, previous + 1))

    crops: list[Image.Image] = []
    for top, bottom in groups:
        if bottom - top < 12:
            continue
        line_ink = ink[top:bottom]
        columns = np.flatnonzero(line_ink.sum(axis=0) > 0)
        if columns.size == 0:
            continue
        padding_x = max(8, round((bottom - top) * 0.25))
        padding_y = max(4, round((bottom - top) * 0.12))
        left = max(0, int(columns[0]) - padding_x)
        right = min(page_image.width, int(columns[-1]) + 1 + padding_x)
        crops.append(
            page_image.crop(
                (
                    left,
                    max(0, top - padding_y),
                    right,
                    min(page_image.height, bottom + padding_y),
                )
            ).convert("RGB")
        )
    return crops


def _recognize_pdf(
    source_pdf: Path,
    output_path: Path,
    dpi: int,
    device: str,
) -> None:
    try:
        import torch
        from transformers import pipeline
    except ImportError as error:
        raise RuntimeError(
            "Install the isolated model dependencies with "
            "`python -m pip install torch transformers PyMuPDF Pillow numpy`."
        ) from error

    if device == "auto":
        selected_device = 0 if torch.cuda.is_available() else -1
    elif device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but no CUDA-enabled PyTorch device is available.")
        selected_device = 0
    else:
        selected_device = -1

    recognizer = pipeline(
        "image-to-text",
        model=MODEL_ID,
        device=selected_device,
    )
    results: list[dict[str, Any]] = []
    with pymupdf.open(source_pdf) as document:
        for page_index, page in enumerate(document):
            pixmap = page.get_pixmap(dpi=dpi, alpha=False)
            page_image = Image.frombytes(
                "RGB",
                (pixmap.width, pixmap.height),
                pixmap.samples,
            )
            lines = []
            for line_index, crop in enumerate(_line_crops(page_image), start=1):
                prediction = recognizer(crop, max_new_tokens=128)
                lines.append(
                    {
                        "line_number": line_index,
                        "text": prediction[0]["generated_text"].strip(),
                    }
                )
            results.append(
                {
                    "page_number": page_index + 1,
                    "width": pixmap.width,
                    "height": pixmap.height,
                    "lines": lines,
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "model": MODEL_ID,
                "source_document": source_pdf.name,
                "render_dpi": dpi,
                "device": "cuda" if selected_device >= 0 else "cpu",
                "note": (
                    "This is standalone TrOCR output from image-based line crops. "
                    "No prior OCR results were read or compared. Line segmentation "
                    "is heuristic; inspect the crops and predictions."
                ),
                "pages": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run standalone TrOCR on detected text lines in a scanned PDF."
    )
    parser.add_argument("--input-pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not args.input_pdf.is_file():
        parser.error(f"Input PDF not found: {args.input_pdf}")
    if not 72 <= args.dpi <= 400:
        parser.error("--dpi must be between 72 and 400.")
    if args.output.resolve() == args.input_pdf.resolve():
        parser.error("Output path must not overwrite the source PDF.")

    try:
        _recognize_pdf(
            args.input_pdf,
            args.output,
            args.dpi,
            args.device,
        )
    except (OSError, RuntimeError, ValueError, pymupdf.FileDataError) as error:
        print(f"TrOCR failed: {error}", file=sys.stderr)
        return 1
    print(f"Standalone TrOCR output written to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
