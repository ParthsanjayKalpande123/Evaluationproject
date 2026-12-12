"""Read-only rendering of supported scanned documents into page images."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import pymupdf as fitz
from PIL import Image, UnidentifiedImageError

from .errors import DocumentIngestionError

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".webp",
}
MAX_INLINE_IMAGE_BYTES = 6 * 1024 * 1024


@dataclass(frozen=True)
class RenderedPage:
    page_number: int
    width: int
    height: int
    image_bytes: bytes
    render_dpi: int | None


def render_document_pages(path: Path, dpi: int = 200) -> list[RenderedPage]:
    """Render a PDF or supported raster image without changing its source."""
    if dpi < 72 or dpi > 400:
        raise DocumentIngestionError("invalid_dpi", "DPI must be between 72 and 400.")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DocumentIngestionError(
            "unsupported_format",
            "Input must be a PDF or a supported raster image.",
        )
    if not path.is_file():
        raise DocumentIngestionError("input_not_found", "Input document was not found.")

    if suffix == ".pdf":
        return _render_pdf(path, dpi)
    return _render_image(path)


def _render_pdf(path: Path, dpi: int) -> list[RenderedPage]:
    try:
        document = fitz.open(path)
    except (fitz.FileDataError, OSError, ValueError):
        raise DocumentIngestionError(
            "invalid_pdf",
            "PDF could not be opened.",
        ) from None

    pages: list[RenderedPage] = []
    try:
        for index in range(document.page_count):
            page = document.load_page(index)
            current_dpi = dpi
            while True:
                pixmap = page.get_pixmap(dpi=current_dpi, alpha=False)
                image_bytes = pixmap.tobytes("png")
                if len(image_bytes) <= MAX_INLINE_IMAGE_BYTES:
                    pages.append(
                        RenderedPage(
                            page_number=index + 1,
                            width=pixmap.width,
                            height=pixmap.height,
                            image_bytes=image_bytes,
                            render_dpi=current_dpi,
                        )
                    )
                    break
                next_dpi = _lower_dpi(current_dpi)
                if next_dpi is None:
                    raise DocumentIngestionError(
                        "image_too_large",
                        "Rendered PDF page exceeds the safe OCR request size.",
                    )
                current_dpi = next_dpi
    except DocumentIngestionError:
        raise
    except (RuntimeError, OSError, ValueError):
        raise DocumentIngestionError(
            "pdf_render_failed",
            "A PDF page could not be rendered.",
        ) from None
    finally:
        document.close()
    if not pages:
        raise DocumentIngestionError("empty_document", "PDF contains no pages.")
    return pages


def _render_image(path: Path) -> list[RenderedPage]:
    pages: list[RenderedPage] = []
    try:
        with Image.open(path) as image:
            for index in range(getattr(image, "n_frames", 1)):
                image.seek(index)
                frame = image.convert("RGB")
                image_bytes = _encode_bounded_image(frame)
                pages.append(
                    RenderedPage(
                        page_number=index + 1,
                        width=frame.width,
                        height=frame.height,
                        image_bytes=image_bytes,
                        render_dpi=None,
                    )
                )
    except DocumentIngestionError:
        raise
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        raise DocumentIngestionError(
            "invalid_image",
            "Image could not be opened or rendered.",
        ) from None
    if not pages:
        raise DocumentIngestionError("empty_document", "Image contains no frames.")
    return pages


def _lower_dpi(current_dpi: int) -> int | None:
    if current_dpi > 100:
        return max(100, current_dpi - 25)
    if current_dpi > 72:
        return 72
    return None


def _encode_bounded_image(image: Image.Image) -> bytes:
    current = image
    while True:
        buffer = BytesIO()
        current.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()
        if len(image_bytes) <= MAX_INLINE_IMAGE_BYTES:
            return image_bytes
        width = max(1, int(current.width * 0.85))
        height = max(1, int(current.height * 0.85))
        if width == current.width and height == current.height:
            raise DocumentIngestionError(
                "image_too_large",
                "Raster image exceeds the safe OCR request size.",
            )
        current = current.resize((width, height), Image.Resampling.LANCZOS)
