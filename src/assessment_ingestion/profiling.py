"""Document and page profiling from source geometry, pixels, and OCR layout."""

from pathlib import Path

import pymupdf

from .documents import render_document_pages
from .models import (
    OCRPage,
    PageOrientation,
    PageProfile,
    PreprocessingVariantMetrics,
)
from .preprocessing import create_preprocessing_variants, image_quality_metrics

DEFAULT_VARIANT_PAGES = 1


def profile_document(
    path: Path,
    ocr_pages: list[OCRPage],
    dpi: int = 72,
    compare_variants: bool = False,
) -> tuple[list[PageProfile], list[PreprocessingVariantMetrics]]:
    rendered_pages = render_document_pages(path, dpi=dpi)
    ocr_by_page = {page.page_number: page for page in ocr_pages}
    profiles: list[PageProfile] = []
    variants: list[PreprocessingVariantMetrics] = []

    for rendered in rendered_pages:
        ocr_page = ocr_by_page.get(rendered.page_number)
        width = ocr_page.width if ocr_page and ocr_page.width else rendered.width
        height = ocr_page.height if ocr_page and ocr_page.height else rendered.height
        word_count = len(ocr_page.words) if ocr_page else 0
        mean_luminance, contrast_std, ink_coverage = image_quality_metrics(
            rendered.image_bytes
        )
        columns = _estimate_column_count(ocr_page.words, width) if ocr_page else 1
        density = word_count / max((width * height) / 1_000_000, 0.001)
        estimated_blank = word_count == 0 and ink_coverage < 0.01
        rotation = _source_rotation(path, rendered.page_number)
        flags: list[str] = []
        if estimated_blank:
            flags.append("estimated_blank")
        if mean_luminance < 70:
            flags.append("dark_page")
        elif mean_luminance > 245:
            flags.append("very_light_page")
        if contrast_std < 20:
            flags.append("low_contrast")
        if columns > 1:
            flags.append("possible_multiple_columns")
        profiles.append(
            PageProfile(
                page_number=rendered.page_number,
                width=width,
                height=height,
                orientation=_orientation(width, height),
                rotation_degrees=rotation,
                word_count=word_count,
                text_density_per_megapixel=density,
                estimated_blank=estimated_blank,
                column_count=columns,
                mean_luminance=mean_luminance,
                contrast_std=contrast_std,
                ink_coverage=ink_coverage,
                skew_degrees=None,
                skew_assessment="not_implemented",
                image_quality_flags=flags,
            )
        )
        if compare_variants and rendered.page_number <= DEFAULT_VARIANT_PAGES:
            variants.extend(
                variant.metrics
                for variant in create_preprocessing_variants(
                    rendered.image_bytes,
                    page_number=rendered.page_number,
                )
            )
    return profiles, variants


def _source_rotation(path: Path, page_number: int) -> int:
    if path.suffix.casefold() != ".pdf":
        return 0
    try:
        with pymupdf.open(path) as document:
            return document.load_page(page_number - 1).rotation % 360
    except (pymupdf.FileDataError, OSError, RuntimeError, ValueError):
        return 0


def _orientation(width: int, height: int) -> PageOrientation:
    if width > height:
        return PageOrientation.LANDSCAPE
    if height > width:
        return PageOrientation.PORTRAIT
    return PageOrientation.SQUARE


def _estimate_column_count(words, page_width: int) -> int:
    if page_width <= 0 or len(words) < 12:
        return 1
    bins = [0] * 40
    for word in words:
        if word.bounding_box is None:
            continue
        center = word.bounding_box.x + word.bounding_box.width / 2
        index = min(39, max(0, int(center / page_width * 40)))
        bins[index] += 1
    candidates = [
        gap
        for gap in range(4, 36)
        if all(value == 0 for value in bins[gap - 2 : gap + 2])
        and sum(bins[:gap]) >= 4
        and sum(bins[gap:]) >= 4
    ]
    return 2 if candidates else 1
