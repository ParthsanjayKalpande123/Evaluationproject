"""Opt-in image preprocessing and descriptive comparison metrics."""

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from .models import PreprocessingVariantMetrics

PREPROCESSING_VARIANTS = (
    "original",
    "autocontrast",
    "contrast_1_25",
    "median_3",
    "threshold_170",
)


def load_preprocessing_mode(config_path: Path | None = None) -> str:
    if config_path is None:
        return "original"
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        mode = payload["preprocessing"]["selected_variant"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError):
        raise ValueError("Preprocessing profile is missing or invalid.") from None
    if mode not in PREPROCESSING_VARIANTS:
        raise ValueError("Preprocessing profile selects an unsupported variant.")
    return mode


@dataclass(frozen=True)
class PreprocessingVariant:
    name: str
    image_bytes: bytes
    metrics: PreprocessingVariantMetrics


def create_preprocessing_variants(
    image_bytes: bytes,
    page_number: int,
) -> list[PreprocessingVariant]:
    """Create bounded variants for inspection; none is selected for OCR automatically."""
    with Image.open(BytesIO(image_bytes)) as image:
        source = image.convert("RGB")
    variants = [
        ("original", source),
        ("autocontrast", ImageOps.autocontrast(source.convert("L")).convert("RGB")),
        (
            "contrast_1_25",
            ImageEnhance.Contrast(source.convert("L")).enhance(1.25).convert("RGB"),
        ),
        ("median_3", source.filter(ImageFilter.MedianFilter(size=3))),
        ("threshold_170", _threshold(source, 170)),
    ]
    return [
        PreprocessingVariant(
            name=name,
            image_bytes=encoded,
            metrics=_metrics(name, page_number, variant, encoded),
        )
        for name, variant in variants
        for encoded in [_encode_png(variant)]
    ]


def apply_preprocessing(
    image_bytes: bytes,
    mode: str = "original",
) -> bytes:
    if mode not in PREPROCESSING_VARIANTS:
        raise ValueError(f"Unsupported preprocessing mode: {mode}")
    if mode == "original":
        return image_bytes
    match = next(
        variant
        for variant in create_preprocessing_variants(image_bytes, page_number=1)
        if variant.name == mode
    )
    return match.image_bytes


def image_quality_metrics(image_bytes: bytes) -> tuple[float, float, float]:
    with Image.open(BytesIO(image_bytes)) as image:
        grayscale = image.convert("L")
        stats = ImageStatAdapter.from_image(grayscale)
        ink_coverage = _ink_coverage(grayscale)
    return stats.mean, stats.standard_deviation, ink_coverage


def _metrics(
    name: str,
    page_number: int,
    image: Image.Image,
    encoded: bytes,
) -> PreprocessingVariantMetrics:
    mean_luminance, contrast_std, ink_coverage = image_quality_metrics(encoded)
    return PreprocessingVariantMetrics(
        variant_name=name,
        source_page_number=page_number,
        width=image.width,
        height=image.height,
        encoded_bytes=len(encoded),
        mean_luminance=mean_luminance,
        contrast_std=contrast_std,
        ink_coverage=ink_coverage,
        ocr_compared=False,
    )


def _encode_png(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _threshold(image: Image.Image, threshold: int) -> Image.Image:
    grayscale = image.convert("L")
    lookup = [255 if value >= threshold else 0 for value in range(256)]
    return grayscale.point(lookup).convert("RGB")


def _ink_coverage(image: Image.Image) -> float:
    thumbnail = image.copy()
    thumbnail.thumbnail((512, 512))
    histogram = thumbnail.histogram()
    pixel_count = thumbnail.width * thumbnail.height
    if pixel_count == 0:
        return 0.0
    dark_pixels = sum(histogram[:220])
    return dark_pixels / pixel_count


class ImageStatAdapter:
    @staticmethod
    def from_image(image: Image.Image) -> "ImageStatAdapter":
        from PIL import ImageStat

        stats = ImageStat.Stat(image)
        return ImageStatAdapter(stats.mean[0], stats.stddev[0])

    def __init__(self, mean: float, standard_deviation: float) -> None:
        self.mean = mean
        self.standard_deviation = standard_deviation
