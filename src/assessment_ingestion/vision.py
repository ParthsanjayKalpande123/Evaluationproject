"""Google Vision REST client with sanitized errors and response parsing."""

import base64
import json
import logging
import os
import time
from collections.abc import Mapping
from statistics import mean
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from pydantic import ValidationError

from .errors import ConfigurationError, VisionAPIError
from .models import BoundingBox, OCRPage, OCRWord, ReviewFlag

LOGGER = logging.getLogger(__name__)
VISION_ENDPOINT = "https://vision.googleapis.com/v1/images:annotate"
RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES = 3


class VisionOCRClient:
    """Calls document text detection using a key read only from the environment."""

    def __init__(self, api_key: str, timeout_seconds: float = 60.0) -> None:
        if not api_key.strip():
            raise ConfigurationError("missing_api_key", "GOOGLE_API_KEY is not set.")
        self._api_key = api_key.strip()
        self._timeout_seconds = timeout_seconds

    @classmethod
    def from_environment(cls, timeout_seconds: float = 60.0) -> "VisionOCRClient":
        api_key = os.environ.get("GOOGLE_API_KEY", "")
        if not api_key.strip():
            raise ConfigurationError(
                "missing_api_key",
                "Set GOOGLE_API_KEY in the process environment.",
            )
        return cls(api_key, timeout_seconds)

    def recognize(
        self,
        image_bytes: bytes,
        page_number: int,
        width: int,
        height: int,
    ) -> OCRPage:
        encoded_image = base64.b64encode(image_bytes)
        if len(encoded_image) > 10 * 1024 * 1024:
            raise VisionAPIError(
                "image_too_large",
                "Rendered page exceeds the Vision API inline image request limit; lower DPI.",
            )
        payload = {
            "requests": [
                {
                    "image": {"content": encoded_image.decode("ascii")},
                    "features": [{"type": "DOCUMENT_TEXT_DETECTION"}],
                }
            ]
        }
        encoded_payload = json.dumps(payload).encode("utf-8")
        response_body = b""
        for attempt in range(MAX_RETRIES + 1):
            request = Request(
                f"{VISION_ENDPOINT}?key={quote(self._api_key, safe='')}",
                data=encoded_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urlopen(request, timeout=self._timeout_seconds) as response:
                    response_body = response.read()
                break
            except HTTPError as error:
                if error.code in RETRYABLE_HTTP_STATUS and attempt < MAX_RETRIES:
                    LOGGER.warning(
                        "Retryable Google Vision status %s; retry=%s.",
                        error.code,
                        attempt + 1,
                    )
                    time.sleep(min(2**attempt, 8))
                    continue
                LOGGER.warning("Google Vision returned HTTP status %s.", error.code)
                raise VisionAPIError(
                    f"vision_http_{error.code}",
                    f"Google Vision returned HTTP status {error.code}; response body withheld.",
                ) from None
            except (URLError, TimeoutError, OSError):
                if attempt < MAX_RETRIES:
                    LOGGER.warning("Transient Google Vision transport error; retry=%s.", attempt + 1)
                    time.sleep(min(2**attempt, 8))
                    continue
                LOGGER.warning("Google Vision request failed due to a transport error.")
                raise VisionAPIError(
                    "vision_transport_error",
                    "Google Vision request failed due to a transport error.",
                ) from None

        try:
            decoded = json.loads(response_body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise VisionAPIError(
                "vision_invalid_json",
                "Google Vision returned an unreadable response.",
            ) from None

        if not isinstance(decoded, dict):
            raise VisionAPIError(
                "vision_invalid_response",
                "Google Vision returned an unreadable response.",
            )
        responses = decoded.get("responses")
        if not isinstance(responses, list) or not responses or not isinstance(responses[0], dict):
            raise VisionAPIError(
                "vision_invalid_response",
                "Google Vision response did not contain an annotation result.",
            )
        api_error = responses[0].get("error")
        if isinstance(api_error, dict):
            code = api_error.get("code")
            safe_code = f"vision_api_{code}" if isinstance(code, int) else "vision_api_error"
            raise VisionAPIError(
                safe_code,
                "Google Vision reported an annotation error; response body withheld.",
            )

        try:
            return self._page_from_response(
                responses[0],
                page_number=page_number,
                width=width,
                height=height,
            )
        except ValidationError:
            raise VisionAPIError(
                "vision_invalid_annotation",
                "Google Vision annotation did not match the expected response schema.",
            ) from None

    @staticmethod
    def _page_from_response(
        response: Mapping[str, object],
        page_number: int,
        width: int,
        height: int,
    ) -> OCRPage:
        annotation = response.get("fullTextAnnotation")
        if not isinstance(annotation, dict):
            return OCRPage(
                page_number=page_number,
                width=width,
                height=height,
                raw_text="",
                review_flags=[ReviewFlag.UNREADABLE_TEXT],
            )

        raw_text_value = annotation.get("text", "")
        raw_text = raw_text_value if isinstance(raw_text_value, str) else ""
        words: list[OCRWord] = []
        annotation_pages = annotation.get("pages", [])
        if isinstance(annotation_pages, list):
            for annotation_page in annotation_pages:
                if not isinstance(annotation_page, dict):
                    continue
                for block in annotation_page.get("blocks", []):
                    if not isinstance(block, dict):
                        continue
                    for paragraph in block.get("paragraphs", []):
                        if not isinstance(paragraph, dict):
                            continue
                        for word in paragraph.get("words", []):
                            if not isinstance(word, dict):
                                continue
                            text = VisionOCRClient._word_text(word)
                            if not text:
                                continue
                            box = VisionOCRClient._bounding_box(word.get("boundingBox"))
                            confidence_value = word.get("confidence")
                            confidence = (
                                float(confidence_value)
                                if isinstance(confidence_value, (float, int))
                                else None
                            )
                            words.append(
                                OCRWord(
                                    text=text,
                                    page_number=page_number,
                                    bounding_box=box,
                                    confidence=confidence,
                                )
                            )

        confidences = [word.confidence for word in words if word.confidence is not None]
        page_confidence = mean(confidences) if confidences else None
        flags: list[ReviewFlag] = []
        if not raw_text.strip() or not words:
            flags.append(ReviewFlag.UNREADABLE_TEXT)
        if page_confidence is not None and page_confidence < 0.65:
            flags.append(ReviewFlag.LOW_OCR_CONFIDENCE)
        return OCRPage(
            page_number=page_number,
            width=width,
            height=height,
            raw_text=raw_text,
            words=words,
            ocr_confidence=page_confidence,
            review_flags=flags,
        )

    @staticmethod
    def _word_text(word: dict[str, object]) -> str:
        symbols = word.get("symbols")
        if isinstance(symbols, list):
            pieces = [
                symbol.get("text", "")
                for symbol in symbols
                if isinstance(symbol, dict) and isinstance(symbol.get("text"), str)
            ]
            if pieces:
                return "".join(pieces)
        text = word.get("text", "")
        return text if isinstance(text, str) else ""

    @staticmethod
    def _bounding_box(value: object) -> BoundingBox | None:
        if not isinstance(value, dict):
            return None
        vertices = value.get("vertices")
        if not isinstance(vertices, list) or not vertices:
            return None
        try:
            points = [
                (int(vertex.get("x", 0)), int(vertex.get("y", 0)))
                for vertex in vertices
                if isinstance(vertex, dict)
            ]
        except (TypeError, ValueError):
            return None
        if not points:
            return None
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        left, top = min(xs), min(ys)
        return BoundingBox(
            x=max(0, left),
            y=max(0, top),
            width=max(0, max(xs) - left),
            height=max(0, max(ys) - top),
        )
