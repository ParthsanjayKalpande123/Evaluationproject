"""Idempotent result persistence."""

import json
import os
import tempfile
from pathlib import Path

from .errors import DocumentIngestionError
from .models import DocumentExtraction


def write_extraction(result: DocumentExtraction, output_directory: Path) -> Path:
    destination = output_directory / f"{result.student_id}.json"
    temporary_path: Path | None = None
    try:
        output_directory.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{result.student_id}.",
            suffix=".tmp",
            dir=output_directory,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(
                json.dumps(
                    result.model_dump(mode="json"),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            output.write("\n")
        os.replace(temporary_path, destination)
    except OSError:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                raise DocumentIngestionError(
                    "output_cleanup_failed",
                    "Temporary extraction output could not be removed.",
                ) from None
        raise DocumentIngestionError(
            "output_write_failed",
            "Extraction result could not be written.",
        ) from None
    return destination
