"""Safe, structured errors used by the ingestion pipeline."""


class IngestionError(Exception):
    """Base class for errors safe to report without including input contents."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class ConfigurationError(IngestionError):
    """Raised when required local configuration is absent or invalid."""


class DatasetMappingError(IngestionError):
    """Raised when student documents cannot be mapped unambiguously."""


class DocumentIngestionError(IngestionError):
    """Raised when an input document cannot be read or rendered."""


class VisionAPIError(IngestionError):
    """Raised for sanitized Google Vision transport or response errors."""
