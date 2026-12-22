"""Domain exception hierarchy bound to standard Python exception bases."""

from typing import ClassVar


class FrameworkError(Exception):
    """Base exception for expected framework errors formatted cleanly by the CLI."""

    label: ClassVar[str] = "Error"


class ConfigError(FrameworkError, ValueError):
    """Raised when configuration loading, interpolation, or component validation fails."""

    label: ClassVar[str] = "Config error"


class DataError(FrameworkError, ValueError):
    """Raised on missing or corrupted data files, invalid rows, or unseen target labels."""

    label: ClassVar[str] = "Data error"


class RegistryError(FrameworkError, LookupError):
    """Raised on component registration or lookup failures."""

    label: ClassVar[str] = "Registry error"


class ModelError(FrameworkError, RuntimeError):
    """Raised on model assembly or forward tensor contract violations."""

    label: ClassVar[str] = "Model error"


class ExportError(FrameworkError, RuntimeError):
    """Raised when model export or numerical parity verification fails."""

    label: ClassVar[str] = "Export error"
