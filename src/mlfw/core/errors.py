"""Domain exception hierarchy bound to standard Python exception bases."""


class FrameworkError(Exception):
    """Base exception for expected framework errors formatted cleanly by the CLI."""


class ConfigError(FrameworkError, ValueError):
    """Raised when configuration loading, interpolation, or component validation fails."""


class DataError(FrameworkError, ValueError):
    """Raised on missing or corrupted data files, invalid rows, or unseen target labels."""


class RegistryError(FrameworkError, LookupError):
    """Raised on component registration or lookup failures."""


class ModelError(FrameworkError, RuntimeError):
    """Raised on model assembly or forward tensor contract violations."""
