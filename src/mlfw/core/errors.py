"""Domain exception hierarchy for the framework."""


class FrameworkError(Exception):
    """Base exception for all framework errors."""


class ConfigError(FrameworkError):
    """Raised when configuration loading, interpolation, or validation fails."""


class DataError(FrameworkError):
    """Raised on missing data files, corrupted rows, or unseen target labels."""


class RegistryError(FrameworkError):
    """Raised on component registration or lookup failures."""
