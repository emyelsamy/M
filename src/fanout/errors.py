"""Exceptions that should surface to the user as a clean message, not a traceback."""


class FanoutError(Exception):
    """Base class for errors fanout raises deliberately."""


class ConfigError(FanoutError):
    """An invalid combination of run options, caught before any request is sent."""


class InputError(FanoutError):
    """Malformed or unusable input data."""
