"""Lazy native schema view, independent of application build-pin policy."""

# PEP 562 schema exports are intentionally absent until first attribute access.
# ruff: noqa: F822

from . import native

__all__ = (
    "PRIMITIVE_TYPES",
    "OPCODES",
    "BOOLEAN_OPS",
    "MODIFIER_TYPES",
    "LIMITS",
    "FORMATS",
)


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return native.SCHEMA[name]


def __dir__():
    return sorted(__all__)
