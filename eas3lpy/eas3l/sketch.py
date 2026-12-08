"""Editable 2D sketches.

    from eas3l.sketch import DrawingSession, apply_drawing, compile_profile, create_sketch

    sketch = create_sketch("front")
    drawing = DrawingSession("CIRCLE", sketch.document)
    drawing.confirm((0, 0))
    sketch = apply_drawing(sketch, drawing.confirm((5, 0)), "disc")
    print(compile_profile(sketch).evaluate((0, 0)))  # -5.0

A sketch is a document of points, lines, arcs and circles on a plane, the
constraints between them and the operations that join drawn regions into one
profile. A model is an immutable value: every command returns a new one.

The classes and functions are the compiled kernel's own, the ones in
``eas3l_native.sketch``. This module is their name beside the rest of the
modeling API. Importing it loads no native code; the kernel loads when a name
is first read.
"""

from importlib import import_module


def _backend():
    from .native import NativeBuildMismatch

    module = import_module("eas3l_native")
    if (
        getattr(module, "HAS_NATIVE_SKETCH", False) is not True
        or getattr(module, "SKETCH_API_VERSION", None) != 1
    ):
        raise NativeBuildMismatch(
            "This Eas3l SDK requires the native Rust sketch API. "
            "Install/rebuild the matching eas3l wheel and restart the host."
        )
    return module.sketch


def __getattr__(name):
    # `__all__` is read by `from eas3l.sketch import *`. No other underscore
    # name is forwarded: tools probe modules for names such as `__path__` and
    # `__wrapped__`, and such a probe must not load the kernel.
    if name.startswith("_") and name != "__all__":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        return getattr(_backend(), name)
    except AttributeError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None


def __dir__():
    return sorted(_backend().__all__)
