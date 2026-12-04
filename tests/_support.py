"""What Eas3l's own tests share. No host, no add-on: only the standard library."""

from __future__ import annotations

import os


def easelpy_env() -> dict[str, str]:
    """This process's environment with ``eas3l`` on PYTHONPATH, for a child Python."""

    from . import EASELPY

    paths = [EASELPY, *filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))]
    return {**os.environ, "PYTHONPATH": os.pathsep.join(dict.fromkeys(paths))}
