"""Eas3l's Python tests: the script API ``eas3l`` and the native module ``eas3l_native``.

They need an ``eas3l_native`` on the path: the kernel-only wheel, or a host's wheel that
holds the kernel (Chisel's). From this folder's parent::

    python -m unittest discover -s tests -t .

The package marker exists so a test module can ``from ._support import easelpy_env``.
"""

from __future__ import annotations

import os
import sys

# The script API is its own module, ``eas3l``, beside this folder, and tests import it as
# ``eas3l``. A test that starts another Python passes ``_support.easelpy_env()`` to it.
EASELPY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eas3lpy")
if EASELPY not in sys.path:
    sys.path.insert(0, EASELPY)
