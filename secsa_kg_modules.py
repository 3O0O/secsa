"""Compatibility alias for `secsa.legacy.kg_modules`."""

from secsa.legacy import kg_modules as _module
import sys as _sys

_sys.modules[__name__] = _module

