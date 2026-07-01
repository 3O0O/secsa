"""Compatibility alias for `secsa.legacy.evolution_engine`."""

from secsa.legacy import evolution_engine as _module
import sys as _sys

_sys.modules[__name__] = _module

