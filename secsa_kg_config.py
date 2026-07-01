"""Compatibility alias for `secsa.legacy.kg_config`."""

from secsa.legacy import kg_config as _module
import sys as _sys

_sys.modules[__name__] = _module

