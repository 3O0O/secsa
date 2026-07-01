"""Compatibility alias for `secsa.legacy.oracle_evaluator`."""

from secsa.legacy import oracle_evaluator as _module
import sys as _sys

_sys.modules[__name__] = _module
