"""Compatibility wrapper for the refactored core reasoner."""

from secsa.core.reasoner import ReasoningTrace, SECSAReasoner, main

__all__ = [
    "SECSAReasoner",
    "ReasoningTrace",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
