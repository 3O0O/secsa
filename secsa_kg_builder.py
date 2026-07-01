"""Compatibility wrapper that forwards to the refactored core builder CLI."""

from secsa.core.builder import main


if __name__ == "__main__":
    raise SystemExit(main())
