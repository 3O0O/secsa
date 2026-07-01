"""Project-local environment file loading for SECSA.

The loader intentionally uses only the Python standard library so experiment
entrypoints can read a local ``.env`` file without introducing another runtime
dependency. Real environment variables take precedence over file values.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
ENV_FILE_VAR = "SECSA_ENV_FILE"
_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LOADED_FILES: set[Path] = set()


def _strip_inline_comment(value: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for index, char in enumerate(value):
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_double:
            escaped = True
            continue
        if char == "'" and not in_double:
            in_single = not in_single
            continue
        if char == '"' and not in_single:
            in_double = not in_double
            continue
        if char == "#" and not in_single and not in_double:
            if index == 0 or value[index - 1].isspace():
                return value[:index].rstrip()
    return value.strip()


def _unquote(value: str) -> str:
    value = _strip_inline_comment(value)
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
        if value and value[0] != "'":
            value = value.replace(r"\n", "\n").replace(r"\"", '"').replace(r"\\", "\\")
    return value


def parse_env_lines(lines: Iterable[str]) -> dict[str, str]:
    """Parse a small dotenv-compatible subset into key/value strings."""

    values: dict[str, str] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not _KEY_PATTERN.match(key):
            continue
        values[key] = _unquote(raw_value.strip())
    return values


def default_env_path() -> Path:
    configured = os.environ.get(ENV_FILE_VAR, "").strip()
    return Path(configured).expanduser() if configured else DEFAULT_ENV_FILE


def load_project_env(
    path: str | Path | None = None,
    *,
    override: bool = False,
    force: bool = False,
) -> dict[str, str]:
    """Load project environment variables from ``.env`` if it exists.

    Values already present in ``os.environ`` are not overwritten unless
    ``override`` is true. The return value contains keys loaded in this call.
    """

    env_path = Path(path).expanduser() if path is not None else default_env_path()
    env_path = env_path.resolve()
    if not env_path.exists():
        return {}
    if env_path in _LOADED_FILES and not force:
        return {}

    parsed = parse_env_lines(env_path.read_text(encoding="utf-8").splitlines())
    loaded: dict[str, str] = {}
    for key, value in parsed.items():
        if override or key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    _LOADED_FILES.add(env_path)
    return loaded
