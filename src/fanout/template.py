"""Prompt templating.

Deliberately smaller than `str.format`: only `{name}` and `{a.b}` placeholders are
substituted, so a template containing literal JSON (`{"role": "user"}`) passes
through untouched and needs no brace escaping.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .errors import InputError

_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\}")


def placeholders(template: str) -> list[str]:
    """Placeholder names in order of first appearance."""
    seen: list[str] = []
    for match in _PLACEHOLDER.finditer(template):
        name = match.group(1)
        if name not in seen:
            seen.append(name)
    return seen


def _lookup(data: Any, path: str) -> Any:
    current = data
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            raise KeyError(path)
    return current


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        # sort_keys keeps the rendered prompt byte-stable across runs, which
        # matters when the rendered text sits inside a cached prefix.
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def render(template: str, data: Any) -> str:
    """Substitute placeholders from `data`; raise on any missing field."""
    missing: list[str] = []

    def replace(match: re.Match[str]) -> str:
        path = match.group(1)
        try:
            return _stringify(_lookup(data, path))
        except KeyError:
            missing.append(path)
            return match.group(0)

    result = _PLACEHOLDER.sub(replace, template)
    if missing:
        raise InputError(
            "record is missing template field(s): " + ", ".join(sorted(set(missing)))
        )
    return result
