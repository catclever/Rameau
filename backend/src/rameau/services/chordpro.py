"""Lightweight ChordPro parsing helpers (zero heavy dependencies)."""

from __future__ import annotations

import re

_DIRECTIVE_RE = re.compile(r"^\s*\{([a-zA-Z_][a-zA-Z0-9_-]*)\s*:\s*(.*?)\s*\}\s*$", re.MULTILINE)

_KEY_ALIASES: dict[str, str] = {
    "t": "title",
    "title": "title",
    "st": "subtitle",
    "subtitle": "subtitle",
    "a": "artist",
    "artist": "artist",
    "k": "key",
    "key": "key",
    "tempo": "tempo",
    "capo": "capo",
}


def parse_chordpro_header(text: str) -> dict[str, str]:
    """Extract canonical metadata directives ({title:...}, {artist:...}, {key:...}) from ChordPro text.

    Common short aliases ({t:...}, {st:...}, {a:...}, {k:...}) are normalized to their
    full names. The first non-empty occurrence of a directive wins.
    """
    headers: dict[str, str] = {}
    for match in _DIRECTIVE_RE.finditer(text):
        raw_name, raw_value = match.group(1).lower(), match.group(2).strip()
        value = raw_value.strip()
        if not value:
            continue
        canonical = _KEY_ALIASES.get(raw_name, raw_name)
        headers.setdefault(canonical, value)
    return headers
