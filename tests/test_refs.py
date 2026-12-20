"""``refs.bib`` parses and holds every reference cited in ``infimum/``.

A citation is any of:

- ``[key]`` in a docstring (``[golub2013] Alg. 4.2.2``, ``[nocedal2006] §3.1``);
- a reference bullet ``- ``key``: ...`` in a docstring;
- a ``reference="key"`` keyword argument (``MethodInfo``, ``Problem``).
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BIB = ROOT / "refs.bib"
PACKAGE = ROOT / "infimum"

# Citations are matched loosely, so a key in an old or wrong format is still
# found (and then fails the bib checks) instead of being skipped.
_KEY = r"[A-Za-z][A-Za-z_-]*\d{2}(?:\d{2})?[a-z]?"
_BRACKET_CITE = re.compile(rf"\[({_KEY})\]")
_BULLET_CITE = re.compile(rf"^\s*[-*]\s+``({_KEY})``\s*:", re.MULTILINE)
# D13: lowercase first-author surname + 4-digit year, letter suffix on collision.
_D13_KEY = re.compile(r"[a-z]+\d{4}[a-z]?")
_ENTRY_START = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,")


def parse_bib(text: str) -> list[tuple[str, str]]:
    """Return ``(entry_type, key)`` for each entry; raise on unbalanced braces."""
    entries = []
    pos = 0
    while True:
        at = text.find("@", pos)
        if at == -1:
            return entries
        match = _ENTRY_START.match(text, at)
        if match is None:
            line = text.count("\n", 0, at) + 1
            raise ValueError(f"line {line}: malformed entry header")
        depth = 0
        for i in range(text.index("{", at), len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            elif text[i] == "@" and depth == 1:
                line = text.count("\n", 0, at) + 1
                raise ValueError(f"line {line}: entry {match.group(2)!r} is not closed")
        else:
            line = text.count("\n", 0, at) + 1
            raise ValueError(f"line {line}: entry {match.group(2)!r} is not closed")
        entries.append((match.group(1).lower(), match.group(2)))
        pos = i + 1


def _docstrings(tree: ast.Module):
    nodes = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if isinstance(node, nodes):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                yield doc


def cited_keys() -> dict[str, set[str]]:
    """Map each cited key to the files citing it."""
    cites: dict[str, set[str]] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        keys = set()
        for doc in _docstrings(tree):
            keys.update(_BRACKET_CITE.findall(doc))
            keys.update(_BULLET_CITE.findall(doc))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.keyword)
                and node.arg == "reference"
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                keys.add(node.value.value)
        for key in keys:
            cites.setdefault(key, set()).add(str(path.relative_to(ROOT)))
    return cites


def test_parser_rejects_unclosed_entry():
    with pytest.raises(ValueError, match="not closed"):
        parse_bib("@book{a2000,\n  title = {T},\n@book{b2001,\n  title = {U},\n}\n")


def test_parser_reads_nested_braces():
    text = "@article{a2000,\n  title = {The {L}ipschitz case},\n}\n@book{b01, year={2001}}"
    assert parse_bib(text) == [("article", "a2000"), ("book", "b01")]


def test_bib_parses():
    assert parse_bib(BIB.read_text(encoding="utf-8"))


def test_bib_keys_are_unique():
    keys = [key for _, key in parse_bib(BIB.read_text(encoding="utf-8"))]
    duplicates = sorted(key for key, n in Counter(keys).items() if n > 1)
    assert not duplicates, f"duplicate keys in refs.bib: {duplicates}"


def test_bib_keys_follow_d13():
    keys = [key for _, key in parse_bib(BIB.read_text(encoding="utf-8"))]
    bad = sorted(key for key in keys if not _D13_KEY.fullmatch(key))
    assert not bad, f"keys not in lowercase surname + year form (D13): {bad}"


def test_bib_has_one_header():
    text = BIB.read_text(encoding="utf-8")
    assert text.count("% Every reference cited") == 1


def test_citations_are_found():
    # Guards the scanner itself: if it silently found nothing, the next test
    # would pass vacuously.
    assert {"nocedal2006", "golub2013", "more1981"} <= set(cited_keys())


def test_every_cited_key_is_in_bib():
    keys = {key for _, key in parse_bib(BIB.read_text(encoding="utf-8"))}
    missing = {key: sorted(files) for key, files in cited_keys().items() if key not in keys}
    assert not missing, f"cited but not in refs.bib: {missing}"
