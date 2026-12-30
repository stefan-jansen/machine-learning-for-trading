#!/usr/bin/env python3
"""Assert the README library table sends a reader to each package's repository.

The defect this prevents: every library name linking to the documentation site while
six `github.com/ml4t/` links sit in a Source column, which a count of GitHub links in
the file passes. It parses the table and checks each row's *first* cell, and that the
repository named there matches that row's package.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"
ROW = re.compile(r"^\|\s*(?P<first>[^|]+?)\s*\|(?P<rest>.*)\|\s*$")
LINK = re.compile(r"\[`(?P<name>ml4t-[a-z]+)`\]\((?P<href>[^)]+)\)")
EXPECTED_HOST = "https://github.com/ml4t/"


def library_rows(text: str) -> list[tuple[str, str, str]]:
    """Return (package, href, rest-of-row) for every row whose first cell names a package."""
    rows = []
    for line in text.splitlines():
        match = ROW.match(line)
        if not match:
            continue
        link = LINK.fullmatch(match["first"])
        if link:
            rows.append((link["name"], link["href"], match["rest"]))
    return rows


def main() -> int:
    text = README.read_text(encoding="utf-8")
    rows = library_rows(text)
    errors = []

    if len(rows) != 6:
        errors.append(
            f"expected 6 library rows whose first cell links the package name, found {len(rows)}"
        )

    for package, href, rest in rows:
        repo = package.removeprefix("ml4t-")
        want = f"{EXPECTED_HOST}{repo}"
        if href.rstrip("/") != want:
            errors.append(f"{package}: first cell links {href!r}, expected {want!r}")
        if "pip install" in rest:
            errors.append(f"{package}: the row still carries a per-package install command")
        if "github.com/ml4t" in rest:
            errors.append(f"{package}: the row still carries a Source column link")

    names = [package for package, _, _ in rows]
    if len(set(names)) != len(names):
        errors.append(f"a package is listed twice: {names}")

    for error in errors:
        print(f"check_library_table: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
