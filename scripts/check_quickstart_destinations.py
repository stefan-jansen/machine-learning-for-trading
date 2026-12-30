#!/usr/bin/env python3
"""Assert every reader command cut from the README still has a destination it links to.

The defect this prevents: a command a reader needs disappearing with the section that
carried it. `docs/installation.md` does not document `--skip-firm-characteristics` or
`scripts/download_artifacts.py`, so cutting the quick start down to a link to that one
file would lose both.

It diffs the README against a base revision, takes every shell command the base had and
the current file does not, and requires each to appear in a file the current README links
to by a relative path.

    uv run python scripts/check_quickstart_destinations.py [--base <rev>]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
FENCE = re.compile(r"```(?:bash|sh|console)\n(?P<body>.*?)```", re.DOTALL)
RELATIVE_LINK = re.compile(r"\]\((?P<href>(?!https?:|#|mailto:)[^)]+)\)")
# A command worth tracking names a repository script or a flag of one. A bare `cd`,
# `git clone` or `source` is scaffolding every install guide repeats.
TRACKED = re.compile(r"(?P<token>--[a-z][a-z0-9-]+|(?:data|scripts|docs)/[A-Za-z0-9_./-]+\.py)")
SCAFFOLDING = {"--free-only", "--version", "--help", "--rm", "--profile", "-LsSf"}


def commands(text: str) -> set[str]:
    tokens: set[str] = set()
    for fence in FENCE.finditer(text):
        for line in fence["body"].splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tokens |= {m["token"] for m in TRACKED.finditer(line)}
    return tokens - SCAFFOLDING


def linked_files(text: str) -> list[Path]:
    paths = []
    for match in RELATIVE_LINK.finditer(text):
        target = ROOT / match["href"].split("#", 1)[0]
        if target.is_file():
            paths.append(target)
        elif target.is_dir() and (target / "README.md").is_file():
            paths.append(target / "README.md")
    return sorted(set(paths))


def base_readme(rev: str) -> str:
    result = subprocess.run(
        ["git", "show", f"{rev}:README.md"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"check_quickstart_destinations: cannot read {rev}:README.md\n{result.stderr}"
        )
    return result.stdout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base", default="origin/main", help="revision the README is compared with"
    )
    args = parser.parse_args()

    current = README.read_text(encoding="utf-8")
    removed = commands(base_readme(args.base)) - commands(current)
    if not removed:
        print("check_quickstart_destinations: the README cut no tracked command")
        return 0

    destinations = linked_files(current)
    corpus = {path: path.read_text(encoding="utf-8") for path in destinations}

    errors = []
    for token in sorted(removed):
        holders = [
            path.relative_to(ROOT).as_posix() for path, text in corpus.items() if token in text
        ]
        if holders:
            print(f"check_quickstart_destinations: {token} -> {', '.join(holders)}")
        else:
            errors.append(
                f"{token} was cut from the README and appears in none of the "
                f"{len(destinations)} files it links to"
            )

    for error in errors:
        print(f"check_quickstart_destinations: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
