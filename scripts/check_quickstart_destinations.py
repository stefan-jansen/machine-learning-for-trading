#!/usr/bin/env python3
"""Assert every reader command cut from the README still has a destination it links to.

The defect this prevents: a command a reader needs disappearing with the section that
carried it. `docs/installation.md` does not document `--skip-firm-characteristics` or
`scripts/download_artifacts.py`, so cutting the quick start down to a link to that one
file would lose both.

It diffs the README against a base revision, takes every shell command the base had and
the current file does not, and requires each to appear in a file the current README links
to by a relative path. A command is tracked per execution mode, because a guide that shows
only `uv run python scripts/verify_installation.py` does not tell a Docker reader how to
verify a container install, and matching on the script path alone would call that covered.

    uv run python scripts/check_quickstart_destinations.py [--base <rev>]
"""

from __future__ import annotations

import argparse
import os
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


def mode_of(line: str) -> str:
    """How the reader runs the command, since a guide covers one mode and not the other."""
    return "docker" if "docker compose run" in line or "docker run" in line else "local"


def commands(text: str) -> set[tuple[str, str]]:
    """Every tracked (mode, token) the page tells a reader to run."""
    found: set[tuple[str, str]] = set()
    for fence in FENCE.finditer(text):
        for line in fence["body"].splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            mode = mode_of(line)
            found |= {
                (mode, m["token"]) for m in TRACKED.finditer(line) if m["token"] not in SCAFFOLDING
            }
    return found


def linked_files(text: str) -> list[Path]:
    paths = []
    for match in RELATIVE_LINK.finditer(text):
        target = ROOT / match["href"].split("#", 1)[0]
        if target.is_file():
            paths.append(target)
        elif target.is_dir() and (target / "README.md").is_file():
            paths.append(target / "README.md")
    return sorted(set(paths))


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def resolves(rev: str) -> bool:
    return git("rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}").returncode == 0


def resolve_base(explicit: str | None) -> str:
    """The revision to compare against, in a checkout that may hold only one commit.

    `actions/checkout` fetches the pull request's merge ref at depth 1, so neither
    `origin/main` nor `main` exists there and hardcoding either made this check fail in
    CI while passing on every developer machine. The merge ref's first parent is the
    base branch's tip, which answers it without a network call; the fetch is the last
    resort, because a check that cannot read its base must say so rather than pass.
    """
    if explicit:
        if not resolves(explicit):
            raise SystemExit(f"check_quickstart_destinations: {explicit} is not a revision")
        return explicit

    candidates = []
    base_ref = os.environ.get("GITHUB_BASE_REF")
    if base_ref:
        candidates += [f"origin/{base_ref}", base_ref]
        if len(git("rev-list", "--parents", "-n", "1", "HEAD").stdout.split()) == 3:
            candidates.append("HEAD^1")
    candidates += ["origin/HEAD", "origin/main", "main"]

    for rev in candidates:
        if resolves(rev):
            return rev

    target = base_ref or "main"
    fetch = git("fetch", "--depth", "1", "origin", target)
    if fetch.returncode == 0 and resolves("FETCH_HEAD"):
        print(f"check_quickstart_destinations: fetched {target} to compare against")
        return "FETCH_HEAD"

    raise SystemExit(
        "check_quickstart_destinations: no base revision to compare with; tried "
        + ", ".join(candidates)
        + f", and fetching {target} failed:\n{fetch.stderr}"
    )


def base_readme(rev: str) -> str:
    result = git("show", f"{rev}:README.md")
    if result.returncode != 0:
        raise SystemExit(
            f"check_quickstart_destinations: cannot read {rev}:README.md\n{result.stderr}"
        )
    return result.stdout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=None, help="revision the README is compared with")
    args = parser.parse_args()

    base = resolve_base(args.base)
    current = README.read_text(encoding="utf-8")
    removed = commands(base_readme(base)) - commands(current)
    if not removed:
        print("check_quickstart_destinations: the README cut no tracked command")
        return 0

    destinations = linked_files(current)
    corpus = {path: path.read_text(encoding="utf-8") for path in destinations}

    errors = []
    for mode, token in sorted(removed):
        holders = [
            path.relative_to(ROOT).as_posix()
            for path, text in corpus.items()
            if any(token in line and mode_of(line) == mode for line in text.splitlines())
        ]
        if holders:
            print(f"check_quickstart_destinations: {mode} {token} -> {', '.join(holders)}")
        else:
            errors.append(
                f"the {mode} form of {token} was cut from the README and appears in none of the "
                f"{len(destinations)} files it links to"
            )

    for error in errors:
        print(f"check_quickstart_destinations: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
