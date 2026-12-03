#!/usr/bin/env python3
"""Fail if any tracked file names the private issue tracker.

Work on this repository is tracked partly in a private repository. Its issue numbers
used to be cited in comments, docstrings, test messages and notebook cells, where a
reader of the public repository meets a reference they cannot open. 263 lines carried
one before they were rewritten to describe the defect instead.

A bare `#N` is not checked: on GitHub it resolves to this repository's own issues and
pull requests, which is what most of them are.

Static check over the tracked tree with `git grep` - no imports beyond the standard
library, no network, no data. `--selftest` proves the pattern still catches the shapes
that leaked.
"""

from __future__ import annotations

import re
import subprocess
import sys

# Assembled at runtime so this file does not match itself.
PRIVATE_REPO = "agent" + "-workspace"
PATTERN = re.escape(PRIVATE_REPO)


def find_references() -> list[str]:
    """Return `path:line: text` for every tracked line that names the private tracker."""
    result = subprocess.run(
        ["git", "grep", "-n", "-I", "-E", PATTERN],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"git grep failed: {result.stderr.strip()}")
    return [line for line in result.stdout.splitlines() if line]


def selftest() -> int:
    leaked = [
        f"# Fixed under ml4t/{PRIVATE_REPO}#1077.",
        f"    the {PRIVATE_REPO} #218 horizon",
        f'"fixture feeds). `ml4t/{PRIVATE_REPO}#1019`."',
        f"https://github.com/ml4t/{PRIVATE_REPO}/issues/920",
    ]
    clean = [
        "# Fixed in public PR #1209.",
        "# agent workspace settings live elsewhere",
    ]
    missed = [s for s in leaked if not re.search(PATTERN, s)]
    flagged = [s for s in clean if re.search(PATTERN, s)]
    for s in missed:
        print(f"selftest: a leaked shape is not caught: {s!r}")
    for s in flagged:
        print(f"selftest: a clean line is flagged: {s!r}")
    if missed or flagged:
        return 1
    print(f"selftest: {len(leaked)} leaked shapes caught, {len(clean)} clean lines pass")
    return 0


def main() -> int:
    if "--selftest" in sys.argv[1:]:
        return selftest()
    hits = find_references()
    if not hits:
        print("private tracker references: none")
        return 0
    print(
        f"{len(hits)} tracked line(s) name the private tracker. A public reader cannot open "
        "it: describe the defect instead of citing its number.\n"
    )
    for hit in hits:
        print(f"  {hit[:200]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
