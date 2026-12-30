"""The README's claims, each as a test that fails when the claim stops being true.

Three claims of the README are checkable from the repository alone:

- the nine case studies name the provider of the data they load (C2),
- ml4t-data reaches the number of providers the README states (C4),
- each of the four vocabulary terms is used where it is the accurate word (C10).

Each test runs the check that decides it and fails on the mutation of README.md
that makes the claim false, so a wrong README fails here rather than shipping.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
VOCABULARY = (
    "systematic trading",
    "algorithmic trading",
    "quantitative trading",
    "quantitative research",
)
# A sentence that names three or more of the terms is a synonym list: it satisfies a grep
# without saying anything, which is the way this claim fails in practice.
SYNONYM_LIST = 3


def run_check(name: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_case_studies_name_their_provider():
    """C2: every case study's README row names the provider its loaders actually read."""
    result = run_check("check_case_study_providers.py")
    assert result.returncode == 0, result.stdout + result.stderr


def test_library_names_link_to_their_repository():
    """Each package row sends a reader to the code, not to the documentation site."""
    result = run_check("check_library_table.py")
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_cut_command_has_a_destination():
    """A reader command removed from the README is documented in a file it links to."""
    result = run_check("check_quickstart_destinations.py")
    assert result.returncode == 0, result.stdout + result.stderr


def test_provider_count_matches_the_installed_package():
    """C4: the provider count the README states is the one ml4t-data advertises."""
    providers = pytest.importorskip("ml4t.data.providers", reason="ml4t-data is not installed")
    advertised = sum(
        1 for spec in providers.PROVIDER_REGISTRY.values() if getattr(spec, "advertised", False)
    )
    stated = re.search(r"Market data from (\d+) providers", README.read_text(encoding="utf-8"))
    assert stated, "the package table no longer states a provider count"
    assert int(stated[1]) == advertised, (
        f"the README says {stated[1]} providers; ml4t-data advertises {advertised}"
    )


def sentences(text: str) -> list[str]:
    body = "\n".join(line for line in text.splitlines() if not line.startswith("|"))
    return [s.strip() for s in re.split(r"(?<=[.:!?])\s+", body) if s.strip()]


def test_vocabulary_terms_are_used_not_listed():
    """C10: each term appears, and none sits in a sentence that is a list of synonyms."""
    text = README.read_text(encoding="utf-8")
    lowered = text.lower()
    missing = [term for term in VOCABULARY if term not in lowered]
    assert not missing, f"the README uses none of: {missing}"

    listed = [
        sentence
        for sentence in sentences(text)
        if sum(term in sentence.lower() for term in VOCABULARY) >= SYNONYM_LIST
    ]
    assert not listed, f"a sentence lists the terms instead of using them: {listed}"
