#!/usr/bin/env python3
"""Assert the README names, for each case study, the provider of the data it actually loads.

The defect this prevents: two case studies with their providers swapped. A membership
test over `data/README.md` passes that, because both provider names appear there. This
resolves the provider from each case study's own code instead:

    case_studies/<id>/01_feasibility_analysis.py   every `from data import load_*` it runs
      -> data/<area>/loader.py                     where that loader is defined
        -> the loader's docstring, else its row in data/README.md's loader table,
           else data/<area>/README.md's `**Source**:` line

and compares the answer with the provider the README states in that case study's row.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
CASE_STUDIES = ROOT / "case_studies"
DATA = ROOT / "data"

# The provider vocabulary, read from the Source column of data/README.md's catalog. A
# provider is recognised in prose by any of its spellings; the first is canonical.
PROVIDER_SPELLINGS: dict[str, tuple[str, ...]] = {
    "AlgoSeek": ("algoseek",),
    "Yahoo Finance": ("yahoo finance", "yahoo"),
    "NASDAQ Data Link": ("nasdaq data link", "nasdaq dl"),
    "Databento": ("databento", "datebento"),
    "OANDA": ("oanda",),
    "Binance": ("binance",),
    "Chen-Pelger-Zhu": ("chen-pelger-zhu", "chen, pelger, and zhu"),
}

LOADER_DEF = re.compile(r"^def (?P<name>load_[a-z0-9_]+)\(", re.MULTILINE)
SOURCE_LINE = re.compile(r"^-?\s*\*\*Source\*\*:\s*(?P<value>.+)$", re.MULTILINE)
LOADER_ROW = re.compile(r"^\|\s*`(?P<name>load_[a-z0-9_]+)\(\)`\s*\|(?P<rest>.*)$", re.MULTILINE)
ENTRY_NOTEBOOK = "01_feasibility_analysis.py"


def providers_in(text: str) -> set[str]:
    lowered = text.lower()
    return {
        canonical
        for canonical, spellings in PROVIDER_SPELLINGS.items()
        if any(spelling in lowered for spelling in spellings)
    }


def loader_names(case_study: Path) -> list[str]:
    entry = case_study / ENTRY_NOTEBOOK
    if not entry.is_file():
        raise FileNotFoundError(f"{case_study.name}: no {ENTRY_NOTEBOOK} to resolve loaders from")
    text = entry.read_text(encoding="utf-8")
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:  # a jupytext .py that does not parse is a defect of its own
        raise ValueError(f"{case_study.name}: {ENTRY_NOTEBOOK} does not parse: {exc}") from exc
    names = [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module is not None
        and node.module.split(".")[0] == "data"
        for alias in node.names
        if alias.name.startswith("load_")
    ]
    if not names:
        raise ValueError(f"{case_study.name}: {ENTRY_NOTEBOOK} imports no data loader")
    return sorted(set(names))


def loader_modules() -> dict[str, Path]:
    """Map every loader function name to the loader module that defines it."""
    found: dict[str, Path] = {}
    for module in sorted(DATA.glob("*/loader.py")):
        text = module.read_text(encoding="utf-8")
        for match in LOADER_DEF.finditer(text):
            found.setdefault(match["name"], module)
    return found


def catalog_providers() -> dict[str, set[str]]:
    """Per-loader provenance, from the Loader/Dataset/Source table in data/README.md."""
    text = (DATA / "README.md").read_text(encoding="utf-8")
    return {m["name"]: providers_in(m["rest"]) for m in LOADER_ROW.finditer(text)}


def loader_docstring(module: Path, name: str) -> str:
    """The body of the function, up to the next top-level def, which holds its docstring."""
    text = module.read_text(encoding="utf-8")
    start = text.find(f"\ndef {name}(")
    if start < 0:
        return ""
    rest = text[start + 1 :]
    end = rest.find("\ndef ")
    return rest if end < 0 else rest[:end]


def resolve(case_study: Path, modules: dict[str, Path], catalog: dict[str, set[str]]) -> set[str]:
    """Every provider the case study's own loaders attribute their data to."""
    resolved: set[str] = set()
    for name in loader_names(case_study):
        module = modules.get(name)
        if module is None:
            raise LookupError(f"{case_study.name}: no data/*/loader.py defines {name}")
        from_doc = providers_in(loader_docstring(module, name))
        if from_doc:
            resolved |= from_doc
            continue
        if catalog.get(name):
            resolved |= catalog[name]
            continue
        if name in catalog:
            raise ValueError(
                f"{case_study.name}: the loader table in data/README.md names no provider for "
                f"{name}; its Source cell says what step made the file, not who supplied the data"
            )
        card = module.parent / "README.md"
        if not card.is_file():
            raise FileNotFoundError(
                f"{case_study.name}: {name} names no provider and {card} is absent"
            )
        source = SOURCE_LINE.search(card.read_text(encoding="utf-8"))
        if source is None:
            raise ValueError(f"{case_study.name}: {card} has no `**Source**:` line for {name}")
        from_card = providers_in(source["value"])
        if not from_card:
            raise ValueError(
                f"{case_study.name}: {card} names a provider outside the known set: {source['value']!r}"
            )
        resolved |= from_card
    return resolved


def readme_rows() -> dict[str, str]:
    """Map case-study directory -> the text of its README row."""
    rows: dict[str, str] = {}
    for line in README.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        match = re.search(r"\(case_studies/(?P<id>[a-z0-9_]+)/\)", line)
        if match:
            rows[match["id"]] = line
    return rows


def main() -> int:
    modules = loader_modules()
    catalog = catalog_providers()
    rows = readme_rows()
    directories = sorted(d.name for d in CASE_STUDIES.iterdir() if (d / ENTRY_NOTEBOOK).is_file())
    errors = []

    missing = set(directories) - set(rows)
    if missing:
        errors.append(f"the README lists no row for: {sorted(missing)}")
    extra = set(rows) - set(directories)
    if extra:
        errors.append(f"the README lists a case study that does not exist: {sorted(extra)}")

    for case_study in directories:
        if case_study not in rows:
            continue
        try:
            resolved = resolve(CASE_STUDIES / case_study, modules, catalog)
        except (FileNotFoundError, LookupError, ValueError) as exc:
            errors.append(str(exc))
            continue
        stated = providers_in(rows[case_study])
        if not stated:
            errors.append(
                f"{case_study}: the README row names no provider; its data comes from "
                f"{sorted(resolved)}"
            )
        elif stated != resolved:
            # Equality, not containment: a case study whose loaders span two providers has to
            # name both, or a wrong attribution on one loader hides inside the union.
            errors.append(
                f"{case_study}: the README says {sorted(stated)}, but its loaders attribute the "
                f"data to {sorted(resolved)}"
            )

    for error in errors:
        print(f"check_case_study_providers: {error}", file=sys.stderr)
    if not errors:
        print(
            f"check_case_study_providers: {len(directories)} case studies, every provider matches"
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
