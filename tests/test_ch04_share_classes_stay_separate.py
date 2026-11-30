import ast
from pathlib import Path

import polars as pl
from rapidfuzz import fuzz as rfuzz
from rapidfuzz import process as rprocess

NOTEBOOK = (
    Path(__file__).resolve().parents[1] / "04_fundamental_alternative_data/05_entity_resolution.py"
)
DEFINITIONS = {
    "LEGAL_SUFFIXES",
    "normalize_company_name",
    "fuzzy_match",
    "SecurityMaster",
    "FUZZY_THRESHOLD",
}


def _build_master():
    """Execute the notebook's resolver definitions and its security-master cell.

    The master cell is every top-level statement from `master = SecurityMaster()` up to the
    `master.entities` display, so the test reads the aliases exactly as the notebook registers
    them.
    """
    module = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    nodes, in_master = [], False
    for node in module.body:
        name = getattr(node, "name", None) or getattr(
            getattr(node, "targets", [None])[0], "id", None
        )
        if name in DEFINITIONS:
            nodes.append(node)
        if name == "master":
            in_master = True
        if in_master:
            if isinstance(node, ast.Expr) and ast.unparse(node) == "master.entities":
                break
            nodes.append(node)
    ns = {"pl": pl, "rfuzz": rfuzz, "rprocess": rprocess}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), ns)
    return ns["master"]


def test_class_c_ticker_resolves_to_its_own_security():
    """GOOG (Class C) and GOOGL (Class A) are two securities of one issuer.

    Listing GOOG among GOOGL's aliases resolves it to GOOGL at the alias stage, and without
    its own entry the fuzzy stage scores "goog" against "googl" well above the threshold and
    resolves it to GOOGL anyway. Either way a pipeline joining on the result merges two
    securities with different prices and share counts.
    """
    master = _build_master()
    assert master.resolve("GOOG")["ticker"] == "GOOG"


def test_class_a_ticker_and_brand_still_resolve_to_class_a():
    """Control: the Class A listing and Alphabet's former names keep resolving to GOOGL."""
    master = _build_master()
    assert master.resolve("GOOGL")["ticker"] == "GOOGL"
    assert master.resolve("Google LLC")["ticker"] == "GOOGL"
