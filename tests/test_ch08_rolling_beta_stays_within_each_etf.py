import ast
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from ml4t.engineer.features.cross_asset import beta_to_market

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "08_financial_features/03_structural_cross_instrument_features.py"
)
ROWS = 300


def _beta_frame(ca_returns: pl.DataFrame) -> pl.DataFrame:
    """Execute the notebook's own market-join and rolling-beta statements on `ca_returns`."""
    module = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    nodes = {}
    for node in module.body:
        name = getattr(node.targets[0], "id", None) if isinstance(node, ast.Assign) else None
        if name in {"spy_ret", "ca_with_market", "beta_df"}:
            nodes.setdefault(name, node)
    nodes = [nodes["spy_ret"], nodes["ca_with_market"], nodes["beta_df"]]
    ns = {"pl": pl, "beta_to_market": beta_to_market, "ca_returns": ca_returns}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), ns)
    return ns["beta_df"]


def _panel() -> pl.DataFrame:
    """SPY, and an ETF whose return is exactly twice SPY's, stacked one after the other."""
    market = np.random.default_rng(0).normal(0, 0.01, ROWS)
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(ROWS)]
    return pl.concat(
        [
            pl.DataFrame({"symbol": "SPY", "timestamp": days, "ret": market}),
            pl.DataFrame({"symbol": "XLK", "timestamp": days, "ret": 2 * market}),
        ]
    )


def test_each_etf_beta_uses_only_its_own_returns():
    """An ETF stacked after another must not have windows that read the other's rows.

    Computed over the stacked panel, XLK's first windows mix SPY's returns (beta 1) with its
    own (beta 2) and report values between the two. Within XLK alone every reported beta is 2.
    """
    xlk = _beta_frame(_panel()).filter(pl.col("symbol") == "XLK").sort("timestamp")
    reported = xlk["beta_63d"].drop_nulls().to_numpy()
    assert reported.size > 0
    np.testing.assert_allclose(reported, 2.0, rtol=1e-9)


def test_beta_is_reported_only_from_a_full_window():
    """A column named beta_63d must not carry a beta estimated from fewer than 63 sessions."""
    xlk = _beta_frame(_panel()).filter(pl.col("symbol") == "XLK").sort("timestamp")
    first = xlk["beta_63d"].is_not_null().arg_max()
    assert first == 62
