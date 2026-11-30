import ast
from pathlib import Path

import numpy as np
from scipy import stats


# Execute only the notebook function, not the top-level data and plotting cells.
def _load_function(name):
    path = Path(__file__).resolve().parents[1] / "19_risk_management/01_var_cvar.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"np": np, "stats": stats}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


def _sparse_losers():
    """Two 100-day series with three losing days each, losing on different days.

    Three losses is fewer than the five days of tail mass at 95%, so the 5th
    percentile of each series falls on the atom at zero. That is the case a
    conditional mean over `returns <= quantile` gets wrong, and it is not exotic:
    any series with flat days has an atom.
    """
    a = np.zeros(100)
    b = np.zeros(100)
    a[:3] = -0.10
    b[3:6] = -0.10
    return a, b


def test_historical_cvar_is_subadditive():
    """Section 3 calls CVaR subadditive and section 10 reads a benefit off that.

    Averaging everything at or below the quantile is not subadditive when the
    quantile sits on an atom: each series alone averages all 100 days and reports
    0.003, while their sum has six losing days, clears the atom, and reports 0.10.
    0.10 exceeds 0.003 + 0.003, so the measure the notebook calls coherent is not.
    """
    historical_cvar = _load_function("historical_cvar")
    a, b = _sparse_losers()
    es_a, es_b, es_sum = historical_cvar(a), historical_cvar(b), historical_cvar(a + b)
    assert es_sum <= es_a + es_b + 1e-12, (
        f"ES(A+B)={es_sum:.6f} exceeds ES(A)+ES(B)={es_a + es_b:.6f}"
    )


def test_historical_cvar_averages_the_tail_mass_not_the_whole_sample():
    """An atom at the threshold silently widens the tail to every observation.

    The worst five days of a hundred are three losses of 10% and two flat days,
    so the 95% expected shortfall is exactly 6%. A conditional mean over
    `returns <= 0.0` averages all hundred days and reports 0.3%, twenty times too
    small - the error a reader inherits by reusing this function on sparse losses.
    """
    historical_cvar = _load_function("historical_cvar")
    a, _ = _sparse_losers()
    assert abs(historical_cvar(a, confidence=0.95) - 0.06) < 1e-12


def test_a_continuous_series_is_unchanged():
    """Every value this notebook prints comes from a continuous series.

    Without atoms the two definitions agree up to the fractional boundary
    observation, so this holds before and after the change. It fails if the new
    estimator is mis-weighted or mis-sorted, which would move the printed figures.
    """
    historical_cvar = _load_function("historical_cvar")
    rng = np.random.default_rng(0)
    returns = rng.standard_t(5, size=10_000) * 0.01
    cutoff = np.percentile(returns, 5)
    conditional_mean = -returns[returns <= cutoff].mean()
    assert abs(historical_cvar(returns, confidence=0.95) - conditional_mean) < 5e-4
