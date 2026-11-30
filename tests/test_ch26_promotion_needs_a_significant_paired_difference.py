import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from case_studies.utils.uncertainty import compute_paired_uncertainty

NOTEBOOK = Path(__file__).resolve().parents[1] / "26_mlops_governance/03_safe_model_rollout.py"
SESSIONS = 63


def _run_gate(incumbent_returns: np.ndarray, candidate_returns: np.ndarray) -> dict:
    """Run the notebook's own gate, from the shadow statistics to the decision.

    The statements executed are the notebook's: its literal settings, its Sharpe and drawdown
    helpers, and every top-level statement from `shadow_stats = ...` to `failed = ...`, minus
    the display and print calls. Only the shadow books and the two similarity measures are
    supplied, and both similarity measures are set well above their thresholds so that the
    Sharpe criteria decide.
    """
    module = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    nodes, in_gate = [], False
    for node in module.body:
        target = node.targets[0] if isinstance(node, ast.Assign) else None
        name = getattr(target, "id", None) or getattr(node, "name", None)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            if name and name.isupper():
                nodes.append(node)
        elif name in {"annualized_sharpe", "max_drawdown"}:
            nodes.append(node)
        if name == "shadow_stats":
            in_gate = True
        if in_gate and not isinstance(node, ast.Expr):
            nodes.append(node)
        if name == "failed":
            break
    ns = {
        "np": np,
        "pd": pd,
        "dataclass": dataclass,
        "compute_paired_uncertainty": compute_paired_uncertainty,
        "incumbent": "incumbent",
        "candidate": "candidate",
        "shadow_pivot": pd.DataFrame(
            {"incumbent": incumbent_returns, "candidate": candidate_returns}
        ),
        "shadow_dates": list(range(SESSIONS)),
        "signal_correlation": 0.95,
        "position_agreement": [0.9] * SESSIONS,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), ns)
    return ns


def _with_sharpe_gap(incumbent: np.ndarray, candidate: np.ndarray, gap: float) -> np.ndarray:
    """Shift the candidate's mean so its annualized Sharpe exceeds the incumbent's by `gap`."""
    scale = np.sqrt(252)
    target = scale * incumbent.mean() / incumbent.std(ddof=1) + gap
    return candidate - candidate.mean() + target * candidate.std(ddof=1) / scale


def test_an_effect_sized_gap_inside_the_paired_noise_is_held():
    """A Sharpe gain above MIN_SHARPE_IMPROVEMENT that the paired difference cannot tell
    from noise must not promote.

    Two books with daily-return correlation near 0.4 over 63 sessions have a paired Sharpe
    difference whose 95% interval spans several units, so a gap of 1.0 is noise. The gate
    that justified its 0.20 hurdle as the noise check promoted this candidate.
    """
    rng = np.random.default_rng(4)
    common = rng.normal(0, 0.01, SESSIONS)
    incumbent = 0.0002 + 0.6 * common + 0.8 * rng.normal(0, 0.01, SESSIONS)
    candidate = _with_sharpe_gap(
        incumbent, 0.6 * common + 0.8 * rng.normal(0, 0.01, SESSIONS), gap=1.0
    )
    ns = _run_gate(incumbent, candidate)
    assert ns["sharpe_improvement"] == pytest.approx(1.0)
    assert not ns["promotion_passed"]
    assert ns["failed"] == ["Sharpe difference p-value"]


def test_a_consistent_gain_on_the_same_sessions_still_promotes():
    """Control: a candidate that beats the incumbent on nearly every session by a margin far
    above its own tracking noise clears every criterion and promotes."""
    rng = np.random.default_rng(1)
    incumbent = rng.normal(0.0002, 0.01, SESSIONS)
    candidate = incumbent + 0.002 + rng.normal(0, 0.0005, SESSIONS)
    ns = _run_gate(incumbent, candidate)
    assert ns["sharpe_improvement"] > 2.0
    assert ns["promotion_passed"], ns["failed"]
