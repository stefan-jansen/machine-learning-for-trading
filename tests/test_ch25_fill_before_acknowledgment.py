import ast
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "25_live_trading/07_order_state_machine.py"
DEFINITIONS = {"OrderState", "OrderEvent", "VALID_TRANSITIONS", "StateTransition", "Order"}


def _load_state_machine():
    """Execute the notebook's state-machine definitions, not its data or plotting cells."""
    module = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    nodes = [
        n
        for n in module.body
        if (isinstance(n, ast.ClassDef) and n.name in DEFINITIONS)
        or (isinstance(n, ast.AnnAssign) and getattr(n.target, "id", None) in DEFINITIONS)
    ]
    ns = {
        "Enum": Enum,
        "auto": auto,
        "dataclass": dataclass,
        "field": field,
        "datetime": datetime,
        "math": math,
        "Callable": Callable,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), ns)
    return ns["Order"], ns["OrderState"], ns["OrderEvent"]


@pytest.mark.parametrize(
    ("acknowledged", "event", "qty", "expected"),
    [
        (False, "FILL", 100, "FILLED"),
        (False, "PARTIAL_FILL", 40, "PARTIALLY_FILLED"),
        (True, "PARTIAL_FILL", 40, "PARTIALLY_FILLED"),
    ],
)
def test_a_fill_that_overtakes_its_confirmation_is_accepted(acknowledged, event, qty, expected):
    """Section 25.5: a fill may arrive before acknowledgment and must be accepted.

    A transition table without fill edges out of PENDING_NEW (or a partial-fill edge out of
    NEW) raises ValueError on a broker message that is a normal ordering anomaly.
    """
    Order, OrderState, OrderEvent = _load_state_machine()
    order = Order(id="T", symbol="SPY", side="buy", qty=100, order_type="market")
    if acknowledged:
        order.apply_event(OrderEvent.ACKNOWLEDGE)
    order.apply_event(OrderEvent[event], {"qty": qty, "price": 500.0})
    assert order.state is OrderState[expected]
    assert order.filled_qty == qty


def test_a_terminal_order_still_rejects_events():
    """Control: widening the early states must not open edges out of FILLED."""
    Order, _, OrderEvent = _load_state_machine()
    order = Order(id="T", symbol="SPY", side="buy", qty=100, order_type="market")
    order.apply_event(OrderEvent.ACKNOWLEDGE)
    order.apply_event(OrderEvent.ACCEPT)
    order.apply_event(OrderEvent.FILL, {"qty": 100, "price": 500.0})
    with pytest.raises(ValueError, match="Invalid transition"):
        order.apply_event(OrderEvent.CANCEL_REQUEST)
