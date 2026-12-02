"""Contract identity and expiry-ordered carry for the continuous CME bars."""

from __future__ import annotations

import math
from datetime import date

import polars as pl
import pytest

from data.futures.contracts import (
    annualized_carry,
    attach_contracts,
    contract_month,
    expiry_ordered_curve,
    resolve_contract_symbols,
)

CARRY = annualized_carry(pl.col("f0"), pl.col("f1"), pl.col("m0"), pl.col("m1"))


def _session(rows: list[tuple[int, str, float, date]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema=["position", "raw_symbol", "raw_close", "contract_month"], orient="row"
    ).with_columns(product=pl.lit("ES"), timestamp=pl.lit(date(2024, 3, 12)))


def test_carry_reads_the_curve_in_expiry_order_not_volume_rank():
    """Late in a roll the expiring contract ranks third by volume, behind the two after it.
    Carry runs from the earliest contract to the next; the two most traded give the spread
    between the second and third expiries instead."""
    bars = _session(
        [
            (0, "ESM4", 5200.0, date(2024, 6, 1)),
            (1, "ESU4", 5260.0, date(2024, 9, 1)),
            (2, "ESH4", 5150.0, date(2024, 3, 1)),
        ]
    )
    carry = expiry_ordered_curve(bars).select(CARRY).item()
    assert carry == pytest.approx(math.log(5150.0 / 5200.0) * 12 / 3)


def test_carry_is_a_yearly_rate_over_the_months_between_expiries():
    """A quarterly curve one percent steeper per contract is four percent a year, not twelve."""
    bars = _session([(0, "ESH4", 101.0, date(2024, 3, 1)), (1, "ESM4", 100.0, date(2024, 6, 1))])
    carry = expiry_ordered_curve(bars).select(CARRY).item()
    assert carry == pytest.approx(math.log(1.01) * 4)


def test_a_contract_held_under_two_ranks_counts_once():
    """If two ranks hold one contract on a date, the next point out is the next contract,
    not a zero-month spread."""
    bars = _session(
        [
            (0, "ESH4", 101.0, date(2024, 3, 1)),
            (1, "ESH4", 101.0, date(2024, 3, 1)),
            (2, "ESM4", 100.0, date(2024, 6, 1)),
        ]
    )
    curve = expiry_ordered_curve(bars)
    assert curve["m1"].item() == date(2024, 6, 1)
    assert curve.select(CARRY).item() == pytest.approx(math.log(1.01) * 4)


@pytest.mark.parametrize(
    ("ticker", "on", "expected"),
    [
        ("ESH4", date(2014, 1, 10), date(2014, 3, 1)),
        ("ESH4", date(2024, 1, 10), date(2024, 3, 1)),
        ("ESZ3", date(2024, 1, 2), date(2023, 12, 1)),
        ("ESH0", date(2019, 12, 20), date(2020, 3, 1)),
        ("ZCZ29", date(2025, 6, 2), date(2029, 12, 1)),
    ],
)
def test_contract_month_takes_the_decade_from_the_bar_date(ticker, on, expected):
    """`ESH4` names the 2014 and the 2024 contract; only the bar's date says which."""
    frame = pl.DataFrame({"raw_symbol": [ticker], "on": [on]})
    got = frame.select(contract_month(pl.col("raw_symbol"), pl.col("on"))).item()
    assert got == expected


def test_attach_contracts_uses_the_range_that_contains_the_bar_date():
    """Databento reuses instrument ids, so an id-only join attaches another product's ticker."""
    symbols = pl.DataFrame(
        {
            "instrument_id": [7, 7],
            "raw_symbol": ["ESH4", "CLF5"],
            "d0": [date(2013, 12, 1), date(2024, 11, 1)],
            "d1": [date(2014, 3, 22), date(2024, 12, 20)],
        }
    )
    bars = pl.DataFrame(
        {
            "instrument_id": pl.Series([7, 7], dtype=pl.UInt32),
            "timestamp": [date(2024, 11, 5), date(2014, 1, 6)],
        }
    )
    out = attach_contracts(bars, symbols)
    assert out["raw_symbol"].to_list() == ["CLF5", "ESH4"]
    assert out["contract_month"].to_list() == [date(2025, 1, 1), date(2014, 3, 1)]


def test_attach_contracts_refuses_a_bar_outside_every_range():
    """A bar after its id's last range has no contract; silently keeping it would place an
    unknown contract on the curve."""
    symbols = pl.DataFrame(
        {
            "instrument_id": [7],
            "raw_symbol": ["ESH4"],
            "d0": [date(2013, 12, 1)],
            "d1": [date(2014, 3, 22)],
        }
    )
    bars = pl.DataFrame(
        {"instrument_id": pl.Series([7], dtype=pl.UInt32), "timestamp": [date(2014, 4, 1)]}
    )
    with pytest.raises(ValueError, match="no contract symbol"):
        attach_contracts(bars, symbols)


class _Symbology:
    def __init__(self, unresolved: set[str]):
        self.unresolved = unresolved
        self.batches: list[int] = []

    def resolve(self, *, symbols, **_):
        self.batches.append(len(symbols))
        found = [s for s in symbols if s not in self.unresolved]
        return {
            "result": {s: [{"d0": "2024-01-01", "d1": "2024-04-01", "s": "ESH4"}] for s in found},
            "not_found": [s for s in symbols if s in self.unresolved],
        }


class _Client:
    def __init__(self, unresolved: set[str] = frozenset()):
        self.symbology = _Symbology(set(unresolved))


def test_resolve_contract_symbols_batches_and_keeps_every_range():
    client = _Client()
    out = resolve_contract_symbols(list(range(2500)), "2024-01-01", "2024-04-01", client=client)
    assert client.symbology.batches == [1000, 1000, 500]
    assert out.height == 2500
    assert out.schema["d0"] == pl.Date


def test_resolve_contract_symbols_refuses_an_unresolved_id():
    """An id without a ticker would later surface as an unmatched bar; fail at download."""
    with pytest.raises(ValueError, match="did not resolve"):
        resolve_contract_symbols([1, 2], "2024-01-01", "2024-04-01", client=_Client({"2"}))
