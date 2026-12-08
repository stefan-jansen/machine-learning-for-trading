"""The contract-definitions step of ``data/futures/market/databento_individual.py``.

``06_futures_continuous`` reads ``futures/market/contract_definitions.parquet``,
and until ``--definitions`` existed no step in the repo wrote it. Databento is
stubbed at ``get_range`` and ``get_cost``, so these run without a key or credits.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

import data.download_all as da

SCRIPT = Path(da.__file__).parent / "futures" / "market" / "databento_individual.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("futures_individual_download", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


di = _load_module()

UTC = dt.UTC


def _record(symbol, instrument_class, expiration):
    return {
        "ts_recv": dt.datetime(2016, 1, 4, tzinfo=UTC),
        "rtype": 19,
        "instrument_id": abs(hash(symbol)) % 100_000,
        "symbol": symbol,
        "instrument_class": instrument_class,
        "expiration": expiration,
        "unit_of_measure_qty": 50.0,
        "min_price_increment": 0.25,
        "unit_of_measure": "IPNT",
    }


# What Databento lists for ES.FUT on two of the snapshot days: in 2016 the March
# 2016 contract, a contract that is still listed a year later, and a calendar
# spread; in 2017 that same contract again; in 2025 the March 2026 contract, whose
# symbol is the March 2016 contract's.
SNAPSHOTS = {
    "2016-01-04": [
        _record("ESH6", "F", dt.datetime(2016, 3, 18, 13, 30, tzinfo=UTC)),
        _record("ESH7", "F", dt.datetime(2017, 3, 17, 13, 30, tzinfo=UTC)),
        _record("ESH6-ESM6", "S", dt.datetime(2016, 3, 18, 13, 30, tzinfo=UTC)),
    ],
    "2017-01-03": [
        _record("ESH7", "F", dt.datetime(2017, 3, 17, 13, 30, tzinfo=UTC)),
    ],
    "2025-01-02": [
        _record("ESH6", "F", dt.datetime(2026, 3, 20, 13, 30, tzinfo=UTC)),
    ],
}


class _FakeStore:
    def __init__(self, records):
        self._records = records

    def to_df(self):
        columns = list(_record("X", "F", None))
        return pd.DataFrame(self._records, columns=columns).set_index("ts_recv")


class _FakeClient:
    def __init__(self):
        self.timeseries = self
        self.metadata = self
        self.requests: list[tuple] = []

    def get_cost(self, dataset, symbols, schema, start, end, stype_in):
        return 0.001

    def get_range(self, dataset, symbols, schema, start, end, stype_in):
        assert schema == "definition"
        self.requests.append((tuple(symbols), start, end, stype_in))
        return _FakeStore(SNAPSHOTS.get(start, []))


def _config():
    return di.IndividualConfig.load(di.get_config_path())


def test_a_symbol_reused_a_decade_later_stays_two_contracts():
    """Deduplicating on symbol alone would keep one ESH6 and lose the other decade."""
    defs = di.download_definitions(_FakeClient(), _config(), ["ES"])

    esh6 = defs.filter(pl.col("symbol") == "ESH6").sort("expiration")
    assert esh6["expiration"].dt.year().to_list() == [2016, 2026]


def test_spreads_are_dropped_and_a_contract_seen_twice_is_one_row():
    defs = di.download_definitions(_FakeClient(), _config(), ["ES"])

    assert not defs["symbol"].str.contains("-").any()
    assert defs.filter(pl.col("symbol") == "ESH7").height == 1
    assert defs.height == 3


def test_every_yearly_snapshot_in_the_window_is_requested_once():
    client = _FakeClient()
    di.download_definitions(client, _config(), ["ES"])

    starts = [start for _, start, _, _ in client.requests]
    assert starts == di.snapshot_dates(_config())
    assert len(starts) == 10
    assert {(symbols, stype) for symbols, _, _, stype in client.requests} == {
        (("ES.FUT",), "parent")
    }


def test_the_cli_writes_the_file_the_notebook_reads(tmp_path, monkeypatch):
    """06_futures_continuous reads this path and these columns, filtered to ES."""
    import databento

    monkeypatch.setenv("DATABENTO_API_KEY", "stub")
    monkeypatch.setattr(databento, "Historical", _FakeClient)
    monkeypatch.setattr(
        sys,
        "argv",
        [str(SCRIPT), "--definitions", "--product", "ES", "--force", "--data-dir", str(tmp_path)],
    )

    assert di.main() == 0

    written = pl.read_parquet(tmp_path / "futures" / "market" / "contract_definitions.parquet")
    assert written.columns == ["product", "symbol", "expiration", "multiplier", "tick_size", "unit"]
    es = written.filter(pl.col("product") == "ES")
    assert es.height == 3
    assert es.schema["expiration"] == pl.Datetime("ns", "UTC")


def test_no_outright_definitions_is_an_error_not_an_empty_file():
    client = _FakeClient()
    client.get_range = lambda **kw: _FakeStore(
        [_record("ESH6-ESM6", "S", dt.datetime(2016, 3, 18, tzinfo=UTC))]
    )

    with pytest.raises(SystemExit, match="No outright contract definitions"):
        di.download_definitions(client, _config(), ["ES"])
