"""Which listed contract each continuous CME bar holds, and when that contract expires.

Databento's continuous symbols (``ES.v.0``, ``ES.v.1``, ...) rank the listed contracts of a
product by volume, so ``tenor`` is a volume rank rather than an expiry order: around a roll
the second-ranked contract is often the one expiring first. Each bar carries the
``instrument_id`` of the contract it came from, and a symbology lookup turns that id into the
exchange ticker (``ESH4``), whose month code and year digit give the contract month.

Databento reuses instrument ids over time, so the lookup returns date ranges and a bar maps
to the ticker whose range contains its date.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH

CONTRACT_SYMBOLS_PATH = (
    ML4T_DATA_PATH / "futures" / "market" / "continuous" / "contract_symbols.parquet"
)
MONTH_CODES = {code: month for month, code in enumerate("FGHJKMNQUVXZ", start=1)}
_TICKER = r"([FGHJKMNQUVXZ])(\d{1,2})$"
_RESOLVE_BATCH = 1000


def resolve_contract_symbols(
    instrument_ids: list[int],
    start: str | date,
    end: str | date,
    dataset: str = "GLBX.MDP3",
    client=None,
) -> pl.DataFrame:
    """Look up the exchange ticker of each instrument id over ``[start, end)``.

    Returns one row per (instrument_id, ticker, date range) with columns ``instrument_id``,
    ``raw_symbol``, ``d0`` and ``d1``; the id maps to ``raw_symbol`` for dates
    ``d0 <= date < d1``. Symbology lookups are not billed. Raises if any id does not resolve.
    """
    if client is None:
        import databento as db

        client = db.Historical()
    ids = sorted({int(i) for i in instrument_ids})
    rows: list[tuple[int, str, str, str]] = []
    missing: list[str] = []
    for i in range(0, len(ids), _RESOLVE_BATCH):
        response = client.symbology.resolve(
            dataset=dataset,
            symbols=[str(x) for x in ids[i : i + _RESOLVE_BATCH]],
            stype_in="instrument_id",
            stype_out="raw_symbol",
            start_date=str(start),
            end_date=str(end),
        )
        missing.extend(response.get("not_found", []))
        for key, ranges in response["result"].items():
            rows.extend((int(key), r["s"], r["d0"], r["d1"]) for r in ranges)
    if missing:
        raise ValueError(f"{len(missing)} instrument ids did not resolve: {missing[:10]}")
    return (
        pl.DataFrame(rows, schema=["instrument_id", "raw_symbol", "d0", "d1"], orient="row")
        .with_columns(pl.col("instrument_id").cast(pl.UInt32), pl.col("d0", "d1").str.to_date())
        .sort("instrument_id", "d0")
    )


def load_contract_symbols(path: Path = CONTRACT_SYMBOLS_PATH) -> pl.DataFrame:
    """Read the instrument-id-to-ticker ranges that ``data/futures/market/download.py`` writes."""
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="CME contract symbols",
            path=path,
            download_script="data/futures/market/download.py --symbology-only",
            requires_api_key="DATABENTO_API_KEY",
        )
    return pl.read_parquet(path)


def contract_month(raw_symbol: pl.Expr, on: pl.Expr) -> pl.Expr:
    """First day of the contract month a ticker names, as seen from date ``on``.

    A one-digit year is ambiguous by decade; the contract is the one listed at ``on``, so the
    year is the first one from the year before ``on`` that ends in that digit. That allows a
    contract still trading in January after its December expiry and nothing older.
    """
    code = raw_symbol.str.extract(_TICKER, 1)
    digits = raw_symbol.str.extract(_TICKER, 2)
    floor = on.dt.year().cast(pl.Int32) - 1
    year = (
        pl.when(digits.str.len_chars() == 2)
        .then(2000 + digits.cast(pl.Int32))
        .otherwise(floor + (digits.cast(pl.Int32) - floor) % 10)
    )
    month = code.replace_strict(MONTH_CODES, return_dtype=pl.Int32)
    return pl.date(year, month, 1)


def attach_contracts(
    bars: pl.DataFrame, symbols: pl.DataFrame, time_col: str = "timestamp"
) -> pl.DataFrame:
    """Add ``raw_symbol`` and ``contract_month`` to bars that carry ``instrument_id``.

    Raises if any bar's id has no ticker range covering its date, since a bar without a
    contract cannot be placed on the curve.
    """
    on = pl.col(time_col).dt.date() if bars.schema[time_col] != pl.Date else pl.col(time_col)
    keyed = bars.with_columns(
        _date=on, _id=pl.col("instrument_id").cast(pl.UInt32), _row=pl.int_range(pl.len())
    )
    ranges = symbols.select(
        pl.col("instrument_id").cast(pl.UInt32).alias("_id"), "raw_symbol", "d0", "d1"
    ).sort("d0")
    matched = (
        keyed.select("_row", "_id", "_date")
        .sort("_date")
        .join_asof(
            ranges,
            left_on="_date",
            right_on="d0",
            by="_id",
            strategy="backward",
            check_sortedness=False,
        )
        .filter(pl.col("_date") < pl.col("d1"))
    )
    if matched.height != keyed.height:
        unmatched = keyed.join(matched.select("_row"), on="_row", how="anti")
        sample = unmatched.select("instrument_id", "_date").unique().head(5).rows()
        raise ValueError(
            f"{unmatched.height} bars have no contract symbol for their date, e.g. {sample}"
        )
    return (
        keyed.join(matched.select("_row", "raw_symbol"), on="_row")
        .sort("_row")
        .with_columns(contract_month=contract_month(pl.col("raw_symbol"), pl.col("_date")))
        .drop("_date", "_id", "_row")
    )


def expiry_ordered_curve(
    bars: pl.DataFrame,
    price_col: str = "raw_close",
    time_col: str = "timestamp",
    entity_col: str = "product",
    points: int = 3,
) -> pl.DataFrame:
    """One row per product and date with its contracts ordered by expiry.

    ``bars`` holds one row per (product, date, contract) with ``contract_month`` and a price.
    Returns ``f0 .. f{points-1}`` (prices, earliest expiry first) and ``m0 ..`` (contract
    months). A contract held under two volume ranks on one date counts once, and a missing
    or non-positive price drops that contract for the date, so ``f1`` is null wherever fewer
    than two priced contracts remain.
    """
    ranked = (
        bars.filter(pl.col(price_col) > 0)
        .unique([entity_col, time_col, "contract_month"], keep="first", maintain_order=True)
        .sort(entity_col, time_col, "contract_month")
        .with_columns(_k=pl.int_range(pl.len()).over(entity_col, time_col))
        .filter(pl.col("_k") < points)
    )
    return (
        ranked.pivot(on="_k", index=[entity_col, time_col], values=[price_col, "contract_month"])
        .rename(
            {f"{price_col}_{k}": f"f{k}" for k in range(points)}
            | {f"contract_month_{k}": f"m{k}" for k in range(points)},
            strict=False,
        )
        .sort(entity_col, time_col)
    )


def months_between(earlier: pl.Expr, later: pl.Expr) -> pl.Expr:
    """Whole contract months from ``earlier`` to ``later``."""
    return (later.dt.year() * 12 + later.dt.month()).cast(pl.Int32) - (
        earlier.dt.year() * 12 + earlier.dt.month()
    ).cast(pl.Int32)


def annualized_carry(
    near_price: pl.Expr, far_price: pl.Expr, near_month: pl.Expr, far_month: pl.Expr
) -> pl.Expr:
    """Log price of the nearer contract over the farther one, per year between their expiries.

    Positive in backwardation (the nearer contract dearer), negative in contango.
    """
    return (near_price / far_price).log() * 12 / months_between(near_month, far_month)
