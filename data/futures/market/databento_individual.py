#!/usr/bin/env python3
"""Download individual CME futures contracts from Databento.

    uv run python data/futures/market/databento_individual.py --estimate
    uv run python data/futures/market/databento_individual.py --product ES
    uv run python data/futures/market/databento_individual.py --definitions

`download.py` fetches *continuous* contracts (`ES.v.0` and friends): one
synthetic series per tenor, already rolled. The roll itself cannot be taught
from those, because the roll is the thing they have already done. So
`06_futures_continuous` reconstructs it from the individual contracts, and this
script is what fetches them.

The request is by parent symbol (`ES.FUT`, `stype_in="parent"`), which returns
every listed contract for the product, outrights and calendar spreads alike.
The spreads are deliberately kept: the notebook filters them out on price, and
seeing that filter matter is part of the lesson. It is why `close` can be
negative in this file.

One file per product, at `futures/market/individual/{PRODUCT}/data.parquet`,
which is where `data/futures/loader.py` looks.

`--definitions` fetches the contracts' definitions instead: symbol, expiration,
multiplier, tick size and unit, one row per outright contract, in
`futures/market/contract_definitions.parquet`. Databento publishes a definition
for every listed contract each session, so one snapshot a year covers every
contract listed more than a year ahead, which ES and CL contracts are. A CME
symbol carries a one-digit year, so `ESH6` names the March 2016 and the March
2026 contract alike; a contract is identified by its symbol and its expiration.

Cost: the default ES and CL windows are a few dollars at daily resolution, and
their definitions a few cents. Nothing downloads before the estimate is shown
and acknowledged; `--estimate` prints the estimate and stops.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from ml4t.data.futures.config import DefinitionsConfig

from utils.downloading import (
    databento_acknowledge,
    databento_estimate_only_notice,
    patch_databento_symbology,
    resolve_data_dir,
)

# Databento's `rtype` for each OHLCV schema, recorded in the output so a reader
# can tell the resolution of a file from the file itself.
RTYPE_BY_SCHEMA = {
    "ohlcv-1s": 32,
    "ohlcv-1m": 33,
    "ohlcv-1h": 34,
    "ohlcv-1d": 35,
}


@dataclass
class IndividualConfig:
    """The `individual:` block of config.yaml."""

    dataset: str
    schema: str
    stype_in: str
    output_dir: str
    start: str
    end: str
    products: dict[str, dict[str, Any]]

    @classmethod
    def load(cls, config_path: Path) -> IndividualConfig:
        with open(config_path) as f:
            data = yaml.safe_load(f)

        individual = data.get("individual")
        if not individual:
            msg = f"{config_path} has no `individual:` section"
            raise SystemExit(msg)

        return cls(
            dataset=individual.get("dataset", data["dataset"]),
            schema=individual.get("schema", "ohlcv-1d"),
            stype_in=individual.get("stype_in", "parent"),
            output_dir=individual.get("output_dir", "futures/market/individual"),
            start=individual.get("start", data["default_start"]),
            end=individual.get("end", data["default_end"]),
            products=individual.get("products", {}),
        )

    def product_start(self, product: str) -> str:
        return self.products.get(product, {}).get("start", self.start)

    def product_end(self, product: str) -> str:
        return self.products.get(product, {}).get("end", self.end)


def get_config_path() -> Path:
    return Path(__file__).parent / "config.yaml"


def output_path(data_dir: Path, config: IndividualConfig, product: str) -> Path:
    return data_dir / config.output_dir / product / "data.parquet"


def definitions_path(data_dir: Path) -> Path:
    """Where 06_futures_continuous reads the contract definitions."""
    return data_dir / "futures" / "market" / "contract_definitions.parquet"


def snapshot_dates(config: IndividualConfig) -> list[str]:
    """One snapshot a year, covering the configured window from its start.

    Each year uses its day in ml4t-data's schedule, or its first week when the
    schedule has none for it. The window's first snapshot is the one in force
    when it opens: its year's snapshot if that is no later than the start, else
    the start itself (unless the year's snapshot follows within a week).
    """
    schedule = {int(d[:4]): d for d in DefinitionsConfig().snapshot_dates}

    def yearly(year: int) -> str:
        return schedule.get(year, f"{year}-01-01")

    start_year, end_year = int(config.start[:4]), int(config.end[:4])
    first = yearly(start_year)
    if first <= config.start or first < _snapshot_window(config.start)[1]:
        days = [first]
    else:
        days = [config.start] + ([first] if first <= config.end else [])
    return days + [
        yearly(y) for y in range(start_year + 1, end_year + 1) if yearly(y) <= config.end
    ]


def parent_symbol(product: str) -> str:
    """Databento's parent symbol for a futures product's full contract set."""
    return f"{product}.FUT"


def estimate_cost(client, config: IndividualConfig, products: list[str]) -> float:
    """Sum Databento's own cost estimate over the requested products."""
    total = 0.0
    for product in products:
        try:
            total += client.metadata.get_cost(
                dataset=config.dataset,
                symbols=[parent_symbol(product)],
                schema=config.schema,
                start=config.product_start(product),
                end=config.product_end(product),
                stype_in=config.stype_in,
            )
        except Exception as e:  # noqa: BLE001 - a failed estimate must not read as $0
            print(f"  WARNING: cost estimate failed for {product}: {e}")
            print("  Treating this product's cost as unknown, not as zero.")
            return float("nan")
    return total


def _snapshot_window(day: str) -> tuple[str, str]:
    """One session for a scheduled snapshot day, a week from any other day.

    The schedule's days are trading days. A window's own start may be a weekend
    or holiday, so it is requested over a week to reach the next session;
    `reduce_definitions` keeps one row per contract however many sessions list it.
    """
    days = 1 if day in DefinitionsConfig().snapshot_dates else 7
    return day, (date.fromisoformat(day) + timedelta(days=days)).isoformat()


def estimate_definitions_cost(client, config: IndividualConfig, products: list[str]) -> float:
    """Sum Databento's cost estimate over every product's yearly definition snapshots."""
    total = 0.0
    for product in products:
        for day in snapshot_dates(config):
            start, end = _snapshot_window(day)
            try:
                total += client.metadata.get_cost(
                    dataset=config.dataset,
                    symbols=[parent_symbol(product)],
                    schema="definition",
                    start=start,
                    end=end,
                    stype_in="parent",
                )
            except Exception as e:  # noqa: BLE001 - a failed estimate must not read as $0
                print(f"  WARNING: cost estimate failed for {product} on {day}: {e}")
                print("  Treating the definitions' cost as unknown, not as zero.")
                return float("nan")
    return total


def reduce_definitions(raw: pl.DataFrame) -> pl.DataFrame:
    """One row per outright contract, keyed by symbol and expiration.

    `raw` is Databento definition records from several snapshots, with the
    `product` and `snapshot_date` they were requested under. Calendar spreads
    (`instrument_class` "S") are dropped. A contract listed in several snapshots
    keeps its definition from the latest one. Symbol alone is not a key: a
    one-digit year code repeats every decade.
    """
    return (
        raw.filter(pl.col("instrument_class") == "F")
        .sort("snapshot_date", descending=True)
        .unique(subset=["product", "symbol", "expiration"], keep="first")
        .select(
            "product",
            "symbol",
            "expiration",
            pl.col("unit_of_measure_qty").cast(pl.Float64).alias("multiplier"),
            pl.col("min_price_increment").cast(pl.Float64).alias("tick_size"),
            pl.col("unit_of_measure").cast(pl.String).alias("unit"),
        )
        .sort("product", "expiration")
    )


def download_definitions(client, config: IndividualConfig, products: list[str]) -> pl.DataFrame:
    """Fetch every product's yearly definition snapshots and reduce them."""
    snapshots = []
    for product in products:
        for day in snapshot_dates(config):
            start, end = _snapshot_window(day)
            data = client.timeseries.get_range(
                dataset=config.dataset,
                symbols=[parent_symbol(product)],
                schema="definition",
                start=start,
                end=end,
                stype_in="parent",
            )
            df = pl.from_pandas(data.to_df().reset_index())
            if df.is_empty():
                continue
            snapshots.append(
                df.select(
                    "symbol",
                    "instrument_class",
                    "expiration",
                    "unit_of_measure_qty",
                    "min_price_increment",
                    "unit_of_measure",
                ).with_columns(pl.lit(product).alias("product"), pl.lit(day).alias("snapshot_date"))
            )

    if not snapshots:
        msg = f"Databento returned no definitions for {products}"
        raise SystemExit(msg)
    definitions = reduce_definitions(pl.concat(snapshots))
    empty = set(products) - set(definitions["product"].unique())
    if empty:
        msg = f"No outright contract definitions for {sorted(empty)}"
        raise SystemExit(msg)
    return definitions


def download_product(client, config: IndividualConfig, product: str, path: Path) -> int:
    """Fetch one product's contracts and write the parquet. Returns row count."""
    data = client.timeseries.get_range(
        dataset=config.dataset,
        symbols=[parent_symbol(product)],
        schema=config.schema,
        start=config.product_start(product),
        end=config.product_end(product),
        stype_in=config.stype_in,
    )

    df = pl.from_pandas(data.to_df().reset_index())

    # to_df() names the index ts_event; the loader and the notebooks expect
    # `timestamp`.
    if "ts_event" in df.columns:
        df = df.rename({"ts_event": "timestamp"})

    # `symbol` is per-contract and varies in width; instrument_id is what the
    # notebook groups on. Keep the columns the shipped artifact carries, in its
    # order, so a re-download is comparable to what students already have.
    keep = [
        "timestamp",
        "rtype",
        "publisher_id",
        "instrument_id",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    missing = [c for c in keep if c not in df.columns]
    if missing:
        msg = f"{product}: Databento response is missing {missing}; got {df.columns}"
        raise SystemExit(msg)

    df = df.select(keep).with_columns(pl.lit(product).alias("product"))
    df = df.sort(["timestamp", "instrument_id"])

    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="zstd")
    return df.height


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--product",
        "-p",
        action="append",
        dest="products",
        help="Product(s) to download (can repeat). Default: all in the config",
    )
    parser.add_argument("--start-date", default=None, help="Override start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", default=None, help="Override end date (YYYY-MM-DD)")
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        metavar="USD",
        help="Refuse to download if the estimate exceeds this",
    )
    parser.add_argument(
        "--estimate",
        "--estimate-only",
        "-e",
        action="store_true",
        help="Print the cost estimate and stop",
    )
    parser.add_argument(
        "--dry-run", "-n", action="store_true", help="Show what would be downloaded"
    )
    parser.add_argument(
        "--force", "-f", action="store_true", help="Re-download even if the file exists"
    )
    parser.add_argument(
        "--definitions",
        action="store_true",
        help="Download the contract definitions file instead of the price bars",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to config YAML")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override the data directory")
    args = parser.parse_args()

    config_path = args.config or get_config_path()
    if not config_path.exists():
        print(f"ERROR: config not found: {config_path}")
        return 1

    config = IndividualConfig.load(config_path)
    if args.start_date:
        config.start = args.start_date
    if args.end_date:
        config.end = args.end_date
    if config.start > config.end:
        print(f"ERROR: the window starts after it ends: {config.start} to {config.end}")
        return 1

    products = args.products or list(config.products)
    unknown = [p for p in products if p not in config.products]
    if unknown:
        print(f"ERROR: not in the config's individual products: {unknown}")
        print(f"Available: {list(config.products)}")
        return 1

    data_dir = resolve_data_dir(args.data_dir)

    if args.definitions:
        defs_path = definitions_path(data_dir)
        existing = pl.read_parquet(defs_path) if defs_path.exists() else None
        have = (
            []
            if existing is None or args.force
            else [p for p in products if p in set(existing["product"])]
        )
        for product in have:
            print(f"  {product}: definitions already in {defs_path} (--force to redo)")
        todo = [p for p in products if p not in have]
        if not todo:
            print("\nNothing to do.")
            return 0
        print(f"\nTo download: contract definitions for {', '.join(todo)}")
        print(f"  snapshots on {', '.join(snapshot_dates(config))}")
    else:
        todo, have = [], []
        for product in products:
            path = output_path(data_dir, config, product)
            (have if path.exists() and not args.force else todo).append(product)

        for product in have:
            path = output_path(data_dir, config, product)
            print(f"  {product}: already at {path} (--force to redo)")

        if not todo:
            print("\nNothing to do.")
            return 0

        print(f"\nTo download: {', '.join(todo)}")
        for product in todo:
            print(
                f"  {product}  {parent_symbol(product)}  {config.schema}  "
                f"{config.product_start(product)} to {config.product_end(product)}"
            )

    if args.dry_run:
        print("\n--dry-run: stopping before any request.")
        return 0

    if not os.environ.get("DATABENTO_API_KEY"):
        print("\nERROR: DATABENTO_API_KEY is not set. Put it in .env or the environment.")
        return 1

    try:
        import databento as db

        patch_databento_symbology()
        client = db.Historical()
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: could not initialize the Databento client: {e}")
        return 1

    estimate = estimate_definitions_cost if args.definitions else estimate_cost
    cost = estimate(client, config, todo)
    if cost != cost:  # NaN: at least one estimate failed
        print("\nRefusing to download without a cost estimate.")
        return 1

    if args.estimate:
        databento_estimate_only_notice(cost)
        return 0

    if args.max_cost is not None and cost > args.max_cost:
        print(f"\nEstimated ${cost:.2f} exceeds --max-cost ${args.max_cost:.2f}. Not downloading.")
        print("Raise --max-cost, or narrow it with --product / --start-date / --end-date.")
        return 1

    if not databento_acknowledge(cost, force=args.force):
        print("Cancelled.")
        return 0

    if args.definitions:
        print("\nDownloading contract definitions ...")
        definitions = download_definitions(client, config, todo)
        print(f"  {definitions.height:,} contracts for {', '.join(todo)}")
        if existing is not None:
            # Other products' definitions stay; the downloaded products' rows are replaced.
            kept = existing.filter(~pl.col("product").is_in(todo))
            definitions = pl.concat(
                [kept, definitions.select(kept.columns)], how="vertical_relaxed"
            )
            definitions = definitions.sort("product", "expiration")
        defs_path.parent.mkdir(parents=True, exist_ok=True)
        definitions.write_parquet(defs_path, compression="zstd")
        print(f"  {definitions.height:,} contracts -> {defs_path}")
    else:
        for product in todo:
            path = output_path(data_dir, config, product)
            print(f"\nDownloading {product} ...")
            rows = download_product(client, config, product, path)
            print(f"  {rows:,} rows -> {path}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
