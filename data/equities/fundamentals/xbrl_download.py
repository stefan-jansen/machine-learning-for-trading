#!/usr/bin/env python3
"""Download SEC XBRL fundamentals from EDGAR.

The SEC XBRL Frames API exposes cross-sectional snapshots of every
filer's reported XBRL concepts for a given calendar period — far cheaper
than per-filing XML parsing when you need bulk fundamentals for factor
engineering.

This downloader fetches a fixed set of balance-sheet, income-statement,
and cash-flow concepts across a CIK/year grid, joins filing dates from
the Submissions API for point-in-time correctness, and writes a single
canonical parquet that Chapter 4 NB 04 (`04_sec_xbrl_fundamentals.py`)
and any downstream factor notebook can consume via the
`load_sec_xbrl_fundamentals()` loader.

Frames returns each fact as it appears in the *latest* filing reporting
that period, so one row's facts routinely come from several filings: the
balance sheet from the timely original, the income statement from a
comparative filed up to a year later. A row is therefore dated by the
last of its facts - the date everything in it was public. Dating it by
any earlier filing would publish a restated number under an earlier
date, which is lookahead.

Only facts from filings that carry financial statements are kept: 10-K,
10-Q, 20-F, 40-F, their transition reports, 8-K (which carries recast
statements) and the amendments of each. A proxy statement's pay-versus-
performance table also tags NetIncomeLoss, and Frames hands it back as the
latest value for its period when it is the latest filing to report one;
SEC users have measured those facts 1000x off the 10-K's. A dropped fact
leaves its concept null, and the row is dated by the facts that remain.

Output layout under `$ML4T_DATA_PATH/equities/fundamentals/xbrl/`:

    fundamentals.parquet                 joined panel (all requested
                                         concepts × CIKs × quarters)
    filing_dates/CIK{cik}.parquet        per-CIK accession → filing_date
                                         and form cache (avoids re-hitting
                                         Submissions API on re-runs)

Schema of ``fundamentals.parquet``:

    symbol                ticker from the CIK→symbol mapping (or empty
                          string for CIKs passed via --ciks that we
                          don't know the ticker for)
    cik                   int
    entity_name           SEC's reported entity name
    fiscal_quarter_end    date  (XBRL "end" field)
    announcement_date     date  (filing date of the LAST fact in the row;
                          see below)
    accession             str   (the accession that announcement_date
                          came from)
    <concept>_lower       one numeric column per fetched concept
                          (e.g. `assets`, `revenues`, `netincomeloss`)

Usage:
    # Default: 20 major US equities, 2022-2024, 11 standard concepts
    python data/equities/fundamentals/xbrl_download.py

    # Wider or narrower year range
    python data/equities/fundamentals/xbrl_download.py --years 2020,2021,2022,2023,2024

    # Restrict to a single company (CIK)
    python data/equities/fundamentals/xbrl_download.py --ciks 320193

    # Concept override (semicolon-free comma list; instant vs duration
    # is auto-detected from the concept list below)
    python data/equities/fundamentals/xbrl_download.py --concepts Assets,Revenues,NetIncomeLoss

    # Refresh cached filing dates (Submissions API)
    python data/equities/fundamentals/xbrl_download.py --force-filing-dates

Rate limits: SEC EDGAR caps at 10 req/sec. We sleep 0.2s between
requests — conservative and matches the rest of the SEC downloaders.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl
import requests

from utils.downloading import resolve_data_dir

XBRL_FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/{taxonomy}/{concept}/{unit}/{period}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik_padded}.json"
SUBMISSIONS_BASE_URL = "https://data.sec.gov/submissions/"
HEADERS = {"User-Agent": "ML4T Book stefan@ml4trading.io"}

REQUEST_TIMEOUT = 30
RATE_LIMIT_S = 0.2

# Default CIK → ticker mapping for the 20 large-cap companies used by
# Chapter 4 NB 04. --ciks overrides this list; unknown CIKs pass
# through with an empty symbol.
DEFAULT_CIK_TO_TICKER: dict[int, str] = {
    320193: "AAPL",
    789019: "MSFT",
    1652044: "GOOGL",
    1018724: "AMZN",
    1326801: "META",
    1045810: "NVDA",
    1318605: "TSLA",
    19617: "JPM",
    200406: "JNJ",
    1403161: "V",
    732717: "T",
    1800: "ABT",
    2488: "AMD",
    886982: "GS",
    70858: "BAC",
    51143: "IBM",
    34088: "XOM",
    93410: "CVX",
    21344: "KO",
    78003: "PFE",
}

# Instant concepts: balance-sheet items. Period suffix is "I".
DEFAULT_INSTANT_CONCEPTS: list[str] = [
    "Assets",
    "StockholdersEquity",
    "LongTermDebt",
    "CashAndCashEquivalentsAtCarryingValue",
    "Liabilities",
]

# Duration concepts: income-statement + cash-flow items. No suffix.
DEFAULT_DURATION_CONCEPTS: list[str] = [
    "Revenues",
    "NetIncomeLoss",
    "OperatingIncomeLoss",
    "GrossProfit",
    "NetCashProvidedByUsedInOperatingActivities",
    "PaymentsToAcquirePropertyPlantAndEquipment",
]

DEFAULT_CONCEPTS: list[str] = DEFAULT_INSTANT_CONCEPTS + DEFAULT_DURATION_CONCEPTS

# The forms whose XBRL facts are financial statements. 8-K is here because a
# company recasting prior periods (after a segment change, say) files the recast
# statements on one; measured 2026-12-08, the eight 8-K facts in the default
# 2022-2024 panel all equal the 10-K's values. Everything else that carries XBRL
# (proxy statements, registration statements) is dropped.
_STATEMENT_FORMS = ["10-K", "10-Q", "10-KT", "10-QT", "20-F", "40-F", "8-K"]
STATEMENT_FORMS: frozenset[str] = frozenset(_STATEMENT_FORMS + [f"{f}/A" for f in _STATEMENT_FORMS])

# Suffix of the column that records which accession supplied a concept's value.
ACCN_SUFFIX = "__accn"
DEFAULT_YEARS: list[int] = [2022, 2023, 2024]


def _fetch_xbrl_frame(
    taxonomy: str, concept: str, unit: str, period: str, verbose: bool = False
) -> list[dict] | None:
    """Fetch one XBRL frame (one concept × one calendar period)."""
    url = XBRL_FRAMES_URL.format(taxonomy=taxonomy, concept=concept, unit=unit, period=period)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as e:
        if verbose:
            print(f"    {concept}/{period}: request error ({e})")
        return None
    if resp.status_code == 404:
        # Not all concepts are reported every quarter (e.g. GrossProfit
        # for banks). 404 is a normal signal, not a failure.
        return []
    if resp.status_code != 200:
        if verbose:
            print(f"    {concept}/{period}: HTTP {resp.status_code}")
        return []
    try:
        return resp.json().get("data", [])
    except ValueError:
        return []


def _get_json(url: str) -> dict | None:
    """GET one Submissions JSON document, or None if it cannot be read."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return None
        return resp.json()
    except (requests.RequestException, ValueError):
        return None


def _fetch_filings(cik: int) -> pl.DataFrame:
    """Fetch accession, filing_date and form for one CIK via Submissions API.

    The API splits a filer's history: the most recent filings sit in
    `filings.recent`, and everything older is paged into the additional
    documents listed under `filings.files`. A large-cap filer overflows
    `recent` within a couple of years, so reading it alone leaves older
    accessions unresolvable — which surfaces downstream as a null
    `announcement_date` and a row an as-of query silently drops. Measured
    2026-10-12 on the default 20 CIKs over 2022-2024: 53 of the 312
    accessions the grid needs are outside `recent`, and all 312 resolve
    once the paged documents are read.
    """
    data = _get_json(SUBMISSIONS_URL.format(cik_padded=str(cik).zfill(10)))
    if data is None:
        return _filings_frame([], [], [])

    filings = data.get("filings", {})
    blocks = [filings.get("recent", {})]
    for page in filings.get("files", []):
        name = page.get("name")
        if not name:
            continue
        time.sleep(RATE_LIMIT_S)
        older = _get_json(f"{SUBMISSIONS_BASE_URL}{name}")
        if older is not None:
            blocks.append(older)

    accessions, dates, forms = [], [], []
    for block in blocks:
        n = len(block.get("accessionNumber", []))
        accessions += block.get("accessionNumber", [])
        dates += block.get("filingDate", [None] * n)
        forms += block.get("form", [None] * n)
    return _filings_frame(accessions, dates, forms).unique("accession", keep="first")


def _filings_frame(accessions: list, dates: list, forms: list) -> pl.DataFrame:
    return pl.DataFrame(
        {"accession": accessions, "filing_date": dates, "form": forms},
        schema={"accession": pl.String, "filing_date": pl.String, "form": pl.String},
    )


def _load_cached_filings(cache_dir: Path, cik: int) -> pl.DataFrame | None:
    """The cached filings, or None if absent or written before forms were recorded."""
    path = cache_dir / f"CIK{cik}.parquet"
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    if "form" not in df.columns:
        return None
    return df.select("accession", "filing_date", "form")


def _save_cached_filings(cache_dir: Path, cik: int, filings: pl.DataFrame) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    filings.write_parquet(cache_dir / f"CIK{cik}.parquet")


def _load_filings(
    needed: dict[int, set[str]], cache_dir: Path, force_refresh: bool = False
) -> pl.DataFrame:
    """Accession, filing_date and form for every filing of every CIK in `needed`.

    `needed` maps each CIK to the accessions the panel's facts came from. A
    cache that lacks one of them predates that filing and is fetched again;
    reusing it would leave the filing's form unknown.
    """
    frames = []
    print(f"  Filings for {len(needed)} CIK(s):")
    for i, (cik, accessions) in enumerate(sorted(needed.items()), 1):
        cached = None if force_refresh else _load_cached_filings(cache_dir, cik)
        if cached is not None and accessions <= set(cached["accession"]):
            print(f"    [{i}/{len(needed)}] CIK {cik}: cached ({cached.height} filings)")
            frames.append(cached)
            continue

        fetched = _fetch_filings(cik)
        time.sleep(RATE_LIMIT_S)
        print(f"    [{i}/{len(needed)}] CIK {cik}: fetched ({fetched.height} filings)")
        # A failed or partial fetch must not lose what the cache already knew.
        merged = (
            fetched
            if cached is None
            else pl.concat([fetched, cached]).unique("accession", keep="first")
        )
        if fetched.height:
            _save_cached_filings(cache_dir, cik, merged)
        if merged.height:
            frames.append(merged)

    if not frames:
        return _filings_frame([], [], [])
    return pl.concat(frames).unique("accession", keep="first")


def _build_fundamentals(
    target_ciks: set[int],
    instant_concepts: list[str],
    duration_concepts: list[str],
    years: list[int],
    verbose: bool = False,
) -> pl.DataFrame:
    """Fetch all requested concept/quarter pairs, filter to target CIKs.

    One record per (cik, period_end), carrying every concept reported for
    that period and, in `<concept>__accn`, the accession that supplied it.
    The Frames API returns each fact as it appears in the *latest* filing
    reporting that period, so a quarter's facts routinely arrive from
    several filings: the balance sheet from the timely original and the
    income statement from a later comparative. Keeping each fact's
    accession lets `_drop_non_statement_facts` judge it by its form and
    `_add_filing_dates` date the row by the last of what remains.
    """
    # (cik, period_end) → record dict accumulating concepts per (cik, quarter)
    records: dict[tuple[int, str], dict] = {}

    periods = [(y, q) for y in years for q in range(1, 5)]
    total = len(periods)

    for i, (year, quarter) in enumerate(periods, 1):
        print(f"  [{i}/{total}] {year}Q{quarter}…", end="", flush=True)
        items = 0

        instant_period = f"CY{year}Q{quarter}I"
        for concept in instant_concepts:
            data = _fetch_xbrl_frame("us-gaap", concept, "USD", instant_period, verbose)
            time.sleep(RATE_LIMIT_S)
            if not data:
                continue
            for r in data:
                cik = r.get("cik")
                if cik not in target_ciks:
                    continue
                key = (cik, r.get("end"))
                rec = records.setdefault(
                    key,
                    {
                        "cik": cik,
                        "entity_name": r.get("entityName"),
                        "period_end": r.get("end"),
                    },
                )
                rec[concept.lower()] = r.get("val")
                rec[concept.lower() + ACCN_SUFFIX] = r.get("accn")
                items += 1

        duration_period = f"CY{year}Q{quarter}"
        for concept in duration_concepts:
            data = _fetch_xbrl_frame("us-gaap", concept, "USD", duration_period, verbose)
            time.sleep(RATE_LIMIT_S)
            if not data:
                continue
            for r in data:
                cik = r.get("cik")
                if cik not in target_ciks:
                    continue
                key = (cik, r.get("end"))
                rec = records.setdefault(
                    key,
                    {
                        "cik": cik,
                        "entity_name": r.get("entityName"),
                        "period_end": r.get("end"),
                    },
                )
                rec[concept.lower()] = r.get("val")
                rec[concept.lower() + ACCN_SUFFIX] = r.get("accn")
                items += 1

        print(f" ({items} items)")

    if not records:
        return pl.DataFrame()

    return pl.DataFrame(list(records.values()), infer_schema_length=None)


def _needed_accessions(df: pl.DataFrame) -> dict[int, set[str]]:
    """CIK -> the accessions that supplied the panel's facts."""
    accn_cols = [c for c in df.columns if c.endswith(ACCN_SUFFIX)]
    pairs = (
        df.select("cik", pl.concat_list(accn_cols).alias("accn"))
        .explode("accn")
        .drop_nulls()
        .unique()
    )
    needed: dict[int, set[str]] = {}
    for cik, accn in pairs.iter_rows():
        needed.setdefault(cik, set()).add(accn)
    return needed


def _drop_non_statement_facts(
    df: pl.DataFrame, filings: pl.DataFrame
) -> tuple[pl.DataFrame, int, int]:
    """Null every fact not known to come from a filing with financial statements.

    Returns the panel, the number of facts dropped because their filing's form
    carries no statements, and the number dropped because Submissions does not
    list their filing, so its form is unknown. An unknown form is dropped: a
    proxy statement filed after the filing cache was written looks exactly like
    one. Replaces the per-concept accession columns with `accessions`, the
    sorted accessions of the facts that remain, which `_add_filing_dates` dates
    the row by. A row with no fact left is dropped.
    """
    accn_cols = [c for c in df.columns if c.endswith(ACCN_SUFFIX)]
    concepts = [c.removesuffix(ACCN_SUFFIX) for c in accn_cols]
    forms = dict(zip(filings["accession"], filings["form"], strict=True))

    def form(accn_col: str) -> pl.Expr:
        return pl.col(accn_col).replace_strict(forms, default=None, return_dtype=pl.String)

    def from_statement(accn_col: str) -> pl.Expr:
        return form(accn_col).is_in(sorted(STATEMENT_FORMS)).fill_null(False)

    def count(condition) -> int:
        total = df.select(
            pl.sum_horizontal(
                [
                    (pl.col(c).is_not_null() & condition(a)).cast(pl.Int64)
                    for c, a in zip(concepts, accn_cols, strict=True)
                ]
            ).sum()
        ).item()
        return int(total or 0)

    unknown = count(lambda a: form(a).is_null())
    no_statements = count(lambda a: form(a).is_not_null() & ~from_statement(a))

    kept = df.with_columns(
        pl.when(from_statement(a)).then(pl.col(c)).otherwise(None).alias(c)
        for c, a in zip(concepts, accn_cols, strict=True)
    )
    kept = kept.with_columns(
        pl.concat_list(
            pl.when(pl.col(c).is_not_null()).then(pl.col(a))
            for c, a in zip(concepts, accn_cols, strict=True)
        )
        .list.drop_nulls()
        .list.unique()
        .list.sort()
        .alias("accessions")
    )
    kept = kept.filter(pl.col("accessions").list.len() > 0).drop(accn_cols)
    return kept, no_statements, unknown


def _add_filing_dates(df: pl.DataFrame, filings: pl.DataFrame) -> pl.DataFrame:
    """Join announcement dates onto the fundamentals panel."""
    if df.is_empty():
        return df

    if filings.is_empty():
        return df.with_columns(
            pl.col("accessions").list.first().alias("accession"),
            pl.lit(None, dtype=pl.String).alias("filing_date"),
        ).drop("accessions")

    map_df = filings.select("accession", "filing_date")

    # A row's knowledge time is the date the LAST of its facts became public.
    # Dating it by any earlier one would publish a value before it was filed:
    # the Frames API hands back restated income-statement facts attributed to a
    # later comparative, while the balance sheet still comes from the timely
    # original. Measured 2026-10-12 over the default 20 CIKs, 109 of 118 paired
    # facts came from a filing other than the one that used to date the row, and
    # all 109 were filed later - gaps reaching twelve months. Taking the maximum
    # is conservative: it makes every value available no earlier than it was.
    indexed = df.with_row_index("_row")
    resolved = (
        indexed.select("_row", "accessions")
        .explode("accessions")
        .rename({"accessions": "accession"})
        .join(map_df, on="accession", how="left")
    )

    dated = (
        resolved.filter(pl.col("filing_date").is_not_null())
        .sort(["_row", "filing_date", "accession"])
        .group_by("_row", maintain_order=True)
        .last()
    )

    # How many of the row's facts could not be dated at all. Taking the latest of
    # only those that resolved would be worse than not dating the row: if the
    # comparative is the one missing, the row keeps the restated value and gets the
    # original's date, which is the lookahead this function exists to prevent. A
    # row whose facts do not all resolve has no knowable knowledge time.
    unresolved = (
        resolved.group_by("_row", maintain_order=True)
        .agg(pl.col("filing_date").null_count().alias("unresolved"))
        .select("_row", "unresolved")
    )

    # An undated row still records an accession, so its provenance survives; the
    # as-of query drops it on the null date.
    fallback = (
        resolved.sort(["_row", "accession"])
        .group_by("_row", maintain_order=True)
        .first()
        .select("_row", fallback_accession="accession")
    )

    return (
        indexed.drop("accessions")
        .join(dated, on="_row", how="left")
        .join(unresolved, on="_row", how="left")
        .join(fallback, on="_row", how="left")
        .with_columns(
            pl.when(pl.col("unresolved") > 0)
            .then(pl.lit(None, dtype=pl.String))
            .otherwise(pl.col("filing_date"))
            .alias("filing_date"),
            pl.col("accession").fill_null(pl.col("fallback_accession")),
        )
        .drop("_row", "unresolved", "fallback_accession")
    )


def _finalize(df: pl.DataFrame, cik_to_ticker: dict[int, str]) -> pl.DataFrame:
    """Normalize column types + order for the canonical parquet."""
    if df.is_empty():
        return df

    df = df.with_columns(
        pl.col("cik").cast(pl.Int64).replace_strict(cik_to_ticker, default="").alias("symbol"),
        pl.col("period_end").str.to_date().alias("fiscal_quarter_end"),
    )

    if "filing_date" in df.columns:
        df = df.with_columns(
            pl.col("filing_date").str.to_date(strict=False).alias("announcement_date")
        ).drop("filing_date")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Date).alias("announcement_date"))

    leading = [
        "symbol",
        "cik",
        "entity_name",
        "fiscal_quarter_end",
        "announcement_date",
        "accession",
    ]
    concept_cols = [c for c in df.columns if c not in leading and c != "period_end"]
    return df.select(leading + sorted(concept_cols)).sort(["symbol", "fiscal_quarter_end"])


def _split_concepts(concepts: list[str]) -> tuple[list[str], list[str]]:
    """Split a user-provided concept list into (instant, duration) buckets.

    Concepts in DEFAULT_INSTANT_CONCEPTS are instant; everything else is
    duration. This matches XBRL reality for the concepts we ship with.
    Users who want to add a new instant concept can extend
    DEFAULT_INSTANT_CONCEPTS.
    """
    known_instant = set(DEFAULT_INSTANT_CONCEPTS)
    instant = [c for c in concepts if c in known_instant]
    duration = [c for c in concepts if c not in known_instant]
    return instant, duration


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download SEC XBRL fundamentals (Frames + Submissions APIs)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--concepts",
        type=str,
        default=",".join(DEFAULT_CONCEPTS),
        help=(
            "Comma-separated us-gaap concept names (default: "
            + ", ".join(DEFAULT_CONCEPTS)
            + "). Instant/duration split auto-detected."
        ),
    )
    parser.add_argument(
        "--years",
        type=str,
        default=",".join(str(y) for y in DEFAULT_YEARS),
        help=f"Comma-separated calendar years (default: {','.join(str(y) for y in DEFAULT_YEARS)})",
    )
    parser.add_argument(
        "--ciks",
        type=str,
        default=None,
        help=(
            "Comma-separated CIKs (default: 20 large-cap US equities). "
            "Unknown CIKs pass through with an empty symbol column."
        ),
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Override output root (default: $ML4T_DATA_PATH)",
    )
    parser.add_argument(
        "--force-filing-dates",
        action="store_true",
        help="Refresh the per-CIK filing-date cache instead of reusing it",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    concepts = [c.strip() for c in args.concepts.split(",") if c.strip()]
    if not concepts:
        print("ERROR: --concepts produced an empty list")
        return 1
    instant, duration = _split_concepts(concepts)

    try:
        years = [int(y.strip()) for y in args.years.split(",") if y.strip()]
    except ValueError:
        print("ERROR: --years must be a comma-separated list of integer years")
        return 1

    if args.ciks:
        try:
            target_ciks = {int(c.strip()) for c in args.ciks.split(",") if c.strip()}
        except ValueError:
            print("ERROR: --ciks must be a comma-separated list of integers")
            return 1
    else:
        target_ciks = set(DEFAULT_CIK_TO_TICKER.keys())

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "equities" / "fundamentals" / "xbrl"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "filing_dates"

    print()
    print(f"Output:         {output_dir}")
    print(f"Years:          {years}")
    print(f"CIKs:           {len(target_ciks)}")
    print(f"Instant:        {len(instant)} concepts")
    print(f"Duration:       {len(duration)} concepts")
    print(f"Filing cache:   {cache_dir}")
    print()

    print("Fetching XBRL frames…")
    raw = _build_fundamentals(target_ciks, instant, duration, years, verbose=args.verbose)
    if raw.is_empty():
        print("No records fetched — nothing to write.")
        return 1

    print()
    print("Reading filings…")
    filings = _load_filings(
        _needed_accessions(raw), cache_dir, force_refresh=args.force_filing_dates
    )
    statements, no_statements, unknown = _drop_non_statement_facts(raw, filings)
    print(f"  Dropped {no_statements:,} fact(s) filed outside a financial statement")
    print(f"  Dropped {unknown:,} fact(s) whose filing Submissions does not list")
    if statements.is_empty():
        print("No fact came from a financial statement — nothing to write.")
        return 1
    with_dates = _add_filing_dates(statements, filings)

    panel = _finalize(with_dates, DEFAULT_CIK_TO_TICKER)

    out_path = output_dir / "fundamentals.parquet"
    panel.write_parquet(out_path)

    print()
    print(f"  → {out_path.name}")
    print(f"    rows:     {len(panel):,}")
    print(f"    CIKs:     {panel.select('cik').n_unique()}")
    print(f"    quarters: {panel.select('fiscal_quarter_end').n_unique()}")
    if "announcement_date" in panel.columns:
        have_date = panel.filter(pl.col("announcement_date").is_not_null()).height
        print(f"    filed:    {have_date:,} rows with announcement_date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
