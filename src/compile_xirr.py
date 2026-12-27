"""Create the weekly, per-algorithm XIRR scorecard."""

from __future__ import annotations

import math
import re
import subprocess
from collections import defaultdict
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from mf_data_provider import MfDataProvider


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
RANKS_DIR = RESULTS_DIR / "ranks"
BRANCH_DATE_PREFIX = "date/"
INVESTMENT_PER_RUN = 1000.0
TOP_FUNDS = 4
MIN_DATA_DAYS = 1000
DAY_COUNT = 365.2425
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SECTORS = ("Mid Cap", "Multi Asset", "Small Cap", "Total Market")
SECTOR_BENCHMARKS = {
    "Mid Cap": "NIFTY Midcap 150",
    "Small Cap": "NIFTY Smallcap 250",
    "Total Market": "NIFTY 500",
}
MULTI_ASSET_DEBT_ANNUAL_RETURN = 0.07
MULTI_ASSET_SLEEVES = (
    ("Gold", 0.20),
    ("DEBT_7PCT", 0.10),
    ("NIFTY 500", 0.40),
    ("NIFTY 50", 0.30),
)
BENCHMARKS = {
    "NIFTY 50": ".NSEI",
    "NIFTY 500": ".NIFTY500",
    "NIFTY Midcap 150": ".NIMI150",
    "NIFTY Smallcap 250": ".NISM250",
    "Gold": "GBES",
}


def get_run_dates() -> list[str]:
    """Return the dated screener branches in chronological order."""
    branches = subprocess.run(
        ["git", "branch", "-r", "--format=%(refname:short)"], cwd=ROOT_DIR,
        check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    prefix = f"origin/{BRANCH_DATE_PREFIX}"
    return sorted({b[len(prefix):] for b in branches if b.startswith(prefix) and DATE_RE.fullmatch(b[len(prefix):])})


def read_portfolio_rankings(date: str) -> dict[str, tuple[pd.DataFrame, str]]:
    """Load model and combined-sector rankings from one dated branch."""
    branch = f"origin/{BRANCH_DATE_PREFIX}{date}"
    files = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", branch, "--", "results"], cwd=ROOT_DIR,
        check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    rankings: dict[str, tuple[pd.DataFrame, str]] = {}
    for path in files:
        result_path = Path(path)
        algorithm = result_path.stem
        # Experiments also use result CSVs, but are not weekly screener portfolios.
        if result_path.parent != Path("results") or not path.endswith(".csv"):
            continue
        content = subprocess.run(
            ["git", "show", f"{branch}:{path}"], cwd=ROOT_DIR,
            check=True, capture_output=True, text=True,
        ).stdout
        df = pd.read_csv(StringIO(content))
        if "_" in algorithm and {"mfId", "rank"}.issubset(df.columns):
            rankings[algorithm] = (df, "rank")
        elif "_" not in algorithm and {"mfId", "total_rank"}.issubset(df.columns):
            rankings[algorithm] = (df, "total_rank")
    return rankings


def top_funds(results: pd.DataFrame, rank_column: str) -> list[str]:
    ranked = results[["mfId", rank_column]].copy()
    ranked[rank_column] = pd.to_numeric(ranked[rank_column], errors="coerce")
    ids = ranked.dropna().sort_values(rank_column).drop_duplicates("mfId")["mfId"].head(TOP_FUNDS).tolist()
    if len(ids) != TOP_FUNDS:
        raise ValueError(f"Expected {TOP_FUNDS} unique ranked funds, found {len(ids)}")
    return ids


def clean_chart(chart: pd.DataFrame) -> pd.Series:
    chart = chart[["timestamp", "nav"]].copy()
    chart["timestamp"] = pd.to_datetime(chart["timestamp"], utc=True, errors="coerce")
    chart["nav"] = pd.to_numeric(chart["nav"], errors="coerce")
    chart = chart.dropna().loc[lambda frame: frame["nav"] > 0].sort_values("timestamp")
    return chart.drop_duplicates("timestamp", keep="last").set_index("timestamp")["nav"]


def nav_as_of(chart: pd.Series, date: str, mf_id: str) -> float:
    nav = chart.loc[chart.index <= pd.Timestamp(date, tz="UTC")]
    if nav.empty:
        raise ValueError(f"No NAV on or before {date} for {mf_id}")
    return float(nav.iloc[-1])


def xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float | None:
    """Solve XIRR with bisection; None means there is not enough information yet."""
    dates = np.array([(date - cashflows[0][0]).days / DAY_COUNT for date, _ in cashflows])
    amounts = np.array([amount for _, amount in cashflows], dtype=float)
    if dates.max() <= 0 or not (np.any(amounts < 0) and np.any(amounts > 0)):
        return None

    def npv(rate: float) -> float:
        return float(np.sum(amounts / np.power(1 + rate, dates)))

    low, high = -0.999999, 1.0
    f_low, f_high = npv(low), npv(high)
    while f_low * f_high > 0 and high < 1_000_000:
        high *= 2
        f_high = npv(high)
    if not math.isfinite(f_low) or not math.isfinite(f_high) or f_low * f_high > 0:
        return None
    for _ in range(200):
        middle = (low + high) / 2
        f_middle = npv(middle)
        if abs(f_middle) < 1e-8:
            return middle
        if f_low * f_middle <= 0:
            high, f_high = middle, f_middle
        else:
            low, f_low = middle, f_middle
    return (low + high) / 2


def add_baseline_rankings(
    run_results: dict[str, dict[str, tuple[pd.DataFrame, str]]],
    aum_map: dict[str, float],
    subsector_map: dict[str, str],
) -> None:
    """Attach weekly rank_3y and rank_aum baseline rankings to run_results."""
    for rankings in run_results.values():
        for sector in SECTORS:
            if sector not in rankings:
                continue
            df, _ = rankings[sector]
            sub = df.copy()
            sub["avg_data_days"] = pd.to_numeric(sub["avg_data_days"], errors="coerce")
            sub["avg_cagr_3y"] = pd.to_numeric(sub["avg_cagr_3y"], errors="coerce")
            sub["aum"] = pd.to_numeric(sub["mfId"].map(aum_map), errors="coerce")
            sub["subsector"] = sub["mfId"].map(subsector_map)

            sub = sub[sub["avg_data_days"] >= MIN_DATA_DAYS].copy()
            if sector == "Mid Cap":
                sub = sub[sub["subsector"] == "Mid Cap Fund"]

            s3 = sub.dropna(subset=["avg_cagr_3y"]).sort_values("avg_cagr_3y", ascending=False).copy()
            s3["rank_3y"] = range(1, len(s3) + 1)
            rankings[f"{sector}_rank_3y"] = (s3, "rank_3y")

            sa = sub.dropna(subset=["aum"]).sort_values("aum", ascending=False).copy()
            sa["rank_aum"] = range(1, len(sa) + 1)
            rankings[f"{sector}_rank_aum"] = (sa, "rank_aum")


def build_xirr_tables(dates: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (individual_breakdowns_df, comparison_df) across all weekly runs."""
    dates = dates or get_run_dates()
    run_results = {date: read_portfolio_rankings(date) for date in dates}

    # A dedicated cache avoids refetching NAVs on subsequent scorecard rebuilds.
    provider = MfDataProvider(base_dir=str(ROOT_DIR / "data"), date="xirr")
    all_mf = provider.fetch_all_mf_list()
    aum_map = all_mf.set_index("mfId")["aum"].to_dict()
    subsector_map = all_mf.set_index("mfId")["subsector"].to_dict()
    add_baseline_rankings(run_results, aum_map, subsector_map)

    fund_ids = sorted({
        mf_id
        for rankings in run_results.values()
        for results, rank_column in rankings.values()
        for mf_id in top_funds(results, rank_column)
    })

    last_ts = pd.Timestamp(dates[-1], tz="UTC")

    def get_mf_series(mf_id: str) -> pd.Series:
        s = clean_chart(provider.fetch_mf_chart(mf_id, duration="max"))
        if s.empty or s.index.max() < last_ts:
            s = clean_chart(provider.fetch_mf_chart(mf_id, duration="max", force_refresh=True))
        return s

    def get_index_series(index_id: str) -> pd.Series:
        s = clean_chart(provider.fetch_index_chart(index_id))
        if s.empty or s.index.max() < last_ts:
            s = clean_chart(provider.fetch_index_chart(index_id, force_refresh=True))
        return s

    charts = {mf_id: get_mf_series(mf_id) for mf_id in fund_ids}
    if any(chart.empty for chart in charts.values()):
        missing = [mf_id for mf_id, chart in charts.items() if chart.empty]
        raise ValueError(f"No NAV history returned for: {', '.join(missing)}")
    benchmark_charts = {
        name: get_index_series(index_id)
        for name, index_id in BENCHMARKS.items()
    }
    if any(chart.empty for chart in benchmark_charts.values()):
        missing = [name for name, chart in benchmark_charts.items() if chart.empty]
        raise ValueError(f"No NAV history returned for benchmarks: {', '.join(missing)}")

    first_ts = pd.Timestamp(dates[0], tz="UTC")
    debt_series = pd.Series(
        [(1.0 + MULTI_ASSET_DEBT_ANNUAL_RETURN) ** ((pd.Timestamp(d, tz="UTC") - first_ts).days / DAY_COUNT) for d in dates],
        index=pd.DatetimeIndex([pd.Timestamp(d, tz="UTC") for d in dates]),
    )
    sleeve_charts = {**benchmark_charts, "DEBT_7PCT": debt_series}

    units: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    transactions: dict[str, list[tuple[pd.Timestamp, float]]] = defaultdict(list)
    benchmark_units = defaultdict(float)
    benchmark_transactions: dict[str, list[tuple[pd.Timestamp, float]]] = defaultdict(list)
    multi_asset_units = defaultdict(float)
    multi_asset_transactions: list[tuple[pd.Timestamp, float]] = []
    rows: list[dict[str, object]] = []
    for date in dates:
        for algorithm, (results, rank_column) in run_results[date].items():
            for mf_id in top_funds(results, rank_column):
                amount = INVESTMENT_PER_RUN / TOP_FUNDS
                units[algorithm][mf_id] += amount / nav_as_of(charts[mf_id], date, mf_id)
                transactions[algorithm].append((pd.Timestamp(date), -amount))

        row: dict[str, object] = {"date": date}
        for name, chart in benchmark_charts.items():
            benchmark_units[name] += INVESTMENT_PER_RUN / nav_as_of(chart, date, name)
            benchmark_transactions[name].append((pd.Timestamp(date), -INVESTMENT_PER_RUN))
            terminal_value = benchmark_units[name] * nav_as_of(chart, date, name)
            rate = xirr([*benchmark_transactions[name], (pd.Timestamp(date), terminal_value)])
            row[name] = np.nan if rate is None else rate * 100

        for sleeve_name, weight in MULTI_ASSET_SLEEVES:
            amount = INVESTMENT_PER_RUN * weight
            multi_asset_units[sleeve_name] += amount / nav_as_of(sleeve_charts[sleeve_name], date, sleeve_name)
            multi_asset_transactions.append((pd.Timestamp(date), -amount))
        ma_terminal = sum(
            held_units * nav_as_of(sleeve_charts[sleeve_name], date, sleeve_name)
            for sleeve_name, held_units in multi_asset_units.items()
        )
        ma_rate = xirr([*multi_asset_transactions, (pd.Timestamp(date), ma_terminal)])
        row["Multi Asset_Index"] = np.nan if ma_rate is None else ma_rate * 100

        for sector, bench_name in SECTOR_BENCHMARKS.items():
            row[f"{sector}_Index"] = row.get(bench_name, np.nan)

        for algorithm, holdings in units.items():
            terminal_value = sum(held_units * nav_as_of(charts[mf_id], date, mf_id) for mf_id, held_units in holdings.items())
            rate = xirr([*transactions[algorithm], (pd.Timestamp(date), terminal_value)])
            row[algorithm] = np.nan if rate is None else rate * 100
        rows.append(row)

    scores = pd.DataFrame(rows)
    individual_cols = sorted(
        c for c in scores.columns
        if c not in {"date", *BENCHMARKS} and not c.endswith(("_Index", "_rank_3y", "_rank_aum"))
    )
    comparison_cols = [
        col
        for sector in SECTORS
        for col in (sector, f"{sector}_Index", f"{sector}_rank_3y", f"{sector}_rank_aum")
        if col in scores.columns
    ]
    individual = scores.reindex(columns=["date", *BENCHMARKS, *individual_cols])
    comparison = scores.reindex(columns=["date", *comparison_cols])
    return individual, comparison


def build_xirr_scores(dates: list[str] | None = None) -> pd.DataFrame:
    return build_xirr_tables(dates)[0]


def write_xirr_scores() -> Path:
    RANKS_DIR.mkdir(parents=True, exist_ok=True)
    individual, comparison = build_xirr_tables()
    output = RANKS_DIR / "xirr.csv"
    comparison_output = RANKS_DIR / "xirr_comparison.csv"
    individual.to_csv(output, index=False, float_format="%.2f")
    comparison.to_csv(comparison_output, index=False, float_format="%.2f")
    return output


if __name__ == "__main__":
    print(f"Wrote XIRR scores to {write_xirr_scores()}")
