#!/usr/bin/env python3
"""
MF Point-to-Point Returns
Usage:
    python src/experiments/returns.py
    python src/experiments/returns.py --start 2026-10-01 --end 2026-11-06
"""

import sys
import argparse
import subprocess
from datetime import date
from io import StringIO
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mf_data_provider import MfDataProvider

START = "2026-09-22"
END   = date.today().isoformat()
RANKS_DIR = ROOT / "results" / "ranks"
MIN_DATA_DAYS = 1000

UNIVERSES = {
    "Mid Cap":      ["Mid Cap Fund", "Large & Mid Cap Fund"],
    "Small Cap":    ["Small Cap Fund"],
    "Multi Asset":  ["Multi Asset Allocation Fund"],
    "Total Market": ["Flexi Cap Fund", "Multi Cap Fund", "Focused Fund", "Value Fund", "Contra Fund"],
}


def load_algo_ranks(target_date: str) -> pd.Series:
    """Return a Series of mfId -> mf-screener-ai_rank from the last ranking on or before target_date.
    
    If target_date is earlier than available rankings, returns an empty Series.
    """
    if not RANKS_DIR.exists():
        return pd.Series(dtype=float, name="mf-screener-ai_rank")

    frames = []
    for path in sorted(RANKS_DIR.glob("*.csv")):
        if path.name in {"xirr.csv", "xirr_comparison.csv"}:
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        date_cols = sorted([c for c in df.columns if c not in ("mfId", "name")], reverse=True)
        eligible = [d for d in date_cols if d <= target_date]
        if not eligible:
            continue
        col = eligible[0]
        s = df[["mfId", col]].rename(columns={col: "mf-screener-ai_rank"}).dropna(subset=["mf-screener-ai_rank"])
        s["mfId"] = s["mfId"].astype(str).str.strip()
        frames.append(s)

    if not frames:
        return pd.Series(dtype=float, name="mf-screener-ai_rank")

    combined = pd.concat(frames, ignore_index=True)
    return combined.set_index("mfId")["mf-screener-ai_rank"]


def point_return(chart: pd.DataFrame, start: str, end: str):
    df = chart.copy()
    df["date"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["nav"]).sort_values("date")

    s = df[df["date"] <= start]
    e = df[df["date"] <= end]
    if s.empty or e.empty:
        return None

    nav_s = float(s.iloc[-1]["nav"])
    nav_e = float(e.iloc[-1]["nav"])
    if nav_s <= 0 or e.iloc[-1]["date"] <= s.iloc[-1]["date"]:
        return None

    return (nav_e - nav_s) / nav_s * 100


def find_snapshot_branch(target_date: str) -> str | None:
    """Return the latest git date/<YYYY-MM-DD> branch on or before target_date."""
    try:
        out = subprocess.check_output(
            ["git", "for-each-ref", "--format=%(refname:short)", "refs/remotes/origin/date/", "refs/heads/date/"],
            cwd=ROOT,
            text=True,
        )
    except subprocess.CalledProcessError:
        return None

    candidates = []
    for ref in out.splitlines():
        ref = ref.strip()
        if not ref:
            continue
        date_str = ref.split("date/")[-1]
        if date_str <= target_date:
            candidates.append((date_str, ref))

    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], 0 if x[1].startswith("origin/") else 1))
    return candidates[-1][1]


def load_snapshot_category(branch: str, category: str) -> pd.DataFrame | None:
    """Load results/<category>.csv from a git snapshot branch."""
    try:
        out = subprocess.check_output(
            ["git", "show", f"{branch}:results/{category}.csv"],
            cwd=ROOT,
            text=True,
        )
        return pd.read_csv(StringIO(out))
    except Exception:
        return None


def aum_weighted_pairwise_accuracy(
    pred: np.ndarray, actual: np.ndarray, aum: np.ndarray, higher_is_better: bool
) -> float | None:
    """Compute AUM-weighted pairwise accuracy (w_ij = aum_i * aum_j) in percent."""
    n = len(pred)
    if n < 2:
        return None
    iu, ju = np.triu_indices(n, k=1)
    w = aum[iu] * aum[ju]
    total_w = float(np.sum(w))
    if total_w <= 0:
        return None

    if higher_is_better:
        concordant = ((pred[iu] > pred[ju]) & (actual[iu] < actual[ju])) | (
            (pred[iu] < pred[ju]) & (actual[iu] > actual[ju])
        )
    else:
        concordant = ((pred[iu] < pred[ju]) & (actual[iu] < actual[ju])) | (
            (pred[iu] > pred[ju]) & (actual[iu] > actual[ju])
        )
    return float(np.sum(w[concordant]) / total_w * 100.0)


def compute_pairwise_table(
    result_df: pd.DataFrame, target_date: str, min_data_days: int = MIN_DATA_DAYS
) -> pd.DataFrame | None:
    """Compute 4x7 AUM-weighted pairwise accuracy table across universes and models."""
    branch = find_snapshot_branch(target_date)
    if not branch:
        return None

    df = result_df.reset_index() if "rank" not in result_df.columns else result_df.copy()
    metrics = [
        ("combined", "total_rank", False),
        ("rank_3y", "avg_cagr_3y", True),
        ("rank_aum", "aum_cr", True),
        ("Claude", "score_Claude", True),
        ("GPT", "score_GPT", True),
        ("Gemini", "score_Gemini", True),
        ("Grok", "score_Grok", True),
    ]

    rows = []
    for market, subcats in UNIVERSES.items():
        snap = load_snapshot_category(branch, market)
        if snap is None:
            continue
        sub = df[df["category"].isin(subcats)].dropna(subset=["aum_cr"]).merge(
            snap, on="mfId", how="inner", suffixes=("", "_snap")
        )
        sub["avg_data_days"] = pd.to_numeric(sub["avg_data_days"], errors="coerce")
        sub = sub[sub["avg_data_days"] >= min_data_days].copy()

        model_cols = ["score_Claude", "score_GPT", "score_Gemini", "score_Grok"]
        present_model_cols = [c for c in model_cols if c in sub.columns]
        for c in present_model_cols:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
        if present_model_cols:
            sub = sub.dropna(subset=present_model_cols).copy()

        row = {"Market": f"{market} (n={len(sub)})"}
        for label, col, higher_is_better in metrics:
            if col not in sub.columns:
                row[label] = "N/A"
                continue
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
            valid = sub.dropna(subset=[col])
            acc = aum_weighted_pairwise_accuracy(
                valid[col].values,
                valid["rank"].values,
                valid["aum_cr"].values,
                higher_is_better=higher_is_better,
            )
            row[label] = f"{acc:.1f}%" if acc is not None else "N/A"
        rows.append(row)

    if not rows:
        return None
    return pd.DataFrame(rows).set_index("Market")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=START)
    parser.add_argument("--end",   default=END)
    parser.add_argument("--from-csv", type=Path, default=None, help="Evaluate an existing returns CSV without re-fetching charts.")
    args = parser.parse_args()

    if args.from_csv:
        result = pd.read_csv(args.from_csv)
    else:
        provider = MfDataProvider()
        funds = provider.list_all_mf()

        rows = []

        def fetch(f):
            mf_id = f["mfId"]
            try:
                chart = provider.get_mf_chart(mf_id, duration="5y")
                ret = point_return(chart, args.start, args.end)
                if ret is None:
                    return None
                return {
                    "mfId":       mf_id,
                    "name":       f.get("name", mf_id),
                    "category":   f.get("subsector", ""),
                    "sector":     f.get("sector", ""),
                    "aum_cr":     round(float(f["aum"]), 2) if pd.notnull(f.get("aum")) else None,
                    f"return_{args.start}_to_{args.end}": round(ret, 2),
                }
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=16) as ex:
            futures = {ex.submit(fetch, f): f for _, f in funds.iterrows()}
            for fut in as_completed(futures):
                row = fut.result()
                if row:
                    rows.append(row)

        ret_col = f"return_{args.start}_to_{args.end}"
        result = pd.DataFrame(rows).sort_values(ret_col, ascending=False).reset_index(drop=True)
        result.index += 1
        result.index.name = "rank"

        ranks = load_algo_ranks(args.start)
        result["mf-screener-ai_rank"] = pd.to_numeric(result["mfId"].map(ranks), errors="coerce").astype("Int64")

        print(result.to_string())

        out = ROOT / "results" / "experiments" / f"returns_{args.start}_to_{args.end}.csv"
        try:
            result.to_csv(out)
            print(f"\nSaved to {out}")
        except PermissionError:
            pass

    table = compute_pairwise_table(result, args.start)
    if table is not None:
        print(f"\nAUM-Weighted Pairwise Accuracy (avg_data_days >= {MIN_DATA_DAYS}, all models ranked):")
        print(table.to_string())


if __name__ == "__main__":
    main()
