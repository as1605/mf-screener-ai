"""
Publish compiled screener results to Google Sheets.
Uses GOOGLE_SERVICE_ACCOUNT (JSON string) or GOOGLE_SERVICE_ACCOUNT_KEY (file path) and GOOGLE_SHEET_URL.
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import gspread

# ---------------------------------------------------------------------------
# Exponential Backoff for Google Sheets API (Intercepts all gspread calls)
# ---------------------------------------------------------------------------
original_request = gspread.http_client.HTTPClient.request

def backoff_request(self, method, endpoint, params=None, data=None, json=None, files=None):
    retries = 0
    backoff = 2
    while True:
        try:
            return original_request(self, method, endpoint, params=params, data=data, json=json, files=files)
        except gspread.exceptions.APIError as e:
            if getattr(e.response, "status_code", None) == 429 and retries < 5:
                print(f"[429 Rate Limit] Retrying in {backoff} seconds...", flush=True)
                import time
                time.sleep(backoff)
                retries += 1
                backoff *= 2
            else:
                raise

gspread.http_client.HTTPClient.request = backoff_request
from gspread_formatting import (
    ConditionalFormatRule,
    GradientRule,
    InterpolationPoint,
    CellFormat,
    Color,
    Border,
    Borders,
    GridRange,
    get_conditional_format_rules,
    set_column_widths,
    format_cell_range,
    format_cell_ranges,
    cellFormat,
    textFormat,
)
import time

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RANKS_DIR = RESULTS_DIR / "ranks"
XIRR_BENCHMARK_COLUMNS = [
    "NIFTY 50",
    "NIFTY 500",
    "NIFTY Midcap 150",
    "NIFTY Smallcap 250",
    "Gold",
]
XIRR_PORTFOLIO_SECTIONS = ["Mid Cap", "Multi Asset", "Small Cap", "Total Market"]


def load_env():
    """Load .env from project root if present."""
    try:
        from dotenv import load_dotenv
        env_path = Path(__file__).resolve().parent.parent / ".env"
        load_dotenv(env_path)
    except ImportError:
        env_path = Path(__file__).resolve().parent.parent / ".env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    v = v.strip().strip('"').strip("'")
                    os.environ.setdefault(k.strip(), v)


def get_spreadsheet_id_from_url(url: str) -> str:
    """Extract spreadsheet ID from GOOGLE_SHEET_URL or return if already an ID."""
    url = url.strip()
    m = re.search(r"/d/([a-zA-Z0-9-_]+)", url)
    if m:
        return m.group(1)
    if re.match(r"^[a-zA-Z0-9-_]{20,}$", url):
        return url
    raise ValueError(f"Cannot extract SPREADSHEET_ID from URL: {url}")


def get_sheet_url() -> str:
    """Get Google Sheet URL or ID from environment."""
    load_env()
    sheet_url = os.environ.get("GOOGLE_SHEET_URL") or os.environ.get("SPREADSHEET_ID")
    if not sheet_url:
        raise ValueError("GOOGLE_SHEET_URL not set in environment or .env")
    return sheet_url


def get_client():
    """Build gspread client from GOOGLE_SERVICE_ACCOUNT (JSON string) or GOOGLE_SERVICE_ACCOUNT_KEY (file path)."""
    load_env()

    # 1. Direct JSON string from GitHub Secret or environment variable
    sa_env = os.environ.get("GOOGLE_SERVICE_ACCOUNT")
    if sa_env:
        sa_env = sa_env.strip()
        if sa_env.startswith("{"):
            info = json.loads(sa_env)
            return gspread.service_account_from_dict(info)
        path = Path(sa_env)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent.parent / sa_env
        if path.exists():
            return gspread.service_account(filename=str(path))
        info = json.loads(sa_env)
        return gspread.service_account_from_dict(info)

    # 2. File path from GOOGLE_SERVICE_ACCOUNT_KEY
    key_path = os.environ.get("GOOGLE_SERVICE_ACCOUNT_KEY")
    if key_path:
        path = Path(key_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent.parent / key_path
        if not path.exists():
            raise FileNotFoundError(f"Service account key not found: {path}")
        return gspread.service_account(filename=str(path))

    raise ValueError("Neither GOOGLE_SERVICE_ACCOUNT nor GOOGLE_SERVICE_ACCOUNT_KEY is set in environment or .env")


def publish_sector(sector: str, results_dir: Path | None = None) -> None:
    """
    Create or replace worksheet named {sector}, upload results/{sector}.csv,
    resize columns, add conditional formatting on score columns, bold name and final_score.
    """
    results_dir = results_dir or RESULTS_DIR
    csv_path = results_dir / f"{sector}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Compiled file not found: {csv_path}")

    sheet_url = get_sheet_url()
    spreadsheet_id = get_spreadsheet_id_from_url(sheet_url)

    gc = get_client()
    sh = gc.open_by_key(spreadsheet_id)

    # Sheet title: same as sector (Google Sheets allows most chars; avoid : \ / ? * [ ])
    sheet_title = sector[:100]

    try:
        ws = sh.worksheet(sheet_title)
        ws.clear()
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=sheet_title, rows=1000, cols=30)

    df = pd.read_csv(csv_path)
    # Ensure we write strings for display; keep numbers as numbers
    data = [df.columns.tolist()] + df.astype(str).fillna("").values.tolist()
    ws.update(data, value_input_option="USER_ENTERED")

    nrows, ncols = len(data), len(df.columns)
    if nrows == 0 or ncols == 0:
        return

    # Resize columns to fit (reasonable widths: first col narrow, name wide, rest medium)
    col_config = []
    for j, col in enumerate(df.columns):
        letter = _col_index_to_a1(j)
        if col == "mfId":
            col_config.append((letter, 90))
        elif col == "name":
            col_config.append((letter, 280))
        else:
            col_config.append((letter, 100))
    set_column_widths(ws, col_config)

    # Score columns: final_score and score_*
    score_cols = [c for c in df.columns if c == "final_score" or c.startswith("score_")]
    # Conditional format: lowest = white, highest = green (per column)
    rules = get_conditional_format_rules(ws)
    rules.clear()
    white = Color(1, 1, 1)
    green = Color(0.4, 0.8, 0.4)
    for col_name in score_cols:
        j = df.columns.get_loc(col_name)
        col_letter = _col_index_to_a1(j)
        a1_range = f"{col_letter}2:{col_letter}{nrows}"
        rule = ConditionalFormatRule(
            ranges=[GridRange.from_a1_range(a1_range, ws)],
            gradientRule=GradientRule(
                minpoint=InterpolationPoint(
                    type="MIN",
                    color=white,
                ),
                maxpoint=InterpolationPoint(
                    type="MAX",
                    color=green,
                ),
            ),
        )
        rules.append(rule)
    rules.save()

    # Bold header row and columns "name" and "final_score"
    name_col = df.columns.get_loc("name") + 1
    final_score_col = df.columns.get_loc("final_score") + 1
    name_letter = _col_index_to_a1(name_col - 1)
    final_letter = _col_index_to_a1(final_score_col - 1)
    fmt_bold = cellFormat(textFormat=textFormat(bold=True))
    format_cell_ranges(ws, [
        (f"A1:{_col_index_to_a1(ncols - 1)}1", fmt_bold),
        (f"{name_letter}1:{name_letter}{nrows}", fmt_bold),
        (f"{final_letter}1:{final_letter}{nrows}", fmt_bold)
    ])

    # Create filter on top row (header + all data)
    sh.batch_update({
        "requests": [{
            "setBasicFilter": {
                "filter": {
                    "range": {
                        "sheetId": ws.id,
                        "startRowIndex": 0,
                        "endRowIndex": nrows,
                        "startColumnIndex": 0,
                        "endColumnIndex": ncols,
                    }
                }
            }
        }]
    })
    
    # Sleep to avoid Google Sheets API rate limit (60 writes / min / user)
    time.sleep(2)


def publish_rank_csv(title: str, csv_path: Path) -> None:
    """Publish a rank-history CSV to its own worksheet."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Rank CSV not found: {csv_path}")

    sheet_url = get_sheet_url()
    sh = get_client().open_by_key(get_spreadsheet_id_from_url(sheet_url))

    try:
        ws = sh.worksheet(title)
        ws.clear()
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=title, rows=1000, cols=30)

    df = pd.read_csv(csv_path)
    if title.startswith("Ranks - "):
        rank_cols = [c for c in df.columns if c not in ("mfId", "name")]
        rev_rank_cols = sorted(rank_cols, reverse=True)
        latest_col = rev_rank_cols[0]
        df = df[["mfId", "name"] + rev_rank_cols]
        df = df.sort_values(by=latest_col, na_position="last")
        for c in rev_rank_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
        rows = []
        for row in df.values:
            cleaned_row = []
            for val in row:
                if pd.isna(val):
                    cleaned_row.append("")
                elif isinstance(val, (int, np.integer)):
                    cleaned_row.append(int(val))
                elif isinstance(val, (float, np.floating)) and val.is_integer():
                    cleaned_row.append(int(val))
                else:
                    cleaned_row.append(val)
            rows.append(cleaned_row)
        data = [df.columns.tolist()] + rows
    else:
        rows = []
        for row in df.values:
            cleaned_row = ["" if pd.isna(val) else val for val in row]
            rows.append(cleaned_row)
        data = [df.columns.tolist()] + rows
    ws.update(data, value_input_option="USER_ENTERED")
    nrows, ncols = len(data), len(df.columns)
    if nrows and ncols:
        format_cell_range(ws, f"A1:{_col_index_to_a1(ncols - 1)}1", cellFormat(textFormat=textFormat(bold=True)))
        set_column_widths(ws, [(_col_index_to_a1(j), 115 if col != "date" else 105) for j, col in enumerate(df.columns)])
        if title in {"XIRR", "XIRR Comparison"}:
            format_xirr_sheet(ws, df, nrows)
        elif title.startswith("Ranks - "):
            format_rank_sheet(ws, df, nrows)
        if title in {"XIRR", "XIRR Comparison"}:
            ws.clear_basic_filter()
        else:
            sh.batch_update({"requests": [{"setBasicFilter": {"filter": {
                "range": {"sheetId": ws.id, "startRowIndex": 0, "endRowIndex": nrows,
                          "startColumnIndex": 0, "endColumnIndex": ncols}
            }}}]})
            
    # Sleep to avoid Google Sheets API rate limit (60 writes / min / user)
    time.sleep(2)


def format_xirr_sheet(ws, df: pd.DataFrame, nrows: int) -> None:
    """Apply a fixed divergent return scale and section dividers to the XIRR tab."""
    set_column_widths(ws, [(_col_index_to_a1(j), 100) for j in range(len(df.columns))])
    last_column = _col_index_to_a1(len(df.columns) - 1)
    rules = get_conditional_format_rules(ws)
    rules.clear()
    rules.append(ConditionalFormatRule(
        ranges=[GridRange.from_a1_range(f"B2:{last_column}{nrows}", ws)],
        gradientRule=GradientRule(
            minpoint=InterpolationPoint(type="NUMBER", value="-50", color=Color(0.855, 0.180, 0.180)),
            midpoint=InterpolationPoint(type="NUMBER", value="0", color=Color(1, 1, 1)),
            maxpoint=InterpolationPoint(type="NUMBER", value="50", color=Color(0.180, 0.600, 0.280)),
        ),
    ))
    rules.save()

    divider_columns = ["date", XIRR_BENCHMARK_COLUMNS[-1]]
    for section in XIRR_PORTFOLIO_SECTIONS:
        section_columns = [column for column in df.columns if column == section or column.startswith(f"{section}_")]
        if section_columns:
            divider_columns.append(section_columns[-1])
    divider = Border(style="SOLID_MEDIUM", color=Color(0.545, 0.600, 0.690))
    fmt_divider = cellFormat(borders=Borders(right=divider))
    ranges = []
    for column in divider_columns:
        if column in df.columns:
            column_letter = _col_index_to_a1(df.columns.get_loc(column))
            ranges.append((f"{column_letter}1:{column_letter}{nrows}", fmt_divider))
    
    if ranges:
        format_cell_ranges(ws, ranges)


def format_rank_sheet(ws, df: pd.DataFrame, nrows: int) -> None:
    """Color rank 1 green, fading to white at rank 10 across a rank-history tab."""
    last_column = _col_index_to_a1(len(df.columns) - 1)
    rules = get_conditional_format_rules(ws)
    rules.clear()
    rules.append(ConditionalFormatRule(
        ranges=[GridRange.from_a1_range(f"B2:{last_column}{nrows}", ws)],
        gradientRule=GradientRule(
            minpoint=InterpolationPoint(type="NUMBER", value="1", color=Color(0.400, 0.800, 0.400)),
            maxpoint=InterpolationPoint(type="NUMBER", value="10", color=Color(1, 1, 1)),
        ),
    ))
    rules.save()


def publish_xirr_and_ranks() -> None:
    """Publish the XIRR scorecards and one rank-history tab per sector."""
    publish_rank_csv("XIRR", RANKS_DIR / "xirr.csv")
    comparison_csv = RANKS_DIR / "xirr_comparison.csv"
    if comparison_csv.exists():
        publish_rank_csv("XIRR Comparison", comparison_csv)
    for csv_path in sorted(RANKS_DIR.glob("*.csv")):
        if csv_path.name not in {"xirr.csv", "xirr_comparison.csv"}:
            publish_rank_csv(f"Ranks - {csv_path.stem}", csv_path)


def _col_index_to_a1(j: int) -> str:
    """Convert 0-based column index to A1 letter(s)."""
    out = []
    j += 1
    while j:
        j, r = divmod(j - 1, 26)
        out.append(chr(65 + r))
    return "".join(reversed(out))


if __name__ == "__main__":
    import argparse
    import sys
    from compile_results import discover_sectors, compile_and_write

    parser = argparse.ArgumentParser(description="Publish screener results to Google Sheets.")
    parser.add_argument(
        "--ranks", action="store_true",
        help="Also publish XIRR and rank-history worksheets.",
    )
    args = parser.parse_args()
    load_env()
    sectors = discover_sectors()
    if not sectors:
        print("No sector result files found.", file=sys.stderr)
        sys.exit(1)
    for sector in sectors:
        compile_and_write(sector)
        publish_sector(sector)
        print(f"Published {sector}")
    if args.ranks:
        publish_xirr_and_ranks()
        print("Published XIRR and rank-history worksheets")
