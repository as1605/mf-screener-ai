import os
import re
import pandas as pd

RESULTS_DIR = "results"
OUTPUT_FILE = "docs/RANKINGS.md"


def replace_section(doc: str, tag: str, body: str) -> str:
    """Replace content between <!-- {tag}_START --> and <!-- {tag}_END --> markers."""
    start_marker = f"<!-- {tag}_START -->"
    end_marker = f"<!-- {tag}_END -->"
    pattern = re.compile(rf"{re.escape(start_marker)}.*?{re.escape(end_marker)}", re.DOTALL)
    if not pattern.search(doc):
        raise ValueError(f"Missing {start_marker} / {end_marker} markers in {OUTPUT_FILE}")
    replacement = f"{start_marker}\n{body.strip()}\n{end_marker}"
    return pattern.sub(lambda _: replacement, doc, count=1)


def fmt_xirr(val) -> str:
    return f"{val:.2f}%" if pd.notnull(val) else "N/A"


def build_xirr_section() -> tuple[str, str]:
    xirr_comparison_path = os.path.join(RESULTS_DIR, "ranks", "xirr_comparison.csv")
    xirr_path = xirr_comparison_path if os.path.exists(xirr_comparison_path) else os.path.join(RESULTS_DIR, "ranks", "xirr.csv")
    if not os.path.exists(xirr_path):
        return "", "Unknown Date"

    xirr_df = pd.read_csv(xirr_path)
    if xirr_df.empty:
        return "", "Unknown Date"

    latest_xirr = xirr_df.iloc[-1]
    date_str = str(latest_xirr["date"])

    lines = [
        f"*Latest data as of: {date_str}*\n",
        "<table>",
        "  <thead>",
        "    <tr>",
        '      <th rowspan="2">Category</th>',
        '      <th rowspan="2">AI Strategy (XIRR)</th>',
        '      <th colspan="3">Baselines (XIRR)</th>',
        '      <th rowspan="2">Benchmark Index</th>',
        "    </tr>",
        "    <tr>",
        "      <th>Top 3Y Return</th>",
        "      <th>Largest AUM</th>",
        "      <th>Benchmark</th>",
        "    </tr>",
        "  </thead>",
        "  <tbody>",
    ]
    rows_spec = [
        ("Small Cap", "Small Cap_Index", "NIFTY Smallcap 250"),
        ("Mid Cap", "Mid Cap_Index", "NIFTY Midcap 150"),
        ("Total Market", "Total Market_Index", "NIFTY 500"),
        ("Multi Asset", "Multi Asset_Index", "20% Gold + 10% Debt + 40% N500 + 30% N50"),
    ]
    for cat, bench_col, bench_label in rows_spec:
        lines.extend([
            "    <tr>",
            f"      <td><strong>{cat}</strong></td>",
            f"      <td>{fmt_xirr(latest_xirr.get(cat))}</td>",
            f"      <td>{fmt_xirr(latest_xirr.get(f'{cat}_rank_3y'))}</td>",
            f"      <td>{fmt_xirr(latest_xirr.get(f'{cat}_rank_aum'))}</td>",
            f"      <td>{fmt_xirr(latest_xirr.get(bench_col))}</td>",
            f"      <td>{bench_label}</td>",
            "    </tr>",
        ])
    lines.extend(["  </tbody>", "</table>"])
    return "\n".join(lines), date_str


def build_top_funds_section(date_str: str) -> str:
    parts = [f"*Last updated: {date_str}*\n"]
    for file in sorted(os.listdir(RESULTS_DIR)):
        if not (file.endswith(".csv") and "_" not in file):
            continue
        category_name = file.replace(".csv", "")
        df = pd.read_csv(os.path.join(RESULTS_DIR, file))
        if "total_rank" in df.columns:
            df = df.sort_values(by="total_rank")
        df_top = df.head(10).copy()

        cols_to_keep = ["total_rank", "name", "final_score", "avg_cagr_3y"]
        display_cols = ["Rank", "Fund Name", "Composite Score", "3Y CAGR (%)"]
        for model in ["Claude", "GPT", "Gemini", "Grok"]:
            col_name = f"score_{model}"
            if col_name in df_top.columns:
                cols_to_keep.append(col_name)
                display_cols.append(f"{model} Score")

        existing_cols = [c for c in cols_to_keep if c in df_top.columns]
        display_cols = [display_cols[i] for i, c in enumerate(cols_to_keep) if c in df_top.columns]

        df_display = df_top[existing_cols].copy()
        df_display.columns = display_cols
        for col in ["Composite Score", "3Y CAGR (%)", "Claude Score", "GPT Score", "Gemini Score", "Grok Score"]:
            if col in df_display.columns:
                df_display[col] = df_display[col].apply(
                    lambda x: f"{x:.2f}" if pd.notnull(x) and isinstance(x, (int, float)) else ("N/A" if pd.isna(x) else str(x))
                )

        parts.append(f"### {category_name}\n")
        parts.append("| " + " | ".join(display_cols) + " |")
        parts.append("|" + "|".join(["---" for _ in display_cols]) + "|")
        for _, row in df_display.iterrows():
            parts.append("| " + " | ".join(str(x) for x in row.values) + " |")

        csv_link = f"https://github.com/as1605/mf-screener-ai/blob/main/results/{file.replace(' ', '%20')}"
        parts.append(f"\n[📥 Download / View full {category_name} results CSV]({csv_link})\n")
    return "\n".join(parts)


def main() -> None:
    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        doc = f.read()

    xirr_body, date_str = build_xirr_section()
    if xirr_body:
        doc = replace_section(doc, "XIRR_TABLE", xirr_body)
    doc = replace_section(doc, "TOP_FUNDS", build_top_funds_section(date_str))

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(doc)
    print("Markdown single-page rankings generated successfully.")


if __name__ == "__main__":
    main()
