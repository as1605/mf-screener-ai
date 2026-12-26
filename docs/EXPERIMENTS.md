# Experiments

This is for ad-hoc analysis of data

## SIF

```bash
python src/experiments/sif.py
```

This populates the results:

- [NAV](../results/experiments/sif_nav.csv)
- [3 Month Returns](../results/experiments/sif_3m.csv)
- [6 Month Returns](../results/experiments/sif_6m.csv)

## Point-to-Point Returns

```bash
python src/experiments/returns.py
python src/experiments/returns.py --start 2026-10-23 --end 2026-11-06
python src/experiments/returns.py --start 2026-09-22 --end 2026-12-25 --from-csv results/experiments/returns_2026-09-22_to_2026-12-25.csv
```

Computes point-to-point returns for mutual funds sorted descending by performance over a specified period. Parallelized with 16 workers using `ThreadPoolExecutor`.

- Enriches each fund with metadata: category, sector, AUM.
- Joins `mf-screener-ai_rank` from the last available weekly ranking on or before `--start` across universes (`Mid Cap`, `Small Cap`, `Multi Asset`, `Total Market`).
- If `--start` is too far back (prior to available rankings), `mf-screener-ai_rank` remains empty.
- Automatically saves results to `results/experiments/returns_<start>_to_<end>.csv`.
- Prints an **AUM-weighted pairwise accuracy** table ($w_{ij} = \text{AUM}_i \times \text{AUM}_j$) across all 4 universes (`Mid Cap`, `Small Cap`, `Multi Asset`, `Total Market`) and 7 columns (`combined`, `rank_3y`, `rank_aum`, `Claude`, `GPT`, `Gemini`, `Grok`) using the git `date/*` snapshot on or before `--start`, filtering to `avg_data_days >= 1000`, excluding funds marked `N/A (not ranked)` by any of the 4 models, and excluding `Large & Mid Cap Fund` from `Mid Cap`. Use `--from-csv` to re-evaluate an existing returns CSV without re-fetching charts.
