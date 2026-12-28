# Experiments & Validation

Alongside the weekly [Rankings](RANKINGS.md), this folder holds scripts that stress-test whether the AI rankings actually hold up in real market conditions—and how they compare against simple rules an everyday investor might use.

## 1. Point-to-Point Returns & Ordering Accuracy

How do you know if a fund ranking is genuinely good? One way is to pick a past start date, look at what each fund actually returned afterward, and check how often the ranking put the better-performing fund ahead of the worse-performing one.

```bash
python src/experiments/returns.py
python src/experiments/returns.py --start 2026-09-22 --end 2026-12-25
python src/experiments/returns.py --from-csv results/experiments/returns_2026-09-22_to_2026-12-25.csv
```

### What the script does
1. Computes actual point-to-point returns for mutual funds over `--start` to `--end` and saves the full list to `results/experiments/returns_<start>_to_<end>.csv`.
2. Matches each fund with the ranking we had *before* `--start` (so there is no hindsight).
3. Prints a summary table showing **AUM-weighted pairwise accuracy** across all 4 categories (`Mid Cap`, `Small Cap`, `Multi Asset`, `Total Market`) for our combined rank, each individual AI model (`Claude`, `GPT`, `Gemini`, `Grok`), and two simple baselines.

### How to read the accuracy table
- **Pairwise accuracy (50% = coin flip):** Look at every pair of funds in a category. What percentage of the time did the fund ranked higher *actually* earn a higher return afterward? **50%** means random guessing, **above 50%** means the ranking got the order right more often than not, and **below 50%** means it got it backwards.
- **Why weighted by AUM:** Not all funds matter equally—some manage ₹30,000+ Cr while others are tiny ₹50 Cr funds. Weighting pairs by fund size (AUM) measures accuracy where most investor money actually sits.
- **What `rank_3y` and `rank_aum` mean:** These are two simple rules to beat:
  - `rank_3y` = *"Just rank funds by their past 3-year return."*
  - `rank_aum` = *"Just rank funds by size (biggest AUM first)."*
  If an AI model scores above **50%** *and* beats both `rank_3y` and `rank_aum`, it is adding real signal beyond basic filters.
- **Why young/unranked funds are excluded:** To make a fair apples-to-apples comparison across all 4 AI models, the summary table skips funds with under ~3 years of NAV history (`avg_data_days < 1000`) or funds not scored by all 4 models.
- **Keep the horizon in mind:** Our AI models are built to optimize a **2-year SIP + hold** journey, whereas these CSVs test shorter lump-sum windows (a few weeks to a few months). Short-term market rotations can temporarily invert rankings even for good long-term funds.

---

## 2. SIF (Specialized Investment Funds / Long-Short) Tracker

Tracks NAV history, 3-month returns, and 6-month returns for Long-Short / SIF funds (automated monthly via GitHub Actions).

```bash
python src/experiments/sif.py
```

Outputs:
- [NAV](../results/experiments/sif_nav.csv)
- [3 Month Returns](../results/experiments/sif_3m.csv)
- [6 Month Returns](../results/experiments/sif_6m.csv)
