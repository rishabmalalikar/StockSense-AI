# Project progress

## Stage 1 — Project setup

- Complete: Python package skeleton, configuration, current NSE starter universe, pinned dependencies, JupyterLab, CLI/task entry points, disclaimer, and config/import tests.
- Commit: `stage-1: project setup`.

## Stage 2 — Ingestion, validation, and PostgreSQL storage

- Complete: yfinance downloader with 10-symbol batches, three retries with exponential backoff, one-day Parquet cache, and per-symbol failure reporting.
- Complete: benchmark-calendar validation, duplicate removal, short-gap price-only forward fill, >5% missing-data exclusion, LONG history eligibility, and CSV/Parquet outputs.
- Complete in code: PostgreSQL schema for instruments, source prices, clean prices, ingestion runs, and quality reports; Python load/read functions use parameterized SQL and psycopg.
- Data snapshot: PostgreSQL contains 138,101 source rows for 50 stocks plus `^NSEI`; the clean snapshot has 135,050 rows across 50 symbols after holding TMPV out for review.
- Quality summary: 44 pass, 7 warn, 0 fail. Warnings are six zero-volume streak flags and one >40% daily move flag for TMPV; review before later modeling.
- Cache check: second run reused the cached files and completed in about 1.2 seconds.
- Offline tests: 15 passed, including schema, Python-to-database row conversion, gap fill, and suspicious-move exclusion checks.
- Live database verified: the PostgreSQL 16 Compose container is healthy. Run 1 loaded 51 instruments, 138,101 source-price rows, 135,050 clean-price rows, and 51 per-symbol quality reports.
- Limitations: Yahoo Finance is unofficial; adjusted prices, corporate actions, holidays, and historical membership can require manual review.

## Stage 3 — Targets and baseline

- Complete: reusable target generation compares each stock's future 20/126/252-session return with NIFTY 50 on the same benchmark trading calendar. Rows with filled endpoint prices or unavailable future horizons are omitted.
- Complete: historical momentum features use only trailing prices available at each as-of date.
- Complete: an equal-weight top-10 momentum baseline is evaluated on the later 30% of dates, rebalancing every horizon to avoid overlapping holding periods.
- Live database notebook run: 125,819 / 120,625 / 114,451 target rows for 20 / 126 / 252 sessions. The out-of-sample baseline used 40 / 6 / 3 holding periods and beat NIFTY 50 in 67.5% / 100% / 100% of them, before costs.
- Caution: the 126- and 252-session results have very few periods; all results are gross of costs and use today's index constituents across history. They are preliminary and are not recommendations.

## Stage 4 — Explainable model features

- Complete: reusable technical features include 20/126/252-session momentum excess versus NIFTY 50, 20/60-session annualized realized volatility, relative volatility, 20/50/200-session moving-average distance, and RSI-14.
- Complete: supervised dataset builder joins trailing features to future excess-return labels and drops rows with incomplete feature windows or labels.
- Notebook: `notebooks/03_model_features.ipynb` ran against PostgreSQL; no missing values remain in the generated model inputs.
- Next: train a simple classifier with chronological date splits and compare its ranking with the Stage 3 momentum baseline.

## Stage 5 — First classifier and held-out comparison

- Complete: standardized logistic regression classifiers trained separately for 20/126/252-session outperformance targets.
- Leakage control: chronological 70/30 split at 2023-09-04; training rows whose target ends on/after the test start were purged.
- Held-out ROC AUC: 0.493 / 0.527 / 0.513. Model top-10 mean excess return was 0.91 / 10.12 / 22.52 percentage points versus the momentum baseline's 1.00 / 12.77 / 30.11.
- Outcome: the first classifier did not beat the momentum baseline on mean excess return at any horizon. Keep the simple baseline as the current reference; do not treat this classifier as a recommendation model.
- Caveats: one chronological split, only 6 and 3 long-horizon periods, no transaction costs, and current-constituent survivorship bias.

## Stage 6 — Walk-forward evaluation with costs

- Complete: expanding-window evaluation with 60% initial training and four consecutive 10% test folds. Training target windows that cross a fold start are purged; test labels must end inside the fold.
- Complete: logistic and momentum top-10 portfolios use the same fold dates, equal weights, and non-overlapping horizon holds. Costs are applied to purchases, rebalances, and final liquidation.
- Costs: configured brokerage/tax (0.10%) plus slippage (0.05%) per side. These are estimates; NIFTY 50 is treated as passive and has no modeled trading cost.
- Net mean excess return over NIFTY 50: model vs momentum was 0.61 vs 0.85 pp (20 sessions, 52 periods), 8.66 vs 6.76 pp (126 sessions, 8 periods), and 22.84 vs 26.12 pp (252 sessions, 4 periods).
- Outcome: classifier beat the baseline only in the mid-horizon mean, with a small sample. It still does not establish a stable recommendation model.

## Stage 7 — Point-in-time universe audit

- Added a compact archive of reconstructed NIFTY 50 membership intervals at `config/nifty50_membership_history.csv`; each row preserves its source label, public source URL, and source notes.
- Added `ml.membership` helpers for validated half-open intervals (`valid_from <= date < valid_to`) and month-end membership counts.
- Added PostgreSQL migration `002_index_membership.sql` and a loader that stores intervals with provenance in `index_membership_history`.
- Added migration `003_pit_member_prices.sql`; 65,604 validated price rows for 27 former members active during the configured data period are stored separately in `pit_member_prices`.
- Run `python -m ml.reports.membership_audit` from the project environment to compare the interval archive with PostgreSQL clean-price coverage and the configured current universe.
- The project-period universe has 77 symbols; all have clean price rows. Month-end coverage is complete at 128/129 benchmark months, with October 2025 incomplete because the distributed TMCV share was not yet listed.
- HDFC history was recovered from NSE and adjusted for 12 cash dividends through its last traded date (July 12, 2023). HDFC-to-HDFC Bank merger continuation is not synthesized, so labels crossing that conversion remain unavailable.
- Four >40% historical moves for INDUSINDBK and YESBANK were checked against official NSE closes and are retained as warnings in `config/approved_large_moves.csv`; unexplained moves remain excluded.
- The Tata Motors 1:1 demerger is represented as a holder-value series: TMPV before the event, then TMPV + TMCV from TMCV listing. The 19 trading days before TMCV could be priced are left missing.
- `python -m ml.reports.pit_dataset_audit` reports 907 / 767 / 641 complete 50-stock feature-and-label dates for 20 / 126 / 252 sessions. Those daily dates overlap and are not independent portfolio trials.
- Cache files are kept under ignored `data/raw_historical/` and `data/raw_historical_nse/`. Rebuild HDFC with `python -m ml.reports.repair_hdfc_history`, reload with `python -m ml.reports.load_historical_prices`, rebuild TMPV with `python -m ml.reports.repair_tata_demerger`, and rerun the audit. PIT rows remain separate from `clean_prices` and Stage 6 inputs.
- The Stage 6 long-horizon result remains based on only 8 mid-horizon and 4 long-horizon holding periods. Membership history does not increase those independent sample counts; longer history and more complete data are needed.

## Stage 8 — Point-in-time walk-forward comparison

- Complete: added a separate expanding-fold evaluator using historical NIFTY 50 membership, full 50-stock feature/label groups, purged fold boundaries, and equal-weight top-10 portfolios after configured costs.
- Complete: compared logistic ranking with a momentum-excess baseline on complete non-overlapping holding periods. Run `python -m ml.reports.pit_walk_forward` to rebuild the ignored reports in `reports/pit_walk_forward/`.
- Complete: added model coefficient summaries, repeated-selection frequencies, and same-date stock overlap diagnostics to the report command.
- Latest PIT results: 20 sessions had 28 periods and mean net excess of +0.30 pp for logistic vs -0.25 pp for momentum; 126 sessions had 3 periods (+0.42 vs -1.29 pp); 252 sessions had only 1 period (-0.51 vs +4.28 pp).
- The 20-session pooled AUC was 0.518. The longer-horizon samples are too small to assess reliably, and the 20-session result is preliminary rather than evidence of dependable future performance. Details and interpretation are in `docs/pit_walk_forward.md`.

## Stage 9 — Daily PIT ranking pipeline

- Complete: added `ml.recommendations.generate_daily_recommendations` and the `python -m ml.reports.daily_recommendations` CLI. It identifies a date with features for all 50 active members, trains each horizon only on fully matured PIT labels, and reports model rank alongside momentum rank/excess versus NIFTY 50.
- Latest successful run scored through 2026-12-17 and wrote top-10 CSVs plus per-horizon training cutoffs under ignored `reports/daily_recommendations/`.
- The score is a ranking value, not a calibrated probability. The current walk-forward AUC remains near 0.5, so the CSV should be presented as an educational model output with an as-of date and visible caveats.
- Usage and example are in `docs/daily_recommendations.md`. Next: build a small UI that reads this result and presents the three horizons, as-of timestamp, baseline rank, and data-quality context.

## Stage 10 — Local dashboard

- Complete: added a FastAPI app and responsive browser dashboard at `/` with short-, mid-, and long-horizon tabs, top-10 model rankings, momentum rank/excess comparison, training cutoff metadata, refresh behavior, and experimental-model caveats.
- `python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000` serves the UI locally. The API recalculates rankings from PostgreSQL when the page loads or refresh is clicked.
- Verification: local HTTP requests returned 200 for the page, JavaScript asset, and ranking endpoint; the endpoint returned 10 stocks for each horizon as of 2026-12-17.

## Stage 11 — Dashboard comparison chart and themes

- Complete: added a stock-versus-NIFTY 50 indexed-performance chart for the selected top-10 stock and selected horizon. Both series start at 100; the chart shows the full holding-period history and total return comparison.
- Complete: added persistent light/dark theme switching and fixed the loading indicator so it hides when ranking data has rendered. Horizon changes also refresh the comparison chart for the selected stock.
- Verification: page and ranking API returned 200; a 20-session comparison returned 21 aligned points through 2026-12-17.

## Stage 12 — Return regression candidate

- Complete experiment: added a Ridge-regression candidate for total stock return, with point-in-time membership groups, chronological folds, and purged label boundaries.
- Result: Ridge MAE/RMSE was worse than the fold-specific training-mean estimate at all horizons; R² was negative. The short top-10 portfolio had +0.528 pp net excess over 28 periods, while mid/long comparisons had only 3/1 periods.
- Decision: keep regression estimates out of the UI for now. See `docs/return_regression.md`; next inspect residuals and feature behavior, then compare a small number of justified candidates under the same folds.


## Stage 13 — Return-regression residual diagnostics

- Complete: added fold-level bias/error, predicted-return bucket, feature/residual correlation, and standardized coefficient reports for the Ridge candidate.
- Finding: prediction buckets do not show a stable relationship with realized returns; short-horizon predictions especially overstate the highest bucket. Fold bias also changes direction and size, which points to unstable calibration.
- The 252-session diagnostics contain only one fold and 50 rows. All daily residual rows overlap, so they are descriptive diagnostics rather than independent evidence.
- Decision: keep predicted returns out of the dashboard. Next compare one justified nonlinear candidate with Ridge and the training-mean baseline using identical purged folds.


## Stage 14 — Nonlinear return-model comparison

- Complete: added a shallow `HistGradientBoostingRegressor` candidate to the same PIT chronological folds and purged label boundaries used by Ridge. The report now compares both candidates with the fold-specific training-mean baseline and the momentum portfolio.
- Result: boosting slightly improved short-horizon error over Ridge but remained worse than the training-mean baseline and produced a smaller net excess (+0.411 pp vs Ridge +0.528 pp across 28 periods). Mid-horizon boosting was worse than Ridge; long-horizon tiny error differences are based on one fold/period.
- Decision: keep expected-return estimates out of the UI. Focus the next step on data coverage and more independent holding periods before considering further tuning. See `docs/return_regression.md`.
