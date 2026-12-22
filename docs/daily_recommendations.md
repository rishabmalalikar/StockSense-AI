# Daily point-in-time ranking

## Generate the rankings

From the project root, run:

```powershell
.\.venv\Scripts\python.exe -m ml.reports.daily_recommendations
```

The command reads the PostgreSQL clean and PIT price tables, finds the latest session with valid features for all 50 active NIFTY 50 members, and writes the model-ranked top 10 for every configured horizon to `reports/daily_recommendations/top_stocks.csv`. Training counts and date cutoffs are written to `training_summary.csv`.

To score a specific completed market session or change the number of stocks:

```powershell
.\.venv\Scripts\python.exe -m ml.reports.daily_recommendations --as-of-date 2026-12-17 --top-n 10
```

The score is calculated after the selected session's close. For a before-market screen on the next session, use the previous completed session's date.

## How the ranking is made

For each horizon, the pipeline fits the existing standardized logistic classifier on full 50-stock PIT feature groups whose labels have matured by the as-of date. Labels end on or before the as-of date; feature dates must be earlier. It then scores each of the 50 active constituents. `model_rank` sorts the logistic score, while `momentum_rank` and `momentum_excess` let the UI compare the model shortlist with the momentum baseline versus NIFTY 50.

`model_score` is a ranking score from the classifier, not a calibrated probability of profit or an expected return. Current walk-forward AUC is close to 0.5 for all horizons, and the 126- and 252-session validation samples were very small. Treat these lists as educational model output and show the as-of date and data limitations in the UI.

## Example run

The available database snapshot scored through **2026-12-17**. It trained on 45,350 / 38,350 / 32,050 PIT rows for 20 / 126 / 252 sessions, respectively. The most recent fully matured label dates were 2026-11-20 / 2026-04-21 / 2025-10-22. Rerun the command to refresh these outputs after updating market data.
