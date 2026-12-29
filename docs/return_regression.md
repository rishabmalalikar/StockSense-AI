# Return-regression experiment

The current dashboard classifier ranks stocks by its model score for benchmark outperformance. It does not estimate how much a stock will return. This experiment tests a separate model for that question before any return estimate is shown in the UI.

## What the new target means

The Ridge regression model predicts `forward_stock_return`, the stock's total simple return over 20, 126, or 252 future benchmark sessions. For example, a predicted value of `0.08` corresponds to an estimated `+8%` total return over that horizon. This is a model estimate, not a promise or confidence interval.

Ridge regression is a regularized linear model. It first standardizes the features, then fits a weighted combination of them. The regularization setting reduces the effect of unstable weights. This is an explainable candidate, not a claim that linear regression is the best method.

## Leakage controls and validation

Run the chronological PIT evaluation with:

```powershell
.\.venv\Scripts\python.exe -m ml.reports.pit_return_regression
```

Training labels must finish before a fold begins, and test labels must finish inside the fold. Only complete groups of all 50 active members are eligible. The report compares regression MAE and RMSE with a simple training-mean prediction. Lower error is better. It also compares non-overlapping top-10 portfolios ranked by predicted total return with the historical momentum baseline after the project cost assumptions.

Daily prediction rows overlap because adjacent feature dates share much of their forward-return window. They are useful for measuring prediction error but are not independent trials. The portfolio summary separately counts non-overlapping holding periods. Medium- and long-horizon results remain too small to establish reliable performance.

The reports are written to the ignored `reports/pit_return_regression/` folder. Do not display a point estimate as a reliable user-facing forecast unless walk-forward errors and uncertainty have been reviewed first.

The command also saves residual diagnostics: `residual_by_fold.csv` shows where the model over- or under-predicts (`actual - predicted`, so a positive bias means under-prediction); `residual_by_prediction_bucket.csv` checks whether higher predicted-return groups also had higher average realized returns; `feature_residual_correlations.csv` finds features associated with remaining errors; and `coefficient_summary.csv` summarizes standardized Ridge weights across folds. These are exploratory diagnostics on overlapping daily rows, not independent significance tests.

## First result

The first run used the current PIT snapshot and four chronological folds. The return model did not beat the fold-specific training-mean predictor on MAE or RMSE at any horizon:

| Horizon | Model MAE | Mean-baseline MAE | Model RMSE | Mean-baseline RMSE | Model R² |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 sessions | 5.386 pp | 5.296 pp | 7.131 pp | 6.968 pp | -0.052 |
| 126 sessions | 10.791 pp | 10.623 pp | 14.188 pp | 13.920 pp | -0.031 |
| 252 sessions | 15.346 pp | 14.968 pp | 19.653 pp | 18.485 pp | -0.137 |

Error values are percentage points of total return. The short-horizon regression-ranked portfolio averaged +0.528 pp net excess over NIFTY 50 across 28 non-overlapping periods, compared with -0.251 pp for momentum. The 126-session comparison had only 3 periods (+0.061 pp for regression vs -1.286 pp for momentum), and the 252-session comparison had 1 period (-6.445 pp vs +4.284 pp). These portfolio numbers do not repair the weak return-error results, and the longer horizons cannot support a conclusion.

For now, the return regression is an experiment only. Next, inspect its residuals and feature behavior, then compare a small number of better-justified models under the same folds before deciding whether any estimated return belongs in the UI.


## Residual review

The diagnostics show why the model should not yet display return estimates. Bias (`actual - predicted`) changes direction across short-horizon folds: the model underpredicts by 4.346 percentage points in one fold, then overpredicts by 1.591 and 1.236 points in later folds. That is unstable calibration, even though daily rows overlap and should not be treated as independent observations.

Predicted-return buckets also fail to order realized returns consistently. At 20 sessions, the highest predicted bucket averaged +3.979% predicted but only +1.599% realized. At 126 sessions the predicted bucket means span +0.149% to +9.968%, while realized means are +2.503% to +6.623% and are not monotonic. The 252-session report has only 50 rows from one fold, so its bucket pattern is too small to interpret.

Some features correlate with residuals (for example, short-horizon relative volatility), which suggests the linear model leaves structure unexplained. These correlations are exploratory and do not prove a feature will improve forecasts. The next experiment should compare one justified nonlinear candidate against Ridge and the training-mean baseline using the same chronological, purged folds.


## Nonlinear candidate comparison

A small `HistGradientBoostingRegressor` candidate was added to the same expanding chronological folds and purged label boundaries. It uses shallow trees, a limited number of boosting rounds, and a fixed seed. This is a controlled first comparison, not an extensive hyperparameter search.

| Horizon | Candidate | MAE (pp) | Training-mean MAE (pp) | RMSE (pp) | Training-mean RMSE (pp) | Non-overlapping top-10 periods | Mean net excess (pp) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 sessions | Ridge | 5.386 | 5.296 | 7.131 | 6.968 | 28 | +0.528 |
| 20 sessions | Gradient boosting | 5.364 | 5.296 | 7.038 | 6.968 | 28 | +0.411 |
| 126 sessions | Ridge | 10.791 | 10.623 | 14.188 | 13.920 | 3 | +0.061 |
| 126 sessions | Gradient boosting | 11.022 | 10.623 | 14.269 | 13.920 | 3 | -2.885 |
| 252 sessions | Ridge | 15.346 | 14.968 | 19.653 | 18.485 | 1 | -6.445 |
| 252 sessions | Gradient boosting | 15.333 | 14.968 | 18.467 | 18.485 | 1 | -6.515 |

The nonlinear model is marginally better than Ridge for short-horizon error, but it still loses to the training-mean baseline and its top-10 portfolio is below Ridge. At 126 sessions it is worse than both Ridge and the mean baseline. At 252 sessions, tiny error differences come from just one fold and one holding period, so they are not meaningful evidence of an improvement.

Decision: neither candidate is ready to provide a user-facing expected return. The next useful project step is to improve data coverage and collect more independent medium- and long-horizon periods, then rerun this fixed comparison. Avoid tuning repeatedly against this same small validation history.
