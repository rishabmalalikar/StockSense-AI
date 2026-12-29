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

## First result

The first run used the current PIT snapshot and four chronological folds. The return model did not beat the fold-specific training-mean predictor on MAE or RMSE at any horizon:

| Horizon | Model MAE | Mean-baseline MAE | Model RMSE | Mean-baseline RMSE | Model R² |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 sessions | 5.386 pp | 5.296 pp | 7.131 pp | 6.968 pp | -0.052 |
| 126 sessions | 10.791 pp | 10.623 pp | 14.188 pp | 13.920 pp | -0.031 |
| 252 sessions | 15.346 pp | 14.968 pp | 19.653 pp | 18.485 pp | -0.137 |

Error values are percentage points of total return. The short-horizon regression-ranked portfolio averaged +0.528 pp net excess over NIFTY 50 across 28 non-overlapping periods, compared with -0.251 pp for momentum. The 126-session comparison had only 3 periods (+0.061 pp for regression vs -1.286 pp for momentum), and the 252-session comparison had 1 period (-6.445 pp vs +4.284 pp). These portfolio numbers do not repair the weak return-error results, and the longer horizons cannot support a conclusion.

For now, the return regression is an experiment only. Next, inspect its residuals and feature behavior, then compare a small number of better-justified models under the same folds before deciding whether any estimated return belongs in the UI.
