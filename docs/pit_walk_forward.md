# Point-in-time walk-forward comparison

## What this run does

This evaluation trains one logistic-regression classifier per horizon and expanding time fold. It uses only stocks that belonged to the NIFTY 50 on each historical date, and only date/horizon groups with valid labels for all 50 members. Training labels whose forward-return window reaches the test fold are purged. The model's top 10 are compared with the top 10 ranked by historical excess momentum.

Portfolio results use equal weights and the brokerage, tax, and slippage assumptions in the project settings. Rebalance dates are chosen from complete PIT groups, and a new period is selected only after the previous target date, so the reported holding periods do not overlap within a fold.

## Latest run

Run from the project root with:

```powershell
.\.venv\Scripts\python.exe -m ml.reports.pit_walk_forward
```

The command writes detailed predictions, selections, fold diagnostics, period returns, standardized logistic coefficients, selection frequencies, and model-versus-momentum overlap to the ignored `reports/pit_walk_forward/` folder.

| Horizon | Strategy | Folds | Independent periods | Mean net excess per period | Periods beating NIFTY 50 | Cumulative net return |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 20 sessions | Logistic model | 4 | 28 | +0.304 percentage points | 64.3% | +22.04% |
| 20 sessions | Momentum baseline | 4 | 28 | -0.251 percentage points | 50.0% | +5.59% |
| 126 sessions | Logistic model | 2 | 3 | +0.423 percentage points | 66.7% | +1.09% |
| 126 sessions | Momentum baseline | 2 | 3 | -1.286 percentage points | 33.3% | -4.86% |
| 252 sessions | Logistic model | 1 | 1 | -0.511 percentage points | 0.0% | +6.36% |
| 252 sessions | Momentum baseline | 1 | 1 | +4.284 percentage points | 100.0% | +11.15% |

The logistic model's pooled classification AUC was 0.518 for 20 sessions, 0.485 for 126 sessions, and 0.524 for 252 sessions. Values near 0.5 mean the classifier has little ranking separation in this run. The 252-session outcome is a single observation and cannot support a conclusion about long-term performance. The 126-session sample is also too small for a reliable conclusion.

## Looking inside the model

`feature_coefficient_summary.csv` averages the logistic weights across available folds. We standardize inputs before fitting, so each coefficient describes how a one-standard-deviation feature change affects the model log odds, holding the other features fixed. A positive coefficient raises the predicted chance that a stock beats NIFTY 50. This is a model relationship, not evidence that the feature causes future returns. The short-horizon fold weights were directionally consistent for the five largest average absolute weights, but this is only four folds and the AUC remains close to 0.5.

`selected_stock_summary.csv` shows how often each stock appeared in the historical top 10 and its realized average excess return in those periods. For example, HEROMOTOCO, INFY, and POWERGRID were each selected 12 times in the 28 short-horizon periods; their average realized excess returns ranged from about -0.99 to +0.33 percentage points. Repeated selection did not guarantee positive returns.

`strategy_overlap.csv` compares each model portfolio with the momentum portfolio on the same date. The 20-session portfolios shared an average of 0.36 stocks out of 10, so they were meaningfully different strategies. The coefficient, frequency, and overlap files are diagnostics of this historical run, not forecasts for today's picks.

## How to read this

The 20-session comparison is the only horizon with a useful number of simulated periods, and its result is historical evidence for this particular split, feature set, universe reconstruction, and cost assumption. It is not proof that future selections will outperform. The cumulative returns compound only the selected, non-overlapping test periods in this evaluation; they are not a full-period buy-and-hold return or a live trading result.

Several folds are skipped for longer horizons because a complete 50-member group with a full forward label does not fit inside that fold. More historical PIT coverage and more completed test periods are needed before assessing medium- and long-horizon performance. The model is an educational research artifact, not investment advice.
