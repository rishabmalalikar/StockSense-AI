# Target and baseline design

## Prediction target

At an as-of date `t`, for stock `i` and horizon `h` benchmark trading sessions:

- Stock forward return: `close(i, t+h) / close(i, t) - 1`
- NIFTY 50 forward return: `close(NIFTY 50, t+h) / close(NIFTY 50, t) - 1`
- Forward excess return: stock forward return minus NIFTY 50 forward return
- Binary target: `1` if forward excess return is positive, otherwise `0`

The configured horizons are 20, 126, and 252 trading sessions. Target dates follow the NIFTY 50 trading calendar. An observation is omitted when a complete future horizon is unavailable or either stock endpoint was forward-filled during cleaning.

## Baseline feature and evaluation

The baseline score is trailing stock return minus trailing NIFTY 50 return over the same horizon, ending on the as-of date. It ranks eligible stocks using only prices known at that date. For evaluation, the earliest 70% of benchmark dates provide historical context and the later 30% are held out. The top 10 stocks are equally weighted and held for the horizon; rebalance dates are spaced by the horizon so evaluated holding periods do not overlap.

Reported performance is gross of brokerage, taxes, slippage, and market impact. This first baseline uses the current NIFTY 50 membership history, which creates survivorship bias. Long-horizon evaluation has only a few non-overlapping periods in the current dataset. Neither the baseline nor its historical selections are live recommendations.

## Learning sequence

Use the baseline as the reference point. Add explainable features next, then train and evaluate a model using the same forward targets and time-ordered split. A model should only be considered useful if it improves on the baseline on held-out dates and remains useful after realistic trading costs.

## Explainable input features

- `momentum_excess_20`, `momentum_excess_126`, `momentum_excess_252`: trailing stock return minus NIFTY 50 return over the same sessions.
- `volatility_20`, `volatility_60`: annualized standard deviation of trailing daily returns.
- `relative_volatility_20`: stock 20-session volatility divided by NIFTY 50 20-session volatility.
- `sma_distance_20`, `sma_distance_50`, `sma_distance_200`: current close divided by its trailing simple moving average, minus 1.
- `rsi_14`: 14-session relative strength index on a 0–100 scale.

Each feature is calculated with data available on the as-of date. Future return columns are labels for training/evaluation only and must never be included in model inputs. Rows without a complete trailing feature window are omitted.

## First classifier experiment

The first model is a `StandardScaler` plus logistic regression pipeline, trained separately for each horizon. The split uses the earliest 70% of benchmark dates for training and the later 30% for testing. A training row is purged if its forward target ends on or after the test start date. The ten feature columns are the momentum, volatility, moving-average distance, and RSI inputs above.

| Horizon | Held-out ROC AUC | Model mean top-10 excess | Momentum baseline mean excess | Holding periods |
| ---: | ---: | ---: | ---: | ---: |
| 20 sessions | 0.493 | 0.91 pp | 1.00 pp | 40 |
| 126 sessions | 0.527 | 10.12 pp | 12.77 pp | 6 |
| 252 sessions | 0.513 | 22.52 pp | 30.11 pp | 3 |

The classifier's mean top-10 excess return is below the momentum baseline at each horizon. The ROC AUC values are near 0.5. This single experiment gives no reason to use the classifier for recommendations. Results are gross of costs; the mid- and long-horizon samples are especially small.

## Walk-forward evaluation and cost assumptions

The expanding-window notebook begins with 60% of benchmark dates for training and evaluates four consecutive 10% folds. For each fold, training rows are purged unless their target end date is strictly before the fold start. Test labels are kept only when their target end date falls inside that fold. The training window expands with each fold.

At each rebalance, the model and momentum baseline each hold an equal-weight top 10 for the horizon, using the same candidate rows and dates. One-way turnover is half the sum of absolute weight changes. The estimated transaction cost is two times one-way turnover times configured per-side brokerage/tax plus slippage; initial entry and final liquidation are charged. Current settings are 0.10% brokerage/tax and 0.05% slippage per side. NIFTY 50 is treated as passive and incurs no modeled costs.

| Horizon | Folds | Holding periods | Model net excess | Momentum net excess | Model ROC AUC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 sessions | 4 | 52 | 0.61 pp | 0.85 pp | 0.488 |
| 126 sessions | 4 | 8 | 8.66 pp | 6.76 pp | 0.523 |
| 252 sessions | 4 | 4 | 22.84 pp | 26.12 pp | 0.544 |

The classifier's net mean excess return is higher than the momentum baseline only at 126 sessions. There are only 8 mid-horizon and 4 long-horizon holding periods, so those estimates are unstable. Transaction costs are simplified, survivorship bias remains, and the NIFTY comparison is gross. These results are not suitable for direct UI recommendations.
