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
