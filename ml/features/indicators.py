"""Technical indicators calculated from prices available on each date."""

from __future__ import annotations

import numpy as np
import pandas as pd


def trailing_return(close: pd.Series, window: int) -> pd.Series:
    """Close-to-close return over ``window`` prior trading sessions."""
    if window <= 0:
        raise ValueError("window must be a positive integer")
    return close.div(close.shift(window)).sub(1)


def annualized_realized_volatility(close: pd.Series, window: int) -> pd.Series:
    """Annualized standard deviation of trailing daily returns."""
    if window <= 1:
        raise ValueError("volatility window must be greater than one")
    daily_returns = close.pct_change(fill_method=None)
    return daily_returns.rolling(window=window, min_periods=window).std(ddof=1) * np.sqrt(252)


def moving_average_distance(close: pd.Series, window: int) -> pd.Series:
    """Relative distance between the current close and its trailing average."""
    if window <= 0:
        raise ValueError("window must be a positive integer")
    average = close.rolling(window=window, min_periods=window).mean()
    return close.div(average).sub(1)


def relative_strength_index(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder-style relative strength index using exponentially smoothed moves."""
    if window <= 0:
        raise ValueError("RSI window must be a positive integer")
    delta = close.diff()
    average_gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    average_loss = -delta.clip(upper=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    relative_strength = average_gain.div(average_loss.where(average_loss.ne(0)))
    rsi = 100 - (100 / (1 + relative_strength))
    rsi = rsi.mask(average_loss.eq(0) & average_gain.gt(0), 100)
    return rsi
