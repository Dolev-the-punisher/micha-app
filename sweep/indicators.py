"""Pine Script's built-in indicators, reproduced bar for bar.

Checking the port against a TradingView export only works if every input is
the number TradingView computed.  These follow Pine's own definitions, which
differ from the textbook ones in ways that move a backtest:

    ta.tr(true)  high - low on the first bar, where there is no previous
                 close; otherwise max(high - low, |high - close[1]|,
                 |low - close[1]|)
    ta.rma       Wilder's average SEEDED WITH A SIMPLE MEAN of the first
                 `length` values.  pandas' ewm(alpha=1/length) seeds with the
                 first value instead, and disagrees for hundreds of bars.
    ta.atr       ta.rma(ta.tr(true), length)
    ta.sma       mean of the last `length` values; na until there are that
                 many, and na while any of them is na

RMA is recursive, so its value on any bar depends on where the series began,
and TradingView begins at the first bar loaded on the chart.  To reproduce its
ATR, run on exactly the bars the chart export contains.  A longer archive of
the same symbol gives a different -- more converged -- ATR.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def pine_tr(high, low, close) -> np.ndarray:
    """ta.tr(true)."""
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    close = np.asarray(close, dtype=float)
    rng = high - low
    if len(rng) == 0:
        return rng
    prev_close = np.concatenate(([np.nan], close[:-1]))
    prev_high = np.concatenate(([np.nan], high[:-1]))
    tr = np.maximum(rng, np.maximum(np.abs(high - prev_close),
                                    np.abs(low - prev_close)))
    first = np.isnan(prev_high)            # Pine tests na(high[1])
    tr[first] = rng[first]
    return tr


def pine_sma(src, length: int) -> np.ndarray:
    """ta.sma."""
    if length < 1:
        raise ValueError(f"length must be >= 1, got {length}")
    x = np.asarray(src, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) >= length:
        out[length - 1:] = sliding_window_view(x, length).mean(axis=1)
    return out


def pine_rma(src, length: int) -> np.ndarray:
    """ta.rma, from Pine's published implementation:

        sum := na(sum[1]) ? ta.sma(src, length)
                          : alpha * src + (1 - alpha) * nz(sum[1])
    """
    x = np.asarray(src, dtype=float)
    seed = pine_sma(x, length).tolist()
    alpha = 1.0 / length
    prev = math.nan
    out = []
    for i, v in enumerate(x.tolist()):
        prev = seed[i] if math.isnan(prev) else alpha * v + (1.0 - alpha) * prev
        out.append(prev)
    return np.array(out, dtype=float)


def pine_atr(high, low, close, length: int = 14) -> np.ndarray:
    """ta.atr(length)."""
    return pine_rma(pine_tr(high, low, close), length)
