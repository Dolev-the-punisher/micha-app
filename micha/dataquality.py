"""Fill daily bars that Yahoo is missing for a symbol (it happens: 2026-09-22 was absent
for HBM / EXTR / GEHC / NXPI / SHOO while SPY and AAPL had it).

A missing day shifts every window the method uses -- the 20-day trend, the 20 / 150
averages, the stage, the support and resistance levels -- so it is rebuilt from the
hourly bars of that session before anything is calculated.
"""

from __future__ import annotations

import pandas as pd

CAL = None                                                # SPY's trading days, cached per run


def trading_days(start, end) -> pd.DatetimeIndex:
    """The sessions the US market actually had, taken from SPY."""
    global CAL
    if CAL is None:
        import yfinance as yf
        spy = yf.Ticker("SPY").history(start=str(pd.Timestamp(start).date()), interval="1d", auto_adjust=False)
        CAL = pd.DatetimeIndex(pd.to_datetime(spy.index).tz_localize(None).normalize())
    return CAL[(CAL >= pd.Timestamp(start)) & (CAL <= pd.Timestamp(end))]


def fill_missing_days(bars: pd.DataFrame, symbol: str, lookback: int = 30) -> pd.DataFrame:
    """Add any session of the last `lookback` days that `bars` is missing, built from 60m bars."""
    if len(bars) < 2:
        return bars
    recent = bars.index[-1] - pd.Timedelta(days=lookback)
    missing = [d for d in trading_days(recent, bars.index[-1]) if d not in bars.index]
    if not missing:
        return bars
    import yfinance as yf
    h = yf.Ticker(symbol).history(start=str(min(missing).date()), end=str((max(missing) + pd.Timedelta(days=1)).date()),
                                  interval="60m", auto_adjust=False, prepost=False)
    if h.empty:
        return bars
    h.index = pd.to_datetime(h.index).tz_convert("America/New_York").tz_localize(None)
    h = h.rename(columns=str.lower)
    rows = {}
    for day in missing:
        d = h[h.index.normalize() == day]
        if len(d):
            rows[day] = {"open": float(d["open"].iloc[0]), "high": float(d["high"].max()),
                         "low": float(d["low"].min()), "close": float(d["close"].iloc[-1]),
                         "volume": float(d["volume"].sum())}
    if not rows:
        return bars
    add = pd.DataFrame.from_dict(rows, orient="index")[list(bars.columns)]
    return pd.concat([bars, add]).sort_index()
