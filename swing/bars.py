"""Bars for the swing strategy: the 60-minute archive, and 4-hour bars built from it.

TradingView aligns 4-hour bars on US stocks to the regular session: one bar
from 09:30 to 13:30 and one from 13:30 to the 16:00 close (2.5 hours).  A half
day produces only the morning bar.  Each 4-hour bar is stamped with the time
of its first hourly bar, as the chart stamps it.
"""

from __future__ import annotations

import pandas as pd

NY = "America/New_York"
AFTERNOON = 13 * 60 + 30


def load_60m(path: str) -> pd.DataFrame:
    """One symbol's CSV -> open/high/low/close/volume indexed by New York time."""
    d = pd.read_csv(path)
    tcol = "timestamp" if "timestamp" in d.columns else d.columns[0]
    d.index = pd.DatetimeIndex(pd.to_datetime(d.pop(tcol), utc=True)).tz_convert(NY)
    d.columns = [str(c).lower() for c in d.columns]
    return d[["open", "high", "low", "close", "volume"]].sort_index()


def to_4h(bars: pd.DataFrame) -> pd.DataFrame:
    idx = pd.DatetimeIndex(bars.index)
    minutes = idx.hour * 60 + idx.minute
    df = bars.assign(_ts=idx, _day=idx.tz_localize(None).normalize(),
                     _half=(minutes >= AFTERNOON).astype(int))
    out = df.groupby(["_day", "_half"], sort=True).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), ts=("_ts", "first"))
    out.index = pd.DatetimeIndex(out.pop("ts"))
    out.index.name = None
    return out


def resample(bars: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    if timeframe == "60m":
        return bars
    if timeframe == "4h":
        return to_4h(bars)
    raise ValueError(f"unknown timeframe {timeframe!r}")
