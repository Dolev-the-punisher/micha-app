"""From bars to setups: daily trend, shallow pullback, confirmed break, stop level.

Everything here is known at the close of the trigger bar.  The daily trend and
the gap floor come from completed sessions before the current one; the
same-slot volume average comes from earlier sessions only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sweep.events import eve_mask
from sweep.indicators import pine_atr, pine_sma
from sweep.signals import slot_volume

from .config import SwingConfig

NY = "America/New_York"


def ema(src, length: int) -> np.ndarray:
    """Exponential average, alpha = 2 / (length + 1), seeded with the simple
    mean of the first `length` values."""
    x = np.asarray(src, dtype=float)
    seed = pine_sma(x, length).tolist()
    alpha = 2.0 / (length + 1)
    prev, out = math.nan, []
    for i, v in enumerate(x.tolist()):
        prev = seed[i] if math.isnan(prev) else alpha * v + (1.0 - alpha) * prev
        out.append(prev)
    return np.array(out, dtype=float)


def run_length(flag) -> np.ndarray:
    """How many consecutive True values end at each position."""
    out = np.zeros(len(flag), dtype=np.int64)
    r = 0
    for i, f in enumerate(np.asarray(flag, dtype=bool).tolist()):
        r = r + 1 if f else 0
        out[i] = r
    return out


def daily_trend(close, cfg: SwingConfig) -> np.ndarray:
    """+1 up, -1 down, 0 neither -- per session, at that session's close."""
    c = np.asarray(close, dtype=float)
    sma = pine_sma(c, cfg.trend_sma)
    k = cfg.trend_slope_sessions
    prev = np.full(len(c), np.nan)
    if len(c) > k:
        prev[k:] = sma[:-k]
    with np.errstate(invalid="ignore"):
        up = (c > sma) & (sma > prev)
        down = (c < sma) & (sma < prev)
    return np.where(up, 1, np.where(down, -1, 0)).astype(np.int64)


def gap_floor(session_open, session_close, cfg: SwingConfig) -> np.ndarray:
    """Per session: the chosen quantile of |overnight gap| over the PRIOR
    `gap_floor_sessions` sessions, as a fraction of price."""
    o = np.asarray(session_open, dtype=float)
    c = np.asarray(session_close, dtype=float)
    g = np.full(len(c), np.nan)
    g[1:] = np.abs(o[1:] / c[:-1] - 1.0)
    w = cfg.gap_floor_sessions
    q = pd.Series(g).rolling(w, min_periods=w).quantile(cfg.gap_floor_quantile)
    return q.shift(1).to_numpy(dtype=float)


def weekend_block(session_dates, calendar, max_sessions: int) -> np.ndarray:
    """Per session: True if a trade entered in it would be held across a
    non-trading day before its time stop -- more than one calendar day between
    consecutive trading sessions inside its window.

    `calendar` is the market's trading days (every session in the archive), so
    a day missing from one stock's data is not mistaken for a holiday.  The
    last session is never blocked: what follows it is unknown.
    """
    sess = pd.DatetimeIndex(session_dates)
    cal = pd.DatetimeIndex(calendar if calendar is not None else sess).unique().sort_values()
    big = np.zeros(len(cal), dtype=bool)
    if len(cal) > 1:
        big[:-1] = np.asarray(cal[1:] - cal[:-1]) > np.timedelta64(1, "D")
    block = np.zeros(len(cal), dtype=bool)
    for k in range(max_sessions - 1):
        block[:len(cal) - k] |= big[k:]
    pos = cal.get_indexer(sess)
    out = np.zeros(len(sess), dtype=bool)
    out[pos >= 0] = block[pos[pos >= 0]]
    return out


def setups(o, h, l, c, v, vol_ref, ema_, trend, cfg: SwingConfig) -> dict:
    """Long and short setups on each bar's close, with their stop levels."""
    o, h, l, c, v, vol_ref, ema_ = (np.asarray(x, dtype=float)
                                    for x in (o, h, l, c, v, vol_ref, ema_))
    trend = np.asarray(trend)
    n, kmax = len(c), cfg.pullback_max
    none = np.zeros(n, dtype=bool)
    if n <= kmax + 1:
        return {"long": none, "short": none.copy(), "long_stop": np.full(n, np.nan),
                "short_stop": np.full(n, np.nan), "pullback": np.zeros(n, dtype=np.int64)}

    lower_high = np.zeros(n, dtype=bool)
    lower_high[1:] = h[1:] < h[:-1]
    higher_low = np.zeros(n, dtype=bool)
    higher_low[1:] = l[1:] > l[:-1]
    k_long = np.zeros(n, dtype=np.int64)
    k_long[1:] = run_length(lower_high)[:-1]         # pullback bars ending at b-1
    k_short = np.zeros(n, dtype=np.int64)
    k_short[1:] = run_length(higher_low)[:-1]

    # lowest low / highest high of the j bars before each bar, for j = 1..kmax
    pull_low = np.full((kmax + 1, n), np.nan)
    pull_high = np.full((kmax + 1, n), np.nan)
    for j in range(1, kmax + 1):
        lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
        for i in range(1, j + 1):
            lo[i:] = np.minimum(lo[i:], l[:-i])
            hi[i:] = np.maximum(hi[i:], h[:-i])
        lo[:j], hi[:j] = np.nan, np.nan
        pull_low[j], pull_high[j] = lo, hi

    at = np.arange(n)
    pl = pull_low[np.clip(k_long, 0, kmax), at]
    ph = pull_high[np.clip(k_short, 0, kmax), at]
    ema_prev = np.r_[np.nan, ema_[:-1]]
    h_prev = np.r_[np.nan, h[:-1]]
    l_prev = np.r_[np.nan, l[:-1]]
    with np.errstate(invalid="ignore"):
        vol_ok = v > cfg.vol_mult * vol_ref
        long = (bool(cfg.allow_longs) & (trend == 1)
                & (k_long >= cfg.pullback_min) & (k_long <= kmax)
                & (pl >= ema_prev) & (c > h_prev) & vol_ok)
        short = (bool(cfg.allow_shorts) & (trend == -1)
                 & (k_short >= cfg.pullback_min) & (k_short <= kmax)
                 & (ph <= ema_prev) & (c < l_prev) & vol_ok)
    return {
        "long": long, "short": short,
        "long_stop": np.where(long, np.minimum(pl, l) - cfg.tick, np.nan),
        "short_stop": np.where(short, np.maximum(ph, h) + cfg.tick, np.nan),
        "pullback": np.where(long, k_long, np.where(short, k_short, 0)),
    }


@dataclass
class SwingFeatures:
    index: pd.DatetimeIndex
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    atr: np.ndarray
    ema: np.ndarray
    vol_ref: np.ndarray
    trend: np.ndarray          # the previous session's daily trend, per bar
    gap_floor: np.ndarray      # fraction of price, per bar (from prior sessions)
    session_id: np.ndarray
    last: np.ndarray           # bool: last bar of its session
    session_last: np.ndarray   # bar index of each session's last bar
    long: np.ndarray
    short: np.ndarray
    long_stop: np.ndarray
    short_stop: np.ndarray
    pullback: np.ndarray       # pullback length behind each setup
    ts: np.ndarray             # bar times, ns
    days: pd.DatetimeIndex     # calendar date of each bar
    eve: np.ndarray | None = None
    weekend: np.ndarray | None = None   # entering here would hold over a non-trading day

    @property
    def n(self) -> int:
        return len(self.close)


def features(bars: pd.DataFrame, cfg: SwingConfig, earnings=None,
             calendar=None) -> SwingFeatures:
    """bars: the signal timeframe (already resampled), oldest first.
    earnings: this stock's report times.  calendar: the market's trading days
    (naive dates); defaults to this stock's own sessions."""
    idx = pd.DatetimeIndex(bars.index)
    idx = idx.tz_convert(NY) if idx.tz is not None else idx.tz_localize(NY)
    o, h, l, c, v = (bars[k].to_numpy(dtype=float)
                     for k in ("open", "high", "low", "close", "volume"))
    days = idx.tz_localize(None).normalize()
    sid = pd.factorize(days)[0].astype(np.int64)
    s_open = pd.Series(o).groupby(sid).first().to_numpy(dtype=float)
    s_close = pd.Series(c).groupby(sid).last().to_numpy(dtype=float)
    trend_s = daily_trend(s_close, cfg)
    trend_prev = np.r_[0, trend_s[:-1]].astype(np.int64)
    floor_s = gap_floor(s_open, s_close, cfg)

    atr = pine_atr(h, l, c, cfg.atr_len)
    e = ema(c, cfg.ema_len)
    vol_ref = slot_volume(v, idx, cfg.vol_sessions)
    s = setups(o, h, l, c, v, vol_ref, e, trend_prev[sid], cfg)
    last = np.r_[sid[1:] != sid[:-1], True]
    return SwingFeatures(
        index=idx, open=o, high=h, low=l, close=c, volume=v, atr=atr, ema=e,
        vol_ref=vol_ref, trend=trend_prev[sid], gap_floor=floor_s[sid],
        session_id=sid, last=last, session_last=np.flatnonzero(last),
        long=s["long"], short=s["short"], long_stop=s["long_stop"],
        short_stop=s["short_stop"], pullback=s["pullback"],
        ts=idx.as_unit("ns").asi8, days=days,
        eve=eve_mask(idx, earnings) if cfg.earnings_filter else None,
        weekend=(weekend_block(pd.DatetimeIndex(pd.unique(days)), calendar,
                               cfg.max_sessions)[sid]
                 if cfg.skip_weekend_entries else None))


__all__ = ["ema", "run_length", "daily_trend", "gap_floor", "weekend_block",
           "setups", "SwingFeatures", "features"]
