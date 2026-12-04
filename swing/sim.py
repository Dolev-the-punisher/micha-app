"""Setups to trades: entry at the next open, the stop, the time stop, earnings.

ONE POSITION PER SYMBOL.  A setup on a bar's close sends a market order for the
next bar's open.  While a position is open, new setups are ignored; a setup on
the bar a position exits may open the next one.

PER TRADE, IN ORDER
    entry     refused if the fill bar sits in a report's eve session, or in a
              session whose holding window crosses a weekend or holiday;
              skipped if the open is already through the stop, or the stock
              has no 60-session gap history yet.  Fill = open + slippage.
    risk      max(stop distance, gap floor x fill).  Position size and R both
              use it, so a gap the size of the floor costs about 1R.
    each bar  the stop, at the open if the bar gaps through it (plus slippage),
              otherwise at the stop price when the range reaches it
              the time stop at the close of day `max_sessions`
              at a session's close in a report's eve: close the position
    marks     R at every session close, and the bar path, for portfolio.py

walk() carries one trade from its fill to its exit.  run_symbol() uses it, and
a random-entry control must use it too, so both share one set of exit rules.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from sweep.exits import SymbolRun, Trade, close_trade, mark_open

from .config import SwingConfig
from .signals import SwingFeatures, features


def time_stop_bar(f: SwingFeatures, t: int, cfg: SwingConfig) -> int:
    """The bar whose close ends a trade filled on bar t; -1 if past the data."""
    target = int(f.session_id[t]) + cfg.max_sessions - 1
    return int(f.session_last[target]) if target < len(f.session_last) else -1


def stop_fill(d: int, stop: float, o: float, h: float, l: float, slip: float):
    if d > 0:
        if o <= stop:
            return o - slip
        if l <= stop:
            return stop - slip
    else:
        if o >= stop:
            return o + slip
        if h >= stop:
            return stop + slip
    return None


def open_trade(f: SwingFeatures, cfg: SwingConfig, symbol: str, d: int,
               stop: float, signal_bar: int, t: int):
    """(Trade, None) or (None, why it was skipped)."""
    fill = float(f.open[t]) + d * cfg.slippage
    dist = d * (fill - stop)
    if not dist > 0:
        return None, "gapped_through_stop"
    floor = float(f.gap_floor[t])
    if not math.isfinite(floor):
        return None, "no_gap_history"
    risk = max(dist, floor * fill)
    return Trade(symbol=symbol, direction=d, signal_bar=signal_bar, entry_bar=t,
                 entry_price=fill, qty=1.0, stop=stop, target=math.nan,
                 anchor=fill, atr=float(f.atr[signal_bar]), risk=risk,
                 commission=cfg.commission_per_share + fill * cfg.commission_pct / 100.0,
                 entry_time=f.index[t], live_stop=stop), None


def walk(tr: Trade, t0: int, f: SwingFeatures, cfg: SwingConfig,
         record: bool = True) -> Trade:
    """Carry a trade from its fill on bar t0 to its exit."""
    d, slip, n = tr.direction, cfg.slippage, f.n
    end = time_stop_bar(f, t0, cfg)
    for t in range(t0, n):
        if record:
            tr.bars.append((int(f.ts[t]), float(f.open[t]), float(f.close[t])))
        when = f.index[t]
        px = stop_fill(d, tr.live_stop, float(f.open[t]), float(f.high[t]),
                       float(f.low[t]), slip)
        if px is not None:
            return close_trade(tr, t, px, "stop", cfg, when)
        if t == end:
            return close_trade(tr, t, float(f.close[t]) - d * slip, "time", cfg, when)
        if f.last[t]:
            if cfg.earnings_filter and f.eve is not None and f.eve[t]:
                return close_trade(tr, t, float(f.close[t]) - d * slip,
                                   "earnings", cfg, when)
            tr.marks.append((f.days[t], d * (float(f.close[t]) - tr.entry_price)
                             / tr.risk))
    return mark_open(tr, n - 1, float(f.close[n - 1]), f.index[n - 1])


def run_symbol(bars, cfg: SwingConfig, symbol: str = "", earnings=None,
               f: SwingFeatures | None = None) -> SymbolRun:
    """bars: the signal timeframe, already resampled.  Pass `f` to reuse features."""
    if f is None:
        f = features(bars, cfg, earnings)
    trades, skipped = [], Counter()
    n, t = f.n, 0
    while t < n - 1:
        d = 1 if f.long[t] else (-1 if f.short[t] else 0)
        if d == 0:
            t += 1
            continue
        entry = t + 1
        if cfg.earnings_filter and f.eve is not None and f.eve[entry]:
            skipped["earnings_eve"] += 1
            t = entry
            continue
        if cfg.skip_weekend_entries and f.weekend is not None and f.weekend[entry]:
            skipped["weekend"] += 1
            t = entry
            continue
        stop = float(f.long_stop[t] if d > 0 else f.short_stop[t])
        tr, why = open_trade(f, cfg, symbol, d, stop, t, entry)
        if tr is None:
            skipped[why] += 1
            t = entry
            continue
        walk(tr, entry, f, cfg)
        trades.append(tr)
        t = tr.exit_bar
    return SymbolRun(symbol, cfg, trades, dict(skipped), 0.0)


__all__ = ["time_stop_bar", "stop_fill", "open_trade", "walk", "run_symbol"]
