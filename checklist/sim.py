"""Checklist setups to trades: next-open entry, SL, TP1/TP2, time stop, earnings.

ONE SETUP PER STOCK AT A TIME.  Each setup is two equal legs that share one
entry and one stop:
    leg 1  exits at TP1 = entry + tp1_r x stop distance
    leg 2  exits at TP2 = entry + tp2_r x stop distance; the day after TP1
           fills, its stop moves to the entry price

PER DAY, FOR EACH OPEN LEG
    the open through the stop -> filled at the open, less slippage
    the open through the target -> filled at the open (a limit: no slippage)
    the range reaching the stop -> filled at the stop, less slippage; if the
        range also reaches the target, the stop is taken to come first
    the range reaching the target -> filled at the target
then, for whatever is still open: the close of day max_hold, or of a report's
eve, closes it.

ENTRY
    signal on day t's close, on a stock in the index that day, inside the
    test period; market order at day t+1's open.  Refused if t+1 is a report's
    eve; skipped if that open is already through the stop or the stock lacks
    60 days of gap history.  Risk = max(stop distance, gap floor x fill);
    each leg carries half of it.

walk_setup() carries one setup from its fill to the last leg's exit;
run_symbol() uses it, and so does the random-entry control.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sweep.events import eve_mask
from sweep.exits import SymbolRun, Trade, close_trade, mark_open
from swing.signals import gap_floor

from .config import ChecklistConfig
from .rules import evaluate

NY = "America/New_York"


@dataclass
class DailyFeatures:
    index: pd.DatetimeIndex        # naive session dates
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    atr: np.ndarray
    gap_floor: np.ndarray
    member: np.ndarray
    long: np.ndarray
    short: np.ndarray
    stop_long: np.ndarray
    stop_short: np.ndarray
    score: np.ndarray
    votes: dict
    ts: np.ndarray                 # ns, for the book
    stamp: pd.DatetimeIndex        # New York dates, for trade records
    eve: np.ndarray | None = None
    signal_ok: np.ndarray | None = None
    tp1_long: np.ndarray | None = None      # price targets, for rule sets that set them
    tp2_long: np.ndarray | None = None
    tp1_short: np.ndarray | None = None
    tp2_short: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.close)


def features(bars: pd.DataFrame, cfg: ChecklistConfig, member=None,
             earnings=None) -> DailyFeatures:
    """bars: daily OHLCV indexed by date.  member: bool Series by date."""
    idx = pd.DatetimeIndex(bars.index)
    if idx.tz is not None:
        idx = idx.tz_convert(NY).tz_localize(None)
    idx = idx.normalize()
    stamp = idx.tz_localize(NY)
    o, h, l, c, v = (bars[k].to_numpy(dtype=float)
                     for k in ("open", "high", "low", "close", "volume"))
    ev = evaluate(o, h, l, c, v, cfg)
    mem = (np.ones(len(c), dtype=bool) if member is None else
           pd.Series(member).reindex(idx, fill_value=False).to_numpy(dtype=bool))
    return DailyFeatures(
        index=idx, open=o, high=h, low=l, close=c, atr=ev["atr"],
        gap_floor=gap_floor(o, c, cfg), member=mem, long=ev["long"],
        short=ev["short"], stop_long=ev["stop_long"], stop_short=ev["stop_short"],
        score=ev["score"], votes=ev["votes"], ts=stamp.as_unit("ns").asi8,
        stamp=stamp, eve=eve_mask(stamp, earnings) if cfg.earnings_filter else None)


def day_exit(d: int, stop: float, target: float, o: float, h: float, l: float,
             slip: float):
    if d > 0:
        if o <= stop:
            return o - slip, "stop"
        if o >= target:
            return o, "target"
        if l <= stop:
            return stop - slip, "stop"
        if h >= target:
            return target, "target"
    else:
        if o >= stop:
            return o + slip, "stop"
        if o <= target:
            return o, "target"
        if h >= stop:
            return stop + slip, "stop"
        if l <= target:
            return target, "target"
    return None


def make_legs(symbol: str, d: int, fill: float, stop: float, risk: float,
              atr: float, signal_bar: int, t: int, when, cfg: ChecklistConfig,
              targets: tuple | None = None) -> list:
    """Two half-size legs.  targets: (TP1, TP2) prices; default tp1_r / tp2_r
    times the stop distance."""
    dist = d * (fill - stop)
    goals = targets if targets is not None else (fill + d * cfg.tp1_r * dist,
                                                 fill + d * cfg.tp2_r * dist)
    legs = []
    for leg, goal in ((1, goals[0]), (2, goals[1])):
        tr = Trade(symbol=symbol, direction=d, signal_bar=signal_bar, entry_bar=t,
                   entry_price=fill, qty=0.5, stop=stop, target=float(goal),
                   anchor=fill, atr=atr, risk=risk,
                   commission=0.5 * (cfg.commission_per_share
                                     + fill * cfg.commission_pct / 100.0),
                   entry_time=when, live_stop=stop)
        tr.leg = leg
        legs.append(tr)
    return legs


def open_setup(f: DailyFeatures, cfg: ChecklistConfig, symbol: str, d: int,
               stop: float, signal_bar: int, t: int, targets: tuple | None = None):
    """(legs, None) or (None, why it was skipped)."""
    fill = float(f.open[t]) + d * cfg.slippage
    dist = d * (fill - stop)
    if not dist > 0:
        return None, "gapped_through_stop"
    if targets is not None and not d * (targets[0] - fill) > 0:
        return None, "gapped_past_target"
    floor = float(f.gap_floor[t])
    if not math.isfinite(floor):
        return None, "no_gap_history"
    return make_legs(symbol, d, fill, stop, max(dist, floor * fill),
                     float(f.atr[signal_bar]), signal_bar, t, f.stamp[t], cfg,
                     targets), None


def walk_setup(legs: list, t0: int, f: DailyFeatures, cfg: ChecklistConfig,
               record: bool = True) -> list:
    d, slip, n = legs[0].direction, cfg.slippage, f.n
    end = t0 + cfg.max_hold - 1
    live, to_entry = list(legs), False
    for t in range(t0, n):
        o, h, l, c = (float(f.open[t]), float(f.high[t]), float(f.low[t]),
                      float(f.close[t]))
        when = f.stamp[t]
        if to_entry:
            for tr in live:
                tr.live_stop, tr.be_moved = tr.anchor, True
            to_entry = False
        still = []
        for tr in live:
            if record:
                tr.bars.append((int(f.ts[t]), o, c))
            hit = day_exit(d, tr.live_stop, tr.target, o, h, l, slip)
            if hit is None:
                still.append(tr)
                continue
            close_trade(tr, t, hit[0], hit[1], cfg, when)
            if hit[1] == "target" and tr.leg == 1 and cfg.breakeven_after_tp1:
                to_entry = True
        live = still
        if not live:
            return legs
        why = None
        if t == end:
            why = "time"
        elif cfg.earnings_filter and f.eve is not None and f.eve[t]:
            why = "earnings"
        if why:
            for tr in live:
                close_trade(tr, t, c - d * slip, why, cfg, when)
            return legs
        for tr in live:
            tr.marks.append((f.index[t], d * (c - tr.entry_price) / tr.risk))
    for tr in live:
        mark_open(tr, n - 1, float(f.close[n - 1]), f.stamp[n - 1])
    return legs


def run_symbol(bars, cfg: ChecklistConfig, symbol: str = "", member=None,
               earnings=None, f: DailyFeatures | None = None) -> SymbolRun:
    if f is None:
        f = features(bars, cfg, member, earnings)
    ok = np.ones(f.n, dtype=bool) if f.signal_ok is None else f.signal_ok
    trades, skipped = [], Counter()
    t, n = 0, f.n
    while t < n - 1:
        d = 1 if f.long[t] else (-1 if f.short[t] else 0)
        if d == 0 or not ok[t] or not f.member[t]:
            t += 1
            continue
        entry = t + 1
        if cfg.earnings_filter and f.eve is not None and f.eve[entry]:
            skipped["earnings_eve"] += 1
            t = entry
            continue
        stop = float(f.stop_long[t] if d > 0 else f.stop_short[t])
        targets = None
        if f.tp1_long is not None:
            targets = ((float(f.tp1_long[t]), float(f.tp2_long[t])) if d > 0
                       else (float(f.tp1_short[t]), float(f.tp2_short[t])))
        legs, why = open_setup(f, cfg, symbol, d, stop, t, entry, targets)
        if legs is None:
            skipped[why] += 1
            t = entry
            continue
        walk_setup(legs, entry, f, cfg)
        trades.extend(legs)
        t = max(tr.exit_bar for tr in legs)
    return SymbolRun(symbol, cfg, trades, dict(skipped), 0.0)


def setups(trades: list) -> list:
    """Group legs into setups: [(symbol, entry_bar, direction, R, legs)].
    R per setup is the mean of its legs' R (the legs are equal halves)."""
    groups = {}
    for tr in trades:
        groups.setdefault((tr.symbol, tr.entry_bar), []).append(tr)
    return [(s, b, legs[0].direction, float(np.mean([x.r for x in legs])), legs)
            for (s, b), legs in sorted(groups.items(), key=lambda kv: (kv[1][0].entry_time, kv[0][0]))]


__all__ = ["DailyFeatures", "features", "day_exit", "make_legs", "open_setup",
           "walk_setup", "run_symbol", "setups"]
