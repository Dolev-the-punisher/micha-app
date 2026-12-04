"""Trend-matched random-entry control: does the trigger beat holding a trending stock?

For every real trade, one draw opens a trade that keeps everything except the
choice of stock:

    same fill bar and direction
    a random stock whose daily trend on its signal bar points the same way,
        and that the strategy would be allowed to enter on that bar: not in a
        report's eve, not in a weekend-spanning session, with 60 sessions of
        gap history
    the same stop distance in ATR (the new stock's ATR on its signal bar), the
        same gap-aware sizing, time stop, earnings exit and costs -- carried by
        swing.sim.walk, the function the strategy itself uses

So it asks: at that moment, did the pullback-and-breakout pick a better
trending stock than a random trending stock would have been?  Whatever a
plain trend premium is worth, both sides get it.

Before any draw, every real trade is re-walked from its fill and must
reproduce its exit bar, price, reason and R.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sweep.exits import Trade

from .config import SwingConfig
from .sim import walk


@dataclass
class Panel:
    symbols: list
    feats: list
    keys: dict          # direction -> (sorted fill times ns, symbol index, bar index)


def build_panel(feats_by_symbol: dict, cfg: SwingConfig) -> Panel:
    symbols = sorted(feats_by_symbol)
    parts = {1: ([], [], []), -1: ([], [], [])}
    for i, s in enumerate(symbols):
        f = feats_by_symbol[s]
        ok = np.zeros(f.n, dtype=bool)
        ok[1:] = np.isfinite(f.atr[:-1]) & (f.atr[:-1] > 0)
        ok &= np.isfinite(f.gap_floor)
        if cfg.earnings_filter and f.eve is not None:
            ok &= ~f.eve
        if cfg.skip_weekend_entries and f.weekend is not None:
            ok &= ~f.weekend
        for d in (1, -1):
            trend_ok = np.zeros(f.n, dtype=bool)
            trend_ok[1:] = f.trend[:-1] == d            # trend on the signal bar
            t = np.flatnonzero(ok & trend_ok)
            parts[d][0].append(f.ts[t])
            parts[d][1].append(np.full(len(t), i, dtype=np.int32))
            parts[d][2].append(t.astype(np.int32))
    keys = {}
    for d, (K, S, B) in parts.items():
        k = np.concatenate(K) if K else np.zeros(0, dtype=np.int64)
        order = np.argsort(k, kind="stable")
        keys[d] = (k[order], np.concatenate(S)[order], np.concatenate(B)[order])
    return Panel(symbols, [feats_by_symbol[s] for s in symbols], keys)


def _copy_entry(tr: Trade, cfg: SwingConfig) -> Trade:
    return Trade(symbol=tr.symbol, direction=tr.direction, signal_bar=tr.signal_bar,
                 entry_bar=tr.entry_bar, entry_price=tr.entry_price, qty=tr.qty,
                 stop=tr.stop, target=tr.target, anchor=tr.anchor, atr=tr.atr,
                 risk=tr.risk,
                 commission=cfg.commission_per_share
                 + tr.entry_price * cfg.commission_pct / 100.0,
                 entry_time=tr.entry_time, live_stop=tr.stop)


def rewalk_check(runs, feats_by_symbol: dict, cfg: SwingConfig):
    """(identical, total): real trades reproduced by walk() from their fill."""
    same = total = 0
    for run in runs:
        f = feats_by_symbol[run.symbol]
        for tr in run.trades:
            copy = walk(_copy_entry(tr, cfg), tr.entry_bar, f, cfg, record=False)
            total += 1
            same += int(copy.exit_bar == tr.exit_bar and copy.reason == tr.reason
                        and copy.exit_price == tr.exit_price and copy.r == tr.r)
    return same, total


def draw_once(real: list, spans: list, panel: Panel, cfg: SwingConfig, rng) -> list:
    out = []
    for tr, (lo, hi) in zip(real, spans):
        if hi <= lo:
            continue
        d = tr.direction
        _, sym, bar = panel.keys[d]
        j = lo + int(rng.integers(hi - lo))
        i, t = int(sym[j]), int(bar[j])
        f = panel.feats[i]
        a = float(f.atr[t - 1])
        dist = abs(tr.entry_price - tr.stop) / tr.atr * a
        fill = float(f.open[t]) + d * cfg.slippage
        stop = fill - d * dist
        ctr = Trade(symbol=panel.symbols[i], direction=d, signal_bar=t - 1,
                    entry_bar=t, entry_price=fill, qty=1.0, stop=stop,
                    target=math.nan, anchor=fill, atr=a,
                    risk=max(dist, float(f.gap_floor[t]) * fill),
                    commission=cfg.commission_per_share
                    + fill * cfg.commission_pct / 100.0,
                    entry_time=f.index[t], live_stop=stop)
        out.append(walk(ctr, t, f, cfg, record=False))
    return out


@dataclass
class ControlResult:
    draws: int
    real_R: float
    R: np.ndarray           # mean net R per trade, one per draw
    p_value: float          # share of draws with mean R >= the real one
    rewalk: tuple           # (identical, total)
    unmatched: int          # real trades with no eligible stock at their bar

    @property
    def passes(self) -> bool:
        return self.p_value <= 0.025


def random_entry_control(runs, feats_by_symbol: dict, cfg: SwingConfig,
                         draws: int = 500, seed: int = 0,
                         panel: Panel | None = None) -> ControlResult:
    panel = panel or build_panel(feats_by_symbol, cfg)
    real = [t for r in runs for t in r.trades
            if t.risk > 0 and np.isfinite(t.r) and t.atr > 0]
    spans = []
    for tr in real:
        k = panel.keys[tr.direction][0]
        ns = int(pd.Timestamp(tr.entry_time).as_unit("ns").value)
        spans.append((int(np.searchsorted(k, ns, "left")),
                      int(np.searchsorted(k, ns, "right"))))
    unmatched = sum(1 for lo, hi in spans if hi <= lo)
    rewalk = rewalk_check(runs, feats_by_symbol, cfg)
    rng = np.random.default_rng(seed)
    Rs = np.zeros(draws)
    for k in range(draws):
        ctr = draw_once(real, spans, panel, cfg, rng)
        Rs[k] = float(np.mean([t.r for t in ctr])) if ctr else np.nan
    real_R = float(np.mean([t.r for t in real])) if real else np.nan
    return ControlResult(draws, real_R, Rs, float(np.mean(Rs >= real_R)),
                         rewalk, unmatched)


__all__ = ["Panel", "build_panel", "rewalk_check", "draw_once", "ControlResult",
           "random_entry_control"]
