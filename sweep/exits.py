"""Orders to trades: TradingView's broker emulator, and the clean simulation.

ONE LOOP PER SYMBOL, IN TRADINGVIEW'S ORDER
    1. the entry placed at the previous close fills at this bar's open
    2. exit orders are resolved along the bar's intrabar path
    3. the script runs at the close: the entry block (only while flat), then
       the breakeven block (only while in a position), which moves the stop
       from the NEXT bar on

FILL RULES (TradingView's strategy documentation)
    market orders          the next bar's open, plus slippage against you
    stop and limit orders  at their price when the path crosses it; at the
                           OPEN if the bar gaps past it
    slippage               market and stop fills only; limits get none
    limit orders           fill on touch (backtest_fill_limits_assumption = 0)
    intrabar path          open nearer the high: open-high-low-close;
                           open nearer the low: open-low-high-close
    commission             a percentage of each fill's value, entry and exit
    percent-of-equity      equity x 10%, rounded down to whole shares; a
                           quantity below one share skips the trade

CLEAN MODE
    - stop, target and breakeven are priced off the actual fill.  A fill that
      has already gone through the stop, or leaves less than min_risk_atr of
      room, is skipped.
    - when one bar's range holds both the stop and the target, the stop is
      assumed to have come first
    - one share per trade: R net of $0.0035/share each side, marked at every
      session close so portfolio.py can carry overnight positions honestly

Managing an open position -- exit checks, breakeven, daily marks -- lives in
module-level helpers, so the random-entry control (control.py) carries its
trades with exactly the code the strategy uses.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import SweepConfig
from .signals import Features, Order, decider, features, trade_levels


@dataclass
class Trade:
    symbol: str
    direction: int
    signal_bar: int
    entry_bar: int
    entry_price: float
    qty: float
    stop: float            # initial stop
    target: float
    anchor: float          # the price stop/target/breakeven were computed from
    atr: float             # ATR on the signal bar
    risk: float            # per share, anchor to initial stop
    exit_bar: int = -1
    exit_price: float = math.nan
    reason: str = "open"   # stop | target | breakeven | session_close | open
    be_moved: bool = False
    commission: float = 0.0
    pnl: float = math.nan  # dollars (pine) or dollars per share (clean)
    r: float = math.nan    # net of costs, per share of risk
    entry_time: pd.Timestamp | None = None
    exit_time: pd.Timestamp | None = None
    marks: list = field(default_factory=list)   # (day, R at that session close)
    live_stop: float = math.nan                  # moves to the anchor at breakeven
    bars: list = field(default_factory=list)     # (ts ns, open, close) per bar held


@dataclass
class SymbolRun:
    symbol: str
    cfg: SweepConfig
    trades: list
    skipped: dict
    final_equity: float
    trace: pd.DataFrame | None = None

    def frame(self) -> pd.DataFrame:
        cols = [k for k in Trade.__dataclass_fields__ if k not in ("marks", "bars")]
        return pd.DataFrame([{k: getattr(t, k) for k in cols}
                             for t in self.trades], columns=cols)


# ----------------------------------------------------------------------
def _walk(path, d, stop, limit, slip):
    """First exit along a price path.  Returns (fill, "stop"|"target") or None."""
    p0 = path[0]
    if d > 0:
        if p0 <= stop:
            return p0 - slip, "stop"
        if p0 >= limit:
            return p0, "target"
    else:
        if p0 >= stop:
            return p0 + slip, "stop"
        if p0 <= limit:
            return p0, "target"
    for a, b in zip(path, path[1:]):
        if b < a:                                   # falling
            if d > 0 and b <= stop:
                return stop - slip, "stop"
            if d < 0 and b <= limit:
                return limit, "target"
        elif b > a:                                 # rising
            if d > 0 and b >= limit:
                return limit, "target"
            if d < 0 and b >= stop:
                return stop + slip, "stop"
    return None


def resolve_exit(o, h, l, c, d, stop, limit, cfg: SweepConfig):
    """Does this bar hit the position's stop or target, and at what fill?"""
    slip = cfg.slippage
    if cfg.path_rule == "tradingview":
        up, down = h - o, o - l
        high_first = up < down or (up == down and cfg.path_tie == "high_first")
        path = (o, h, l, c) if high_first else (o, l, h, c)
        return _walk(path, d, stop, limit, slip)
    # stop_first: gaps at the open still fill at the open
    if d > 0:
        if o <= stop:
            return o - slip, "stop"
        if o >= limit:
            return o, "target"
        if l <= stop:
            return stop - slip, "stop"
        if h >= limit:
            return limit, "target"
    else:
        if o >= stop:
            return o + slip, "stop"
        if o <= limit:
            return o, "target"
        if h >= stop:
            return stop + slip, "stop"
        if l <= limit:
            return limit, "target"
    return None


def _breakeven_trigger(anchor, target, pct, d):
    """The script's triggerLvl, with its own operand order for each side."""
    if d > 0:
        return anchor + (target - anchor) * (pct / 100.0)
    return anchor - (anchor - target) * (pct / 100.0)


# ----------------------------------------------------------------------
# managing one open position -- shared by the strategy loop and control.py
def close_trade(tr: Trade, t: int, price: float, reason: str,
                cfg: SweepConfig, when=None) -> Trade:
    d, q = tr.direction, tr.qty
    tr.exit_bar, tr.exit_price, tr.exit_time = t, price, when
    tr.reason = "breakeven" if (reason == "stop" and tr.be_moved) else reason
    tr.commission += q * price * cfg.commission_pct / 100.0 \
        + q * cfg.commission_per_share
    tr.pnl = d * (price - tr.entry_price) * q - tr.commission
    tr.r = ((d * (price - tr.entry_price) - tr.commission / q) / tr.risk
            if tr.risk > 0 else math.nan)
    return tr


def mark_open(tr: Trade, t: int, price: float, when=None) -> Trade:
    """A trade still open when the data ends: valued at the last close, net of
    the entry's costs only, reason left as "open"."""
    d, q = tr.direction, tr.qty
    tr.exit_bar, tr.exit_price, tr.exit_time = t, price, when
    tr.pnl = d * (price - tr.entry_price) * q - tr.commission
    tr.r = ((d * (price - tr.entry_price) - tr.commission / q) / tr.risk
            if tr.risk > 0 else math.nan)
    return tr


def exit_on_bar(tr: Trade, t: int, entered: bool, o, h, l, c,
                cfg: SweepConfig):
    """Stop or target on bar t: (fill, reason), or None."""
    if entered and not cfg.exit_on_entry_bar:
        return None
    return resolve_exit(o[t], h[t], l[t], c[t], tr.direction, tr.live_stop,
                        tr.target, cfg)


def end_of_bar(tr: Trade, t: int, h, l, c, is_last: bool, day,
               cfg: SweepConfig) -> None:
    """The close-of-bar work on a position still open: the breakeven block
    (effective from the next bar), then the session-close mark."""
    if cfg.use_breakeven and not tr.be_moved:
        trig = _breakeven_trigger(tr.anchor, tr.target, cfg.breakeven_at_pct,
                                  tr.direction)
        if (h[t] >= trig) if tr.direction > 0 else (l[t] <= trig):
            tr.live_stop, tr.be_moved = tr.anchor, True
    if is_last and tr.risk > 0:
        tr.marks.append((day, tr.direction * (c[t] - tr.entry_price) / tr.risk))


def forced_exit(t: int, last, eve, cfg: SweepConfig):
    """Why a position must be closed at bar t's close whatever its orders say
    -- "earnings" or "session_close" -- or None."""
    if not last[t]:
        return None
    if cfg.earnings_filter and eve is not None and eve[t]:
        return "earnings"
    if cfg.flat_at_close:
        return "session_close"
    return None


def walk_trade(tr: Trade, t0: int, o, h, l, c, last, days, index,
               cfg: SweepConfig, eve=None, ts=None) -> Trade:
    """Carry one trade from its fill on bar t0 to its exit, exactly as the
    strategy loop would with nothing else happening.  Pass `ts` (bar times in
    ns) to record the bar path portfolio.py resizes against."""
    n = len(c)
    for t in range(t0, n):
        if ts is not None:
            tr.bars.append((int(ts[t]), float(o[t]), float(c[t])))
        hit = exit_on_bar(tr, t, t == t0, o, h, l, c, cfg)
        when = index[t] if index is not None else None
        if hit is not None:
            return close_trade(tr, t, hit[0], hit[1], cfg, when)
        why = forced_exit(t, last, eve, cfg)
        if why is not None:
            return close_trade(tr, t, float(c[t]) - tr.direction * cfg.slippage,
                               why, cfg, when)
        end_of_bar(tr, t, h, l, c, bool(last[t]), days[t], cfg)
    return mark_open(tr, n - 1, float(c[n - 1]),
                     index[n - 1] if index is not None else None)


# ----------------------------------------------------------------------
class _Loop:
    def __init__(self, f: Features, cfg: SweepConfig, symbol: str, trace: bool):
        self.f, self.cfg, self.symbol = f, cfg, symbol
        self.equity = cfg.initial_capital
        self.trades, self.skipped = [], Counter()
        self.dec = decider(f, cfg)
        self.trace = {k: [] for k in TRACE_COLUMNS} if trace else None
        # Pine's var activeSL / activeTP / activeEntry / beDone, for the trace
        self.act = [math.nan, math.nan, math.nan, False]
        # the calendar date of each bar, so marks line up across symbols
        self.days = (f.index.tz_localize(None).normalize()
                     if f.index is not None else f.session_id)
        self.ts = (f.index.as_unit("ns").asi8 if f.index is not None
                   else np.arange(f.n, dtype=np.int64))
        self.eve = f.eve

    def _time(self, i):
        return self.f.index[i] if self.f.index is not None else None

    def open(self, order: Order, t: int):
        cfg, f = self.cfg, self.f
        d = order.direction
        fill = float(f.open[t]) + d * cfg.slippage
        if cfg.anchor == "fill":
            ok, sl, tp = trade_levels(d > 0, order.wick, fill, order.atr, cfg)
            if not ok:
                self.skipped["no_room_at_fill"] += 1
                return None
            anchor = fill
        else:
            sl, tp, anchor = order.stop, order.target, order.close
        if cfg.sizing == "equity_pct":
            price = order.close if cfg.qty_price == "signal_close" else fill
            qty = self.equity * cfg.equity_pct / 100.0 / price
            if cfg.whole_shares:
                qty = math.floor(qty)
            if qty < (1 if cfg.whole_shares else 1e-12):
                self.skipped["qty_below_one"] += 1
                return None
        else:
            qty = 1.0
        comm = qty * fill * cfg.commission_pct / 100.0 \
            + qty * cfg.commission_per_share
        return Trade(symbol=self.symbol, direction=d, signal_bar=order.bar,
                     entry_bar=t, entry_price=fill, qty=qty, stop=sl,
                     target=tp, anchor=anchor, atr=order.atr,
                     risk=d * (anchor - sl), commission=comm,
                     entry_time=self._time(t), live_stop=sl)

    def close(self, tr: Trade, t: int, price: float, reason: str):
        close_trade(tr, t, price, reason, self.cfg, self._time(t))
        if self.cfg.sizing == "equity_pct":
            self.equity += tr.pnl
        self.trades.append(tr)

    def run(self) -> SymbolRun:
        f, cfg = self.f, self.cfg
        o, h, l, c = f.open, f.high, f.low, f.close
        n = f.n
        last = f.last_of_session()
        pos, pending = None, None
        for t in range(n):
            entered = False
            if pending is not None:                      # 1. entry at the open
                if cfg.earnings_filter and self.eve is not None and self.eve[t]:
                    self.skipped["earnings_eve"] += 1    # a report lands before the next open
                else:
                    pos = self.open(pending, t)
                    entered = pos is not None
                pending = None
            if pos is not None:                          # 2. exits
                pos.bars.append((int(self.ts[t]), float(o[t]), float(c[t])))
                hit = exit_on_bar(pos, t, entered, o, h, l, c, cfg)
                why = None if hit is not None else forced_exit(t, last, self.eve, cfg)
                if hit is not None:
                    self.close(pos, t, hit[0], hit[1])
                    pos = None
                elif why is not None:
                    self.close(pos, t, float(c[t]) - pos.direction * cfg.slippage, why)
                    pos = None

            order = self.dec.step(t, pos is None)       # 3. the script, at the close
            if order is not None:
                pending = order
                self.act = [order.stop, order.target, order.close, False]
            if pos is not None:
                moved = pos.be_moved
                end_of_bar(pos, t, h, l, c, bool(last[t]), self.days[t], cfg)
                if pos.be_moved and not moved:
                    self.act[3] = True
            if self.trace is not None:
                self._record(pos)

        if pos is not None:                              # still open at the end
            self.trades.append(mark_open(pos, n - 1, float(c[n - 1]),
                                         self._time(n - 1)))
        trace = pd.DataFrame(self.trace, index=f.index) if self.trace else None
        return SymbolRun(self.symbol, cfg, self.trades, dict(self.skipped),
                         self.equity, trace)

    def _record(self, pos):
        d, tr = self.dec, self.trace
        tr["position"].append(0 if pos is None else pos.direction)
        tr["pending_long"].append(bool(d.pending_long))
        tr["pending_short"].append(bool(d.pending_short))
        tr["pending_wick"].append(getattr(d, "pending_wick", math.nan))
        tr["pending_mid"].append(getattr(d, "pending_mid", math.nan))
        tr["do_long"].append(bool(d.do_long))
        tr["do_short"].append(bool(d.do_short))
        tr["active_sl"].append(self.act[0])     # the script never updates it at BE
        tr["active_tp"].append(self.act[1])
        tr["active_entry"].append(self.act[2])
        tr["be_done"].append(bool(self.act[3]))
        tr["equity"].append(self.equity)


TRACE_COLUMNS = ("position", "pending_long", "pending_short", "pending_wick",
                 "pending_mid", "do_long", "do_short", "active_sl", "active_tp",
                 "active_entry", "be_done", "equity")


def run_symbol(bars, cfg: SweepConfig, symbol: str = "", index=None,
               trace: bool = False, f: Features | None = None,
               earnings=None) -> SymbolRun:
    """Simulate one symbol from its first bar to its last.

    Pass `f` to reuse precomputed features (the self-test builds them by hand),
    and `earnings` (this symbol's report times) when cfg.earnings_filter is on.
    """
    if f is None:
        f = features(bars, cfg, index=index, earnings=earnings)
    return _Loop(f, cfg, symbol, trace).run()


__all__ = ["Trade", "SymbolRun", "resolve_exit", "run_symbol", "walk_trade",
           "close_trade", "mark_open", "exit_on_bar", "end_of_bar",
           "forced_exit", "TRACE_COLUMNS"]
