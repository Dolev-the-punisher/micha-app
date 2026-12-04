"""From bars to orders: the filters, the session window, and the entry block.

Two layers, because only one of them depends on the position:

    features()    stateless arrays per bar -- ATR, the volume and wick
                  verdicts, the session window, and the level scan fed with
                  those verdicts.  Computed once per symbol.
    PineDecider   the script's entry block, line for line.  It is stateful and
    CleanDecider  reads strategy.position_size on every bar, so the order loop
                  in exits.py calls it once per bar with flat=True/False.

WHAT THE PINE ENTRY BLOCK DOES THAT THE CLEAN ONE DOES NOT
    4. Pending sweeps are cleared and set only while flat.  A sweep on the
       bar that places an entry stays pending through the whole trade, and
       fires when the trade closes -- against that bar's close, with a wick
       from days earlier.
    5. Longs and shorts share pendingWick/pendingMid.  An outside bar that
       sweeps both sides leaves the long with the short's wick.
    Also: a signal on the session's last bar fills at the next morning's
    open, because a market order fills on the next bar, whenever that is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SweepConfig, parse_session
from .events import eve_mask
from .indicators import pine_atr, pine_sma
from .levels import LevelScan, scan_levels

NY = "America/New_York"


@dataclass
class Features:
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    atr: np.ndarray
    in_session: np.ndarray      # bool: the bar's OPEN time is inside the window
    session_id: np.ndarray      # int: which trading day the bar belongs to
    sweep_high: np.ndarray
    sweep_low: np.ndarray
    wick_high: np.ndarray
    wick_low: np.ndarray
    volume: np.ndarray | None = None
    vol_ref: np.ndarray | None = None
    ok_high: np.ndarray | None = None
    ok_low: np.ndarray | None = None
    scan: LevelScan | None = None
    index: pd.DatetimeIndex | None = None
    eve: np.ndarray | None = None    # bool: the bar's session is a report's eve

    @property
    def n(self) -> int:
        return len(self.close)

    def last_of_session(self) -> np.ndarray:
        s = self.session_id
        out = np.ones(len(s), dtype=bool)
        out[:-1] = s[1:] != s[:-1]
        return out


@dataclass
class Order:
    """A market order placed at the close of `bar`, to fill at the next open."""
    bar: int
    direction: int        # +1 long, -1 short
    wick: float           # the sweep bar's extreme the stop hangs off
    atr: float            # ATR on the signal bar
    close: float          # the signal bar's close
    stop: float           # computed from `close` (pine); exits.py recomputes
    target: float         #   both from the fill when anchor == "fill"


# ----------------------------------------------------------------------
def ny_index(index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    return idx.tz_localize(NY) if idx.tz is None else idx.tz_convert(NY)


def session_window(index: pd.DatetimeIndex, spec: str) -> np.ndarray:
    """not na(time(timeframe.period, spec)): the bar OPENS inside the window."""
    start, end = parse_session(spec)
    m = (index.hour * 60 + index.minute).to_numpy()
    if start <= end:
        return (m >= start) & (m < end)
    return (m >= start) | (m < end)                  # overnight session


def slot_volume(volume, index: pd.DatetimeIndex, sessions: int) -> np.ndarray:
    """Mean volume of the same bar of the day over the prior `sessions` days.

    The script's SMA(20) of 60-minute volume mixes times of day, and intraday
    volume is U-shaped: on our 558-stock archive, volume > 1.3 x SMA(20)
    passes on 73% of 15:30 bars and 4-6% of midday bars.  Comparing a bar with
    the same bar on earlier days is what "unusual volume" has to mean.
    """
    s = pd.Series(np.asarray(volume, dtype=float))
    slot = (index.hour * 60 + index.minute).to_numpy()
    ref = s.groupby(slot).transform(
        lambda v: v.shift(1).rolling(sessions, min_periods=sessions).mean())
    return ref.to_numpy(dtype=float)


def wick_verdicts(o, h, l, c, cfg: SweepConfig):
    """The script's wickOK for a high sweep and for a low sweep."""
    if not cfg.use_wick_filter:
        ones = np.ones(len(c), dtype=bool)
        return ones, ones.copy()
    body = np.abs(c - o)
    upper = h - np.maximum(c, o)
    lower = np.minimum(c, o) - l
    with np.errstate(divide="ignore", invalid="ignore"):
        up = np.where(body > 0, upper / body, np.nan)
        dn = np.where(body > 0, lower / body, np.nan)
    ok_hi = ((body > 0) & (up >= cfg.min_wick_ratio)) | ((body == 0) & (upper > 0))
    ok_lo = ((body > 0) & (dn >= cfg.min_wick_ratio)) | ((body == 0) & (lower > 0))
    return ok_hi, ok_lo


def features(bars, cfg: SweepConfig, index=None, earnings=None) -> Features:
    """Everything per bar that does not depend on the position.

    bars      DataFrame (or dict) with open, high, low, close, volume; oldest
              first.  Timestamps come from `index` or from bars.index, and are
              read as New York time when they carry no timezone.
    earnings  report times for this symbol (events.load_earnings); used only
              when cfg.earnings_filter is on
    """
    o, h, l, c = (np.asarray(bars[k], dtype=float)
                  for k in ("open", "high", "low", "close"))
    v = np.asarray(bars["volume"], dtype=float)
    n = len(c)
    if index is None:
        index = getattr(bars, "index", None)
    idx = ny_index(index) if index is not None and len(index) == n else None
    needs_time = (cfg.use_session or cfg.vol_basis == "slot"
                  or cfg.fill_same_session or cfg.flat_at_close
                  or cfg.earnings_filter)
    if idx is None and needs_time:
        raise ValueError("these settings need bar timestamps; pass index=")

    atr = pine_atr(h, l, c, cfg.levels.atr_len)
    if cfg.vol_basis == "sma":
        vol_ref = pine_sma(v, cfg.vol_len)
    else:
        vol_ref = slot_volume(v, idx, cfg.vol_len)
    if cfg.use_vol_filter:
        with np.errstate(invalid="ignore"):
            vol_ok = v > vol_ref * cfg.vol_mult            # NaN -> False
    else:
        vol_ok = np.ones(n, dtype=bool)
    wick_hi, wick_lo = wick_verdicts(o, h, l, c, cfg)
    ok_high, ok_low = vol_ok & wick_hi, vol_ok & wick_lo

    scan = scan_levels({"high": h, "low": l, "close": c}, cfg.levels, atr,
                       ok_high, ok_low)
    if idx is not None:
        in_session = (session_window(idx, cfg.session) if cfg.use_session
                      else np.ones(n, dtype=bool))
        session_id = pd.factorize(idx.normalize())[0].astype(np.int64)
    else:
        in_session = np.ones(n, dtype=bool)
        session_id = np.zeros(n, dtype=np.int64)
    eve = eve_mask(idx, earnings) if cfg.earnings_filter else None
    return Features(open=o, high=h, low=l, close=c, atr=atr,
                    in_session=in_session, session_id=session_id,
                    sweep_high=scan.sweep_high, sweep_low=scan.sweep_low,
                    wick_high=scan.wick_high, wick_low=scan.wick_low,
                    volume=v, vol_ref=vol_ref, ok_high=ok_high, ok_low=ok_low,
                    scan=scan, index=idx, eve=eve)


def trade_levels(is_long: bool, wick: float, price: float, atr: float,
                 cfg: SweepConfig):
    """The script's calcTradeLevels(), priced off `price`.

    Returns (qualifies, stop, target).  NaN ATR never qualifies, as in Pine.
    """
    sl = wick - atr * cfg.sl_atr_mult if is_long else wick + atr * cfg.sl_atr_mult
    risk = price - sl if is_long else sl - price
    qualifies = bool(risk >= atr * cfg.min_risk_atr)
    if not qualifies:
        return False, sl, math.nan
    tp = price + risk * cfg.rr_ratio if is_long else price - risk * cfg.rr_ratio
    return True, sl, tp


# ----------------------------------------------------------------------
class PineDecider:
    """The script's entry block, with its `var` state, line for line."""

    def __init__(self, f: Features, cfg: SweepConfig):
        self.f, self.cfg = f, cfg
        self.pending_long = False
        self.pending_short = False
        self.pending_wick = math.nan
        self.pending_mid = math.nan
        self.do_long = False
        self.do_short = False

    def step(self, t: int, flat: bool) -> Order | None:
        f, cfg = self.f, self.cfg
        c = float(f.close[t])
        do_long = do_short = False
        wick = math.nan
        session_ok = (not cfg.use_session) or bool(f.in_session[t])
        if flat:
            if cfg.use_confirm:
                if (self.pending_long and c > self.pending_mid
                        and cfg.allow_longs and session_ok):
                    do_long, wick = True, self.pending_wick
                if (self.pending_short and c < self.pending_mid
                        and cfg.allow_shorts and session_ok):
                    do_short, wick = True, self.pending_wick
                self.pending_long = self.pending_short = False
                if f.sweep_low[t]:
                    self.pending_long = True
                    self.pending_wick = float(f.wick_low[t])
                    self.pending_mid = (float(f.wick_low[t]) + c) / 2
                if f.sweep_high[t]:
                    self.pending_short = True
                    self.pending_wick = float(f.wick_high[t])
                    self.pending_mid = (float(f.wick_high[t]) + c) / 2
            else:
                if f.sweep_low[t] and cfg.allow_longs and session_ok:
                    do_long, wick = True, float(f.wick_low[t])
                if f.sweep_high[t] and cfg.allow_shorts and session_ok:
                    do_short, wick = True, float(f.wick_high[t])
        self.do_long, self.do_short = do_long, do_short
        if not (do_long or do_short):
            return None
        is_long = do_long                      # both true: the long wins
        a = float(f.atr[t])
        ok, sl, tp = trade_levels(is_long, wick, c, a, cfg)
        if not ok:
            return None
        return Order(bar=t, direction=1 if is_long else -1, wick=wick, atr=a,
                     close=c, stop=sl, target=tp)


class CleanDecider:
    """One pending sweep per side, confirmed on the very next bar or dropped.

    A sweep is recorded whether or not a position is open, but it can only
    trigger an entry while flat, and only on the bar right after it.  If
    both sides confirm on one bar, neither is taken.
    """

    def __init__(self, f: Features, cfg: SweepConfig):
        self.f, self.cfg = f, cfg
        self.long = None          # (bar, wick, mid)
        self.short = None
        self.last = f.last_of_session() if cfg.fill_same_session else None
        self.do_long = False
        self.do_short = False
        self.pending_long = self.pending_short = False
        self.pending_wick = self.pending_mid = math.nan

    def step(self, t: int, flat: bool) -> Order | None:
        f, cfg = self.f, self.cfg
        c = float(f.close[t])
        session_ok = (not cfg.use_session) or bool(f.in_session[t])
        cands = []
        if cfg.use_confirm:
            for side, rec, allowed in ((1, self.long, cfg.allow_longs),
                                       (-1, self.short, cfg.allow_shorts)):
                if rec is None or rec[0] != t - 1 or not allowed:
                    continue
                if (c > rec[2]) if side > 0 else (c < rec[2]):
                    cands.append((side, rec[1]))
            self.long = ((t, float(f.wick_low[t]),
                          (float(f.wick_low[t]) + c) / 2)
                         if f.sweep_low[t] else None)
            self.short = ((t, float(f.wick_high[t]),
                           (float(f.wick_high[t]) + c) / 2)
                          if f.sweep_high[t] else None)
        else:
            if f.sweep_low[t] and cfg.allow_longs:
                cands.append((1, float(f.wick_low[t])))
            if f.sweep_high[t] and cfg.allow_shorts:
                cands.append((-1, float(f.wick_high[t])))
        self.pending_long = self.long is not None
        self.pending_short = self.short is not None

        take = cands[0] if len(cands) == 1 else None
        if self.last is not None and self.last[t]:
            take = None                        # would fill in the next session
        if not (flat and session_ok) or take is None:
            self.do_long = self.do_short = False
            return None
        side, wick = take
        self.do_long, self.do_short = side > 0, side < 0
        a = float(f.atr[t])
        ok, sl, tp = trade_levels(side > 0, wick, c, a, cfg)
        # the fill decides in clean mode; this only screens NaN ATR
        if not math.isfinite(sl):
            return None
        return Order(bar=t, direction=side, wick=wick, atr=a, close=c,
                     stop=sl, target=tp)


def decider(f: Features, cfg: SweepConfig):
    return PineDecider(f, cfg) if cfg.shared_pending else CleanDecider(f, cfg)
