"""Checklist rules, second version: what the lesson-7 lecture says, as hard rules.

STATUS: FROZEN on 2026-09-13, before any return of these rules was computed.
What was seen first: two mechanics-only dry runs on 2008-2013 (setup counts,
filter funnel, exit mix, holding time, sizing); the second came after the one
stop change described below.  The 2008-2013 exit mix is outcome information,
but that period was already spent; the holdout below has seen nothing.

THE ONE SCORED RUN: signals 2014-01-02 .. 2016-08-31 (the sealed holdout),
checklist_run.py --rules lecture --period holdout.  A second run is refused.
PASS needs all four:
    1. net R per setup > 0, after $0.0035/share and one tick of slippage
    2. t >= 2 on the book's daily returns (0.5% risk, entry-only allocation,
       gross <= 2x, net <= 0.5x)
    3. mean daily return positive in both halves of the period
    4. mean net R per setup above the 97.5th percentile of 500 draws of the
       same-morning random-stock control, with the same stop distance in ATR
       and the same target distances in stop units
POWER, stated before the run: 2008-2013 produced ~43 setups a year, so the
holdout should hold ~115.  A standard error near 0.1R per setup means only a
large edge can pass; a FAIL at that size is weak evidence of no edge, a PASS
would be strong evidence of one.  Survivor bias in the sample flatters longs
(checklist/config.py).

WHY A SECOND RULE SET
    checklist/rules.py was written from the sheet alone, before the lecture
    was available.  Those rules were frozen and failed on 2008-2013.  The
    transcribed lecture shows three items meant something else: an unfilled
    gap is a target the price tends to return to, not support; volume is read
    against the trend (a green day on less volume than the sellers' day does
    not convince); and a reversal is not to be anticipated -- trade with the
    trend.  It also adds what the sheet leaves out: judge reward against risk
    before entering, and when it is unclear who is in control, wait.

    These rules are a NEW hypothesis.  Their mechanics may be checked on
    2008-2013, which is already spent; their returns are scored ONCE, on the
    sealed holdout, 2014-01-02 .. 2016-08-31 (checklist_run.py enforces both).

THE LECTURE, ITEM BY ITEM -> THE RULE (long; shorts mirror it)
    fundamentals first    not testable here: every sampled stock is treated as
                          already chosen
    trend                 close above its level 20 and 5 sessions ago; no entry
                          against the trend, however attractive the candle
    who is in control     the signal day is a buyers' candle: green, closing in
    (candle + volume)     the top half of its range, on more volume than the
                          most recent red day of the prior 10 sessions (the
                          prior 10-day average if there was none)
    20-day SMA            the close is above it; it is the support the stop sits
                          under
    gaps                  an unfilled gap below the price, made in the last 20
                          sessions, is a place the price tends to fall back to:
                          no long while one is open
    support/resistance    resistance = the nearest swing high of the prior 60
                          sessions above the close that no close has broken
                          since (broken resistance stops being resistance)
    RSI                   no long at RSI(14) >= 70: near 70 the upside is small
    risk before entry     stop half an ATR(14) under the 20-day SMA -- the SMA is
                          the support, and a stop belongs beyond support, not on
                          it.  Reward:risk to the first target must be at least
                          2, with risk the larger of the stop distance and the
                          stock's 90th-percentile overnight gap.  The lecture
                          rejects 1:1 but names no number; 2 is this module's.
                          (A first draft put the stop 1 tick under the SMA.  Its
                          2008-2013 mechanics -- no returns -- showed the stop
                          inside daily noise: 170 next opens already through it,
                          a median trade of 2 days, and a 2:1 gate passed mostly
                          by near-zero stops.  The buffer and the gap-aware risk
                          replaced it before anything was frozen.)
    targets               TP1, half: the nearest resistance, or the measured-
                          move target when there is none.  TP2, the other half:
                          the measured-move target -- the median rise of the last
                          three completed runs above the 20-day SMA, applied to
                          the price where the current run crossed it -- or, if
                          that is not beyond TP1, TP1 + (TP1 - entry).
    unclear -> wait       no entry that day; the next close is checked again
                          (the lecture's price alert)
    earnings              treated as a coin toss: no entry on a report's eve,
                          out at the eve's close
    time                  the lecture names no limit; a 40-session time stop
                          keeps a trade from sitting forever
    execution             signal at the close, market order at the next open;
                          skipped if that open is already through the stop or
                          past TP1.  Costs, gap-aware sizing and the book are
                          those of the first checklist test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sweep.events import eve_mask
from sweep.indicators import pine_atr, pine_sma
from swing.signals import gap_floor

from .rules import roll_max, roll_min, rsi, shift
from .sim import NY, DailyFeatures

CONDITIONS = ("trend", "sma", "candle", "rsi", "no_gap", "room")


@dataclass(frozen=True)
class LectureConfig:
    trend_month: int = 20
    trend_week: int = 5
    sma_len: int = 20
    rsi_len: int = 14
    rsi_high: float = 70.0
    rsi_low: float = 30.0
    candle_close_half: float = 0.5
    volume_lookback: int = 10
    gap_lookback: int = 20
    swing_k: int = 2
    level_lookback: int = 60
    run_history: int = 250
    runs_used: int = 3
    runs_min: int = 2
    min_reward_risk: float = 2.0
    stop_buffer_atr: float = 0.5
    allow_longs: bool = True
    allow_shorts: bool = True

    # trade management (the fields checklist.sim reads)
    breakeven_after_tp1: bool = False
    max_hold: int = 40
    tp1_r: float = 1.0               # unused: targets are price levels
    tp2_r: float = 2.0
    atr_len: int = 14
    earnings_filter: bool = True
    gap_floor_quantile: float = 0.90
    gap_floor_sessions: int = 60
    tick: float = 0.01
    slippage_ticks: int = 1
    commission_per_share: float = 0.0035
    commission_pct: float = 0.0

    @property
    def slippage(self) -> float:
        return self.slippage_ticks * self.tick

    @property
    def warmup(self) -> int:
        return max(self.level_lookback, self.trend_month, self.sma_len, self.rsi_len,
                   self.atr_len, self.volume_lookback, self.gap_lookback) + 1


# ----------------------------------------------------------------------
def trend(c, cfg: LectureConfig):
    c = np.asarray(c, dtype=float)
    month, week = shift(c, cfg.trend_month), shift(c, cfg.trend_week)
    with np.errstate(invalid="ignore"):
        return (c > month) & (c > week), (c < month) & (c < week)


def control_candles(o, h, l, c, v, cfg: LectureConfig):
    """(buyers in control, sellers in control) on each day's close."""
    o, h, l, c, v = (np.asarray(x, dtype=float) for x in (o, h, l, c, v))
    rng = h - l
    with np.errstate(invalid="ignore"):
        green, red = c > o, c < o
        top = (rng > 0) & (c - l >= cfg.candle_close_half * rng)
        bottom = (rng > 0) & (h - c >= cfg.candle_close_half * rng)
    k = cfg.volume_lookback
    last_red = pd.Series(np.where(red, v, np.nan)).ffill(limit=k - 1).shift(1).to_numpy()
    last_green = pd.Series(np.where(green, v, np.nan)).ffill(limit=k - 1).shift(1).to_numpy()
    avg = shift(pine_sma(v, k))
    with np.errstate(invalid="ignore"):
        buy_vol = np.where(np.isfinite(last_red), v > last_red, v > avg)
        sell_vol = np.where(np.isfinite(last_green), v > last_green, v > avg)
    return green & top & buy_vol, red & bottom & sell_vol


def unfilled_gaps(o, h, l, lookback: int):
    """(an unfilled gap below the price, an unfilled gap above it), each made
    within `lookback` sessions."""
    o, h, l = (np.asarray(x, dtype=float) for x in (o, h, l))
    ph, pl = shift(h), shift(l)
    with np.errstate(invalid="ignore"):
        gap_up, gap_down = o > ph, o < pl
    below = np.zeros(len(o), dtype=bool)
    above = np.zeros(len(o), dtype=bool)
    for j in range(lookback):
        with np.errstate(invalid="ignore"):
            below |= (shift(gap_up.astype(float), j) == 1.0) & (roll_min(l, j + 1) > shift(ph, j))
            above |= (shift(gap_down.astype(float), j) == 1.0) & (roll_max(h, j + 1) < shift(pl, j))
    return below, above


def nearest_levels(h, l, c, cfg: LectureConfig):
    """(nearest unbroken resistance above the close, nearest unbroken support
    below it).  Swing points need `swing_k` bars on each side, so they are
    known `swing_k` bars late; a close beyond one removes it for good."""
    h, l, c = (np.asarray(x, dtype=float) for x in (h, l, c))
    n, k, span = len(c), cfg.swing_k, cfg.level_lookback
    res, sup = np.full(n, np.nan), np.full(n, np.nan)
    highs, lows = [], []
    for t in range(n):
        p = t - k
        if p - k >= 0:
            if h[p] > h[p - k:p].max() and h[p] >= h[p + 1:t + 1].max():
                highs.append(p)
            if l[p] < l[p - k:p].min() and l[p] <= l[p + 1:t + 1].min():
                lows.append(p)
        ct = c[t]
        highs = [q for q in highs if q >= t - span and not ct > h[q]]
        lows = [q for q in lows if q >= t - span and not ct < l[q]]
        above = [h[q] for q in highs if h[q] > ct]
        below = [l[q] for q in lows if l[q] < ct]
        if above:
            res[t] = min(above)
        if below:
            sup[t] = max(below)
    return res, sup


def measured_targets(c, sma, cfg: LectureConfig):
    """Measured-move targets: (up, down) per day, from completed runs only."""
    c, sma = np.asarray(c, dtype=float), np.asarray(sma, dtype=float)
    n = len(c)
    up_t, dn_t = np.full(n, np.nan), np.full(n, np.nan)
    with np.errstate(invalid="ignore"):
        above, below = c > sma, c < sma
    runs_up, runs_dn = [], []                    # (last bar of the run, size)
    s_up = s_dn = None
    peak = trough = np.nan
    for t in range(n):
        if above[t]:
            if s_up is None:
                s_up, peak = t, c[t]
            else:
                peak = max(peak, c[t])
            recent = [z for e, z in runs_up if e >= t - cfg.run_history][-cfg.runs_used:]
            if len(recent) >= cfg.runs_min:
                up_t[t] = c[s_up] * (1.0 + float(np.median(recent)))
        elif s_up is not None:
            runs_up.append((t - 1, peak / c[s_up] - 1.0))
            s_up = None
        if below[t]:
            if s_dn is None:
                s_dn, trough = t, c[t]
            else:
                trough = min(trough, c[t])
            recent = [z for e, z in runs_dn if e >= t - cfg.run_history][-cfg.runs_used:]
            if len(recent) >= cfg.runs_min:
                dn_t[t] = c[s_dn] * (1.0 - float(np.median(recent)))
        elif s_dn is not None:
            runs_dn.append((t - 1, 1.0 - trough / c[s_dn]))
            s_dn = None
    return up_t, dn_t


def decide(c, sma, atr, floor, up, down, buy, sell, r, gap_below, gap_above, res, sup,
           t_up, t_dn, warm, cfg: LectureConfig) -> dict:
    """The components -> setups, stops and targets.  floor: the overnight-gap
    risk floor as a fraction of price (NaN where unknown)."""
    c, sma, atr, floor, r, res, sup, t_up, t_dn = (
        np.asarray(x, dtype=float) for x in (c, sma, atr, floor, r, res, sup, t_up, t_dn))
    buffer = cfg.stop_buffer_atr * atr + cfg.tick
    stop_l, stop_s = sma - buffer, sma + buffer
    with np.errstate(invalid="ignore", divide="ignore"):
        goal_l = np.where(np.isfinite(res), res, t_up)
        goal_s = np.where(np.isfinite(sup), sup, t_dn)
        rr_l = (goal_l - c) / np.fmax(c - stop_l, floor * c)
        rr_s = (c - goal_s) / np.fmax(stop_s - c, floor * c)
        cond_l = {"trend": np.asarray(up, dtype=bool), "sma": c > sma,
                  "candle": np.asarray(buy, dtype=bool), "rsi": r < cfg.rsi_high,
                  "no_gap": ~np.asarray(gap_below, dtype=bool),
                  "room": rr_l >= cfg.min_reward_risk}
        cond_s = {"trend": np.asarray(down, dtype=bool), "sma": c < sma,
                  "candle": np.asarray(sell, dtype=bool), "rsi": r > cfg.rsi_low,
                  "no_gap": ~np.asarray(gap_above, dtype=bool),
                  "room": rr_s >= cfg.min_reward_risk}
        tp2_l = np.where(np.isfinite(t_up) & (t_up > goal_l), t_up, goal_l + (goal_l - c))
        tp2_s = np.where(np.isfinite(t_dn) & (t_dn < goal_s), t_dn, goal_s - (c - goal_s))
    warm = np.asarray(warm, dtype=bool)
    long = warm & bool(cfg.allow_longs) & np.logical_and.reduce([cond_l[k] for k in CONDITIONS])
    short = warm & bool(cfg.allow_shorts) & np.logical_and.reduce([cond_s[k] for k in CONDITIONS])
    nan = np.nan
    return {"long": long, "short": short,
            "stop_long": np.where(long, stop_l, nan), "stop_short": np.where(short, stop_s, nan),
            "tp1_long": np.where(long, goal_l, nan), "tp2_long": np.where(long, tp2_l, nan),
            "tp1_short": np.where(short, goal_s, nan), "tp2_short": np.where(short, tp2_s, nan),
            "cond_long": cond_l, "cond_short": cond_s,
            "from_res_long": np.isfinite(res), "from_res_short": np.isfinite(sup)}


def evaluate(o, h, l, c, v, cfg: LectureConfig) -> dict:
    o, h, l, c, v = (np.asarray(x, dtype=float) for x in (o, h, l, c, v))
    sma = pine_sma(c, cfg.sma_len)
    up, down = trend(c, cfg)
    buy, sell = control_candles(o, h, l, c, v, cfg)
    gap_below, gap_above = unfilled_gaps(o, h, l, cfg.gap_lookback)
    res, sup = nearest_levels(h, l, c, cfg)
    t_up, t_dn = measured_targets(c, sma, cfg)
    warm = np.arange(len(c)) >= cfg.warmup
    atr = pine_atr(h, l, c, cfg.atr_len)
    out = decide(c, sma, atr, gap_floor(o, c, cfg), up, down, buy, sell,
                 rsi(c, cfg.rsi_len), gap_below, gap_above, res, sup, t_up, t_dn, warm, cfg)
    out["atr"] = atr
    return out


def features(bars: pd.DataFrame, cfg: LectureConfig, member=None,
             earnings=None) -> DailyFeatures:
    """The lecture rules on one stock's daily bars, in the simulator's format."""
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
    votes = {f"L_{k}": ev["cond_long"][k].astype(np.int64) for k in CONDITIONS}
    votes.update({f"S_{k}": ev["cond_short"][k].astype(np.int64) for k in CONDITIONS})
    votes["L_from_res"] = ev["from_res_long"].astype(np.int64)
    votes["S_from_res"] = ev["from_res_short"].astype(np.int64)
    return DailyFeatures(
        index=idx, open=o, high=h, low=l, close=c, atr=ev["atr"],
        gap_floor=gap_floor(o, c, cfg), member=mem, long=ev["long"], short=ev["short"],
        stop_long=ev["stop_long"], stop_short=ev["stop_short"],
        score=np.zeros(len(c), dtype=np.int64), votes=votes,
        ts=stamp.as_unit("ns").asi8, stamp=stamp,
        eve=eve_mask(stamp, earnings) if cfg.earnings_filter else None,
        tp1_long=ev["tp1_long"], tp2_long=ev["tp2_long"],
        tp1_short=ev["tp1_short"], tp2_short=ev["tp2_short"])


__all__ = ["CONDITIONS", "LectureConfig", "trend", "control_candles", "unfilled_gaps",
           "nearest_levels", "measured_targets", "decide", "evaluate", "features"]
