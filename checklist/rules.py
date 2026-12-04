"""The checklist's items as votes: +1 bullish, -1 bearish, 0 neither.

Every vote on day t uses only that day's bar and earlier ones, so a setup is
known at the close and traded at the next open.

    candle   bullish engulfing, hammer after a 5-day decline, doji after a
             decline  |  bearish engulfing, shooting star after a 5-day rise,
             doji after a rise.  Conflicting patterns vote 0.
    trend    close above its level 20 AND 5 sessions ago  |  below both
    volume   volume above its prior 20-day average on an up close  |  a down close
    sma      close above the 20-day SMA  |  below
    gap      an unfilled gap up within 10 sessions, below the price (support)
             |  an unfilled gap down above it (resistance).  Both: 0.
    levels   the day's low reaches within 0.5 ATR of a level and the close
             holds above it  |  the day's high reaches a level and the close
             fails below it.  Levels: the prior 20-day low and high, and the
             38.2 / 50 / 61.8% retracements of the prior 60-day range.  Both: 0.
    rsi      RSI(14) under 30  |  over 70 -- oversold / overbought, as listed
    score    the sum of the seven votes: are the bulls or the bears in control
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sweep.indicators import pine_atr, pine_rma, pine_sma

from .config import ChecklistConfig

ITEMS = ("candle", "trend", "volume", "sma", "gap", "levels", "rsi")


def shift(x, k: int = 1) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[:len(x) - k]
    return out


def roll_min(x, n: int) -> np.ndarray:
    return pd.Series(np.asarray(x, dtype=float)).rolling(n, min_periods=n).min().to_numpy()


def roll_max(x, n: int) -> np.ndarray:
    return pd.Series(np.asarray(x, dtype=float)).rolling(n, min_periods=n).max().to_numpy()


def _vote(bull, bear) -> np.ndarray:
    return np.where(bull & ~bear, 1, np.where(bear & ~bull, -1, 0)).astype(np.int64)


def rsi(close, length: int) -> np.ndarray:
    """Wilder's RSI, as Pine's ta.rsi computes it."""
    c = np.asarray(close, dtype=float)
    change = c - shift(c)
    gain = np.where(change > 0, change, 0.0)
    loss = np.where(change < 0, -change, 0.0)
    gain[np.isnan(change)] = np.nan
    loss[np.isnan(change)] = np.nan
    up, down = pine_rma(gain, length), pine_rma(loss, length)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(down == 0, 100.0, 100.0 - 100.0 / (1.0 + up / down))
    out[np.isnan(up) | np.isnan(down)] = np.nan
    return out


def candles(o, h, l, c, cfg: ChecklistConfig) -> dict:
    o, h, l, c = (np.asarray(x, dtype=float) for x in (o, h, l, c))
    body, rng = np.abs(c - o), h - l
    upper, lower = h - np.maximum(o, c), np.minimum(o, c) - l
    po, pc, pbody = shift(o), shift(c), shift(body)
    k = cfg.pattern_lookback
    with np.errstate(invalid="ignore"):
        fell = shift(c, 1) < shift(c, 1 + k)
        rose = shift(c, 1) > shift(c, 1 + k)
        bull_engulf = (pc < po) & (c > o) & (o <= pc) & (c >= po) & (body > pbody)
        bear_engulf = (pc > po) & (c < o) & (o >= pc) & (c <= po) & (body > pbody)
        hammer = ((rng > 0) & (lower >= cfg.hammer_shadow * body)
                  & (c - l >= cfg.hammer_close * rng) & fell)
        star = ((rng > 0) & (upper >= cfg.hammer_shadow * body)
                & (h - c >= cfg.hammer_close * rng) & rose)
        doji = (rng > 0) & (body <= cfg.doji_body * rng)
    bull = bull_engulf | hammer | (doji & fell)
    bear = bear_engulf | star | (doji & rose)
    return {"vote": _vote(bull, bear), "bull_engulf": bull_engulf,
            "bear_engulf": bear_engulf, "hammer": hammer, "star": star, "doji": doji}


def trend_vote(c, cfg: ChecklistConfig) -> np.ndarray:
    c = np.asarray(c, dtype=float)
    month, week = shift(c, cfg.trend_month), shift(c, cfg.trend_week)
    with np.errstate(invalid="ignore"):
        return _vote((c > month) & (c > week), (c < month) & (c < week))


def volume_vote(v, c, cfg: ChecklistConfig) -> np.ndarray:
    v, c = np.asarray(v, dtype=float), np.asarray(c, dtype=float)
    avg = shift(pine_sma(v, cfg.vol_len))                 # the prior 20 days
    with np.errstate(invalid="ignore"):
        big = v > avg
        return _vote(big & (c > shift(c)), big & (c < shift(c)))


def sma_vote(c, cfg: ChecklistConfig) -> np.ndarray:
    c = np.asarray(c, dtype=float)
    s = pine_sma(c, cfg.sma_len)
    with np.errstate(invalid="ignore"):
        return _vote(c > s, c < s)


def gap_vote(o, h, l, c, cfg: ChecklistConfig) -> np.ndarray:
    o, h, l = (np.asarray(x, dtype=float) for x in (o, h, l))
    ph, pl = shift(h), shift(l)
    with np.errstate(invalid="ignore"):
        gap_up, gap_down = o > ph, o < pl
    below = np.zeros(len(o), dtype=bool)
    above = np.zeros(len(o), dtype=bool)
    for j in range(cfg.gap_lookback):                     # gap made j days ago
        with np.errstate(invalid="ignore"):
            below |= (shift(gap_up.astype(float), j) == 1.0) & (roll_min(l, j + 1) > shift(ph, j))
            above |= (shift(gap_down.astype(float), j) == 1.0) & (roll_max(h, j + 1) < shift(pl, j))
    return _vote(below, above)


def level_vote(h, l, c, atr, cfg: ChecklistConfig) -> np.ndarray:
    h, l, c = (np.asarray(x, dtype=float) for x in (h, l, c))
    tol = cfg.level_touch_atr * shift(atr)
    lo_sr, hi_sr = shift(roll_min(l, cfg.sr_lookback)), shift(roll_max(h, cfg.sr_lookback))
    lo_f, hi_f = shift(roll_min(l, cfg.fib_lookback)), shift(roll_max(h, cfg.fib_lookback))
    levels = [lo_sr, hi_sr] + [hi_f - f * (hi_f - lo_f) for f in cfg.fib_levels]
    support = np.zeros(len(c), dtype=bool)
    resistance = np.zeros(len(c), dtype=bool)
    with np.errstate(invalid="ignore"):
        for lv in levels:
            support |= (l <= lv + tol) & (c > lv)
            resistance |= (h >= lv - tol) & (c < lv)
    return _vote(support, resistance)


def rsi_vote(c, cfg: ChecklistConfig) -> np.ndarray:
    r = rsi(c, cfg.rsi_len)
    with np.errstate(invalid="ignore"):
        return _vote(r < cfg.rsi_low, r > cfg.rsi_high)


def combine(votes: dict, patterns: dict, h, l, cfg: ChecklistConfig, warm) -> dict:
    """Votes -> setups and their stop levels."""
    h, l = np.asarray(h, dtype=float), np.asarray(l, dtype=float)
    score = sum(np.asarray(votes[k], dtype=np.int64) for k in ITEMS)
    candle = np.asarray(votes["candle"])
    warm = np.asarray(warm, dtype=bool)
    long = warm & (candle == 1) & (score >= cfg.min_score) & bool(cfg.allow_longs)
    short = warm & (candle == -1) & (score <= -cfg.min_score) & bool(cfg.allow_shorts)
    low2, high2 = np.fmin(l, shift(l)), np.fmax(h, shift(h))
    stop_long = np.where(long, np.where(patterns["bull_engulf"], low2, l) - cfg.tick, np.nan)
    stop_short = np.where(short, np.where(patterns["bear_engulf"], high2, h) + cfg.tick, np.nan)
    return {"score": score, "long": long, "short": short,
            "stop_long": stop_long, "stop_short": stop_short}


def evaluate(o, h, l, c, v, cfg: ChecklistConfig) -> dict:
    o, h, l, c, v = (np.asarray(x, dtype=float) for x in (o, h, l, c, v))
    atr = pine_atr(h, l, c, cfg.atr_len)
    pat = candles(o, h, l, c, cfg)
    votes = {"candle": pat["vote"], "trend": trend_vote(c, cfg),
             "volume": volume_vote(v, c, cfg), "sma": sma_vote(c, cfg),
             "gap": gap_vote(o, h, l, c, cfg), "levels": level_vote(h, l, c, atr, cfg),
             "rsi": rsi_vote(c, cfg)}
    warm = np.arange(len(c)) >= cfg.warmup
    return {"votes": votes, "patterns": pat, "atr": atr,
            **combine(votes, pat, h, l, cfg, warm)}


__all__ = ["ITEMS", "shift", "rsi", "candles", "trend_vote", "volume_vote",
           "sma_vote", "gap_vote", "level_vote", "rsi_vote", "combine", "evaluate"]
