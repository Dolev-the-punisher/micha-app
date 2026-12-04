"""Fidelity's candlestick patterns, each activated by a breakout.

Fidelity: candle patterns are traditionally reversal patterns, but do not
act on one "until the pattern has formed and is activated by a breakout in a
certain direction".  So each is reported at the first close beyond the
pattern's high (up) or low (down) within activate_bars; `expects` keeps the
traditional reading (Fidelity notes the doji, harami and hanging man break
either way).

    doji              open ~= close, shadows roughly equal
    harami            a large body, then a smaller opposite-colour body (or a
                      doji) inside it
    hammer            long lower shadow, high at the open/close, after a fall
    hanging man       the same candle after a rise
    inverted hammer   long upper shadow, low at the open/close, after a fall
    shooting star     the same candle after a rise
    engulfing         black then a tall white whose body engulfs it (bullish),
                      or white then a tall black (bearish)
    piercing line     a large black, then white opening below its close and
                      closing inside its body
    dark cloud cover  a large white, then black opening above its close and
                      closing inside its body

Fidelity's text names hammers and hanging men by body colour, but its
figures label all four one-shadow candles by where they sit (top/bottom),
and say shooting stars and inverted hammers can be either colour; location
is used.  No targets are given for candles.
"""

from __future__ import annotations

import math

import numpy as np

from .config import PatternConfig
from .model import Pattern

EXPECTS = {"doji": "either", "harami": "either", "hammer": "up", "hanging_man": "either",
           "inverted_hammer": "up", "shooting_star": "down", "bullish_engulfing": "up",
           "bearish_engulfing": "down", "piercing_line": "up", "dark_cloud_cover": "down"}


def shapes(o, h, l, c, a, cfg: PatternConfig) -> list:
    """[(name, first_bar, last_bar)] for every candle pattern, before activation."""
    n = len(c)
    rng, body = h - l, np.abs(c - o)
    upper, lower = h - np.maximum(o, c), np.minimum(o, c) - l
    white, black = c > o, c < o
    k = cfg.trend_bars
    move = np.full(n, np.nan)
    if n > k + 1:
        move[k + 1:] = c[k:n - 1] - c[:n - k - 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        rose, fell = move > 0, move < 0
        doji = (rng > 0) & (body <= cfg.doji_body * rng) & (np.abs(upper - lower) <= cfg.doji_balance * rng)
        down_tail = (body > 0) & (lower >= cfg.long_shadow * body) & (upper <= cfg.tiny_shadow * rng)
        up_tail = (body > 0) & (upper >= cfg.long_shadow * body) & (lower <= cfg.tiny_shadow * rng)
        big = body >= cfg.big_body_atr * a
    out = []
    for t in range(1, n):
        if not np.isfinite(a[t]):
            continue
        if doji[t]:
            out.append(("doji", t, t))
        if down_tail[t] and (fell[t] or rose[t]):
            out.append(("hammer" if fell[t] else "hanging_man", t, t))
        if up_tail[t] and (fell[t] or rose[t]):
            out.append(("inverted_hammer" if fell[t] else "shooting_star", t, t))
        p = t - 1
        top_p, bot_p = max(o[p], c[p]), min(o[p], c[p])
        top_t, bot_t = max(o[t], c[t]), min(o[t], c[t])
        if (big[p] and body[t] < body[p] and top_t <= top_p and bot_t >= bot_p
                and not (white[p] and white[t]) and not (black[p] and black[t])):
            out.append(("harami", p, t))
        if black[p] and white[t] and big[t] and o[t] <= c[p] and c[t] >= o[p] and body[t] > body[p]:
            out.append(("bullish_engulfing", p, t))
        if white[p] and black[t] and big[t] and o[t] >= c[p] and c[t] <= o[p] and body[t] > body[p]:
            out.append(("bearish_engulfing", p, t))
        if big[p] and black[p] and white[t] and o[t] < c[p] and c[p] < c[t] < o[p]:
            out.append(("piercing_line", p, t))
        if big[p] and white[p] and black[t] and o[t] > c[p] and o[p] < c[t] < c[p]:
            out.append(("dark_cloud_cover", p, t))
    return out


def candle_patterns(o, h, l, c, a, cfg: PatternConfig) -> list:
    out, n = [], len(c)
    for name, t0, t1 in shapes(o, h, l, c, a, cfg):
        hi, lo = float(h[t0:t1 + 1].max()), float(l[t0:t1 + 1].min())
        for j in range(t1 + 1, min(n, t1 + 1 + cfg.activate_bars)):
            b = cfg.break_atr * a[j]
            d = 1 if c[j] > hi + b else -1 if c[j] < lo - b else 0
            if not d:
                continue
            level, other = (hi, lo) if d > 0 else (lo, hi)
            out.append(Pattern(
                name, d, t0, j, level, hi - lo, float(other - d * b), math.nan,
                points=[("candle", t, float(h[t])) for t in range(t0, t1 + 1)],
                lines=[("break", [(t0, level), (j, level)]), ("support", [(t0, other), (j, other)])],
                notes={"expects": EXPECTS[name],
                       "stop": "default: beyond the pattern's other extreme, with the filter",
                       "target": "none in Fidelity"}))
            break
    return out
