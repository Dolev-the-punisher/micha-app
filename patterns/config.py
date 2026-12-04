"""Geometry settings for the chart patterns the user asked me to recognise.

Two sources; the newer wins where they disagree (the user's instruction,
2026-09-13):
    Fidelity, "Identifying Chart Patterns with Technical Analysis" (Kirkpatrick):
        definitions, breakout lines, targets, protective stops, and the
        candlestick and short-term patterns
    the user's own PDF (12 patterns): kept where Fidelity is silent -- the
        inverted cup and handle, the 3-higher-lows recommendation, the pennant
        stop beyond the other line.  Its "at least 80 candles" for triangles
        was dropped at the user's request: a similar shape is enough.

What changed because Fidelity is newer:
    rectangles, triangles, wedges and pennants break EITHER way; a
        pattern's direction is its breakout's, not its name's
    triple tops/bottoms: the middle swings may sit at any level, and a
        trend line through them is a breakout line too
    cup and handle: no prior uptrend required; target = right lip to cup
        bottom, added to the breakout
    pennant target = pennant low + (flagpole start to pennant high)
    stops: beyond the last reversal point before the breakout, with a
        filter (Fidelity slides 13 and 30).  This settles the user's
        descending-triangle question -- a short's stop goes above.  The
        rectangle's stop is the broken line itself, as slide 30 draws it.

Every number here describes a SHAPE, never an outcome.  Whether any of
these patterns predicts direction is untested in this project.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PatternConfig:
    atr_len: int = 14
    swing_atr: tuple = (2.0, 3.5)    # zigzag reversal sizes in ATRs, one pass per scale
    tol_atr: float = 1.0             # a swing "touches" a level or line within this
    break_atr: float = 0.2           # the confirmation filter: a close must clear the line by this
    min_height_atr: float = 3.0      # pattern height floor
    max_wait: int = 40               # bars from the last swing to the breakout
    min_sep: int = 5                 # bars between repeated peaks
    resignal_bars: int = 10          # a same-direction chart find reusing most of an earlier
                                     # find's bars within this many bars is the same move

    # head and shoulders
    head_margin_atr: float = 1.0     # head above the higher shoulder by at least this
    shoulder_tol_atr: float = 1.5
    shoulder_time_ratio: float = 3.0
    neck_slope_frac: float = 0.3     # |L2 - L1| at most this share of the head height

    # cup and handle
    cup_min_bars: int = 20
    cup_max_bars: int = 250
    cup_bottom_middle: float = 0.2   # the cup bottom sits between 20% and 80% of its width
    cup_round_frac: float = 0.25     # share of the cup's bars in its bottom third (U, not V)
    cup_max_depth_pct: float = 0.5
    handle_min_bars: int = 3
    handle_max_bars: int = 40
    handle_max_width_frac: float = 0.5
    handle_max_depth: float = 0.5    # of the cup depth
    handle_min_depth_atr: float = 0.5  # a real pullback, not a flat approach to the lip

    # rectangles, triangles, wedges: two straight lines through swing points
    flat_atr: float = 1.0            # a line drifting less than this over the pattern is horizontal
    congestion_min_bars: int = 15
    congestion_max_swings: int = 10
    congestion_max_leg_frac: float = 0.5  # no single swing leg longer than half the pattern
    wedge_max_narrowing: float = 0.7  # a wedge's end width at most this share of its start width
    triangle_rec_touches: int = 3    # user's "3 higher lows" -> reported, not required

    # pennants / flags
    pole_min_atr: float = 5.0        # ATRs measured at the pole's start, before it inflates ATR
    pole_min_speed: float = 0.4      # ATRs per bar: a pole, not an ordinary trend
    pole_max_bars: int = 30
    pen_min_bars: int = 7
    pen_max_bars: int = 40
    pen_max_retrace: float = 0.5     # consolidation gives back at most half the pole

    # candlesticks
    trend_bars: int = 10             # "after a rise / fall": close vs this many bars earlier
    doji_body: float = 0.1           # body at most this share of the range
    doji_balance: float = 0.3        # |upper - lower shadow| at most this share of the range
    long_shadow: float = 2.0         # hammer-type shadow at least this many bodies
    tiny_shadow: float = 0.1         # "high coincides with the open or close": within this share
    big_body_atr: float = 0.6        # a "large" body
    activate_bars: int = 5           # candle / bar patterns must break out within this many bars

    # short-term
    gap_min_atr: float = 0.5
    gap_max_wait: int = 10
    pipe_trend_atr: float = 3.0      # the "large trend" before a pipe, over 2 x trend_bars
    pipe_first_close: float = 0.25   # the first pipe bar closes in the bottom quarter of its range
    nr_bars: int = 4
