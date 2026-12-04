"""Chart, candlestick and short-term patterns, as causal detectors.

Sources (patterns/config.py says which rule came from where):
    Fidelity, "Identifying Chart Patterns with Technical Analysis" -- preferred
    the user's own 12-pattern PDF (2026-09-13) -- where Fidelity is silent

    config.py      PatternConfig: shape tolerances + the documents' rules
    swings.py      causal ATR zigzag (a swing is usable only once confirmed)
    model.py       Pattern record (direction = the breakout's), price mirror
    reversals.py   double top, triple top, head and shoulders
    cups.py        cup and handle
    triangles.py   rectangles, ascending/descending/symmetrical triangles, wedges
    pennants.py    pennants and flags
    candles.py     doji, harami, hammer family, engulfing, piercing/dark cloud
    short_term.py  explosion gap pivot, pipe bottom, inside bar, NR4
    detect.py      everything on one symbol, chart duplicates resolved
    draw.py        charts cut at the confirmation bar
    selftest.py    hand-built shapes, mirror and no-lookahead checks
    reference/     the user's example images; reference/fidelity/ the deck's pages

Detection only.  Whether any pattern predicts direction is untested here.
"""
