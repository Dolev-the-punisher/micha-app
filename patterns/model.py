"""What a detector returns, and the price mirror that turns tops into bottoms.

A pattern's direction is set by its breakout, not by its name: the Fidelity
deck (the user's second, preferred document) has rectangles, triangles and
pennants break either way.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

LABELS = {
    "double_top": "Double top", "double_bottom": "Double bottom",
    "triple_top": "Triple top", "triple_bottom": "Triple bottom",
    "head_shoulders": "Head and shoulders", "inverse_head_shoulders": "Inverse head and shoulders",
    "cup_handle": "Cup and handle", "inverted_cup_handle": "Inverted cup and handle",
    "rectangle": "Rectangle", "symmetrical_triangle": "Symmetrical triangle",
    "ascending_triangle": "Ascending triangle", "descending_triangle": "Descending triangle",
    "rising_wedge": "Rising wedge", "falling_wedge": "Falling wedge",
    "pennant_after_rise": "Pennant/flag after a rise", "pennant_after_fall": "Pennant/flag after a fall",
    "doji": "Doji", "harami": "Harami",
    "hammer": "Hammer", "hanging_man": "Hanging man",
    "shooting_star": "Shooting star", "inverted_hammer": "Inverted hammer",
    "bullish_engulfing": "Bullish engulfing", "bearish_engulfing": "Bearish engulfing",
    "piercing_line": "Piercing line", "dark_cloud_cover": "Dark cloud cover",
    "gap_pivot_up": "Explosion gap pivot (up)", "gap_pivot_down": "Explosion gap pivot (down)",
    "pipe_bottom": "Pipe bottom", "pipe_top": "Pipe top",
    "inside_bar": "Inside bar", "nr4": "Narrow range (NR4)",
}
FAMILY = {n: "candle" for n in ("doji", "harami", "hammer", "hanging_man", "shooting_star",
                                "inverted_hammer", "bullish_engulfing", "bearish_engulfing",
                                "piercing_line", "dark_cloud_cover")}
FAMILY.update({n: "short" for n in ("gap_pivot_up", "gap_pivot_down", "pipe_bottom", "pipe_top",
                                    "inside_bar", "nr4")})

_PAIRS = [("double_top", "double_bottom"), ("triple_top", "triple_bottom"),
          ("head_shoulders", "inverse_head_shoulders"), ("cup_handle", "inverted_cup_handle"),
          ("ascending_triangle", "descending_triangle"), ("rising_wedge", "falling_wedge"),
          ("pennant_after_rise", "pennant_after_fall"), ("hammer", "shooting_star"),
          ("hanging_man", "inverted_hammer"), ("bullish_engulfing", "bearish_engulfing"),
          ("piercing_line", "dark_cloud_cover"), ("gap_pivot_up", "gap_pivot_down"),
          ("pipe_bottom", "pipe_top")]
MIRROR = {"rectangle": "rectangle", "symmetrical_triangle": "symmetrical_triangle",
          "doji": "doji", "harami": "harami", "inside_bar": "inside_bar", "nr4": "nr4"}
for a, b in _PAIRS:
    MIRROR[a], MIRROR[b] = b, a


@dataclass
class Pattern:
    name: str
    direction: int             # +1 broke up, -1 broke down
    start: int                 # first bar of the structure (the prior swing)
    confirm: int               # bar whose close broke the line -- known at that close
    level: float               # the broken line's value at `confirm`
    height: float
    stop: float
    target: float
    points: list               # [(label, bar, price)]
    lines: list                # [(style, [(bar, price), ...])]  style: break | support | swing
    notes: dict = field(default_factory=dict)
    scale: float = math.nan    # zigzag size in ATRs that found it

    @property
    def label(self) -> str:
        return LABELS[self.name]

    @property
    def family(self) -> str:
        return FAMILY.get(self.name, "chart")


def mirror_bars(o, h, l, c):
    """Price negated: highs become lows, so a top detector finds bottoms."""
    return -np.asarray(o, float), -np.asarray(l, float), -np.asarray(h, float), -np.asarray(c, float)


def mirror_pattern(p: Pattern) -> Pattern:
    return Pattern(
        name=MIRROR[p.name], direction=-p.direction, start=p.start, confirm=p.confirm,
        level=-p.level, height=p.height, stop=-p.stop, target=-p.target,
        points=[(_mirror_note(lab), i, -px) for lab, i, px in p.points],
        lines=[(style, [(i, -px) for i, px in pts]) for style, pts in p.lines],
        notes={k: _mirror_note(v) for k, v in p.notes.items()}, scale=p.scale)


_WORDS = {"above": "below", "highest": "lowest", "higher": "lower", "high": "low",
          "highs": "lows", "peak": "trough", "peaks": "troughs", "rise": "fall",
          "top": "bottom", "up": "down", "resistance": "support"}
_WORDS.update({v: k for k, v in list(_WORDS.items())})
_WORD_RE = re.compile(r"\b(" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")\b")


def _mirror_note(v):
    """Swap direction words in one pass (notes avoid 'upper/lower line')."""
    if not isinstance(v, str):
        return v
    return _WORD_RE.sub(lambda m: _WORDS[m.group(1)], v)
