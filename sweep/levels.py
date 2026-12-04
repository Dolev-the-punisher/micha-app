"""Swing levels waiting to be swept: detection, spacing, age and removal.

Ported from the "Liquidity Sweep Reversal Strategy" Pine v6 script.  This
module decides which levels exist on every bar and when each one dies.  What a
sweep then triggers -- the volume and wick filters, the confirmation bar, the
entry -- belongs to the signal layer, which hands its filter verdicts in as
`ok_high` / `ok_low`.  Those filters depend only on the bar, never on which
level was swept, which is what makes the split exact.

THE PINE RULES
    pivot     ta.pivothigh(high, L, L) / ta.pivotlow(low, L, L).  A pivot at
              bar p is only knowable at bar p + L.  It is registered then, and
              its age is counted from p.
    spacing   a new pivot is dropped if a level still in the list sits closer
              than min_gap_atr x ATR(14), ATR read on the registration bar,
              strict "<".  The older level always survives.
    sweep     high > level and close < level (mirrored for lows) on a bar that
              passes the filters.  The level is removed and the bar signals.
    expiry    removed on the first bar where bar - p > max_age -- unless that
              same bar sweeps it, because the sweep is tested first.
    order     on every bar: register the new pivot, THEN scan the list.

PINE QUIRKS -- KEPT IN PINE MODE, FIXED IN CLEAN MODE
    1. A bar that CLOSES beyond a level does not remove it.  The level stays
       live, and a later pullback through it is reported as a sweep of stops
       that were run long ago.
    2. A sweep bar that fails the filters does not remove the level either,
       so the same liquidity can be "swept" twice.
    3. A level that dies on bar t still blocks a new pivot registered on t.

    Clean mode: the first bar that trades through a level consumes it, and
    that bar alone decides what it was -- "swept" (closed back inside, passed
    the filters), "filtered" (closed back inside, failed them) or "broken"
    (closed at or beyond the level).  New pivots register after the scan.

TIES ARE NOT YET VERIFIED
    The Pine reference does not say how ta.pivothigh treats equal highs, and
    the secondary sources that claim "strict" cite nothing.  `ties` selects
    among the four possible rules; the default, "strict", is an assumption
    until pine/pivot_tie_probe.pine has been run on a real chart.

BARS
    One symbol, oldest first, and exactly the bars TradingView has on the
    chart when validating: bar_index counts every loaded bar, so a chart with
    extended hours on, or with a different first bar, is a different series.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .indicators import pine_atr

TIES = ("strict", "first", "last", "loose")
REASONS = ("swept", "filtered", "broken", "expired", "open", "too_close")
LEVEL_COLUMNS = ["side", "pivot_bar", "confirm_bar", "price", "atr",
                 "accepted", "end_bar", "reason"]


@dataclass(frozen=True)
class LevelRules:
    """The script's level inputs, plus the two switches that separate modes."""

    pivot_len: int = 7            # pivotLen   "Pivot Lookback (L/R bars)"
    max_age: int = 150            # maxAge     "Level Max Age (bars)"
    min_gap_atr: float = 0.25     # minGapATR  "Min Level Spacing (x ATR)"
    atr_len: int = 14             # ta.atr(14), hardcoded in the script
    ties: str = "strict"          # UNVERIFIED -- see the module docstring
    breach_consumes: bool = False       # clean: fixes quirks 1 and 2
    register_after_scan: bool = False   # clean: fixes quirk 3

    def __post_init__(self):
        if self.pivot_len < 1:
            raise ValueError(f"pivot_len must be >= 1, got {self.pivot_len}")
        if self.max_age < 0:
            raise ValueError(f"max_age must be >= 0, got {self.max_age}")
        if self.min_gap_atr < 0:
            raise ValueError(
                f"min_gap_atr must be >= 0, got {self.min_gap_atr}")
        if self.ties not in TIES:
            raise ValueError(f"ties must be one of {TIES}, got {self.ties!r}")

    @classmethod
    def pine(cls, **overrides) -> "LevelRules":
        """The script as written."""
        return cls(**overrides)

    @classmethod
    def clean(cls, **overrides) -> "LevelRules":
        """The script with quirks 1-3 fixed."""
        return cls(**{"breach_consumes": True, "register_after_scan": True,
                      **overrides})

    @property
    def mode(self) -> str:
        if self.breach_consumes and self.register_after_scan:
            return "clean"
        if not (self.breach_consumes or self.register_after_scan):
            return "pine"
        return "mixed"


def pivots(src, left: int, right: int, kind: str = "high",
           ties: str = "strict") -> np.ndarray:
    """ta.pivothigh / ta.pivotlow, valued on the CONFIRMATION bar.

    out[t] is src[t - right] when bar t - right is a pivot, else NaN: the
    value appears `right` bars after the pivot, when Pine returns it.  A
    window containing NaN produces no pivot.

    ties   strict  the pivot must beat every bar on both sides
           first   equal bars allowed on the right: the first of a pair wins
           last    equal bars allowed on the left: the last of a pair wins
           loose   equal bars allowed on both sides: every bar of a plateau
    """
    if kind not in ("high", "low"):
        raise ValueError(f"kind must be 'high' or 'low', got {kind!r}")
    if ties not in TIES:
        raise ValueError(f"ties must be one of {TIES}, got {ties!r}")
    if left < 0 or right < 0:
        raise ValueError("left and right must be >= 0")
    x = np.asarray(src, dtype=float)
    n, w = len(x), left + right + 1
    out = np.full(n, np.nan)
    if n < w:
        return out
    # a low pivot is a high pivot of the negated series
    win = sliding_window_view(x if kind == "high" else -x, w)
    c = win[:, left]
    none = np.full(len(c), -np.inf)
    lmax = win[:, :left].max(axis=1) if left else none
    rmax = win[:, left + 1:].max(axis=1) if right else none
    left_ok = c >= lmax if ties in ("last", "loose") else c > lmax
    right_ok = c >= rmax if ties in ("first", "loose") else c > rmax
    ok = left_ok & right_ok & ~np.isnan(win).any(axis=1)
    out[w - 1:][ok] = x[left:n - right][ok]
    return out


@dataclass
class LevelScan:
    """Everything the level layer knows, bar by bar and level by level.

    Per-bar arrays describe the END of each bar, after its pivot registered
    and its sweeps and expiries were applied -- the state a Pine plot of
    array.size(highs) shows on that bar.
    """

    rules: LevelRules
    levels: pd.DataFrame      # one row per confirmed pivot, kept or dropped
    pivot_high: np.ndarray    # ta.pivothigh on its confirmation bar, else NaN
    pivot_low: np.ndarray
    sweep_high: np.ndarray    # bool: at least one high level swept this bar
    sweep_low: np.ndarray
    wick_high: np.ndarray     # the sweep bar's high (sweepHighWick), else NaN
    wick_low: np.ndarray
    alive_high: np.ndarray    # array.size(highs) after the bar
    alive_low: np.ndarray
    atr: np.ndarray

    def fates(self) -> pd.DataFrame:
        """How the levels ended, by side."""
        if self.levels.empty:
            return pd.DataFrame()
        t = (self.levels.groupby(["side", "reason"]).size()
             .unstack(fill_value=0))
        return t.reindex(columns=[r for r in REASONS if r in t.columns])

    def bar_frame(self, index=None) -> pd.DataFrame:
        """One row per bar: the columns a TradingView debug plot exports."""
        return pd.DataFrame({
            "atr": self.atr,
            "pivot_high": self.pivot_high, "pivot_low": self.pivot_low,
            "alive_high": self.alive_high, "alive_low": self.alive_low,
            "sweep_high": self.sweep_high, "sweep_low": self.sweep_low,
            "wick_high": self.wick_high, "wick_low": self.wick_low,
        }, index=index)


# ----------------------------------------------------------------------
def _inputs(bars, rules, atr, ok_high, ok_low):
    h = np.asarray(bars["high"], dtype=float)
    l = np.asarray(bars["low"], dtype=float)
    c = np.asarray(bars["close"], dtype=float)
    n = len(c)
    atr = (pine_atr(h, l, c, rules.atr_len) if atr is None
           else np.asarray(atr, dtype=float))
    okh = np.ones(n, dtype=bool) if ok_high is None else np.asarray(ok_high,
                                                                    dtype=bool)
    okl = np.ones(n, dtype=bool) if ok_low is None else np.asarray(ok_low,
                                                                   dtype=bool)
    for name, arr in (("high", h), ("low", l), ("atr", atr),
                      ("ok_high", okh), ("ok_low", okl)):
        if len(arr) != n:
            raise ValueError(f"{name} has {len(arr)} bars, close has {n}")
    return h, l, c, atr, okh, okl


def _frame(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=LEVEL_COLUMNS)
    return df.astype({"side": str, "pivot_bar": np.int64,
                      "confirm_bar": np.int64, "price": float, "atr": float,
                      "accepted": bool, "end_bar": np.int64, "reason": str})


def _fate(kind, p, t, h, l, c, ok, rules):
    """The bar on which a level registered on bar t leaves the list, and why.

    A level's fate depends only on its own price and the bars after it --
    never on the other levels -- so it can be searched for directly instead
    of stepping the whole list forward bar by bar.
    """
    n = len(c)
    start = t + 1 if rules.register_after_scan else t
    expiry = max(t - rules.pivot_len + rules.max_age + 1, start)
    last = min(expiry, n - 1)
    if start <= last:
        seg = slice(start, last + 1)
        if kind == "high":
            through, inside = h[seg] > p, c[seg] < p
        else:
            through, inside = l[seg] < p, c[seg] > p
        if rules.breach_consumes:
            hits = np.flatnonzero(through)
            if hits.size:
                i = int(hits[0])
                k = start + i
                if not inside[i]:
                    return k, "broken"
                return k, ("swept" if ok[k] else "filtered")
        else:
            hits = np.flatnonzero(through & inside & ok[seg])
            if hits.size:
                return start + int(hits[0]), "swept"
    if expiry <= n - 1:
        return expiry, "expired"
    return n, "open"


def _scan_side(kind, h, l, c, atr, ok, rules):
    n, L = len(c), rules.pivot_len
    piv = pivots(h if kind == "high" else l, L, L, kind, rules.ties)
    rows = []
    sweep = np.zeros(n, dtype=bool)
    delta = np.zeros(n + 1, dtype=np.int64)
    book = []                               # (price, end_bar) of kept levels
    for t in np.flatnonzero(~np.isnan(piv)).tolist():
        p, a = float(piv[t]), float(atr[t])
        # the levels still in Pine's array at the moment this pivot registers
        if rules.register_after_scan:
            book = [lv for lv in book if lv[1] > t]
        else:
            book = [lv for lv in book if lv[1] >= t]
        limit = a * rules.min_gap_atr        # NaN ATR: nothing is too close
        if any(abs(q - p) < limit for q, _ in book):
            rows.append((kind, t - L, t, p, a, False, -1, "too_close"))
            continue
        end, reason = _fate(kind, p, t, h, l, c, ok, rules)
        rows.append((kind, t - L, t, p, a, True, end, reason))
        book.append((p, end))
        delta[t] += 1
        delta[end] -= 1                      # end == n: an open level
        if reason == "swept":
            sweep[end] = True
    return rows, piv, sweep, np.cumsum(delta[:n])


def scan_levels(bars, rules: LevelRules | None = None, atr=None,
                ok_high=None, ok_low=None) -> LevelScan:
    """Run the level layer over one symbol's bars, oldest first.

    bars      anything indexable by "high", "low" and "close": a DataFrame,
              or a dict of arrays
    rules     LevelRules.pine() (default) or LevelRules.clean()
    atr       ATR per bar; default ta.atr(rules.atr_len) on these bars
    ok_high   bool per bar: the bar passes the filters for a HIGH sweep
    ok_low    the same for a LOW sweep.  Both default to all True.
    """
    rules = rules or LevelRules.pine()
    h, l, c, atr, okh, okl = _inputs(bars, rules, atr, ok_high, ok_low)
    rh, ph, sh, ah = _scan_side("high", h, l, c, atr, okh, rules)
    rl, pl, sl, al = _scan_side("low", h, l, c, atr, okl, rules)
    return LevelScan(rules=rules, levels=_frame(rh + rl),
                     pivot_high=ph, pivot_low=pl,
                     sweep_high=sh, sweep_low=sl,
                     wick_high=np.where(sh, h, np.nan),
                     wick_low=np.where(sl, l, np.nan),
                     alive_high=ah, alive_low=al, atr=atr)


# ----------------------------------------------------------------------
def _pine_register(t, kind, piv, book, rows, atr, rules):
    """The script's `if not na(pivH)` block, including tooClose()."""
    if np.isnan(piv[t]):
        return
    px = float(piv[t])
    too_close = False
    for lv in book:
        if abs(lv["price"] - px) < atr[t] * rules.min_gap_atr:
            too_close = True
    row = [kind, t - rules.pivot_len, t, px, float(atr[t]), not too_close,
           -1, "too_close"]
    rows.append(row)
    if not too_close:
        book.append({"price": px, "bar": t - rules.pivot_len, "row": row})


def pine_reference(bars, rules: LevelRules | None = None, atr=None,
                   ok_high=None, ok_low=None) -> LevelScan:
    """The script's level code, transliterated line for line.

    Slow and literal on purpose: every bar walks the whole list in the
    script's own order, with its own while-loop removal.  It exists so the
    self-test can hold scan_levels, which reaches its answer by a different
    route, to the Pine logic.
    """
    rules = rules or LevelRules.pine()
    h, l, c, atr, okh, okl = _inputs(bars, rules, atr, ok_high, ok_low)
    n = len(c)
    out = {}
    for kind, src, ok in (("high", h, okh), ("low", l, okl)):
        piv = pivots(src, rules.pivot_len, rules.pivot_len, kind, rules.ties)
        book, rows = [], []
        sweep = np.zeros(n, dtype=bool)
        alive = np.zeros(n, dtype=np.int64)
        for t in range(n):
            if not rules.register_after_scan:
                _pine_register(t, kind, piv, book, rows, atr, rules)
            i = 0
            while i < len(book):
                lv = book[i]
                if kind == "high":
                    through, inside = h[t] > lv["price"], c[t] < lv["price"]
                else:
                    through, inside = l[t] < lv["price"], c[t] > lv["price"]
                aged = (t - lv["bar"]) > rules.max_age
                if through and inside and ok[t]:
                    sweep[t] = True
                    fate = "swept"
                elif rules.breach_consumes and through:
                    fate = "filtered" if inside else "broken"
                elif aged:
                    fate = "expired"
                else:
                    i += 1
                    continue
                lv["row"][6], lv["row"][7] = t, fate
                book.pop(i)
            if rules.register_after_scan:
                _pine_register(t, kind, piv, book, rows, atr, rules)
            alive[t] = len(book)
        for lv in book:
            lv["row"][6], lv["row"][7] = n, "open"
        out[kind] = (rows, piv, sweep, alive)

    rh, ph, sh, ah = out["high"]
    rl, pl, sl, al = out["low"]
    return LevelScan(rules=rules, levels=_frame([tuple(r) for r in rh + rl]),
                     pivot_high=ph, pivot_low=pl,
                     sweep_high=sh, sweep_low=sl,
                     wick_high=np.where(sh, h, np.nan),
                     wick_low=np.where(sl, l, np.nan),
                     alive_high=ah, alive_low=al, atr=atr)


__all__ = ["TIES", "REASONS", "LevelRules", "LevelScan", "pivots",
           "scan_levels", "pine_reference"]
