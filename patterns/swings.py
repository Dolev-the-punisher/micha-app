"""Causal zigzag: the black swing lines drawn over the user's example charts.

A swing high at bar i is only KNOWN at bar `conf` -- the first bar whose low
has come down k ATRs from it.  Detectors may use a pivot at bar j only when
conf <= j, so nothing is read from the future.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sweep.indicators import pine_atr

HIGH, LOW = 1, -1


@dataclass
class Swings:
    idx: np.ndarray      # bar of the extreme
    price: np.ndarray
    kind: np.ndarray     # HIGH / LOW, alternating
    conf: np.ndarray     # bar at which the swing became known

    def __len__(self):
        return len(self.idx)


def atr(h, l, c, length: int) -> np.ndarray:
    return pine_atr(h, l, c, length)


def zigzag(h, l, a, k: float) -> Swings:
    h, l, a = (np.asarray(x, dtype=float) for x in (h, l, a))
    n = len(h)
    out = []                                   # (idx, price, kind, conf)
    start = int(np.argmax(np.isfinite(a))) if np.isfinite(a).any() else n
    if start >= n:
        return Swings(*(np.array([], dtype=t) for t in (int, float, int, int)))
    trend = 0
    hi, hi_i, lo, lo_i = h[start], start, l[start], start
    for i in range(start + 1, n):
        thr = k * a[i]
        if trend >= 0 and h[i] > hi:
            hi, hi_i = h[i], i
        if trend <= 0 and l[i] < lo:
            lo, lo_i = l[i], i
        if trend == 0:
            if hi - l[i] >= thr and hi_i < i:
                out.append((hi_i, hi, HIGH, i))
                trend, lo, lo_i = -1, l[i], i
            elif h[i] - lo >= thr and lo_i < i:
                out.append((lo_i, lo, LOW, i))
                trend, hi, hi_i = 1, h[i], i
        elif trend == 1 and hi - l[i] >= thr and hi_i < i:
            out.append((hi_i, hi, HIGH, i))
            trend, lo, lo_i = -1, l[i], i
        elif trend == -1 and h[i] - lo >= thr and lo_i < i:
            out.append((lo_i, lo, LOW, i))
            trend, hi, hi_i = 1, h[i], i
    if not out:
        return Swings(*(np.array([], dtype=t) for t in (int, float, int, int)))
    idx, price, kind, conf = zip(*out)
    return Swings(np.array(idx), np.array(price), np.array(kind), np.array(conf))
