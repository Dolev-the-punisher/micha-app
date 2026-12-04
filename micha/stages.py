"""Micha's "four stages" (lesson: buying and selling 1 - when to buy, and how much to put in).

    1  still falling, under the moving averages, the drop may not be over  -> up to 10% of the planned amount
    2  basing: bouncing around a floor (support), no new lows               -> add 10-20%, total 20-30%
    3  turning: waves up, crossing back over the moving averages            -> add ~20%, total ~50%
    4  above the averages and the averages rising, gaining speed            -> complete the position (100%)

Plus "locking in profits": near a strong resistance, sell 10-20% of the position.

The lesson describes the stages by eye; the rules below make them concrete with
MA20 / MA50 / MA150 (MA150 as in the user's TradingView panel) on daily closes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HE = {1: "שלב 1 - עדיין יורדת", 2: "שלב 2 - מתייצבת על רצפה", 3: "שלב 3 - מתחילה להסתובב",
      4: "שלב 4 - מעל הממוצעים ותופסת תאוצה"}
SIZE = {1: "עד 10% מהסכום המתוכנן", 2: "סה\"כ 20%-30% מהסכום המתוכנן",
        3: "סה\"כ כ-50% מהסכום המתוכנן", 4: "משלימים ל-100% מהסכום המתוכנן"}


def stage(close: pd.Series, low: pd.Series, t: int) -> dict:
    """The stage at bar t, with the numbers that decided it.

    The lesson names the 50 / 100 / 200-day averages; MA150 is added because it is on the
    user's TradingView panel.  MA20 is not part of the stages: a stock above all of those
    but under its MA20 is a stage-4 stock in a short pullback, and is flagged as such."""
    c = close.to_numpy(float)
    lo = low.to_numpy(float)
    ma = {n: close.rolling(n).mean().to_numpy() for n in (20, 50, 100, 150, 200)}
    long_mas = [ma[n][t] for n in (50, 100, 150, 200) if np.isfinite(ma[n][t])]
    ma150, ma50, ma20 = ma[150][t], ma[50][t], ma[20][t]
    rising150 = t >= 20 and ma150 > ma[150][t - 20]
    rising50 = t >= 20 and ma50 > ma[50][t - 20]
    new_low = lo[max(0, t - 9):t + 1].min() <= lo[max(0, t - 59):t + 1].min()   # a 3-month low in the last 2 weeks
    if long_mas and c[t] > max(long_mas) and rising150 and rising50:
        k = 4
    elif c[t] > ma50 or c[t] > ma150:
        k = 3
    elif new_low:
        k = 1
    else:
        k = 2
    pullback = k == 4 and c[t] < ma20
    text = HE[k] + (" (בתיקון קצר - מתחת לממוצע 20)" if pullback else "")
    return {"stage": k, "pullback": bool(pullback), "ma20": float(ma20), "ma50": float(ma50),
            "ma150": float(ma150), "rising150": bool(rising150), "new_low": bool(new_low),
            "text": text, "size": SIZE[k]}
