"""The lesson-7 checks on the last completed daily bar of one stock.

Meanings follow the lesson transcript (memory: micha-checklist-lesson7-semantics):
    trend      trade with it; don't front-run reversals
    volume     judged against the move: a green day on less volume than the
               last red day is not convincing; price up on falling volume = weak
    SMA20      acts as support / resistance
    candles    only a trigger when there is a clear pattern
    gaps       an unfilled gap is a target price wants to close
    levels     nearest unbroken resistance / support
    RSI        near 70 = limited upside, near 30 = limited downside
    earnings   a coin flip -- avoid holding through them
    plan       SL / TP1 / TP2 set before entry; reward weighed against risk
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from checklist.lecture import LectureConfig, control_candles, measured_targets, nearest_levels, trend
from checklist.rules import rsi
from patterns.candles import EXPECTS, shapes
from patterns.config import PatternConfig
from patterns.swings import atr
from sweep.indicators import pine_sma

CFG = LectureConfig()


@dataclass
class Check:
    name: str
    vote: int          # +1 bulls, -1 bears, 0 neither
    text: str


@dataclass
class Report:
    symbol: str
    date: pd.Timestamp
    close: float
    checks: list
    plan: dict
    gaps_above: list = field(default_factory=list)
    gaps_below: list = field(default_factory=list)
    resistance: float = math.nan
    support: float = math.nan
    sma20: np.ndarray = None
    fundamentals: dict = field(default_factory=dict)
    earnings: pd.Timestamp = None


def open_gaps(o, h, l, lookback: int = 60):
    """Unfilled gaps from the last `lookback` bars: (above the price, below it)
    as (low, high) price bands."""
    n = len(o)
    above, below = [], []
    for i in range(max(1, n - lookback), n):
        if l[i] > h[i - 1] and l[i:].min() > h[i - 1]:
            below.append((float(h[i - 1]), float(min(l[i:].min(), l[i]))))
        if h[i] < l[i - 1] and h[i:].max() < l[i - 1]:
            above.append((float(max(h[i:].max(), h[i])), float(l[i - 1])))
    return above, below


def analyse(symbol: str, bars: pd.DataFrame, fundamentals: dict = None, earnings=None,
            stop_atr: float = CFG.stop_buffer_atr) -> Report:
    o, h, l, c, v = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    t = len(c) - 1
    sma = pine_sma(c, 20)
    a = atr(h, l, c, 14)
    r = rsi(c, 14)
    up, down = trend(c, CFG)
    buy, sell = control_candles(o, h, l, c, v, CFG)
    res, sup = nearest_levels(h, l, c, CFG)
    t_up, t_dn = measured_targets(c, sma, CFG)
    gaps_above, gaps_below = open_gaps(o, h, l)
    checks = []

    ch20, ch5 = c[t] / c[t - 20] - 1, c[t] / c[t - 5] - 1
    tv = 1 if up[t] else -1 if down[t] else 0
    checks.append(Check("מגמה", tv, {1: "עולה", -1: "יורדת", 0: "לא ברורה"}[tv]
                        + f" (20 ימים {ch20:+.1%}, 5 ימים {ch5:+.1%})"))

    last10 = slice(t - 9, t + 1)
    prev10 = slice(t - 19, t - 9)
    price_up = c[t] > c[t - 10]
    vol_rising = v[last10].mean() > v[prev10].mean()
    if buy[t]:
        vv, vt = 1, "נר ירוק חזק על נפח גבוה מהיום האדום האחרון: הקונים בשליטה"
    elif sell[t]:
        vv, vt = -1, "נר אדום חזק על נפח גבוה מהיום הירוק האחרון: המוכרים בשליטה"
    elif price_up and not vol_rising:
        vv, vt = -1, "המחיר עלה ב-10 ימים אבל הנפח ירד: עלייה חלשה"
    elif not price_up and not vol_rising:
        vv, vt = 1, "המחיר ירד ב-10 ימים על נפח יורד: המוכרים מתעייפים"
    else:
        vv, vt = (1 if price_up else -1), ("עלייה" if price_up else "ירידה") + " על נפח עולה: הנפח תומך בתנועה"
    checks.append(Check("נפח", vv, vt))

    dist = c[t] / sma[t] - 1
    slope = sma[t] / sma[t - 5] - 1
    sv = 1 if c[t] > sma[t] else -1
    checks.append(Check("ממוצע 20", sv, f"המחיר {'מעל' if sv > 0 else 'מתחת'} (מרחק {dist:+.1%}), "
                        f"הממוצע {'עולה' if slope > 0 else 'יורד'} ({slope:+.1%} בשבוע)"))

    recent = [(nm, t1) for nm, t0, t1 in shapes(o, h, l, c, a, PatternConfig()) if t1 >= t - 2]
    if recent:
        names = ", ".join(sorted({nm for nm, _ in recent}))
        exp = {EXPECTS[nm] for nm, _ in recent}
        cv = 1 if exp == {"up"} else -1 if exp == {"down"} else 0
        checks.append(Check("נרות", cv, f"בשלושת הימים האחרונים: {names}"))
    else:
        checks.append(Check("נרות", 0, "אין תבנית נרות מיוחדת"))

    gv = 0
    parts = []
    if gaps_below:
        g = max(gaps_below, key=lambda x: x[1])
        parts.append(f"גאפ פתוח מתחת {g[0]:.2f}-{g[1]:.2f} (יעד שהמחיר עשוי לרדת אליו)")
        gv -= 1
    if gaps_above:
        g = min(gaps_above, key=lambda x: x[0])
        parts.append(f"גאפ פתוח מעל {g[0]:.2f}-{g[1]:.2f} (יעד שהמחיר עשוי לעלות אליו)")
        gv += 1
    checks.append(Check("גאפים", int(np.sign(gv)), "; ".join(parts) if parts else "אין גאפים פתוחים ב-60 יום"))

    lv_text = []
    if np.isfinite(res[t]):
        lv_text.append(f"התנגדות {res[t]:.2f} ({res[t] / c[t] - 1:+.1%})")
    if np.isfinite(sup[t]):
        lv_text.append(f"תמיכה {sup[t]:.2f} ({sup[t] / c[t] - 1:+.1%})")
    checks.append(Check("תמיכה/התנגדות", 0, ", ".join(lv_text) if lv_text else "אין רמות קרובות"))

    rv = -1 if r[t] >= 65 else 1 if r[t] <= 35 else 0
    checks.append(Check("RSI", rv, f"{r[t]:.0f}" + (" (קרוב ל-70: מקום מוגבל למעלה)" if rv < 0 else
                                                  " (קרוב ל-30: מקום מוגבל למטה)" if rv > 0 else "")))

    if earnings is not None:
        days = (earnings - bars.index[t]).days
        ev = -1 if 0 <= days <= 14 else 0
        checks.append(Check("דוחות", 0, f"הדוח הבא {earnings.date()} (בעוד {days} ימים)"
                            + (" - הטלת מטבע, עדיף לא להחזיק דרכו" if ev else "")))
    else:
        checks.append(Check("דוחות", 0, "תאריך הדוח הבא לא ידוע"))

    plan = make_plan(c[t], sma[t], a[t], res[t], sup[t], t_up[t], t_dn[t], tv, stop_atr)
    return Report(symbol, bars.index[t], float(c[t]), checks, plan, gaps_above, gaps_below,
                  float(res[t]), float(sup[t]), sma, fundamentals or {}, earnings)


def make_plan(c, sma, a, res, sup, t_up, t_dn, trend_vote, stop_atr: float = CFG.stop_buffer_atr) -> dict:
    """Lesson-style plan in the trend's direction; none when the trend is unclear."""
    if trend_vote == 0:
        return {"side": None, "note": "המגמה לא ברורה - לא נכנסים; לשים התראת מחיר ולבדוק שוב"}
    if trend_vote < 0:
        return {"side": None, "note": "מגמה יורדת - הצ'ק ליסט הוא לקנייה, לא קונים נגד המגמה"}
    d = trend_vote
    buffer = stop_atr * a
    stop = sma - d * buffer
    if d * (c - stop) <= 0:
        return {"side": None, "note": "המחיר בצד הלא נכון של הממוצע - אין סטופ הגיוני מתחת/מעל לממוצע 20"}
    goal = res if d > 0 else sup
    measured = t_up if d > 0 else t_dn
    tp1 = goal if np.isfinite(goal) else measured
    if not np.isfinite(tp1):
        tp1 = c + d * 2 * abs(c - stop)
    tp2 = measured if np.isfinite(measured) and d * (measured - tp1) > 0 else tp1 + d * abs(tp1 - c)
    risk, reward = abs(c - stop), abs(tp1 - c)
    rr = reward / risk if risk > 0 else math.nan
    candle = "קנייה" if d > 0 else "מכירה"
    note = (f"יחס סיכוי/סיכון נמוך - לחכות לפריצה על נר {candle} חזק" if rr < 1.5 else "יחס סיכוי/סיכון סביר")
    return {"side": "לונג" if d > 0 else "שורט", "entry": c, "stop": stop, "tp1": tp1, "tp2": tp2,
            "risk_pct": risk / c, "rr": rr, "note": note,
            "scale": "אפשרות: לממש 25% בכל 5-10% תנועה לטובה"}


def tally(report: Report) -> str:
    bulls = sum(ch.vote > 0 for ch in report.checks)
    bears = sum(ch.vote < 0 for ch in report.checks)
    if bulls >= bears + 2:
        side = "נראה שהקונים בשליטה"
    elif bears >= bulls + 2:
        side = "נראה שהמוכרים בשליטה"
    else:
        side = "לא ברור מי בשליטה - לפי מיכה: לא נכנסים, שמים התראה"
    return f"{bulls} סימנים לקונים, {bears} למוכרים: {side}"
