"""Micha Stocks' "20 method" (TA lesson 7; micha/lessons/04_BKHMoU4fysU.txt) as rules.

Daily bars, judged at the close.  Seven items, each bull (+1) / bear (-1) / none (0):
    candle   a bullish / bearish candle pattern on the last bar(s), or a strong
             candle on more volume than the other side's last day
    trend    1-4 weeks: close above its level 20 AND 5 sessions ago / below both
    volume   against the 5-day move: falling on falling volume = sellers tiring
             (bull), falling on rising volume (bear), rising on rising (bull),
             rising on falling (bear)
    sma20    distance: >= 1 ATR below SMA20 = room back up (bull); >= 1 ATR above (bear)
    gaps     an open gap above = magnet up (bull); only below (bear); none/both = 0
    levels   the last 2 days tested support (low within 0.5 ATR) and it held (bull);
             tested resistance and it held (bear).  Swing levels plus the 1-year
             Fibonacci levels, as in the checklist lesson ("they also serve as
             supports and resistances", micha/lessons/11_brkmFtmHlZ8.txt [06:42])
    cci      CCI(14) turning up after being under -100 in the last 5 days (bull);
             turning down after being over +100 (bear)

LONG SETUP -- "fill the whole column": no bearish item, levels AND cci bullish
(the pivot at support) and at least 5 of the 7 bullish.  The lesson says a
full column; a missing gap or a mixed trend counts as neutral rather than a
veto (Micha's Shopify example has no gap).  That threshold is my reading.
PLAN: entry next open; stop just under the tested support (0.1 ATR); TP1 the
nearest resistance or open-gap edge above, TP2 the next one; TP1 must be at
least 1x the risk away.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from checklist.lecture import LectureConfig, control_candles, trend
from patterns.candles import EXPECTS, shapes
from patterns.config import PatternConfig
from patterns.swings import atr
from sweep.indicators import pine_sma

from .checklist import open_gaps

ITEMS = ("candle", "trend", "volume", "sma20", "gaps", "levels", "cci")
HE = {"candle": "צורת הנר", "trend": "טרנד (שבוע-חודש)", "volume": "ווליום ביחס לטרנד",
      "sma20": "מרחק מממוצע 20", "gaps": "גאפים", "levels": "תמיכה/התנגדות", "cci": "CCI"}


def cci(h, l, c, n: int = 14) -> np.ndarray:
    tp = pd.Series((h + l + c) / 3.0)
    mean = tp.rolling(n).mean()
    dev = tp.rolling(n).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return ((tp - mean) / (0.015 * dev)).to_numpy()


def swing_levels(h, l, c, t: int, k: int = 3, lookback: int = 120):
    """Unbroken swing highs above and swing lows below the close of bar t,
    using only bars up to t: (resistances ascending, supports descending)."""
    highs, lows = set(), set()
    for p in range(max(k, t - lookback), t - k + 1):
        after = slice(p + 1, t + 1)
        if h[p] >= h[p - k:p].max() and h[p] >= h[p + 1:p + k + 1].max():
            if h[p] > c[t] and c[after].max() <= h[p]:
                highs.add(float(h[p]))
        if l[p] <= l[p - k:p].min() and l[p] <= l[p + 1:p + k + 1].min():
            if l[p] < c[t] and c[after].min() >= l[p]:
                lows.add(float(l[p]))
    return sorted(highs), sorted(lows, reverse=True)


class Method20:
    """Precomputed indicators for one stock; evaluate any bar causally."""

    def __init__(self, bars: pd.DataFrame):
        self.bars = bars
        self.o, self.h, self.l, self.c, self.v = (bars[k].to_numpy(float)
                                                  for k in ("open", "high", "low", "close", "volume"))
        o, h, l, c, v = self.o, self.h, self.l, self.c, self.v
        cfg = LectureConfig()
        self.sma = pine_sma(c, 20)
        self.atr = atr(h, l, c, 14)
        self.cci = cci(h, l, c, 14)
        self.up, self.down = trend(c, cfg)
        self.buy, self.sell = control_candles(o, h, l, c, v, cfg)
        self.patterns = {}
        for name, _, t1 in shapes(o, h, l, c, self.atr, PatternConfig()):
            self.patterns.setdefault(t1, set()).add(name)

    def items(self, t: int) -> dict:
        o, h, l, c, v, a = self.o, self.h, self.l, self.c, self.v, self.atr[t]
        out = {}
        names = self.patterns.get(t, set())
        exp = {EXPECTS[n] for n in names}
        cv = 1 if ("up" in exp or self.buy[t]) and "down" not in exp and not self.sell[t] else \
            -1 if ("down" in exp or self.sell[t]) and "up" not in exp and not self.buy[t] else 0
        strong = "נר ירוק חזק על ווליום" if self.buy[t] else "נר אדום חזק על ווליום" if self.sell[t] else ""
        out["candle"] = (cv, ", ".join(sorted(names) + ([strong] if strong else [])) or "אין תצורה ברורה")

        tv = 1 if self.up[t] else -1 if self.down[t] else 0
        out["trend"] = (tv, f"20 ימים {c[t] / c[t - 20] - 1:+.1%}, 5 ימים {c[t] / c[t - 5] - 1:+.1%}")

        dp = c[t] - c[t - 5]
        v_now, v_prev = v[t - 4:t + 1].mean(), v[t - 9:t - 4].mean()
        falling_vol = v_now < v_prev
        if dp < 0:
            out["volume"] = (1, "ירידה על ווליום יורד - המוכרים מתעייפים") if falling_vol else \
                (-1, "ירידה על ווליום עולה")
        else:
            out["volume"] = (-1, "עלייה על ווליום יורד - עלייה חלשה") if falling_vol else \
                (1, "עלייה על ווליום עולה")

        dist = (c[t] - self.sma[t]) / a
        sv = 1 if dist <= -1 else -1 if dist >= 1 else 0
        out["sma20"] = (sv, f"{dist:+.1f} ATR מהממוצע ({c[t] / self.sma[t] - 1:+.1%})")

        above, below = open_gaps(o[:t + 1], h[:t + 1], l[:t + 1])
        gv = 1 if above and not below else -1 if below and not above else 0
        parts = ([f"מעל {min(g[0] for g in above):.2f}"] if above else []) + \
                ([f"מתחת {max(g[1] for g in below):.2f}"] if below else [])
        out["gaps"] = (gv, "גאפ פתוח " + ", ".join(parts) if parts else "אין גאפ פתוח")

        res, sup = swing_levels(h, l, c, t)
        fib = {float(y): f"פיבונאצ'י {r * 100:.1f}%" for r, y in fib_levels(h, l, t)["levels"].items()}
        sup_all = sorted(set(sup) | {y for y in fib if y < c[t]}, reverse=True)   # checklist lesson: Fibonacci
        res_all = sorted(set(res) | {y for y in fib if y > c[t]})                # levels are S/R too
        tag = lambda x: f" ({fib[x]})" if x in fib else ""                        # noqa: E731
        low2, high2 = min(l[t - 1], l[t]), max(h[t - 1], h[t])
        if sup_all and low2 <= sup_all[0] + 0.5 * a:
            out["levels"] = (1, f"נבדקה תמיכה {sup_all[0]:.2f}{tag(sup_all[0])} והחזיקה")
        elif res_all and high2 >= res_all[0] - 0.5 * a:
            out["levels"] = (-1, f"נבדקה התנגדות {res_all[0]:.2f}{tag(res_all[0])} והחזיקה")
        else:
            out["levels"] = (0, (f"תמיכה {sup_all[0]:.2f}{tag(sup_all[0])}" if sup_all else "אין תמיכה") + ", " +
                             (f"התנגדות {res_all[0]:.2f}{tag(res_all[0])}" if res_all else "אין התנגדות"))

        x = self.cci
        lv = 1 if np.nanmin(x[t - 4:t + 1]) < -100 and x[t] > x[t - 1] else \
            -1 if np.nanmax(x[t - 4:t + 1]) > 100 and x[t] < x[t - 1] else 0
        out["cci"] = (lv, f"{x[t]:.0f}" + (" - מסתובב למעלה ממכירת יתר" if lv > 0 else
                                          " - מסתובב למטה מקניית יתר" if lv < 0 else ""))
        self._levels = (res, sup, above, below)
        return out

    def setup(self, t: int) -> dict:
        items = self.items(t)
        res, sup, above, below = self._levels
        votes = [items[k][0] for k in ITEMS]
        bulls, bears = votes.count(1), votes.count(-1)
        ok = bears == 0 and items["levels"][0] == 1 and items["cci"][0] == 1 and bulls >= 5
        plan = {"side": None, "bulls": bulls, "bears": bears}
        if items["levels"][0] == 1 and sup:
            c, a = self.c[t], self.atr[t]
            stop = sup[0] - 0.1 * a
            targets = sorted({x for x in res + [g[0] for g in above] if x > c})
            if targets and c > stop:
                tp1 = targets[0]
                tp2 = targets[1] if len(targets) > 1 else tp1
                rr = (tp1 - c) / (c - stop)
                plan.update({"stop": stop, "tp1": tp1, "tp2": tp2, "rr": rr, "support": sup[0]})
                if ok and rr >= 1:
                    plan["side"] = "לונג"
        return {"items": items, "long": plan["side"] is not None, "plan": plan,
                "resistance": res[0] if res else np.nan, "support": sup[0] if sup else np.nan,
                "gaps_above": above, "gaps_below": below}


def fib_levels(h, l, t: int, lookback: int = 252) -> dict:
    """Fibonacci retracements (38.2 / 50 / 61.8%) of the largest move in the last
    `lookback` bars.  The checklist lesson lists "Fib levels" under support/resistance,
    so they count in the S/R item and as supports / targets in the plan."""
    i0 = max(0, t - lookback + 1)
    hi_i = i0 + int(np.argmax(h[i0:t + 1]))
    lo_i = i0 + int(np.argmin(l[i0:t + 1]))
    top, bottom = float(h[hi_i]), float(l[lo_i])
    rise = hi_i > lo_i                                  # the move ended at the high
    levels = {r: (top - r * (top - bottom)) if rise else (bottom + r * (top - bottom))
              for r in (0.382, 0.5, 0.618)}
    return {"rise": rise, "top": top, "bottom": bottom, "levels": levels}


def trailing_pct(close: float, atr_value: float) -> float:
    """Micha's trailing stop: 2-4% depending on how fast the stock moves (~1 ATR)."""
    return float(min(0.04, max(0.02, round(atr_value / close, 2))))


def actions(m: "Method20", t: int, s: dict = None) -> dict:
    """What to do per the lessons: a limit buy at the turn, a buy-stop over
    resistance for a breakout, or an alert at support to wait for the turn."""
    s = s or m.setup(t)
    c, a, it = m.c[t], m.atr[t], s["items"]
    p = s["plan"]
    trail = trailing_pct(c, a)
    out = {"trail": trail, "status": "אין עמודה"}
    if s["long"]:
        out.update(status="עמודה מלאה", action="קנייה בלימיט", price=c, stop=p["stop"],
                   tp1=p["tp1"], tp2=p["tp2"], rr=p["rr"])
        return out
    res, sup = s["resistance"], s["support"]
    near_full = p["bulls"] >= 4 and p["bears"] == 0
    if near_full:
        out["status"] = "כמעט מלאה"
    if it["trend"][0] == 1 and np.isfinite(res) and 0 < (res - c) / c <= 0.03 and p["bears"] <= 1:
        trigger = res + 0.1 * a
        stop = sup - 0.1 * a if np.isfinite(sup) and sup < c else c - 2 * a
        out.update(action="קניית פריצה (Buy Stop)", price=trigger, stop=stop,
                   risk=(trigger - stop) / trigger)
    elif np.isfinite(sup):
        out.update(action="התראה בתמיכה - לחכות להסתובבות", price=sup)
    else:
        out.update(action="לחכות")
    return out


KIND_HE = {"now": "העמודה מלאה - נכנסים בהסתובבות בתמיכה",
           "breakout": "קניית פריצה - רק אם המחיר עובר את ההתנגדות",
           "wait": "מחכים שהמחיר יגיע לתמיכה ויסתובב שם למעלה"}

STOP_RATIO, STOP_MIN, STOP_MAX = 2.0, 0.02, 0.05       # stop = gain to TP1 / 2, within 2%-5%


def trade_plan(m: "Method20", t: int, s: dict = None, act: dict = None, fib: dict = None):
    """The plan from Micha's lessons, with the stop rule the user chose.

    Technical analysis 7 (the 20 method): wait for the stock at support, enter
    only on the turn there, targets: the first resistance, then the gap, then the
    next resistance.  His stop just under that support ("not a matter of percent")
    kept getting hit by noise, so the main stop follows his "5 things before
    buying" example instead (see below).  General 39: a buy-stop above resistance for a
    breakout; a broken resistance becomes support, so its stop sits just under it.
    Support is the nearest level below the price he would draw on the chart:
    a swing low, or else the recent (20- / 60-day) low.  At the user's request
    (2026-09-15) Fibonacci levels of the last year also count as supports and targets.
    """
    s = s or m.setup(t)
    act = act or actions(m, t, s)
    a, c, h, l = m.atr[t], m.c[t], m.h, m.l
    fibs = [(float(y), f"פיבונאצ'י {r * 100:.1f}%") for r, y in (fib or {}).get("levels", {}).items()]
    lows = [(s["support"], "שפל קודם"), (float(l[t - 19:t + 1].min()), "שפל 20 יום"),
            (float(l[max(0, t - 59):t + 1].min()), "שפל 60 יום")] + fibs
    support, support_src = max(((x, src) for x, src in lows if np.isfinite(x) and x <= c), key=lambda z: z[0])
    if s["long"]:
        kind, entry, stop = "now", c, s["plan"]["stop"]
    elif "stop" in act:
        kind, entry, stop = "breakout", act["price"], s["resistance"] - 0.1 * a
    else:
        kind, entry, stop = "wait", support + 0.1 * a, support - 0.1 * a
    above = [(g[0], "גאפ") for g in s["gaps_above"]] + [(s["resistance"], "התנגדות"),
             (float(h[t - 19:t + 1].max()), "שיא 20 יום"), (float(h[max(0, t - 59):t + 1].max()), "שיא 60 יום")] + fibs
    targets = []                                          # (price, source), levels within 0.5 ATR merged
    for x, src in sorted((x, src) for x, src in above if np.isfinite(x) and x > entry + 0.5 * a):
        if not targets or x - targets[-1][0] > 0.5 * a:
            targets.append((float(x), src))
    if not targets or stop >= entry:
        return None
    tp1, tp1_src = targets[0]
    tp2, tp2_src = targets[1] if len(targets) > 1 else (None, None)
    # Stop chosen by the user (2026-09-15), from Micha's "5 things before buying" example
    # (a 5% stop for a +10% target, "5% at most"): the gain to TP1 divided by 2, kept
    # within 2%-5% (2% = his smallest trailing stop).  The stop just under support is
    # kept for information.  A target too close for 1:2 is marked not worth entering.
    gain = tp1 / entry - 1
    stop_pct = min(max(gain / STOP_RATIO, STOP_MIN), STOP_MAX)
    rr = gain / stop_pct
    return {"kind": kind, "entry": float(entry), "stop": float(entry * (1 - stop_pct)), "tp1": tp1, "tp2": tp2,
            "stop_pct": stop_pct, "stop_support": float(stop), "risk": stop_pct, "rr": rr,
            "rr_show": float(np.floor(rr * 10 + 1e-6) / 10),   # rounded down, so 1.95 never shows as 1:2.0
            "worth": bool(rr >= STOP_RATIO - 1e-9), "distance": entry / c - 1,
            "tp1_src": tp1_src, "tp2_src": tp2_src, "support": float(support), "support_src": support_src}


def follow(o, h, l, c, e: int, stop: float, tp1: float, tp2: float) -> dict:
    """Half at TP1 (stop moves to entry), the rest at TP2; stop counts first in a day."""
    entry, left, pnl, half = o[e], 1.0, 0.0, False
    for k in range(e, len(c)):
        if l[k] <= stop:
            px = min(stop, o[k]) if k > e else stop
            pnl += left * (px - entry)
            return {"result": "TP1 ואז סטופ בכניסה" if half else "סטופ", "pnl": pnl, "exit_day": k}
        if not half and h[k] >= tp1:
            if tp2 <= tp1:
                return {"result": "TP1", "pnl": tp1 - entry, "exit_day": k}
            pnl, left, half, stop = pnl + 0.5 * (tp1 - entry), 0.5, True, max(stop, entry)
        if half and h[k] >= tp2:
            return {"result": "TP2", "pnl": pnl + 0.5 * (tp2 - entry), "exit_day": k}
    return {"result": ("TP1, " if half else "") + "עדיין פתוח", "pnl": pnl + left * (c[-1] - entry),
            "exit_day": len(c) - 1}


def replay(bars: pd.DataFrame, months: int, max_risk: float = 0.0) -> list:
    m = Method20(bars)
    o, h, l, c = m.o, m.h, m.l, m.c
    first = int(bars.index.searchsorted(bars.index[-1] - pd.DateOffset(months=months)))
    trades, busy = [], -1
    for t in range(max(first, 130), len(c) - 1):
        if t <= busy or not (np.nanmin(m.cci[t - 4:t + 1]) < -100 and m.cci[t] > m.cci[t - 1]):
            continue                                   # cheap pre-filter: the CCI pivot is required
        s = m.setup(t)
        if not s["long"]:
            continue
        p, e = s["plan"], t + 1
        if o[e] <= p["stop"] or o[e] >= p["tp1"]:
            continue
        if max_risk and (o[e] - p["stop"]) / o[e] > max_risk:
            continue                                   # too far above the support: no entry
        out = follow(o, h, l, c, e, p["stop"], p["tp1"], p["tp2"])
        risk = o[e] - p["stop"]
        trades.append({"signal": bars.index[t].date(), "entry": round(o[e], 2), "SL": round(p["stop"], 2),
                       "TP1": round(p["tp1"], 2), "TP2": round(p["tp2"], 2), "risk": f"{risk / o[e]:.1%}",
                       "result": out["result"], "exit_date": bars.index[out["exit_day"]].date(),
                       "change": f"{out['pnl'] / o[e]:+.1%}", "R": round(out["pnl"] / risk, 2)})
        busy = out["exit_day"]
    return trades


def turned_up(o, h, l, c, t: int, support: float, atr: float) -> bool:
    """The turn Micha waits for: the day dips to the support and closes green and strong.

    today's low within 0.5 ATR of the support, a green candle, the close in the top
    third of the day's range, and a close above yesterday's close."""
    return (l[t] <= support + 0.5 * atr and c[t] > o[t] and c[t] > c[t - 1]
            and c[t] >= l[t] + 0.66 * (h[t] - l[t]))
