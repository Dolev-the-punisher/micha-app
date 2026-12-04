"""Micha Stocks' "20 method" checklist on one or more stocks (daily bars from Yahoo).

    python micha_check.py AAPL
    python micha_check.py AAPL NVDA MSFT --no-chart

Prints the seven items (bull / bear), whether the long column is full (pivot at
support), the plan (stop = gain to TP1 / 2 within 2%-5%, TP1 / TP2 at resistance or gaps),
basic fundamentals (Micha uses them for long-term investing only) and the next
earnings date, and saves a chart to micha_out/.  A decision aid only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys

import pandas as pd

from micha.chart import draw
from micha.method20 import HE, ITEMS, KIND_HE, Method20, actions, fib_levels, trade_plan
from micha.dataquality import fill_missing_days
from micha.stages import stage

OUT = "micha_out"
FUND = [("marketCap", "שווי שוק", "cap"), ("revenueGrowth", "צמיחת הכנסות", "pct"),
        ("earningsGrowth", "צמיחת רווחים", "pct"), ("profitMargins", "שולי רווח", "pct"),
        ("trailingPE", "מכפיל", "x"), ("forwardPE", "מכפיל עתידי", "x")]


def completed(bars):
    """Drop today's bar while the US session is still open (Micha reads the chart after the close)."""
    now = pd.Timestamp.now(tz="America/New_York")
    if len(bars) and bars.index[-1].date() == now.date() and now.hour < 16:
        return bars.iloc[:-1]
    return bars


def live_note(live, closed):
    """'HH:MM Israel time' while `live` still holds today's unfinished bar, else None."""
    if len(live) == len(closed):
        return None
    return pd.Timestamp.now(tz="Asia/Jerusalem").strftime("%H:%M") + " שעון ישראל"


def fetch(symbol: str):
    import yfinance as yf
    tk = yf.Ticker(symbol)
    # Real traded prices (split-adjusted only), as TradingView shows them -- not dividend-adjusted.
    bars = tk.history(start=str(dt.date.today() - dt.timedelta(days=650)), interval="1d", auto_adjust=False)
    bars = bars.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    bars.index = pd.to_datetime(bars.index).tz_localize(None)
    bars = fill_missing_days(bars, symbol)      # Yahoo sometimes drops a session
    try:
        info = tk.info or {}
    except Exception:  # noqa: BLE001
        info = {}
    earnings = None
    try:
        ed = tk.get_earnings_dates(limit=8)
        today = pd.Timestamp.today().normalize()
        future = [d.tz_localize(None) for d in ed.index if d.tz_localize(None) >= today]
        earnings = min(future) if future else None
    except Exception:  # noqa: BLE001
        pass
    return bars, info, earnings


def fmt(value, kind):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    return {"cap": lambda x: f"${x / 1e9:,.1f}B", "pct": lambda x: f"{x:+.1%}",
            "x": lambda x: f"{x:.1f}"}[kind](value)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("symbols", nargs="+")
    ap.add_argument("--no-chart", action="store_true")
    args = ap.parse_args()
    for sym in dict.fromkeys(s.upper() for s in args.symbols):
        live, info, earnings = fetch(sym)                 # includes today's bar while it is still open
        bars = completed(live)                            # the plan uses closed candles only
        now = live_note(live, bars)
        if len(bars) < 140:
            print(f"{sym}: לא מספיק נתונים")
            continue
        m = Method20(bars)
        t = len(bars) - 1
        s = m.setup(t)
        p = s["plan"]
        print(f"\n=== {sym}  {bars.index[t].date()}  סגירה {m.c[t]:.2f} ===")
        if now:
            print(f" מחיר עכשיו: {live['close'].iloc[-1]:.2f} ({now}, הנר של היום עוד לא נסגר)")
        for k in ITEMS:
            vote, text = s["items"][k]
            print(f" [{ {1: 'שורי', -1: 'דובי', 0: '  - '}[vote] }] {HE[k]}: {text}")
        print(f" >> {p['bulls']} שוריים, {p['bears']} דוביים")
        ma150 = bars["close"].rolling(150).mean().iloc[t]
        if pd.notna(ma150):                               # as in the user's TradingView panel; not counted in the column
            side = "מעל" if m.c[t] > ma150 else "מתחת"
            print(f" ממוצע 150 (לידיעה, לא נספר בעמודה): {side} לממוצע {ma150:.2f} ({m.c[t] / ma150 - 1:+.1%})")
            st = stage(bars["close"], bars["low"], t)       # Micha's four stages: how much of the planned amount
            print(f" {st['text']} -> {st['size']}")
        fib = fib_levels(m.h, m.l, t)
        move = (f"עלייה מ-{fib['bottom']:.2f} ל-{fib['top']:.2f}" if fib["rise"]
                else f"ירידה מ-{fib['top']:.2f} ל-{fib['bottom']:.2f}")
        lv = " | ".join(f"{r * 100:.1f}%: {x:.2f} ({'התנגדות' if x > m.c[t] else 'תמיכה'})"
                        for r, x in fib["levels"].items())
        near = min(fib["levels"].values(), key=lambda x: abs(x - m.c[t]))
        print(f" פיבונאצ'י (משמש כתמיכות ויעדים בתכנית, לא נספר בעמודה) - {move} בשנה האחרונה; {lv}; "
              f"הקרובה {near:.2f} ({near / m.c[t] - 1:+.1%})")
        act = actions(m, t, s)
        tp = trade_plan(m, t, s, act, fib)
        print(f" סטטוס: {act['status']}")
        if tp:
            print(f" תכנית ({KIND_HE[tp['kind']]}):")
            print(f"   כניסה:      {tp['entry']:.2f}  ({tp['distance']:+.1%} מהסגירה האחרונה; תמיכה {tp['support']:.2f} - {tp['support_src']})")
            print(f"   סטופ לוס:   {tp['stop']:.2f}  ({tp['stop_pct']:.1%} = הרווח עד יעד 1 חלקי 2, בין 2% ל-5%)")
            print(f"   יעד 1:      {tp['tp1']:.2f}  ({tp['tp1'] / tp['entry'] - 1:+.1%}, יחס סטופ/רווח 1:{tp['rr_show']:.1f}) - {tp['tp1_src']}")
            if not tp["worth"]:
                print("   ❌ יעד 1 קרוב מדי ליחס 1:2 - לא שווה להיכנס")
            print(f"   (לידיעה: סטופ צמוד מתחת לתמיכה היה {tp['stop_support']:.2f})")
            if tp["tp2"] is not None:
                print(f"   יעד 2:      {tp['tp2']:.2f}  ({tp['tp2'] / tp['entry'] - 1:+.1%}) - {tp['tp2_src']}")
            print(f"   אחרי יעד 1: סטופ נגרר {act['trail']:.0%} מתחת לשיא (לפי מיכה 2-4%)")
        else:
            print(" תכנית: אין כרגע רמות ברורות לכניסה - לחכות")
        if earnings is not None:
            print(f" דוח הבא: {earnings.date()} (בעוד {(earnings - bars.index[t]).days} ימים)")
        print(" פונדמנטלס (להשקעה ארוכת טווח): " + " | ".join(f"{he} {fmt(info.get(k), kind)}" for k, he, kind in FUND))
        if not args.no_chart:
            os.makedirs(OUT, exist_ok=True)
            path = os.path.join(OUT, f"{sym}_{live.index[-1].date()}.png")
            sup_line = tp["entry"] - 0.1 * m.atr[t] if tp and tp["kind"] == "wait" else s["support"]
            draw(live, path, sym, m.sma, tp, sup_line, s["resistance"], fib, live=now)
            print(f" גרף: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
