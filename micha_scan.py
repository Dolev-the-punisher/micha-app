"""Daily Micha "20 method" scan over a watchlist -- one line per stock.

    python micha_scan.py                    # micha/watchlist.txt
    python micha_scan.py AAPL NVDA MSFT     # or given symbols
    python micha_scan.py --sp500 --candidates   # all S&P 500, only full / nearly full / breakouts
    python micha_scan.py --all --candidates     # all US common stocks with market cap >= $1B

Run after the US close.  Columns: bulls/bears of the seven items, column
status, and the action from the lessons -- limit buy at the turn (full
column), buy-stop over resistance (breakout), or an alert at support.
Full / nearly full columns first.  Use micha_check.py SYMBOL for the details.
A decision aid only.
"""

from __future__ import annotations

import datetime as dt
import sys

import pandas as pd

from micha.method20 import Method20, actions, fib_levels, trade_plan, turned_up
from micha.dataquality import fill_missing_days
from micha.stages import stage
from micha_check import completed

ORDER = {"עמודה מלאה": 0, "כמעט מלאה": 1, "אין עמודה": 2}


def fetch(symbols, chunk: int = 200):
    out = {}
    for k in range(0, len(symbols), chunk):
        out.update(fetch_chunk(symbols[k:k + chunk]))
    return out


def fetch_chunk(symbols):
    import yfinance as yf
    start = str(dt.date.today() - dt.timedelta(days=550))
    df = yf.download(symbols, start=start, interval="1d", auto_adjust=False, progress=False,
                     group_by="ticker", threads=True)
    out = {}
    for s in symbols:
        try:
            d = df[s].rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
        except KeyError:
            continue
        if len(d) >= 140:
            d.index = pd.to_datetime(d.index).tz_localize(None)
            out[s] = completed(fill_missing_days(d, s))   # Yahoo sometimes drops a session
    return out


def sp500() -> list:
    """The index members, from Wikipedia, falling back to the datasets.io mirror
    (Wikipedia started returning a page without the table, 2026-09-24)."""
    import io
    import requests
    try:
        r = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                         headers={"User-Agent": "Mozilla/5.0 research script"}, timeout=30)
        t = pd.read_html(io.StringIO(r.text))[0]
    except Exception:  # noqa: BLE001
        r = requests.get("https://raw.githubusercontent.com/datasets/s-and-p-500-companies/"
                         "master/data/constituents.csv", timeout=30)
        t = pd.read_csv(io.StringIO(r.text))
    return sorted(t["Symbol"].astype(str).str.replace(".", "-", regex=False))


def us_stocks(min_cap: float = 1e9) -> list:
    """US-listed common stocks (Nasdaq / NYSE / AMEX) with market cap >= min_cap."""
    import requests
    h = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "application/json"}
    rows = []
    for ex in ("nasdaq", "nyse", "amex"):
        r = requests.get(f"https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=10000&exchange={ex}",
                         headers=h, timeout=60)
        rows += r.json()["data"]["table"]["rows"]
    df = pd.DataFrame(rows)
    df["cap"] = pd.to_numeric(df["marketCap"].astype(str).str.replace(",", ""), errors="coerce")
    common = ~df["name"].str.contains(r"Warrant|Preferred(?! Bank)|Depositary|\bUnits?\b|\bRights?\b|Notes|\bBonds?\b|Debentures|\bETFs?\b|\bFunds?\b",
                                       case=False, regex=True)   # whole words: "ETF" is also inside "Netflix"
    df["symbol"] = df["symbol"].str.strip().str.replace("/", "-", regex=False)   # share classes: BRK/B is BRK-B
    ok = df[common & (df["cap"] >= min_cap) & ~df["symbol"].str.contains(r"[\^ ]", regex=True)]
    return sorted(set(ok["symbol"].str.strip().str.replace(".", "-", regex=False)))


def level(price, close) -> str:
    """'41.27 (+5.5%)' -- the level and its distance from the last close."""
    if price is None or not pd.notna(price):
        return "-"
    return f"{price:.2f} ({price / close - 1:+.1%})"


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--all" in sys.argv:
        symbols = us_stocks()
    elif "--sp500" in sys.argv:
        symbols = sp500()
    else:
        symbols = [s.upper() for s in args] or open("micha/watchlist.txt").read().split()
    rows = []
    for sym, bars in fetch(list(dict.fromkeys(symbols))).items():
        m = Method20(bars)
        t = len(bars) - 1
        s = m.setup(t)
        act = actions(m, t, s)
        tp = trade_plan(m, t, s, act, fib_levels(m.h, m.l, t))
        c = m.c[t]
        line = {"מניה": sym, "שלב": stage(bars["close"], bars["low"], t)["stage"],
                "שורי": s["plan"]["bulls"], "דובי": s["plan"]["bears"],
                "סטטוס": act["status"], "פעולה": act["action"],
                # each column shows the level and how far the last close is from it
                "לסטופ": level(tp and tp["stop"], c),
                "לרווח": level(tp and tp["tp1"], c),
                "לכניסה": level(tp and tp["entry"], c),
                # the green, strong candle at the support that made the backtest profitable
                "הסתובבות": "כן" if turned_up(m.o, m.h, m.l, m.c, t, s["plan"].get("support", float("nan")),
                                              m.atr[t]) else ""}
        rows.append(line)
    if not rows:
        print("אין נתונים")
        return 1
    df = pd.DataFrame(rows)
    df = df.sort_values(["סטטוס", "שורי"], key=lambda col: col.map(ORDER) if col.name == "סטטוס" else -col)
    pd.set_option("display.width", 200)
    print(f"סריקת שיטת ה-20 ({dt.date.today()}), {len(df)} מניות:")
    print(df["סטטוס"].value_counts().to_string(), "\n")
    if "--candidates" in sys.argv:
        df = df[(df["סטטוס"] != "אין עמודה") | df["פעולה"].str.contains("פריצה")]
        print(f"מועמדות (עמודה מלאה / כמעט מלאה / קניית פריצה): {len(df)}\n")
    show = df.drop(columns=["פעולה", "סטטוס", "שורי", "דובי"])
    show.insert(1, "שורי\דובי", df["שורי"].astype(str) + "\\" + df["דובי"].astype(str))
    print(show.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
