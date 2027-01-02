"""Micha app: scan for entries by the 20 method and keep a trade journal, in the browser.

    python micha_app.py          # opens http://127.0.0.1:8765

Everything runs on this computer.  Data (scans and the journal) lives in micha_app_data/.
The scan uses the same code as micha_scan.py / micha_rank.py; the plan is built on closed
daily candles, and the "now" price is the live one while the US session is open.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import socket
import sys
import threading
import time
import traceback
import uuid
import warnings
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pandas as pd

from micha.dataquality import fill_missing_days
from micha.method20 import Method20, actions, fib_levels, trade_plan, turned_up
from micha.stages import SIZE, stage
from micha_check import completed

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
DATA = os.path.join(HERE, "micha_app_data")
JOURNAL = os.path.join(DATA, "journal.json")
POSITIONS = os.path.join(HERE, "micha", "positions.json")
PORT = 8765
EXCH = {"NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ", "NAS": "NASDAQ",
        "NYQ": "NYSE", "NYS": "NYSE", "ASE": "AMEX", "PCX": "AMEX", "BTS": "CBOE"}
EARNINGS_DAYS = 7          # the checklist: no earnings within 7 days
MAX_DISTANCE = 0.03        # the entry must be within 3% of the price
COMPACT = ("now", "close", "stage", "bulls", "bears", "status", "turn", "kind", "entry", "stop",
           "tp1", "tp2", "rr", "worth", "distance", "gain1")   # per stock, for the cloud app (plan + price of every name)
KIND = {"now": "עמודה מלאה - כניסה", "breakout": "קניית פריצה", "wait": "מחכים לתמיכה"}

warnings.filterwarnings("ignore")
os.makedirs(DATA, exist_ok=True)
LOCK = threading.Lock()
JOB = {"running": False, "phase": "", "done": 0, "total": 0, "error": None, "started": None}


# ---------------------------------------------------------------- helpers

def num(x, nd=2):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, nd)


def load(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save(path, obj, compact=False):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, **({"separators": (",", ":")} if compact else {"indent": 1}))
    os.replace(tmp, path)


COLS = ["open", "high", "low", "close", "volume"]


def daily_from_hourly(h):
    """One bar per session from Yahoo's 60-minute bars, on New York dates."""
    h = h.rename(columns=str.lower)[COLS].dropna()
    idx = pd.to_datetime(h.index)
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    return h.groupby(idx.normalize()).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})


def last_session():
    """The last session that has closed, by SPY's hourly bars (they are there before the daily one)."""
    import yfinance as yf
    h = yf.Ticker("SPY").history(period="10d", interval="60m", auto_adjust=False)
    return completed(daily_from_hourly(h)).index[-1]


def fill_last_session(frames, day, chunk=200):
    """In the evening Yahoo often has no daily bar yet for today: build it from the hourly bars."""
    import yfinance as yf
    late = [s for s, d in frames.items() if d.index[-1] < day]
    for k in range(0, len(late), chunk):
        part = late[k:k + chunk]
        try:
            df = yf.download(part, period="5d", interval="60m", auto_adjust=False, progress=False,
                             group_by="ticker", threads=True)
        except Exception:  # noqa: BLE001
            continue
        for s in part:
            try:
                h, d = daily_from_hourly(df[s]), frames[s]
                add = h[(h.index > d.index[-1]) & (h.index <= day)].copy()
                if add.empty:
                    continue
                both = h.index.intersection(d.index)          # hourly volume misses the auctions: scale it
                if len(both):
                    ratio = (d.loc[both, "volume"] / h.loc[both, "volume"]).median()
                    if 0.5 < ratio < 3:
                        add["volume"] *= ratio
                frames[s] = pd.concat([d, add])
            except Exception:  # noqa: BLE001
                continue


def download(symbols, days=550, chunk=200, progress=None):
    """{symbol: (live bars, closed bars)} - the live bars keep today's unfinished candle."""
    import yfinance as yf
    out, frames = {}, {}
    start = str(dt.date.today() - dt.timedelta(days=days))
    for k in range(0, len(symbols), chunk):
        part = symbols[k:k + chunk]
        try:
            df = yf.download(part, start=start, interval="1d", auto_adjust=False, progress=False,
                             group_by="ticker", threads=True)
        except Exception:  # noqa: BLE001
            df = None
        for s in part:
            try:
                d = df[s].rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
            except Exception:  # noqa: BLE001
                continue
            if len(d) >= 140:
                d.index = pd.to_datetime(d.index).tz_localize(None)
                try:
                    d = fill_missing_days(d, s)
                except Exception:  # noqa: BLE001
                    pass
                frames[s] = d
        if progress:
            progress(min(k + chunk, len(symbols)))
    try:
        fill_last_session(frames, last_session())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    for s, d in frames.items():
        out[s] = (d, completed(d))
    return out


def analyze(sym, live, bars):
    """The method's read of one stock on closed candles, plus the live price."""
    m = Method20(bars)
    t = len(bars) - 1
    s = m.setup(t)
    act = actions(m, t, s)
    tp = trade_plan(m, t, s, act, fib_levels(m.h, m.l, t))
    st = stage(bars["close"], bars["low"], t)
    now = float(live["close"].iloc[-1])
    row = {"symbol": sym, "date": str(bars.index[t].date()), "close": num(m.c[t]), "now": num(now),
           "live": len(live) != len(bars), "bulls": s["plan"]["bulls"], "bears": s["plan"]["bears"],
           "status": act["status"], "stage": st["stage"], "stage_text": st["text"], "size": SIZE[st["stage"]],
           "turn": bool(turned_up(m.o, m.h, m.l, m.c, t, s["plan"].get("support", float("nan")), m.atr[t])),
           "items": {k: [v[0], v[1]] for k, v in s["items"].items()}}
    if tp:
        row.update({"kind": tp["kind"], "kind_text": KIND[tp["kind"]], "entry": num(tp["entry"]), "stop": num(tp["stop"]),
                    "stop_pct": num(tp["stop_pct"] * 100, 1), "tp1": num(tp["tp1"]), "tp2": num(tp["tp2"]),
                    "rr": num(tp["rr_show"], 1), "worth": tp["worth"], "distance": num(tp["distance"] * 100, 1),
                    "support": num(tp["support"]), "gain1": num((tp["tp1"] / tp["entry"] - 1) * 100, 1)})
    return row


def judge(row):
    """Why a candidate is out right now (None = it passes the checklist)."""
    if row.get("entry") is None:
        return "אין רמות ברורות"
    if not row["worth"]:
        return "יעד 1 קרוב מדי (פחות מ-1:2)"
    now, entry, stop, tp1 = row["now"], row["entry"], row["stop"], row["tp1"]
    if now <= stop and row["kind"] != "breakout":      # a buy-stop waits below: its stop can be above today's price
        return "המחיר כבר מתחת לסטופ"
    if now >= entry + 0.5 * (tp1 - entry):
        return "ברחה - עברה חצי מהדרך ליעד 1"
    if row["kind"] == "now" and now > entry and (tp1 - now) / (now - stop) < 2:
        return f"ברחה מהכניסה - במחיר עכשיו היחס 1:{(tp1 - now) / (now - stop):.1f}"
    if abs(entry / now - 1) > MAX_DISTANCE:
        return f"הכניסה רחוקה ({entry / now - 1:+.1%} מהמחיר)"
    e = row.get("earnings")
    if e and (pd.Timestamp(e) - pd.Timestamp.today().normalize()).days <= EARNINGS_DAYS:
        return f"דוח ב-{e}"
    return None


TIME = {"time-pre-market": "לפני הפתיחה", "time-after-hours": "אחרי הסגירה"}


def earnings_calendar(days=95):
    """{symbol: [date, when]} for every company reporting in the next `days` business days,
    from Nasdaq's earnings calendar (one request per day, all companies at once)."""
    import requests
    h = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "application/json"}

    failed = []              # in a row: Nasdaq sometimes never answers GitHub's servers, and 95 days of waiting took 38 minutes

    def day(d):
        for _ in range(2):
            if len(failed) >= 4:
                break
            try:
                r = requests.get(f"https://api.nasdaq.com/api/calendar/earnings?date={d.date()}", headers=h, timeout=10)
                rows = (r.json().get("data") or {}).get("rows") or []
                failed.clear()
                return d, rows
            except Exception:  # noqa: BLE001
                failed.append(d)
        return d, []

    out = {}
    with ThreadPoolExecutor(4) as ex:
        for d, rows in ex.map(day, pd.bdate_range(dt.date.today(), periods=days)):
            for r in rows:
                sym = str(r.get("symbol", "")).strip().replace(".", "-")
                if sym and (sym not in out or str(d.date()) < out[sym][0]):
                    out[sym] = [str(d.date()), TIME.get(r.get("time"), "")]
    return out


def earnings_all(symbols, progress=None):
    """{symbol: [date, when]}: Yahoo's next earnings date for every name (about a minute for
    2,300), with Nasdaq's calendar on top where it has the company (confirmed day + before/after)."""
    import yfinance as yf
    today = dt.date.today()

    def one(sym):
        try:
            d = (yf.Ticker(sym).calendar or {}).get("Earnings Date") or []
            d = [x for x in d if x >= today]
            return sym, [str(min(d)), ""] if d else None
        except Exception:  # noqa: BLE001
            return sym, None

    out, done = {}, 0
    for attempt in range(3):
        if attempt:         # Yahoo refused nearly everything ("Invalid Crumb"): log in again and retry
            time.sleep(45 * attempt)
            try:
                from yfinance.data import YfData
                YfData()._crumb = YfData()._cookie = None
            except Exception:  # noqa: BLE001
                pass
        todo = [s for s in symbols if s not in out]
        if todo:
            one(todo[0])    # alone first, so eight threads don't all fetch the cookie at once
        with ThreadPoolExecutor(8) as ex:
            for sym, v in ex.map(one, todo):
                if v:
                    out[sym] = v
                done += 1
                if progress:
                    progress(min(done, len(symbols)))
        if len(out) > len(symbols) / 2:
            break
    try:
        cal = earnings_calendar()
    except Exception:  # noqa: BLE001
        cal = {}
    for sym in symbols:
        if sym in cal:
            out[sym] = cal[sym]
    return out


def earnings_date(sym):
    import yfinance as yf
    try:
        ed = yf.Ticker(sym).get_earnings_dates(limit=8)
        today = pd.Timestamp.today().normalize()
        future = [d.tz_localize(None) for d in ed.index if d.tz_localize(None) >= today]
        return str(min(future).date()) if future else None
    except Exception:  # noqa: BLE001
        return None


def exchange(sym):
    """The listing exchange from Yahoo, never guessed (TFIN moved to NYSE, 2026-12-03)."""
    import yfinance as yf
    for _ in range(3):
        try:
            ex = yf.Ticker(sym).info.get("exchange", "")
            if ex:
                return EXCH.get(ex, "")
        except Exception:  # noqa: BLE001
            pass
    return ""


def tv_symbol(sym, ex):
    s = sym.replace("-", ".")
    return f"{ex}:{s}" if ex else s


def rank_key(r):
    return (-(r["bulls"] - r["bears"]), round(abs(r.get("distance") or 99)), -(r.get("gain1") or 0))


# ---------------------------------------------------------------- scan

def universe(name):
    from micha_scan import sp500, us_stocks
    if name == "sp500":
        return sp500()
    if name == "watchlist":
        return open("micha/watchlist.txt").read().split()
    cache = os.path.join(DATA, "universe.txt")       # the last good list, if Nasdaq's screener refuses us
    try:
        syms = us_stocks()
        if len(syms) > 1000:
            open(cache, "w").write("\n".join(syms))
            return syms
    except Exception:  # noqa: BLE001
        pass
    return open(cache).read().split()


def log(text):                 # in the GitHub run log, to see where the time goes
    print(f"{dt.datetime.now():%H:%M:%S} {text}", flush=True)


def save_bars(data, keep=400):
    """One small file of daily candles per stock, for the chart in the phone app."""
    folder = os.path.join(DATA, "bars")
    os.makedirs(folder, exist_ok=True)
    for sym, (_, bars) in data.items():
        b = bars.tail(keep)
        save(os.path.join(folder, f"{sym}.json"),
             {"t": [str(d.date()) for d in b.index], "v": [int(x) for x in b["volume"]],
              **{k[0]: [num(x, 4) for x in b[k]] for k in ("open", "high", "low", "close")}}, compact=True)


def run_scan(name):
    try:
        log("universe")
        JOB.update(running=True, phase="טוען את רשימת המניות", done=0, total=0, error=None,
                   started=dt.datetime.now().strftime("%H:%M"))
        symbols = list(dict.fromkeys(universe(name)))
        JOB.update(phase="מוריד נתונים", total=len(symbols))
        log(f"download {len(symbols)}")
        data = download(symbols, progress=lambda n: JOB.update(done=n))
        if len(data) < 0.8 * len(symbols):       # Yahoo refused part of the list: keep the last good scan
            raise RuntimeError(f"ירדו נתונים רק ל-{len(data)} מתוך {len(symbols)} מניות")
        day = last_session()
        have = sum(b.index[-1] >= day for _, b in data.values())
        if have < 0.9 * len(data):               # never publish yesterday's candles under today's date
            raise RuntimeError(f"הנר של {day.date()} קיים רק ל-{have} מתוך {len(data)} מניות")
        JOB.update(phase="מחשב את השיטה", done=0, total=len(data))
        save_bars(data)
        log("analyze")
        rows, compact = [], {}
        indexes = [b.index for _, b in data.values()]
        last = max((i[-1] for i in indexes), default=None)
        dates = max((i for i in indexes if i[-1] == last), key=len, default=pd.DatetimeIndex([]))[-60:]
        for i, (sym, (live, bars)) in enumerate(data.items()):
            try:
                r = analyze(sym, live, bars)
                rows.append(r)
                hl = bars[["high", "low"]].reindex(dates)
                compact[sym] = {k: r.get(k) for k in COMPACT} | {
                    "h": [num(x) for x in hl["high"]], "l": [num(x) for x in hl["low"]]}
            except Exception:  # noqa: BLE001
                pass
            JOB["done"] = i + 1
        JOB.update(phase="מוריד תאריכי דוחות", done=0, total=len(compact))
        log("earnings")
        cal = earnings_all(list(compact), progress=lambda n: JOB.update(done=n))
        before = load(os.path.join(DATA, "all_latest.json"), {}).get("stocks", {})
        for sym, c in compact.items():
            old = before.get(sym, {})
            if sym in cal:
                c["e"], c["et"] = cal[sym]
            elif old.get("e", "") >= str(dt.date.today()):      # Yahoo refused this time: keep the known date
                c["e"], c["et"] = old["e"], old.get("et", "")
                cal[sym] = [c["e"], c["et"]]
        log(f"earnings dates for {len(cal.keys() & compact.keys())} of {len(compact)}")
        save(os.path.join(DATA, "all_latest.json"), {"dates": [str(d.date()) for d in dates], "stocks": compact}, compact=True)
        counts = pd.Series([r["status"] for r in rows]).value_counts().to_dict()
        cands = [r for r in rows if r["status"] != "אין עמודה" or r.get("kind") == "breakout"]
        JOB.update(phase="בודק תאריכי דוחות", done=0, total=len(cands))
        missing = [r for r in cands if r["symbol"] not in cal]     # Yahoo only where the calendar has nothing
        for r in cands:
            if r["symbol"] in cal:
                r["earnings"], r["earnings_time"] = cal[r["symbol"]]
        with ThreadPoolExecutor(8) as ex:
            for i, (r, e) in enumerate(zip(missing, ex.map(lambda r: earnings_date(r["symbol"]), missing))):
                r["earnings"] = e
                JOB["done"] = i + 1
        date = max((r["date"] for r in rows), default=str(dt.date.today()))
        for r in cands:                           # halted or delisted: the last candle is old
            r["reason"] = "אין מסחר עדכני במניה" if r["date"] < date else judge(r)
        good = sorted([r for r in cands if r["reason"] is None], key=rank_key)
        JOB.update(phase="בודק באיזו בורסה כל מניה", done=0, total=len(good))
        with ThreadPoolExecutor(6) as ex:
            for i, (r, e) in enumerate(zip(good, ex.map(lambda r: exchange(r["symbol"]), good))):
                r["exchange"] = e
                JOB["done"] = i + 1
        bad = sorted([r for r in cands if r["reason"]], key=rank_key)
        result = {"universe": name, "scanned": len(rows), "counts": counts, "candle_date": date,
                  "made": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "good": good, "out": bad}
        save(os.path.join(DATA, f"scan_{dt.date.today()}.json"), result)
        save(os.path.join(DATA, "scan_latest.json"), result)
        JOB.update(phase="הסתיים")
        log("done")
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        JOB.update(error=str(e), phase="שגיאה")
    finally:
        JOB["running"] = False


def plan_for(sym):
    sym = sym.upper().strip().replace(".", "-")
    data = download([sym], days=650)
    if sym not in data:
        return {"error": f"לא נמצאו נתונים ל-{sym}"}
    row = analyze(sym, *data[sym])
    row["earnings"] = earnings_date(sym)
    row["exchange"] = exchange(sym)
    if row["status"] == "אין עמודה" and row.get("kind") != "breakout":
        row["reason"] = "אין עמודה - לא מלאה ולא כמעט מלאה"
    else:
        row["reason"] = judge(row)
    return row


# ---------------------------------------------------------------- journal

def journal():
    return load(JOURNAL, {"trades": []})


def held_shares(t):
    return t["shares"] - sum(s["shares"] for s in t.get("sells", []))


def sync_positions(j):
    """Keep micha/positions.json "held" in step with the journal (the scripts read it)."""
    cfg = load(POSITIONS, {"held": {}, "watch": {}})
    cfg["held"] = {}
    for t in j["trades"]:
        if t["status"] == "open":
            cfg["held"][t["symbol"]] = {"shares": round(held_shares(t), 4), "entry": t["entry"], "stop": t["stop"],
                                        "targets": [x for x in (t.get("tp1"), t.get("tp2")) if x]}
    save(POSITIONS, cfg)


def journal_change(op, body):
    with LOCK:
        j = journal()
        trades = {t["id"]: t for t in j["trades"]}
        if op == "open":
            t = {"id": uuid.uuid4().hex[:8], "symbol": body["symbol"].upper().strip(), "date": body["date"],
                 "entry": float(body["entry"]), "shares": float(body["shares"]), "stop": float(body["stop"]),
                 "tp1": num(body.get("tp1")), "tp2": num(body.get("tp2")), "stage": body.get("stage"),
                 "column": body.get("column"), "plan_entry": num(body.get("plan_entry")), "note": body.get("note", ""),
                 "sells": [], "status": "open", "stop_history": []}
            j["trades"].append(t)
        else:
            t = trades.get(body.get("id"))
            if t is None:
                return {"error": "העסקה לא נמצאה"}
            if op == "sell":
                sh = min(float(body["shares"]), held_shares(t))
                t["sells"].append({"date": body["date"], "price": float(body["price"]), "shares": sh,
                                   "why": body.get("why", "")})
                if held_shares(t) <= 1e-6:
                    t["status"] = "closed"
            elif op == "stop":
                new = float(body["stop"])
                if new < t["stop"] and not body.get("force"):
                    return {"error": "לפי הכללים לא מורידים סטופ. אם זה תיקון טעות, אשר שוב."}
                t["stop_history"].append({"date": str(dt.date.today()), "from": t["stop"], "to": new})
                t["stop"] = new
            elif op == "edit":
                for k in ("date", "note"):
                    if k in body:
                        t[k] = body[k]
                for k in ("entry", "shares", "tp1", "tp2"):
                    if body.get(k) not in (None, ""):
                        t[k] = float(body[k])
            elif op == "delete":
                j["trades"].remove(t)
        save(JOURNAL, j)
        sync_positions(j)
        return {"ok": True}


def positions_live():
    j = journal()
    opened = [t for t in j["trades"] if t["status"] == "open"]
    data = download(sorted({t["symbol"] for t in opened}), days=400) if opened else {}
    out = []
    for t in opened:
        r = dict(t)
        r["held"] = round(held_shares(t), 4)
        live_closed = data.get(t["symbol"])
        if live_closed:
            live, bars = live_closed
            a = analyze(t["symbol"], live, bars)
            now = a["now"]
            since = live[live.index >= pd.Timestamp(t["date"])]
            high = float(since["high"].max()) if len(since) else now
            low = float(since["low"].min()) if len(since) else now
            realized = sum(s["shares"] * (s["price"] - t["entry"]) for s in t["sells"])
            r.update(now=now, stage=a["stage"], stage_text=a["stage_text"], size=a["size"],
                     column=f"{a['bulls']}/{a['bears']}", status_now=a["status"],
                     pnl=num(r["held"] * (now - t["entry"])), pnl_pct=num((now / t["entry"] - 1) * 100, 1),
                     realized=num(realized), value=num(r["held"] * now),
                     to_stop=num((t["stop"] / now - 1) * 100, 1),
                     to_tp1=num((t["tp1"] / now - 1) * 100, 1) if t.get("tp1") else None,
                     to_tp2=num((t["tp2"] / now - 1) * 100, 1) if t.get("tp2") else None,
                     tp1_hit=bool(t.get("tp1") and high >= t["tp1"]), tp2_hit=bool(t.get("tp2") and high >= t["tp2"]),
                     low_since=num(low), high_since=num(high))
            r["advice"] = advice(r)
        out.append(r)
    return {"open": out, "closed": closed_trades(j)}


def advice(r):
    """What the method and the checklist say for an open position."""
    msgs = []
    sold_any = len(r["sells"]) > 0
    if r["now"] <= r["stop"]:
        msgs.append(("danger", "המחיר מתחת לסטופ. לפי השיטה יוצאים."))
    elif r["to_stop"] is not None and r["to_stop"] > -1:
        msgs.append(("warning", "פחות מ-1% מהסטופ. לוודא שפקודת הסטופ קיימת ב-Blink."))
    if r.get("tp2_hit"):
        msgs.append(("success", "הגיעה ליעד 2. יוצאים מהשאר, או סטופ נגרר של 2%-4%."))
    elif r.get("tp1_hit") and not sold_any:
        msgs.append(("success", "הגיעה ליעד 1. מוכרים חצי ומזיזים את הסטופ למחיר הכניסה."))
    elif r.get("tp1_hit") and r["stop"] < r["entry"]:
        msgs.append(("warning", "אחרי יעד 1 הסטופ צריך לעמוד על מחיר הכניסה."))
    msgs.append(("info", f"שלב {r['stage']} עכשיו: {r['size']}."))
    return msgs


def closed_trades(j):
    out = []
    for t in j["trades"]:
        if t["status"] != "closed":
            continue
        cost = t["shares"] * t["entry"]
        got = sum(s["shares"] * s["price"] for s in t["sells"])
        last = max(s["date"] for s in t["sells"])
        out.append({**t, "cost": num(cost), "got": num(got), "pnl": num(got - cost),
                    "pnl_pct": num((got / cost - 1) * 100, 1) if cost else None, "closed": last})
    return sorted(out, key=lambda t: t["closed"], reverse=True)


def tv_list(body):
    syms = body.get("sections", [])
    parts = []
    for name, items in syms:
        if items:
            parts.append(f"###{name}")
            parts += [tv_symbol(s["symbol"], s.get("exchange") or exchange(s["symbol"])) for s in items]
    return {"text": ",".join(parts)}


# ---------------------------------------------------------------- web

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj, code=200, ctype="application/json; charset=utf-8"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                with open(os.path.join(HERE, "micha_app.html"), "rb") as f:
                    return self.send(f.read(), ctype="text/html; charset=utf-8")
            if u.path == "/api/scan/status":
                return self.send(JOB)
            if u.path == "/api/scan/latest":
                return self.send(load(os.path.join(DATA, "scan_latest.json"), {}))
            if u.path == "/api/plan":
                return self.send(plan_for(q.get("symbol", "")))
            if u.path == "/api/positions":
                return self.send(positions_live())
            if u.path == "/api/journal":
                return self.send(journal())
            self.send({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.send({"error": str(e)}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            if u.path == "/api/scan":
                if JOB["running"]:
                    return self.send({"error": "סריקה כבר רצה"})
                threading.Thread(target=run_scan, args=(body.get("universe", "all"),), daemon=True).start()
                return self.send({"ok": True})
            if u.path.startswith("/api/journal/"):
                return self.send(journal_change(u.path.rsplit("/", 1)[1], body))
            if u.path == "/api/tvlist":
                return self.send(tv_list(body))
            self.send({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.send({"error": str(e)}, 500)


def main() -> int:
    url = f"http://127.0.0.1:{PORT}/"
    with socket.socket() as s:
        busy = s.connect_ex(("127.0.0.1", PORT)) == 0
    if busy:                                   # already running: just open the page
        webbrowser.open(url)
        return 0
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Micha app: {url}  (close this window to stop)")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
