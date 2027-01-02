"""The nightly scan on GitHub's servers: runs the app's scan and publishes it for the phone app."""
import json
import os
import shutil
import sys

import datetime as dt
from zoneinfo import ZoneInfo

import micha_app

# Scheduled several times: the first run after a session closes scans it, the others skip in seconds.
if os.environ.get("GITHUB_EVENT_NAME") == "schedule":
    ny = dt.datetime.now(ZoneInfo("America/New_York"))
    done = json.load(open("docs/data/scan_latest.json", encoding="utf-8")).get("candle_date") if os.path.exists("docs/data/scan_latest.json") else ""
    # the last session that has closed: GitHub can start a scheduled run hours late, even after midnight
    try:
        last = micha_app.last_session().date()          # knows the market holidays
    except Exception:  # noqa: BLE001
        last = ny.date() if ny.hour >= 16 else ny.date() - dt.timedelta(days=1)
        while last.weekday() >= 5:
            last -= dt.timedelta(days=1)
    if (done or "") >= last.isoformat():
        print("skip: the last closed session is already scanned")
        sys.exit(0)


def market():
    """Market mood for the app's card: the indexes vs their SMA20 and the VIX."""
    import yfinance as yf
    names = {"SPY": "S&P 500", "QQQ": "נאסד\"ק 100", "IWM": "ראסל 2000", "^VIX": "VIX"}
    bars = yf.download(list(names), period="3mo", interval="1d", progress=False, auto_adjust=False)["Close"].dropna(how="all")
    import datetime as dt2
    from zoneinfo import ZoneInfo as Z
    ny = dt2.datetime.now(Z("America/New_York"))
    out = {"date": str(bars.index[-1].date()), "items": [],
           "live": dt2.datetime.now(Z("Asia/Jerusalem")).strftime("%H:%M") if ny.hour < 16 and str(ny.date()) == str(bars.index[-1].date()) else None}
    for sym, name in names.items():
        c = bars[sym].dropna()
        sma = float(c.tail(20).mean())
        out["items"].append({"sym": sym, "name": name, "close": round(float(c.iloc[-1]), 2),
                             "chg": round(float(c.iloc[-1] / c.iloc[-2] - 1) * 100, 2),
                             "chg5": round(float(c.iloc[-1] / c.iloc[-6] - 1) * 100, 2),
                             "sma20": round(sma, 2), "above": bool(c.iloc[-1] > sma)})
    return out


if __name__ == "__main__" and os.environ.get("MARKET_ONLY"):
    os.makedirs("docs/data", exist_ok=True)
    json.dump(market(), open("docs/data/market.json", "w", encoding="utf-8"), ensure_ascii=False)
    sys.exit(0)

micha_app.run_scan(os.environ.get("UNIVERSE", "all"))
if micha_app.JOB["error"]:
    sys.exit(1)
os.makedirs("docs/data", exist_ok=True)
for name in ("scan_latest.json", "all_latest.json"):
    shutil.copy(os.path.join(micha_app.DATA, name), os.path.join("docs/data", name))
try:
    json.dump(market(), open("docs/data/market.json", "w", encoding="utf-8"), ensure_ascii=False)
except Exception as e:  # noqa: BLE001  - the card is extra, never fail the scan for it
    print("market card failed:", e)
s = json.load(open("docs/data/scan_latest.json", encoding="utf-8"))
print(f"scanned {s['scanned']}, passed {len(s['good'])}, candles {s['candle_date']}")
