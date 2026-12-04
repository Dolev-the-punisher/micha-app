"""Earnings reports: the sessions a position must not be carried out of.

A report moves a stock at the first open after it.  The session before that
open is the report's EVE, and the earnings filter acts there:

    no entry fills in an eve session
    a position still open is closed at the eve's last close, before the report

TIMING (New York time, from Yahoo's earnings calendar)
    before 09:30           gap at that day's open       eve = the previous session
    16:00 or later         gap at the next open         eve = that session
    09:30-16:00, or 00:00  counted both ways            eve = both sessions
    (time not published)

WHAT THIS CANNOT SEE
    Yahoo lists the date a company actually reported.  Companies usually
    announce the date two to four weeks ahead, so treating it as known is close
    to what a trader had, but a report moved at short notice is treated as if
    it had been scheduled all along.  Symbols Yahoo has no calendar for get no
    protection; fetch() records which ones.

    python -m sweep.events --data orb_data_60m_sp500 --out earnings_dates.csv
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import io
import os
import sys
import time

import numpy as np
import pandas as pd

NY = "America/New_York"
OPEN_MIN, CLOSE_MIN = 9 * 60 + 30, 16 * 60


def load_earnings(path: str) -> dict:
    """symbol -> sorted DatetimeIndex of report times, New York."""
    df = pd.read_csv(path)
    if df.empty:
        return {}
    df["symbol"] = df["symbol"].astype(str).str.upper()
    df["when"] = pd.to_datetime(df["when"], utc=True, errors="coerce").dt.tz_convert(NY)
    df = df.dropna(subset=["when"]).drop_duplicates()
    return {s: pd.DatetimeIndex(g["when"]).sort_values()
            for s, g in df.groupby("symbol")}


def event_opens(sessions: pd.DatetimeIndex, when) -> set:
    """Positions in `sessions` (sorted naive dates) of each session whose open
    is the first chance to trade on a report.  len(sessions) means the open
    after the data ends."""
    out = set()
    if when is None or len(when) == 0:
        return out
    w = pd.DatetimeIndex(when)
    w = w.tz_convert(NY) if w.tz is not None else w.tz_localize(NY)
    dates = w.tz_localize(None).normalize()
    minutes = (w.hour * 60 + w.minute).to_numpy()
    seconds = w.second.to_numpy()
    ge = sessions.searchsorted(dates, "left")
    gt = sessions.searchsorted(dates, "right")
    for m, s, a, b in zip(minutes, seconds, ge, gt):
        undated = m == 0 and s == 0
        if undated or OPEN_MIN <= m < CLOSE_MIN:
            out.update((int(a), int(b)))
        elif m < OPEN_MIN:
            out.add(int(a))
        else:
            out.add(int(b))
    return out


def eve_mask(index, when) -> np.ndarray:
    """bool per bar: the bar's session is the last one before a report's gap."""
    idx = pd.DatetimeIndex(index)
    idx = idx.tz_convert(NY) if idx.tz is not None else idx.tz_localize(NY)
    days = idx.tz_localize(None).normalize()
    sessions = pd.DatetimeIndex(days.unique()).sort_values()
    eve = np.zeros(len(sessions), dtype=bool)
    for p in event_opens(sessions, when):
        if 1 <= p <= len(sessions):
            eve[p - 1] = True
    return eve[sessions.get_indexer(days)]


# ----------------------------------------------------------------------
def fetch(symbols, out_path: str, status_path: str, limit: int = 28,
          pause: float = 0.4) -> None:
    """Download report dates from Yahoo, one symbol at a time, resumable."""
    import yfinance as yf

    done = set()
    if os.path.exists(status_path):
        done = set(pd.read_csv(status_path)["symbol"].astype(str))
    todo = [s for s in symbols if s not in done]
    print(f"  {len(done)} symbols already fetched, {len(todo)} to go", flush=True)
    for i, s in enumerate(todo, 1):
        ed, err = None, ""
        for attempt in range(4):
            try:
                with contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    ed = yf.Ticker(s).get_earnings_dates(limit=limit)
                err = ""
                break
            except Exception as exc:                          # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"[:200]
                low = err.lower()
                if "rate" in low or "429" in low or "too many" in low:
                    time.sleep(30 * (attempt + 1))
                    continue
                break
        rows = []
        if ed is not None and len(ed):
            idx = pd.DatetimeIndex(ed.index)
            idx = idx.tz_convert(NY) if idx.tz is not None else idx.tz_localize(NY)
            rows = [{"symbol": s, "when": t.isoformat()} for t in idx if not pd.isna(t)]
        if rows:
            pd.DataFrame(rows).to_csv(out_path, mode="a", index=False,
                                      header=not os.path.exists(out_path))
        pd.DataFrame([{"symbol": s, "reports": len(rows), "error": err}]).to_csv(
            status_path, mode="a", index=False, header=not os.path.exists(status_path))
        if i % 25 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}  last {s}: {len(rows)} dates {err}", flush=True)
        time.sleep(pause)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="orb_data_60m_sp500")
    ap.add_argument("--out", default="earnings_dates.csv")
    ap.add_argument("--limit", type=int, default=28, help="quarters per symbol")
    ap.add_argument("--pause", type=float, default=0.4)
    args = ap.parse_args()
    symbols = sorted(os.path.basename(p)[:-4]
                     for p in glob.glob(os.path.join(args.data, "*.csv")))
    status = os.path.splitext(args.out)[0] + "_status.csv"
    fetch(symbols, args.out, status, args.limit, args.pause)
    st = pd.read_csv(status).drop_duplicates("symbol", keep="last")
    print(f"\n  {int((st['reports'] > 0).sum())} of {len(st)} symbols have dates; "
          f"{int((st['reports'] == 0).sum())} have none")
    if (st["reports"] == 0).any():
        print("  none: " + ", ".join(st.loc[st["reports"] == 0, "symbol"].head(30)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
