"""Clean-mode trades from many symbols, assembled into one account.

TWO RISK MODELS

    v2 (default) -- designed AFTER the pre-registered run failed
        risk          0.5% of equity per trade, fill to initial stop
        allocation    pro rata.  Whenever the open book would breach a limit,
                      every open position on that side gets the same scale
                      factor -- positions already open are trimmed, new ones
                      sized down -- so arriving first buys no priority.
                      Sizes are recomputed when trades enter (at that bar's
                      open) and after trades exit (at that bar's close).  A
                      position is only resized when it is more than
                      `rebalance_band` off target, and every resize pays
                      slippage and commission.
        gross limit   long + short notional <= 2x equity
        net limit     |long - short| notional <= 0.5x equity; the heavier
                      side is scaled down until it holds

    legacy -- the book the pre-registered test was scored on
        1% risk, 2x gross cap, first come first served, no net limit.  Kept so
        that result can be reproduced exactly (sweep_run.py --legacy).

    entry_only -- for strategies with many overlapping positions
        New entries arriving together share the gross and net room the open
        book leaves, pro rata.  Nothing open is scaled up or rebalanced: the
        one exception is an exit that leaves the book beyond the net limit,
        after which the heavier side is trimmed back to it at that bar's
        close, paying costs on what it sells.  pro_rata's resize-on-every-
        event cost 12% of equity on an 11,600-trade test; this does not.

WHAT NO RISK MODEL CAN DO
    Sizing decides how much rides on each trade; it cannot change the trades.
    Mean R per trade, and the random-entry control scored on it, are the same
    under every book.  (The earnings filter DOES change the trades -- it lives
    in exits.py, not here.)

NOTIONAL
    Measured at the fill price.  A net limit on notional is a rough proxy for
    market exposure: it ignores beta.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

NY = "America/New_York"
TRADING_DAYS = 252


@dataclass(frozen=True)
class BookConfig:
    risk_pct: float = 0.5
    max_gross: float = 2.0
    max_net: float = 0.5
    allocation: str = "pro_rata"        # "pro_rata" | "fcfs" (legacy)
    rebalance_band: float = 0.10        # pro_rata: resize only when >10% off
    commission_per_share: float = 0.0035
    slippage: float = 0.01
    starting_equity: float = 100_000.0

    def __post_init__(self):
        if self.allocation not in ("pro_rata", "entry_only", "fcfs"):
            raise ValueError(f"allocation must be 'pro_rata', 'entry_only' or "
                             f"'fcfs', got {self.allocation!r}")
        if self.risk_pct <= 0 or self.max_gross <= 0:
            raise ValueError("risk_pct and max_gross must be > 0")
        if self.max_net < 0 or self.rebalance_band < 0:
            raise ValueError("max_net and rebalance_band must be >= 0")
        if self.allocation == "fcfs" and math.isfinite(self.max_net):
            raise ValueError("the legacy first-come-first-served book has no "
                             "net limit; use max_net=inf")

    @classmethod
    def legacy(cls, **overrides) -> "BookConfig":
        """The pre-registered book."""
        return cls(**{"risk_pct": 1.0, "max_gross": 2.0, "max_net": math.inf,
                      "allocation": "fcfs", **overrides})

    def describe(self) -> str:
        gross = (f"gross <= {self.max_gross:g}x" if math.isfinite(self.max_gross)
                 else "no gross limit")
        if self.allocation == "fcfs":
            return (f"{self.risk_pct:g}% risk per trade, first come first served, "
                    f"{gross}, no net limit")
        net = (f"net <= {self.max_net:g}x" if math.isfinite(self.max_net)
               else "no net limit")
        if self.allocation == "entry_only":
            return (f"{self.risk_pct:g}% risk per trade, entry-only allocation "
                    f"(same-time entries share the room left; open positions only "
                    f"trimmed when an exit breaches the net limit), {gross}, {net}")
        return (f"{self.risk_pct:g}% risk per trade, pro-rata allocation, {gross}, "
                f"{net}, rebalance band {self.rebalance_band:.0%}")


# ======================================================================
# legacy: first come first served, marked at session closes
# ======================================================================
def trade_table(runs) -> pd.DataFrame:
    """One row per trade from a list of SymbolRun, with its daily marks."""
    rows = []
    for run in runs:
        for t in run.trades:
            if not (t.risk > 0 and np.isfinite(t.r)):
                continue
            rows.append({"symbol": t.symbol, "direction": t.direction,
                         "entry_time": t.entry_time, "exit_time": t.exit_time,
                         "entry_price": t.entry_price, "risk": t.risk,
                         "r": t.r, "reason": t.reason, "marks": t.marks})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["exit_day"] = pd.DatetimeIndex(df["exit_time"]).tz_localize(None) \
            .normalize()
        df = df.sort_values(["entry_time", "symbol"]).reset_index(drop=True)
    return df


def weights(trades: pd.DataFrame, cfg: BookConfig) -> np.ndarray:
    """First come first served: fraction of equity at risk per trade after the
    gross cap.  Entries at the same timestamp share what room is left."""
    rp = cfg.risk_pct / 100.0
    npr = (trades["entry_price"] / trades["risk"]).to_numpy(float)
    entry = trades["entry_time"].to_numpy()
    exits = trades["exit_time"].to_numpy()
    w = np.zeros(len(trades))
    open_heap, gross = [], 0.0          # (exit_time, notional as equity fraction)
    i = 0
    while i < len(trades):
        j = i
        while j < len(trades) and entry[j] == entry[i]:
            j += 1
        while open_heap and open_heap[0][0] < entry[i]:   # exited before this bar
            gross -= heapq.heappop(open_heap)[1]
        need = rp * npr[i:j].sum()
        room = max(0.0, cfg.max_gross - gross)
        scale = min(1.0, room / need) if need > 0 else 0.0
        for k in range(i, j):
            w[k] = rp * scale
            notional = w[k] * npr[k]
            gross += notional
            heapq.heappush(open_heap, (exits[k], notional))
        i = j
    return w


def daily_returns(trades: pd.DataFrame, w: np.ndarray, calendar=None
                  ) -> pd.Series:
    """Marked-to-market portfolio return per session, fixed sizes."""
    days, amounts = [], []
    for k, (marks, r, xday) in enumerate(zip(trades["marks"], trades["r"],
                                             trades["exit_day"])):
        prev = 0.0
        for day, rr in marks:
            days.append(day)
            amounts.append(w[k] * (rr - prev))
            prev = rr
        days.append(xday)
        amounts.append(w[k] * (r - prev))
    s = pd.Series(amounts, index=pd.DatetimeIndex(days)).groupby(level=0).sum()
    if calendar is not None:
        s = s.reindex(pd.DatetimeIndex(calendar), fill_value=0.0)
    return s.sort_index()


# ======================================================================
# v2: pro rata across everything open, with gross and net limits
# ======================================================================
def side_scales(long_notional: float, short_notional: float,
                cfg: BookConfig) -> tuple:
    """One scale for all longs and one for all shorts: the gross limit first,
    then the heavier side shrinks until the net limit holds."""
    total = long_notional + short_notional
    s = min(1.0, cfg.max_gross / total) if total > 0 else 1.0
    sl = ss = s
    if sl * long_notional - ss * short_notional > cfg.max_net:
        sl = (ss * short_notional + cfg.max_net) / long_notional
    elif ss * short_notional - sl * long_notional > cfg.max_net:
        ss = (sl * long_notional + cfg.max_net) / short_notional
    return sl, ss


@dataclass
class ProRata:
    daily: pd.Series
    entry_scale: np.ndarray    # size on entry / the risk target, per trade
    rebalance_cost: float      # resizing costs, summed, fraction of equity
    resizes: int
    peak_gross: float
    peak_net: float


def pro_rata(trades: list, cfg: BookConfig, calendar=None) -> ProRata:
    """Book trades (each carrying its bar path) under the v2 risk model.

    Position sizes are fractions of equity at risk; P&L is size x change in
    R.  Entry and exit commissions are charged at the size held then; entry
    and exit slippage are already in the fill prices; resizes pay slippage and
    commission on the size traded.
    """
    rp = cfg.risk_pct / 100.0
    n = len(trades)
    d = np.array([t.direction for t in trades], dtype=float)
    fill = np.array([t.entry_price for t in trades], dtype=float)
    risk = np.array([t.risk for t in trades], dtype=float)
    qty = np.array([t.qty for t in trades], dtype=float)   # a leg's share of a setup
    base = rp * qty * fill / risk                 # notional at full size
    resize_cost = (cfg.slippage + cfg.commission_per_share) / risk
    commission = cfg.commission_per_share / risk

    entries, exits, closes, prices = {}, {}, {}, []
    for k, t in enumerate(trades):
        if not t.bars:
            raise ValueError(f"{t.symbol} {t.entry_time}: no bar path "
                             f"(run_symbol records one)")
        entries.setdefault(t.bars[0][0], []).append(k)
        exits.setdefault(t.bars[-1][0], []).append(k)
        for ts, _, _ in t.bars[:-1]:
            closes.setdefault(ts, []).append(k)
        prices.append({ts: (o, c) for ts, o, c in t.bars})

    size = np.zeros(n)
    last_r = np.zeros(n)
    entry_scale = np.zeros(n)
    live = set()
    pnl = {}
    tally = {"cost": 0.0, "resizes": 0, "gross": 0.0, "net": 0.0}

    def mark(k, price):
        r = d[k] * (price - fill[k]) / risk[k]
        gain = size[k] * (r - last_r[k])
        last_r[k] = r
        return gain

    def allocate(new):
        longs = sum(base[k] for k in live if d[k] > 0)
        shorts = sum(base[k] for k in live if d[k] < 0)
        sl, ss = side_scales(longs, shorts, cfg)
        gain = 0.0
        for k in live:
            target = rp * qty[k] * (sl if d[k] > 0 else ss)
            if k in new:
                size[k] = target
                gain -= target * commission[k]
            elif abs(target - size[k]) > cfg.rebalance_band * max(target, size[k]):
                cost = abs(target - size[k]) * resize_cost[k]
                gain -= cost
                tally["cost"] += cost
                tally["resizes"] += 1
                size[k] = target
        return gain

    def allocate_new_only(new):
        """entry_only: new entries share the room the open book leaves,
        pro rata; nothing already open is touched."""
        held = [k for k in live if k not in new]
        gross = sum(size[k] * fill[k] / risk[k] for k in held)
        net = sum(d[k] * size[k] * fill[k] / risk[k] for k in held)
        longs = sum(base[k] for k in new if d[k] > 0)
        shorts = sum(base[k] for k in new if d[k] < 0)
        total = longs + shorts
        s = min(1.0, max(0.0, cfg.max_gross - gross) / total) if total > 0 else 0.0
        sl = ss = s
        after = net + sl * longs - ss * shorts
        if after > cfg.max_net and longs > 0:
            sl = min(sl, max(0.0, (cfg.max_net - net + ss * shorts) / longs))
        elif after < -cfg.max_net and shorts > 0:
            ss = min(ss, max(0.0, (cfg.max_net + net + sl * longs) / shorts))
        gain = 0.0
        for k in new:
            size[k] = rp * qty[k] * (sl if d[k] > 0 else ss)
            gain -= size[k] * commission[k]
        return gain

    def trim_to_net():
        """entry_only: after exits, cut the heavier side back to the net limit."""
        longs = sum(size[k] * fill[k] / risk[k] for k in live if d[k] > 0)
        shorts = sum(size[k] * fill[k] / risk[k] for k in live if d[k] < 0)
        net = longs - shorts
        if abs(net) <= cfg.max_net + 1e-12:
            return 0.0
        heavy = 1.0 if net > 0 else -1.0
        heavy_n, light_n = (longs, shorts) if net > 0 else (shorts, longs)
        factor = (light_n + cfg.max_net) / heavy_n
        gain = 0.0
        for k in live:
            if d[k] == heavy:
                cost = size[k] * (1.0 - factor) * resize_cost[k]
                gain -= cost
                tally["cost"] += cost
                tally["resizes"] += 1
                size[k] *= factor
        return gain

    for T in sorted(set(entries) | set(exits) | set(closes)):
        gain = 0.0
        new = entries.get(T)
        if new:
            for k in live:                        # value the book at this open
                q = prices[k].get(T)
                if q is not None:
                    gain += mark(k, q[0])
            for k in new:
                live.add(k)
                last_r[k] = 0.0
            gain += (allocate_new_only(set(new)) if cfg.allocation == "entry_only"
                     else allocate(set(new)))
            for k in new:
                entry_scale[k] = size[k] / (rp * qty[k])
        gone = exits.get(T, [])
        for k in gone:
            t = trades[k]
            gain += mark(k, t.exit_price)
            if t.reason != "open":
                gain -= size[k] * commission[k]
            live.discard(k)
            size[k] = 0.0
        for k in closes.get(T, []):
            if k in live:
                gain += mark(k, prices[k][T][1])
        if gone and live and cfg.allocation == "pro_rata":
            gain += allocate(set())
        elif gone and live and cfg.allocation == "entry_only":
            gain += trim_to_net()
        gross = sum(size[k] * fill[k] / risk[k] for k in live)
        net = sum(d[k] * size[k] * fill[k] / risk[k] for k in live)
        tally["gross"] = max(tally["gross"], gross)
        tally["net"] = max(tally["net"], abs(net))
        pnl[T] = pnl.get(T, 0.0) + gain

    ts = np.fromiter(pnl.keys(), dtype=np.int64, count=len(pnl))
    vals = np.fromiter(pnl.values(), dtype=float, count=len(pnl))
    days = pd.DatetimeIndex(pd.to_datetime(ts, utc=True)).tz_convert(NY) \
        .tz_localize(None).normalize()
    daily = pd.Series(vals, index=days).groupby(level=0).sum().sort_index()
    if calendar is not None:
        daily = daily.reindex(pd.DatetimeIndex(calendar), fill_value=0.0)
    return ProRata(daily, entry_scale, tally["cost"], tally["resizes"],
                   tally["gross"], tally["net"])


# ======================================================================
def evaluate(daily: pd.Series, trades: pd.DataFrame, w: np.ndarray,
             cfg: BookConfig) -> dict:
    r = daily.to_numpy(float)
    eq = cfg.starting_equity * np.cumprod(1.0 + r)
    years = max((daily.index[-1] - daily.index[0]).days / 365.25, 1e-9)
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    mu = float(np.mean(r)) if len(r) else 0.0
    R = trades["r"].to_numpy(float)
    ratio = float(eq[-1] / cfg.starting_equity) if len(eq) else 1.0

    def tstat(x):
        return (float(x.mean()) / (float(x.std(ddof=1)) / np.sqrt(len(x)))
                if len(x) > 1 and x.std(ddof=1) > 0 else 0.0)

    rp = cfg.risk_pct / 100.0
    out = {
        "sessions": len(r), "trades": len(trades),
        "R_per_trade": float(R.mean()) if len(R) else 0.0,
        "R_t_trades": tstat(R) if len(R) else 0.0,
        "hit": float((R > 0).mean()) if len(R) else 0.0,
        "avg_scale": float((w / rp).mean()) if len(w) else 0.0,
        "total": ratio - 1.0,
        "irr": ratio ** (1 / years) - 1 if ratio > 0 else -1.0,
        "vol": sd * np.sqrt(TRADING_DAYS),
        "sharpe": (mu / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0,
        "t_daily": (mu / (sd / np.sqrt(len(r)))) if sd > 0 else 0.0,
        "max_dd": (float((eq / np.maximum.accumulate(eq) - 1.0).min())
                   if len(eq) else 0.0),
        "worst_day": float(r.min()) if len(r) else 0.0,
    }
    for name, d in (("long", 1), ("short", -1)):
        m = trades["direction"].to_numpy() == d
        out[f"{name}_trades"] = int(m.sum())
        out[f"{name}_R"] = float(R[m].mean()) if m.any() else 0.0
    return out


def _eligible(runs) -> list:
    out = [t for run in runs for t in run.trades
           if t.risk > 0 and np.isfinite(t.r) and t.entry_time is not None]
    return sorted(out, key=lambda t: (t.entry_time, t.symbol))


def book(runs, cfg: BookConfig | None = None, calendar=None):
    """runs -> (trades table, size on entry, daily returns, stats)."""
    cfg = cfg or BookConfig()
    tt = trade_table(runs)
    if tt.empty:
        return tt, np.zeros(0), pd.Series(dtype=float), {"trades": 0}
    if cfg.allocation == "fcfs":
        w = weights(tt, cfg)
        daily = daily_returns(tt, w, calendar)
        return tt, w, daily, evaluate(daily, tt, w, cfg)
    trades = _eligible(runs)
    if len(trades) != len(tt):
        raise ValueError("trade table and trade list disagree")
    res = pro_rata(trades, cfg, calendar)
    w = res.entry_scale * cfg.risk_pct / 100.0
    st = evaluate(res.daily, tt, w, cfg)
    st.update(rebalance_cost=res.rebalance_cost, resizes=res.resizes,
              peak_gross=res.peak_gross, peak_net=res.peak_net,
              cut_share=float(np.mean(res.entry_scale < 0.999)))
    return tt, w, res.daily, st


__all__ = ["BookConfig", "trade_table", "weights", "daily_returns",
           "side_scales", "ProRata", "pro_rata", "evaluate", "book"]
