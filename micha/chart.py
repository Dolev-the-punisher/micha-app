"""Chart for a stock: the last ~6 months of daily candles with SMA20 / MA150,
open gaps, support/resistance, the trade plan (entry / stop loss / take profit),
today's price, and volume underneath.  Big and uncluttered: each price sits on
its own line in the empty space right of the candles.  When labels would touch,
that space is widened (the candles move left) until every label fits -- no text
ever covers other text or the candles.  Fibonacci is still computed and printed
by micha_check, just not drawn.  Matplotlib 3.11 lays out Hebrew right-to-left
itself, so labels are normal Hebrew.
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

DAYS = 125                                                # about 6 months of trading days
RIGHT_ROOM = 12                                           # starting empty bars right of today, for the labels
MAX_ROOM = 36                                             # never more -- the candles must stay wide
GREEN, RED = "#26a69a", "#ef5350"
ORANGE = "#ef6c00"                                        # support / resistance
SMA20_COLOR, MA150_COLOR = "#3b6fd8", "#c2185b"
GAP_FILL, GAP_EDGE, GAP_TEXT = "#8e44ad", "#6c3483", "#4a235a"
PLAN = [("entry", "#1565c0", "כניסה"), ("stop", "#c62828", "סטופ לוס"),
        ("tp1", "#2e7d32", "יעד 1"), ("tp2", "#1b5e20", "יעד 2")]


def open_gap_spans(o, h, l, lookback: int = 260) -> list:
    """(bar, low, high) of every still-unfilled gap from the last `lookback` bars."""
    n, out = len(o), []
    for i in range(max(1, n - lookback), n):
        if l[i] > h[i - 1] and l[i:].min() > h[i - 1]:
            out.append((i, float(h[i - 1]), float(l[i:].min())))
        if h[i] < l[i - 1] and h[i:].max() < l[i - 1]:
            out.append((i, float(h[i:].max()), float(l[i - 1])))
    return out


def place_labels(ax, fig, labels, n: int, i0: int):
    """Labels are (side, key, price, text, color, fill).  Right-side ones sit on their lines in the empty
    space right of today, left-side ones at the left end of their lines; a label slides along its line
    while it touches another.  If the right-side ones don't fit, widen that space a little (up to
    MAX_ROOM bars), then try a smaller font; only as a last resort may they cover candles -- never text."""
    renderer = fig.canvas.get_renderer()
    attempts = [(size, room) for size in (12, 11, 10, 9) for room in range(RIGHT_ROOM, MAX_ROOM + 1, 6)]
    for k, (size, room) in enumerate(attempts):
        x_end = n + room
        ax.set_xlim(i0 - 1, x_end)
        to_data = ax.transData.inverted()
        last_px = ax.transData.transform((n - 0.5, 0))[0] + 6
        texts, placed, fits = [], [], True
        for side, key, price, text, color, fill in labels:
            left = side == "left"
            y_px = ax.transData.transform((0, price))[1]
            edge_px = ax.transData.transform((i0 - 0.6 if left else x_end - 0.4, price))[0]
            t = ax.text(0, price, text, ha="left" if left else "right", va="center", fontsize=size,
                        fontweight="bold", zorder=8, color="white" if fill else color,
                        bbox=dict(boxstyle="round,pad=0.25", fc=fill or "white", ec=color, lw=1.1))
            texts.append(t)
            hits = []
            for _ in range(len(labels) + 1):
                t.set_x(to_data.transform((edge_px, y_px))[0])
                e = t.get_window_extent(renderer)
                box = Bbox.from_extents(e.x0 - 7, e.y0 - 5, e.x1 + 7, e.y1 + 5)
                hits = [b for b in placed if b.overlaps(box)]
                if not hits:
                    break
                edge_px = max(b.x1 for b in hits) + 9 if left else min(b.x0 for b in hits) - 9   # 7 px padding + 2
            placed.append(box)
            if hits or (not left and box.x0 < last_px):
                fits = False
        if fits or k == len(attempts) - 1:
            return x_end, placed
        for t in texts:
            t.remove()


def draw(bars, path: str, symbol: str, sma, plan: dict = None, support=math.nan,
         resistance=math.nan, fib: dict = None, days: int = DAYS, live: str = None):
    o, h, l, c, v = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    n = len(c)
    if len(sma) != n:                                     # today's open bar is drawn, not analysed
        sma = bars["close"].rolling(20).mean().to_numpy()
    i0 = max(0, n - days)
    x = np.arange(i0, n)
    fig, (ax, axv) = plt.subplots(2, 1, figsize=(16, 10), dpi=120, sharex=True,
                                  gridspec_kw={"height_ratios": [4.2, 1], "hspace": 0.04})

    # the price range: visible candles and every level that matters for the trade
    levels = [c[-1]] + [p for p in (support, resistance) if np.isfinite(p)]
    if plan:
        levels += [plan[k] for k, *_ in PLAN if plan.get(k) is not None]
    y_lo, y_hi = min([l[i0:].min()] + levels), max([h[i0:].max()] + levels)
    pad = 0.04 * (y_hi - y_lo)
    y_lo, y_hi = y_lo - pad, y_hi + pad
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlim(i0 - 1, n + RIGHT_ROOM)

    up = c[i0:] >= o[i0:]
    col = np.where(up, GREEN, RED)
    if live:
        ax.axvspan(n - 1.5, n - 0.5, color="#ffe082", alpha=0.55, zorder=0)
    ax.vlines(x, l[i0:], h[i0:], color=col, lw=1.3, zorder=2)
    ax.bar(x, np.maximum(np.abs(c[i0:] - o[i0:]), 0.002 * (y_hi - y_lo)), bottom=np.minimum(o[i0:], c[i0:]),
           width=0.72, color=col, zorder=2)
    ma150 = bars["close"].rolling(150).mean().to_numpy()  # information only, not in the 20-method column
    for arr, color, width in ((sma, SMA20_COLOR, 2.2), (ma150, MA150_COLOR, 2.0)):
        ax.plot(x, arr[i0:], color=color, lw=width, zorder=3)

    # (key, price, text, color, fill): the most important first, so it gets the right-most spot
    now_color = GREEN if n < 2 or c[-1] >= c[-2] else RED
    # just the name and the price on each line (the user wants no sources such as Fibonacci)
    labels = [("right", "now", c[-1], f"{'עכשיו' if live else 'סגירה'} {c[-1]:.2f}", now_color, now_color)]
    if plan:
        for key, color, name in PLAN:
            if plan.get(key) is not None:
                labels.append(("right", key, plan[key], f"{name} {plan[key]:.2f}", color, None))
    for key, price, name in (("support", support, "תמיכה"), ("resistance", resistance, "התנגדות")):
        if np.isfinite(price):                            # full-width lines: label at their left end
            labels.append(("left", key, price, f"{name} {price:.2f}", ORANGE, None))
    x_end, placed = place_labels(ax, fig, labels, n, i0)

    gaps = []                                             # (first bar, low, high) of the gaps on screen
    for i, lo, hi in open_gap_spans(o, h, l, 260):
        if hi < y_lo or lo > y_hi:                        # off the visible price range
            continue
        g0 = max(i, i0)
        ax.add_patch(Rectangle((g0 - 0.5, lo), x_end - g0 + 0.5, hi - lo, facecolor=GAP_FILL,
                               alpha=0.25, edgecolor=GAP_EDGE, lw=1.4, zorder=1))
        gaps.append((g0, lo, hi))
    start = n - 15
    if plan and plan.get("tp1") is not None:
        ax.add_patch(Rectangle((start, plan["entry"]), x_end - start, plan["tp1"] - plan["entry"],
                               color="#2e7d32", alpha=0.08, lw=0))
        ax.add_patch(Rectangle((start, plan["stop"]), x_end - start, plan["entry"] - plan["stop"],
                               color="#c62828", alpha=0.15, lw=0))

    # the word GAP inside each gap, at the first spot along it that no other text covers
    renderer = fig.canvas.get_renderer()
    for g0, lo, hi in gaps:
        y = (lo + hi) / 2
        t = ax.text(g0 + 0.5, y, "GAP", ha="left", va="center", fontsize=11, fontweight="bold", color=GAP_TEXT,
                    zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
        for gx in np.arange(g0 + 0.5, x_end - 1, 1.0):
            t.set_x(gx)
            e = t.get_window_extent(renderer)
            box = Bbox.from_extents(e.x0 - 4, e.y0 - 3, e.x1 + 4, e.y1 + 3)
            if e.x1 <= ax.bbox.x1 and not any(b.overlaps(box) for b in placed):
                placed.append(box)
                break
        else:
            t.remove()                                    # no free spot: better no word than a hidden one

    ax.axhline(c[-1], color=now_color, lw=1.6, ls="--", zorder=6)
    for price in (support, resistance):
        if np.isfinite(price):
            ax.axhline(price, color=ORANGE, lw=3, alpha=0.9, zorder=4)
    if plan:
        for key, color, _ in PLAN:
            if plan.get(key) is not None:
                ax.hlines(plan[key], start, x_end, color=color, lw=3.2, zorder=5)

    axv.bar(x, v[i0:], color=col, width=0.72, alpha=0.8)
    avg = np.convolve(v, np.ones(20) / 20, mode="full")[:n]
    axv.plot(x, avg[i0:], color="#555555", lw=1.4, label="ממוצע ווליום 20")
    axv.set_ylabel("ווליום", fontsize=12)
    axv.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda y, _: "0" if y <= 0 else f"{round(y / 1e6, 2):g}M" if y >= 1e6 else f"{round(y / 1e3, 1):g}K"))
    axv.legend(loc="upper left", fontsize=10)

    ticks = np.linspace(i0, n - 1, 6).astype(int)
    axv.set_xticks(ticks, [bars.index[t].strftime("%d/%m/%y") for t in ticks], fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    axv.tick_params(axis="y", labelsize=10)
    for a_ in (ax, axv):
        a_.grid(color="#ececec", lw=0.8)
    title = f"{symbol}   {bars.index[-1].date()}   "
    title += (f"מחיר עכשיו {c[-1]:.2f}   ({live}, הנר של היום עוד לא נסגר)" if live else f"סגירה {c[-1]:.2f}")
    if plan:
        title += f"\nסטופ {plan['risk']:.1%}   יחס 1:{plan.get('rr_show', plan['rr']):.1f}"
        if plan.get("worth") is False:
            title += "   יעד קרוב מדי - לא שווה"
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
