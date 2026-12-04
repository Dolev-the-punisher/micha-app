"""The 24-48 hour trend-pullback swing strategy: every rule, in one place.

STATUS: FROZEN on 2026-09-13, before any run looked at returns.  Only the
mechanics had been checked (trade counts, exit mix, holding times, sizing).
From that check the user chose: 4-hour bars; no entries whose holding window
spans a weekend or holiday; long and short; a trend-matched random control.
Nothing below changes after the first full run.

THE RULES
    bars       4-hour bars built from regular-hours 60-minute bars, aligned the
               way TradingView aligns them: 09:30-13:30 and 13:30-16:00.
    trend      daily, as of the PREVIOUS session's close:
                 up    close > SMA(50) and SMA(50) above its value 10 sessions earlier
                 down  close < SMA(50) and SMA(50) below it
    pullback   (long) the 1 or 2 bars before the trigger bar each make a lower
               high, and their lowest low holds above the 20-bar EMA -- a
               shallow pause, not a reversal.  3+ lower highs is not a setup.
    trigger    the next bar CLOSES above the last pullback bar's high, on volume
               above that bar-of-day's average over the prior 20 sessions.
               Entry: market order at the following bar's open.
    stop       1 tick beyond the extreme of the pullback and trigger bars
    time stop  the close of day 2, the entry session being day 1
    earnings   no entry filling in the session before a report; a position
               still open is closed at that session's close
    weekends   no entry filling in a session whose 2-day window would cross a
               non-trading day (Fridays, the day before a holiday)
    sizing     the risk that sets position size is the LARGER of the stop
               distance and the stock's 90th-percentile overnight gap over the
               prior 60 sessions.  R is measured against that risk.
    shorts     the mirror image, in downtrends
    costs      $0.0035/share each side; one tick of slippage on market, stop
               and closing fills

WHERE THIS DEPARTS FROM THE BLUEPRINT, AND WHY
    - "6-12 bars on a 4H chart": US stocks trade 6.5 hours a day, so a 4H
      chart has 2 bars per session and 6-12 bars would be 3-6 days.  The
      24-48 hour intent is kept, as a session count, and weekends are skipped.
    - "breaks the high with above-average volume": a bar's volume is only
      known when it closes, so the break is confirmed on the close and entry
      is the next open.  Entering on the break itself would use volume that
      had not happened yet.
    - gap-aware sizing is new.  The sweep post-mortem showed that sizing on
      stop distance turns a 1.4% stop and an 11% overnight gap into an 8%
      loss; a strategy that always holds overnight needs the gap in its risk.
    - no profit target and no breakeven: the blueprint exits on the stop or
      the clock.

THE PASS CRITERIA (scored by swing_run.py)
    The sample runs from the first session with a trade (after the 60-session
    warm-up) to the end of the archive.
      1. net R per trade > 0, after costs
      2. t >= 2 on the daily returns of one account: 0.5% risk per trade,
         pro-rata allocation, gross <= 2x, net <= 0.5x, resizing costs charged
      3. mean daily return positive in both halves of the sample
      4. mean net R per trade above the 97.5th percentile of 500 draws of the
         trend-matched random control (swing/control.py): same bar and
         direction, a random stock in the same daily trend, the same stop
         distance in ATR, sizing, exits and costs
    All four, or it fails.  One run, on 4-hour bars; the 60-minute variant is
    not a second chance.

    A pass would still be a single test on an archive that has already hosted
    two failed strategies (ORB, Sweep).  It would need another universe or a
    later period before it meant money.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SwingConfig:
    timeframe: str = "4h"            # "4h" | "60m" (60m is not the frozen test)

    # macro trend: daily, as of the previous session's close
    trend_sma: int = 50
    trend_slope_sessions: int = 10

    # pullback and trigger, on the signal timeframe
    pullback_min: int = 1
    pullback_max: int = 2
    ema_len: int = 20
    atr_len: int = 14
    vol_mult: float = 1.0            # trigger volume > this x same-slot average
    vol_sessions: int = 20
    allow_longs: bool = True
    allow_shorts: bool = True

    # exits
    max_sessions: int = 2            # time stop: close of day N, entry day = 1

    # overnight risk
    earnings_filter: bool = True
    skip_weekend_entries: bool = True
    gap_floor_quantile: float = 0.90
    gap_floor_sessions: int = 60

    # costs
    tick: float = 0.01
    slippage_ticks: int = 1
    commission_per_share: float = 0.0035
    commission_pct: float = 0.0

    def __post_init__(self):
        if self.timeframe not in ("4h", "60m"):
            raise ValueError(f"timeframe must be '4h' or '60m', got {self.timeframe!r}")
        if not 1 <= self.pullback_min <= self.pullback_max:
            raise ValueError("need 1 <= pullback_min <= pullback_max")
        if self.max_sessions < 1:
            raise ValueError("max_sessions must be >= 1")
        if not 0 < self.gap_floor_quantile < 1:
            raise ValueError("gap_floor_quantile must be in (0, 1)")
        for name in ("trend_sma", "trend_slope_sessions", "ema_len", "atr_len",
                     "vol_sessions", "gap_floor_sessions"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")

    @property
    def slippage(self) -> float:
        return self.slippage_ticks * self.tick
