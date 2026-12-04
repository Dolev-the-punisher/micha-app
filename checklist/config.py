"""The daily trading checklist as hard rules: every number, in one place.

STATUS: FROZEN on 2026-09-13, before any run looked at returns.  Only the
mechanics had been checked (setup counts, exit mix, holding time, sizing, the
book's limits).  From that check the user chose: a tally of 4; exits at 1R and
2R with breakeven and a 20-session time stop; and to proceed on the survivor-
leaning sample, judging the checklist mainly on the random control.  Nothing
below changes after the primary test.

THE DATA (checklist/universe.py)
    100 stocks drawn at random (seed 20260913) from everything in the S&P 500
    at any time in 2008-01 .. 2016-08, a period no earlier test in this project
    touched.  A stock is only traded on days it was a member.
      primary test   signals 2008-01-02 .. 2013-12-31
      holdout        signals 2014-01-02 .. 2016-08-31, run only after a primary
                     PASS, with the same frozen rules
    Entries stop max_hold sessions before each period ends, so no trade
    reaches into the next one.
    Survivorship: Yahoo has no bars for companies delisted by 2026, so 71 of
    the 171 names drawn were skipped -- none of them still trades, while 74%
    of the kept names do.  Absolute results (criteria 1-3), longs especially,
    are flattered.  Criterion 4 draws its random stocks from the same sample,
    so the bias sits on both sides of that comparison.

THE SEVEN ITEMS (checklist/rules.py): each votes +1, 0 or -1 at day t's close
    candle   bullish engulfing, hammer or doji after a decline  |  bearish
             engulfing, shooting star or doji after a rise
    trend    close above its level 20 AND 5 sessions ago  |  below both
    volume   above its prior 20-day average on an up close  |  on a down close
    sma      close above the 20-day SMA  |  below
    gap      an unfilled gap below the price, within 10 sessions  |  above
    levels   the day tests support and closes above it  |  tests resistance
             and closes below (prior 20-day low/high; 38.2/50/61.8%
             retracements of the prior 60-day range)
    rsi      RSI(14) under 30  |  over 70

ENTRY
    long   the candle votes +1 AND the seven votes sum to at least +min_score
    short  the candle votes -1 AND they sum to at most -min_score
    market order at the next open, on a stock in the index on the signal day

TRADE MANAGEMENT (checklist/sim.py)
    SL        1 tick beyond the pattern's extreme (both bars of an engulfing)
    TP1       half the position at entry + tp1_r x stop distance
    TP2       the other half at entry + tp2_r x stop distance; its stop moves
              to the entry price the day after TP1 fills
    time      whatever is left closes at the close of day max_hold
    earnings  no entry on a report's eve; open legs close at the eve's close
    sizing    risk = max(stop distance, 90th-percentile overnight gap of the
              prior 60 sessions); both legs together risk 0.5% of equity
    one day   gaps fill at the open; a day whose range holds a leg's stop and
              its target counts as stopped

THE BOOK (sweep/portfolio.py, allocation="entry_only")
    Setups entering the same morning share whatever gross (2x) and net (0.5x)
    room is left, pro rata.  Open positions are never scaled up or rebalanced;
    the only resize is a trim of the heavier side when an exit leaves the book
    beyond the net limit.

PASS CRITERIA -- primary test, all four
    1. net R per setup > 0, after $0.0035/share and one tick of slippage
    2. t >= 2 on the book's daily returns
    3. mean daily return positive in both halves of the period
    4. mean net R per setup above the 97.5th percentile of 500 draws of a
       random-entry control: a random S&P 500 member on the same morning, same
       direction, same stop distance in ATR, same TP1/TP2, time stop, earnings
       exit and costs (checklist/control.py)
HOLDOUT -- only after a primary PASS, all three
    net R per setup > 0; mean daily return > 0; at or above the 95th percentile
    of its own 500 control draws.

WHERE THE SHEET HAD TO BE INTERPRETED
    - it lists bullish and bearish boxes but never says how many must agree:
      the candle is the trigger and the tally ("bulls or bears in control")
      decides
    - RSI under 30 and "above the 20 SMA in an uptrend" rarely coincide; they
      are opposite votes and the tally settles it
    - "a gap above or below" is read as an unfilled gap acting as resistance
      (above) or support (below)
    - TP1 and TP2 are not quantified on the sheet: 1R and 2R of the stop
      distance, half at each, breakeven after TP1
    - the sheet names no holding period: without one a trade can sit between
      SL and TP2 indefinitely, so a 20-session time stop is added
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChecklistConfig:
    # indicators
    sma_len: int = 20
    rsi_len: int = 14
    rsi_low: float = 30.0
    rsi_high: float = 70.0
    atr_len: int = 14
    vol_len: int = 20
    trend_month: int = 20
    trend_week: int = 5

    # candles
    doji_body: float = 0.10          # body <= 10% of the range
    hammer_shadow: float = 2.0       # the long shadow >= 2x the body
    hammer_close: float = 2 / 3      # close in the top (bottom) third of the range
    pattern_lookback: int = 5        # hammer/star/doji need this many days of decline/rise

    # gaps and levels
    gap_lookback: int = 10
    sr_lookback: int = 20
    fib_lookback: int = 60
    fib_levels: tuple = (0.382, 0.5, 0.618)
    level_touch_atr: float = 0.5

    # entry
    min_score: int = 4
    allow_longs: bool = True
    allow_shorts: bool = True

    # exits
    tp1_r: float = 1.0
    tp2_r: float = 2.0
    breakeven_after_tp1: bool = True
    max_hold: int = 20               # sessions, the entry day being day 1

    # overnight risk
    earnings_filter: bool = True
    gap_floor_quantile: float = 0.90
    gap_floor_sessions: int = 60

    # costs
    tick: float = 0.01
    slippage_ticks: int = 1
    commission_per_share: float = 0.0035
    commission_pct: float = 0.0

    def __post_init__(self):
        if not 1 <= self.min_score <= 7:
            raise ValueError("min_score must be between 1 and 7")
        if not 0 < self.tp1_r < self.tp2_r:
            raise ValueError("need 0 < tp1_r < tp2_r")
        if self.max_hold < 1:
            raise ValueError("max_hold must be >= 1")

    @property
    def slippage(self) -> float:
        return self.slippage_ticks * self.tick

    @property
    def warmup(self) -> int:
        return max(self.fib_lookback, self.sr_lookback, self.trend_month,
                   self.vol_len, self.sma_len, self.rsi_len, self.atr_len) + 1
