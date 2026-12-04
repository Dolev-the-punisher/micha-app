"""24-48 hour trend-pullback swing strategy.

The rules and pass criteria in swing/config.py were frozen on 2026-09-13,
before any run looked at returns.

Shared infrastructure comes from the sweep package, which is otherwise retired:
the earnings calendar (sweep.events), the one-account book with pro-rata
allocation and exposure limits (sweep.portfolio), the trade record and cost
accounting (sweep.exits), and the indicators.

    swing.config    every rule, the departures from the blueprint, the pass criteria
    swing.bars      60-minute archive -> 4-hour bars aligned like TradingView
    swing.signals   daily trend, shallow pullback, confirmed break, stop, weekends
    swing.sim       entry, stop, time stop, earnings, gap-aware sizing
    swing.control   trend-matched random-entry control
    swing.selftest  hand-built bars with answers worked out by hand

    python -m swing.selftest
    python swing_run.py --dry-run --limit 30    # mechanics, no returns
    python swing_run.py                         # the frozen test
"""

from .bars import load_60m, resample, to_4h
from .config import SwingConfig
from .control import random_entry_control
from .signals import SwingFeatures, features, setups, weekend_block
from .sim import run_symbol, walk

__all__ = ["load_60m", "resample", "to_4h", "SwingConfig", "SwingFeatures",
           "features", "setups", "weekend_block", "random_entry_control",
           "run_symbol", "walk"]
