"""Liquidity Sweep Reversal, ported from Pine v6 so it can be tested on real bars.

The same code runs in two modes (see sweep/config.py for the full table):

    pine    reproduces the TradingView script, quirks and fill rules included,
            so the port can be checked bar by bar against a chart export
    clean   the same idea with the script's defects fixed -- the version that
            gets tested on the 558-stock archive

    sweep.indicators   ta.tr / ta.rma / ta.atr / ta.sma, seeded as Pine seeds them
    sweep.levels       pivots, spacing, age, and how each level dies
    sweep.config       every setting, and the pine / clean presets
    sweep.events       earnings calendar: report eves, fetched from Yahoo
    sweep.signals      volume and wick filters, session window, the entry block
    sweep.exits        TradingView's broker emulator and the clean simulation
    sweep.portfolio    clean trades from many symbols -> one account
                       (v2 pro-rata risk model, or the legacy pre-registered book)
    sweep.control      random-entry control
    sweep.selftest     hand-built bars with answers worked out by hand

    python -m sweep.selftest
    python -m sweep.events --out earnings_dates.csv   # the earnings calendar
    python sweep_compare.py --self-check              # the TradingView diff tool
    python sweep_run.py --mode clean                  # the archive runner
"""

from .config import SweepConfig
from .events import eve_mask, load_earnings
from .exits import SymbolRun, Trade, run_symbol
from .indicators import pine_atr, pine_rma, pine_sma, pine_tr
from .levels import (REASONS, TIES, LevelRules, LevelScan, pine_reference,
                     pivots, scan_levels)
from .portfolio import BookConfig, book, pro_rata
from .signals import Features, Order, features

__all__ = ["SweepConfig", "eve_mask", "load_earnings", "SymbolRun", "Trade",
           "run_symbol", "pine_atr", "pine_rma", "pine_sma", "pine_tr",
           "REASONS", "TIES", "LevelRules", "LevelScan", "pine_reference",
           "pivots", "scan_levels", "BookConfig", "book", "pro_rata",
           "Features", "Order", "features"]
