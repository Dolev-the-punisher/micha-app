"""The daily trading checklist, turned into hard rules and tested for an edge.

The rules and pass criteria in checklist/config.py were frozen on 2026-09-13,
before any run looked at returns.

    checklist.universe  fresh sample: 100 random S&P 500 members, 2008-01 .. 2016-08
    checklist.config    every number, the data split, the pass criteria
    checklist.rules     the seven items as +1 / 0 / -1 votes
    checklist.sim       entry, SL, TP1/TP2 legs, breakeven, time stop, earnings
    checklist.control   same-morning random-stock control
    checklist.selftest  hand-built bars with answers worked out by hand

Shared infrastructure comes from the sweep and swing packages: the earnings
calendar, the trade record and cost accounting, the gap floor, and the book
(allocation="entry_only": no resizing).

    python -m checklist.selftest
    python -m checklist.universe --earnings
    python checklist_run.py --dry-run
"""

from .config import ChecklistConfig
from .rules import ITEMS, evaluate
from .sim import features, run_symbol, setups, walk_setup

__all__ = ["ChecklistConfig", "ITEMS", "evaluate", "features", "run_symbol",
           "setups", "walk_setup"]
