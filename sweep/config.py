"""Every setting of the sweep strategy, and the two presets that matter.

PINE    the TradingView script exactly as written, fills included, so a chart
        export can be diffed bar by bar.  Its numbers exist for that diff.
CLEAN   the version that gets tested: the script's defects fixed, fills made
        pessimistic, and costs and sizing as in the rest of this project.

    setting              pine                        clean
    -------------------  --------------------------  ---------------------------
    levels               quirks 1-3 kept             fixed (see levels.py)
    volume filter        volume > 1.3 x SMA(20)      volume > 1.3 x the same bar
                         -- mostly selects 15:30        of day, prior 20 sessions
    pending sweeps       one shared wick/mid; only   one per side; confirmed on
                         updated while flat, so a       the next bar or dropped
                         sweep can fire trades later
    signal on last bar   fills at next morning's     dropped: the fill must be
                         open, after the gap            in the signal's session
    stop/target/BE from  the signal bar's close      the actual fill
    stop and target in   TradingView path rule       stop first (pessimistic)
      the same bar
    costs                0.04% of value per fill,    $0.0035/share per fill,
                         1 tick slippage                1 tick slippage
    sizing               10% of equity per trade     R units; risk-based sizing
                                                        happens in portfolio.py
    earnings (optional)  none                        earnings_filter=True: no entry
                                                        in the session before a report,
                                                        flat at that session's close
                                                        (events.py; post-hoc)

UNVERIFIED TRADINGVIEW ASSUMPTIONS (pine mode only)
    The documentation covers the intrabar path for an open nearer the high
    or the low, but not an open exactly in the middle (`path_tie`).  It does
    not say whether an exit can fill on its entry bar (`exit_on_entry_bar`),
    or whether percent-of-equity sizing prices the order at the signal close
    or at the fill (`qty_price`).  sweep_compare.py runs every combination
    against a TradingView trade list and reports which one reproduces it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .levels import LevelRules


def parse_session(spec: str) -> tuple:
    """"1200-1600" -> (720, 960) minutes after midnight, exchange time."""
    try:
        a, b = spec.split("-")
        start = int(a[:2]) * 60 + int(a[2:])
        end = int(b[:2]) * 60 + int(b[2:])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"session must look like '1200-1600', got {spec!r}") \
            from exc
    return start, end


@dataclass(frozen=True)
class SweepConfig:
    levels: LevelRules = field(default_factory=LevelRules.pine)

    # ── trade management: the script's inputs ────────────────────────────
    sl_atr_mult: float = 1.2        # stop this many ATR beyond the wick
    min_risk_atr: float = 0.5       # reject stops tighter than this
    rr_ratio: float = 1.5           # target = risk x this
    use_breakeven: bool = True
    breakeven_at_pct: float = 50.0  # of the way to the target
    allow_longs: bool = True
    allow_shorts: bool = True

    # ── filters: the script's inputs ─────────────────────────────────────
    use_vol_filter: bool = True
    vol_mult: float = 1.3
    vol_len: int = 20
    vol_basis: str = "sma"          # "sma" (script) | "slot" (same bar of day)
    use_wick_filter: bool = True
    min_wick_ratio: float = 1.5
    use_confirm: bool = True
    use_session: bool = True
    session: str = "1200-1600"      # exchange time; the bar's OPEN is tested

    # ── decision quirks ──────────────────────────────────────────────────
    shared_pending: bool = True     # pine: see the table above
    anchor: str = "signal_close"    # "signal_close" (pine) | "fill" (clean)
    fill_same_session: bool = False

    # ── broker ───────────────────────────────────────────────────────────
    path_rule: str = "tradingview"  # "tradingview" | "stop_first"
    path_tie: str = "high_first"    # UNVERIFIED: open equidistant from H and L
    exit_on_entry_bar: bool = True  # UNVERIFIED
    slippage_ticks: int = 1
    tick: float = 0.01
    commission_pct: float = 0.04    # percent of fill value, each side
    commission_per_share: float = 0.0
    flat_at_close: bool = False     # optional: exit every position at the bell
    earnings_filter: bool = False   # no entry on a report's eve; flat at its close

    # ── sizing ───────────────────────────────────────────────────────────
    sizing: str = "equity_pct"      # "equity_pct" (pine) | "risk" (clean)
    equity_pct: float = 10.0
    initial_capital: float = 10_000.0
    qty_price: str = "signal_close"  # UNVERIFIED: "signal_close" | "fill"
    whole_shares: bool = True

    def __post_init__(self):
        parse_session(self.session)
        checks = {"vol_basis": ("sma", "slot"),
                  "anchor": ("signal_close", "fill"),
                  "path_rule": ("tradingview", "stop_first"),
                  "path_tie": ("high_first", "low_first"),
                  "sizing": ("equity_pct", "risk"),
                  "qty_price": ("signal_close", "fill")}
        for name, allowed in checks.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, "
                                 f"got {getattr(self, name)!r}")
        if self.vol_len < 1 or self.rr_ratio <= 0 or self.sl_atr_mult < 0:
            raise ValueError("vol_len >= 1, rr_ratio > 0, sl_atr_mult >= 0")

    @property
    def slippage(self) -> float:
        return self.slippage_ticks * self.tick

    @property
    def mode(self) -> str:
        """Which preset the defect-related switches match.  Tunable inputs
        (stop multiple, ratios, session, unverified broker switches) don't
        change the mode."""
        switches = (self.levels.mode, self.vol_basis, self.shared_pending,
                    self.anchor, self.fill_same_session, self.path_rule,
                    self.sizing)
        if switches == ("pine", "sma", True, "signal_close", False,
                        "tradingview", "equity_pct"):
            return "pine"
        if switches == ("clean", "slot", False, "fill", True, "stop_first",
                        "risk"):
            return "clean"
        return "custom"

    def with_(self, **changes) -> "SweepConfig":
        return replace(self, **changes)

    @classmethod
    def pine(cls, **overrides) -> "SweepConfig":
        """The TradingView script, as written."""
        return cls(**overrides)

    @classmethod
    def clean(cls, **overrides) -> "SweepConfig":
        """The script's idea with its defects fixed; the version to test."""
        base = dict(levels=LevelRules.clean(), vol_basis="slot",
                    shared_pending=False, anchor="fill",
                    fill_same_session=True, path_rule="stop_first",
                    commission_pct=0.0, commission_per_share=0.0035,
                    sizing="risk")
        base.update(overrides)
        return cls(**base)
