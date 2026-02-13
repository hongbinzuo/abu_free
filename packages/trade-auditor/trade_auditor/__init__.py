"""trade_auditor — Reusable trade signal audit engine."""

from trade_auditor.core import SimResult, determine_same_bar_winner, simulate_trade

__all__ = ["simulate_trade", "SimResult", "determine_same_bar_winner"]
