import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from db_manager import DBManager
from signal_audit import _adjust_created_at_for_data_lag


class DbAndAuditGuardTests(unittest.TestCase):
    def test_terminal_evaluated_ids_excludes_not_entered(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "test.duckdb"
            db = DBManager(db_path)

            # Plan 1: only NOT_ENTERED => should NOT be terminal-evaluated.
            p1 = db.save_trading_plan(
                {
                    "symbol": "A/USDT:USDT",
                    "pattern": "x",
                    "direction": "long",
                    "entry": "1",
                    "stop_loss": "0.9",
                    "target": "1.1",
                    "strategy": "s",
                    "atr": 0.1,
                    "created_at": datetime(2026, 2, 14, 12, 0, 0),
                }
            )
            db.save_plan_result(p1, "NOT_ENTERED", 0.0, 0.0)

            # Plan 2: TARGET_1 => terminal-evaluated.
            p2 = db.save_trading_plan(
                {
                    "symbol": "B/USDT:USDT",
                    "pattern": "x",
                    "direction": "long",
                    "entry": "1",
                    "stop_loss": "0.9",
                    "target": "1.1",
                    "strategy": "s",
                    "atr": 0.1,
                    "created_at": datetime(2026, 2, 14, 12, 0, 0),
                }
            )
            db.save_plan_result(p2, "TARGET_1", 1.0, 1.0)

            ids = db.get_evaluated_plan_ids()
            self.assertNotIn(p1, ids)
            self.assertIn(p2, ids)
            db.close()

    def test_save_trading_plan_uses_provided_timestamp(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "test.duckdb"
            db = DBManager(db_path)
            ts = datetime(2026, 2, 14, 15, 0, 0)
            plan_id = db.save_trading_plan(
                {
                    "symbol": "C/USDT:USDT",
                    "timestamp": ts,
                    "score": 0.6,
                    "probability": 0.5,
                    "structure": {
                        "cycle": "breakout",
                        "htf_trend": "bearish",
                        "cycle_position": "middle",
                        "trend_strength": 0.8,
                    },
                    "execution": {
                        "direction": "short",
                        "entry_type": "stop",
                        "entry_price": 10.0,
                        "stop_loss": 10.5,
                        "target_1": 9.5,
                        "target_2": 9.0,
                        "risk_reward_1": 1.0,
                        "risk_reward_2": 2.0,
                        "stop_reason": "x",
                        "target_reason": "y",
                    },
                    "risk": {
                        "risk_pct": 0.01,
                        "position_size_usd": 1000.0,
                        "position_size_contracts": 100.0,
                        "max_loss_usd": 100.0,
                    },
                    "invalidation": {
                        "price_level": 10.7,
                        "price_direction": "above",
                        "structure_condition": "invalid",
                        "time_stop_bars": 48,
                        "reason": "invalid",
                    },
                    "analysis_summary": "summary",
                }
            )
            got = db.conn.execute(
                "select created_at from trading_plans where id = ?", [plan_id]
            ).fetchone()[0]
            self.assertEqual(got, ts)
            db.close()

    def test_adjust_created_at_for_data_lag_shifts_timezone_drift(self):
        latest = datetime(2026, 2, 14, 15, 0, 0)
        created = datetime(2026, 2, 14, 23, 56, 0)  # ~9h ahead
        adjusted = _adjust_created_at_for_data_lag(created, latest, "1h")
        self.assertEqual(adjusted, datetime(2026, 2, 14, 14, 0, 0))


if __name__ == "__main__":
    unittest.main()
