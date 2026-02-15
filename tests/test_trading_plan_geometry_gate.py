import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from trading_plan import _apply_geometry_confirmation, generate_plan


def _make_df(n=80):
    x = np.arange(n)
    base = 100 + 0.2 * x + 2.0 * np.sin(x / 4.0)
    close = base
    open_ = close - 0.3
    high = close + 0.6
    low = close - 0.8
    vol = np.full(n, 1000.0)
    idx = pd.date_range("2026-02-10 00:00:00", periods=n, freq="h")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


class TradingPlanGeometryGateTests(unittest.TestCase):
    def test_apply_geometry_confirmation_removes_unconfirmed_wedge(self):
        patterns = ["wedge", "trend"]
        geometry = {"confirmed": False, "wedge_type": "rising_wedge", "geometry_score": 0.3}
        got = _apply_geometry_confirmation(patterns, geometry)
        self.assertNotIn("wedge", got)
        self.assertIn("trend", got)

    def test_generate_plan_uses_signal_timestamp(self):
        df = _make_df()
        htf_df = _make_df(240)
        context = {"patterns": ["trend"], "matches": [], "rules": [], "rule_quality_count": 0}

        with patch(
            "trading_plan.detect_wedge_geometry",
            return_value={
                "confirmed": False,
                "wedge_type": None,
                "breakout_direction": None,
                "breakout_confirmed": False,
                "geometry_score": 0.0,
            },
        ):
            plan = generate_plan("T/USDT:USDT", "1h", df, htf_df, context)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.timestamp, pd.Timestamp(df.index[-1]).to_pydatetime())


if __name__ == "__main__":
    unittest.main()
