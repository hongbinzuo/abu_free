import unittest

import numpy as np
import pandas as pd

from pattern_geometry import detect_wedge_geometry


def _make_rising_wedge_df(n=80):
    x = np.arange(n)
    # Start wide and converge with apex ~35-40 bars ahead of the last bar.
    upper = 11.1 + 0.018 * x
    lower = 9.7 + 0.03 * x
    mid = (upper + lower) / 2

    close = mid + 0.06 * np.sin(x * 0.7)
    open_ = close + 0.01 * np.sin(x * 0.5)
    high = np.maximum(open_, close) + 0.1 + 0.03 * np.sin(x)
    low = np.minimum(open_, close) - 0.1 - 0.03 * np.cos(x)

    # Force a downside breakout with follow-through in the last two bars.
    low[-2] = min(low[-2], lower[-2] - 0.35)
    low[-1] = min(low[-1], lower[-1] - 0.4)
    close[-2] = lower[-2] - 0.2
    close[-1] = lower[-1] - 0.28

    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": 1000.0},
        index=idx,
    )


def _make_non_confirmed_df(n=80):
    x = np.arange(n)
    upper = 10 + 0.03 * x + 1.0
    lower = 10 + 0.03 * x - 1.0
    mid = (upper + lower) / 2
    close = mid + 0.1 * np.sin(x)
    open_ = close + 0.05 * np.sin(x * 0.7)
    high = np.maximum(open_, close) + 0.15
    low = np.minimum(open_, close) - 0.15
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": 1000.0},
        index=idx,
    )


class PatternGeometryTests(unittest.TestCase):
    def test_detects_confirmed_rising_wedge_short(self):
        df = _make_rising_wedge_df()
        res = detect_wedge_geometry(
            df,
            convergence_threshold=0.8,
            max_apex_bars=200,
        )
        self.assertTrue(res["confirmed"])
        self.assertEqual(res["wedge_type"], "rising_wedge")
        self.assertEqual(res["breakout_direction"], "short")
        self.assertTrue(res["breakout_confirmed"])
        self.assertGreaterEqual(res["geometry_score"], 0.55)

    def test_rejects_non_confirmed_structure(self):
        df = _make_non_confirmed_df()
        res = detect_wedge_geometry(df)
        self.assertFalse(res["confirmed"])
        self.assertIn(res["reason"], ("threshold_not_met", "slope_pattern_not_wedge"))


if __name__ == "__main__":
    unittest.main()
