"""月曜朝に混ざる日曜付の先物足を確定足に数えないことの検証(2026-12-04 バグ修正)。"""
import unittest
from datetime import date

import pandas as pd

import futures_trend as ft


def _bars(closes, last_day, sunday=None):
    """last_day(金曜)で終わる平日足。sundayを渡すと日曜付の足を1本足す。"""
    idx = pd.bdate_range(end=last_day, periods=len(closes))
    s = pd.Series([float(c) for c in closes], index=idx)
    if sunday is not None:
        s.loc[pd.Timestamp(last_day) + pd.Timedelta(days=2)] = float(sunday)
    return pd.DataFrame({"Close": s})


def _judge(today, bars):
    return ft.confirmed_trend(today, downloader=lambda *a, **k: bars)


UPTREND = [58000 + 150 * i for i in range(29)]
DOWNTREND = [62000 - 150 * i for i in range(29)]


class SundayBarTest(unittest.TestCase):
    def test_friday_crash_makes_monday_down(self):
        closes = UPTREND + [UPTREND[-1] * 0.975]
        r = _judge(date(2026, 12, 7), _bars(closes, "2026-12-04", sunday=closes[-1]))
        self.assertEqual(r["trend"], ft.DOWN)
        self.assertIn("急落補助条件", r["reason"])
        self.assertEqual(r["trend_data_as_of"], "2026-12-04")
        self.assertAlmostEqual(r["daily_change_pct"], -0.025, places=6)

    def test_friday_surge_makes_monday_up(self):
        closes = DOWNTREND + [DOWNTREND[-1] * 1.02]
        r = _judge(date(2026, 11, 30), _bars(closes, "2026-11-27", sunday=closes[-1]))
        self.assertEqual(r["trend"], ft.UP)
        self.assertIn("急騰補助条件", r["reason"])
        self.assertEqual(r["trend_data_as_of"], "2026-11-27")

    def test_sunday_move_itself_is_ignored(self):
        closes = UPTREND + [UPTREND[-1] * 1.001]
        with_bar = _judge(date(2026, 12, 7), _bars(closes, "2026-12-04", sunday=closes[-1] * 0.95))
        without = _judge(date(2026, 12, 7), _bars(closes, "2026-12-04"))
        self.assertEqual(with_bar, without)
        self.assertEqual(with_bar["trend"], ft.UP)

    def test_weekday_judgement_unchanged(self):
        bars = _bars(UPTREND + [UPTREND[-1] * 0.975], "2026-12-03")
        r = _judge(date(2026, 12, 4), bars)
        self.assertEqual(r["trend_data_as_of"], "2026-12-03")
        self.assertEqual(r["trend"], ft.DOWN)


if __name__ == "__main__":
    unittest.main()
