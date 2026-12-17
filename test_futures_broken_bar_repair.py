"""壊れた先物日足(出来高<=1・4本値同一・値ずれ)を60分足で補正することの検証(2026-12-17 バグ修正)。"""
import unittest
from datetime import date

import pandas as pd

import futures_trend as ft


def _daily(closes, last_day, volumes=None):
    idx = pd.bdate_range(end=last_day, periods=len(closes))
    vols = volumes if volumes is not None else [20000] * len(closes)
    c = [float(x) for x in closes]
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": vols}, index=idx)


def _hourly(day_close):
    """{日付: そのセッションの最後の値} → 60分足(JST tz無し)。各セッションは当日08:00〜翌05:00。"""
    rows = {}
    for day, last in day_close.items():
        start = pd.Timestamp(day) + pd.Timedelta(hours=8)
        for k in range(22):
            rows[start + pd.Timedelta(hours=k)] = float(last) - (21 - k)
    s = pd.Series(rows).sort_index()
    return pd.DataFrame({"Open": s, "High": s, "Low": s, "Close": s, "Volume": 100})


FLAT = [58000.0] * 29
TODAY = date(2026, 12, 17)  # 木曜。確定足は12/16(水)まで


class BrokenBarRepairTest(unittest.TestCase):
    def test_fake_surge_from_broken_bars_is_removed(self):
        # 12/15の日足が壊れて実勢58000→56570に化け、12/16が59000 → 見かけ+4.30%の急騰補助
        closes = FLAT + [56570.0, 59000.0]
        vols = [20000] * 29 + [1, 20000]
        d = _daily(closes, "2026-12-16", vols)
        broken = ft.confirmed_trend(TODAY, downloader=lambda *a, **k: d)
        self.assertIn("急騰補助条件", broken["reason"])  # 補正なし(従来動作)だと偽の急騰補助が出る
        h = _hourly({"2026-12-15": 58000.0, "2026-12-16": 59000.0})
        r = ft.confirmed_trend(TODAY, downloader=lambda *a, **k: d, hourly_downloader=lambda *a, **k: h)
        self.assertEqual(r["source"], "futures")
        self.assertAlmostEqual(r["daily_change_pct"], 59000.0 / 58000.0 - 1, places=9)
        self.assertIn("急騰補助条件", r["reason"])  # 実勢+1.72%でも補助は正しく出る
        self.assertIn("60分足で補正: 12-15", r["reason"])

    def test_fake_crash_is_removed_and_ma_judgement_used(self):
        closes = FLAT + [56570.0, 58100.0]  # 実勢は58000→58100(+0.17%)
        d = _daily(closes, "2026-12-16", [20000] * 29 + [1, 20000])
        h = _hourly({"2026-12-15": 58000.0})
        r = ft.confirmed_trend(TODAY, downloader=lambda *a, **k: d, hourly_downloader=lambda *a, **k: h)
        self.assertNotIn("補助条件", r["reason"])
        self.assertAlmostEqual(r["daily_change_pct"], 58100.0 / 58000.0 - 1, places=9)
        self.assertEqual(r["trend"], ft.UP)

    def test_last_bar_broken_uses_session_last_hourly(self):
        closes = FLAT + [58000.0, 55000.0]
        d = _daily(closes, "2026-12-16", [20000] * 30 + [1])
        h = _hourly({"2026-12-16": 58500.0})
        r = ft.confirmed_trend(TODAY, downloader=lambda *a, **k: d, hourly_downloader=lambda *a, **k: h)
        self.assertAlmostEqual(r["last_close"], 58500.0)
        self.assertEqual(r["trend_data_as_of"], "2026-12-16")

    def test_hourly_unavailable_falls_back_to_cash(self):
        fut = _daily(FLAT + [56570.0, 59000.0], "2026-12-16", [20000] * 29 + [1, 20000])
        cash = _daily(FLAT + [58000.0, 58050.0], "2026-12-16")
        dl = lambda t, *a, **k: fut if t == ft.FUTURES_TICKER else cash
        r = ft.confirmed_trend(TODAY, downloader=dl, hourly_downloader=lambda *a, **k: None)
        self.assertEqual(r["source"], "cash_proxy")
        self.assertIn("補正不可", r["reason"])
        self.assertNotIn("急騰補助条件", r["reason"])

    def test_hourly_missing_that_session_falls_back_to_cash(self):
        fut = _daily(FLAT + [56570.0, 59000.0], "2026-12-16", [20000] * 29 + [1, 20000])
        cash = _daily(FLAT + [58000.0, 58050.0], "2026-12-16")
        dl = lambda t, *a, **k: fut if t == ft.FUTURES_TICKER else cash
        h = _hourly({"2026-12-16": 59000.0})  # 12/15のセッションが無い
        r = ft.confirmed_trend(TODAY, downloader=dl, hourly_downloader=lambda *a, **k: h)
        self.assertEqual(r["source"], "cash_proxy")

    def test_healthy_bars_do_not_fetch_hourly(self):
        d = _daily(FLAT + [58000.0, 58100.0], "2026-12-16")
        calls = []
        r = ft.confirmed_trend(TODAY, downloader=lambda *a, **k: d,
                               hourly_downloader=lambda *a, **k: calls.append(1))
        self.assertEqual(calls, [])
        self.assertNotIn("補正", r["reason"])
        self.assertEqual(r["source"], "futures")

    def test_old_broken_bars_outside_window_ignored(self):
        vols = [1] * 5 + [20000] * 26  # 判定に使わない古い足だけ壊れている
        d = _daily(FLAT + [58000.0, 58100.0], "2026-12-16", vols)
        calls = []
        r = ft.confirmed_trend(TODAY, downloader=lambda *a, **k: d,
                               hourly_downloader=lambda *a, **k: calls.append(1))
        self.assertEqual(calls, [])
        self.assertEqual(r["source"], "futures")

    def test_close_only_frames_unchanged(self):
        idx = pd.bdate_range(end="2026-12-16", periods=31)
        d = pd.DataFrame({"Close": FLAT + [58000.0, 58100.0]}, index=idx)
        base = ft.confirmed_trend(TODAY, downloader=lambda *a, **k: d)
        withh = ft.confirmed_trend(TODAY, downloader=lambda *a, **k: d, hourly_downloader=lambda *a, **k: None)
        self.assertEqual(base, withh)

    def test_injected_daily_downloader_never_touches_network(self):
        d = _daily(FLAT + [56570.0, 59000.0], "2026-12-16", [20000] * 29 + [1, 20000])
        orig = ft._download_hourly
        try:
            ft._download_hourly = lambda *a, **k: (_ for _ in ()).throw(AssertionError("network"))
            r = ft.confirmed_trend(TODAY, downloader=lambda *a, **k: d)
            self.assertEqual(r["source"], "futures")
        finally:
            ft._download_hourly = orig

    def test_validation_series_unchanged(self):
        # 週次検証・policy判定の系列(classify_close_series)には補正を入れない
        d = _daily(FLAT + [56570.0, 59000.0], "2026-12-16", [20000] * 29 + [1, 20000])
        f = ft.classify_close_series(d["Close"])
        self.assertAlmostEqual(float(f["daily_change_pct"].iloc[-1]), 59000.0 / 56570.0 - 1, places=9)


if __name__ == "__main__":
    unittest.main()
