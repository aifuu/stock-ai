"""2026-12-15 OWNER-APPROVED: 急騰補助の日(前日確定比>=+1.5%)はデイトレの新規買いを見送る。
空売り候補は従来どおり選べる。理由は'surge_buy'として記録する(急落ブレーキは従来どおり'brake_buy')。

ネットワークは一切使わない(yfinance/Discordはモック)。
"""
import json
import os
import tempfile
import unittest
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

os.environ.pop("DISCORD_WEBHOOK", None)

import requests  # noqa: E402

requests.post = lambda *a, **k: (_ for _ in ()).throw(AssertionError("network call via requests.post"))

import yfinance as yf  # noqa: E402

yf.download = lambda *a, **k: (_ for _ in ()).throw(AssertionError("network call via yfinance.download"))

import daily_decision  # noqa: E402
import daytrade_tp5000_sl8000_paper as dt  # noqa: E402
import futures_trend  # noqa: E402
import profit_top10_paper as live_p10  # noqa: E402

TZ = ZoneInfo("Asia/Tokyo")
NOW = datetime(2026, 10, 15, 9, 55, tzinfo=TZ)
TODAY = "2026-10-15"


class TmpCwd:
    def setUp(self):
        self._prev = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        dt._DAILY_BARS_CACHE.clear()

    def tearDown(self):
        os.chdir(self._prev)
        self._tmp.cleanup()

    def write_decision(self, date=TODAY, change=0.02, crash_brake=False, trend="up"):
        d = {"schema_version": 1, "date": date, "trend": trend, "last_confirmed_change_pct": change,
             "trend_reason": "test", "entry_allowed": True, "intraday_crash_brake": crash_brake,
             "policy_file": "strategy_policy.json"}
        with open(daily_decision.DECISION_FILE, "w", encoding="utf-8") as f:
            json.dump(d, f)


class TodaysSurgeAssist(TmpCwd, unittest.TestCase):
    def test_threshold_is_futures_surge_threshold(self):
        self.assertEqual(futures_trend.SURGE_THRESHOLD, 0.015)

    def test_surge_day(self):
        self.write_decision(change=0.0289)
        self.assertTrue(daily_decision.todays_surge_assist(NOW))

    def test_exactly_threshold_is_surge(self):
        self.write_decision(change=0.015)
        self.assertTrue(daily_decision.todays_surge_assist(NOW))

    def test_below_threshold_or_down(self):
        for chg in (0.0149, 0.0, -0.03):
            self.write_decision(change=chg)
            self.assertFalse(daily_decision.todays_surge_assist(NOW), chg)

    def test_other_day_missing_or_broken_file_is_false(self):
        self.write_decision(date="2026-10-14", change=0.05)
        self.assertFalse(daily_decision.todays_surge_assist(NOW))
        os.remove(daily_decision.DECISION_FILE)
        self.assertFalse(daily_decision.todays_surge_assist(NOW))
        self.write_decision(change=None)
        self.assertFalse(daily_decision.todays_surge_assist(NOW))
        with open(daily_decision.DECISION_FILE, "w", encoding="utf-8") as f:
            f.write("{broken")
        self.assertFalse(daily_decision.todays_surge_assist(NOW))


class SelectTop1Reason(unittest.TestCase):
    TOP10 = [{"ticker": "7203.T", "price": 3000.0, "direction": "BUY"},
             {"ticker": "9984.T", "price": 3000.0, "direction": "SHORT"}]

    def test_surge_reason_recorded(self):
        chosen, skipped = dt._select_top1(self.TOP10, {}, NOW, block_buy=True, block_buy_reason="surge_buy")
        self.assertEqual(chosen["ticker"], "9984.T")
        self.assertEqual(skipped, [("7203.T", "surge_buy")])

    def test_default_reason_still_brake_buy(self):
        chosen, skipped = dt._select_top1(self.TOP10, {}, NOW, block_buy=True)
        self.assertEqual(skipped, [("7203.T", "brake_buy")])


class TryEntryOnSurgeDay(TmpCwd, unittest.TestCase):
    CANDS = [
        {"ticker": "7203.T", "direction": "BUY", "price": 3000.0, "score": 80.0, "up_probability": 60.0,
         "down_probability": 10.0, "top10_rank": 1, "market_regime": "neutral"},
        {"ticker": "9984.T", "direction": "SHORT", "price": 3000.0, "score": 70.0, "up_probability": 10.0,
         "down_probability": 60.0, "top10_rank": 2, "market_regime": "neutral"},
    ]

    def _entry(self):
        with open("strategy_policy.json", "w", encoding="utf-8") as f:
            f.write('{"status": "PENDING"}')
        state = dt.default_state()
        with patch.object(dt, "choose_policy_file_reusing_live_tick",
                          return_value=("strategy_policy.json", "reused_today_row")), \
             patch.object(live_p10, "load_policy", return_value={"status": "PENDING"}), \
             patch.object(dt, "_get_live_tick_top10", return_value=([dict(c) for c in self.CANDS], 225)):
            dt._try_entry(state, NOW, TODAY)
        return state

    def test_surge_day_skips_buy_and_takes_short(self):
        self.write_decision(change=0.02)
        state = self._entry()
        self.assertEqual(state["pending"]["ticker"], "9984.T")
        self.assertEqual(state["pending"]["direction"], "SHORT")
        self.assertIn("7203.T:surge_buy", state["pending"]["skipped"])

    def test_normal_day_unchanged(self):
        self.write_decision(change=0.01)
        state = self._entry()
        self.assertEqual(state["pending"]["ticker"], "7203.T")
        self.assertEqual(state["pending"]["direction"], "BUY")

    def test_crash_brake_keeps_brake_reason(self):
        self.write_decision(change=0.02, crash_brake=True)
        state = self._entry()
        self.assertEqual(state["pending"]["ticker"], "9984.T")
        self.assertIn("7203.T:brake_buy", state["pending"]["skipped"])

    def test_surge_day_only_buys_available_means_no_entry(self):
        self.write_decision(change=0.03)
        with open("strategy_policy.json", "w", encoding="utf-8") as f:
            f.write('{"status": "PENDING"}')
        state = dt.default_state()
        with patch.object(dt, "choose_policy_file_reusing_live_tick",
                          return_value=("strategy_policy.json", "reused_today_row")), \
             patch.object(live_p10, "load_policy", return_value={"status": "PENDING"}), \
             patch.object(dt, "_get_live_tick_top10", return_value=([dict(self.CANDS[0])], 225)):
            dt._try_entry(state, NOW, TODAY)
        self.assertIsNone(state["pending"])


if __name__ == "__main__":
    unittest.main()
