"""2026-12-18 OWNER-APPROVED (記録専用): 「モデル地合いbearish × 下げ判定日 × 空売り」に
watch_tag='bearish_downday_short' を付けて履歴に残す。判断時の当日trendも entry_trend として残す。
売買・選定・株数は変えない。ネットワークは一切使わない(yfinance/Discordはモック)。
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

import pandas as pd  # noqa: E402

import daily_decision  # noqa: E402
import daytrade_tp5000_sl8000_paper as dt  # noqa: E402
import profit_top10_paper as live_p10  # noqa: E402

TZ = ZoneInfo("Asia/Tokyo")
NOW = datetime(2026, 10, 15, 9, 55, tzinfo=TZ)
TODAY = "2026-10-15"
TAG = "bearish_downday_short"


class WatchTagRule(unittest.TestCase):
    def test_only_bearish_down_short_is_tagged(self):
        self.assertEqual(dt.WATCH_TAG_BEARISH_DOWNDAY_SHORT, TAG)
        self.assertEqual(dt._watch_tag("SHORT", "bearish", "down"), TAG)
        self.assertEqual(dt._watch_tag("short", "BEARISH", "DOWN"), TAG)

    def test_everything_else_is_empty(self):
        for args in [("BUY", "bearish", "down"), ("SHORT", "bullish", "down"), ("SHORT", "neutral", "down"),
                     ("SHORT", "bearish", "up"), ("SHORT", "bearish", None), ("SHORT", None, "down"),
                     (None, "bearish", "down")]:
            self.assertEqual(dt._watch_tag(*args), "", args)


class TmpCwd:
    def setUp(self):
        self._prev = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        dt._DAILY_BARS_CACHE.clear()

    def tearDown(self):
        os.chdir(self._prev)
        self._tmp.cleanup()

    def write_decision(self, trend="down", date=TODAY):
        d = {"schema_version": 1, "date": date, "trend": trend, "last_confirmed_change_pct": 0.0,
             "trend_reason": "test", "entry_allowed": True, "intraday_crash_brake": False,
             "policy_file": "strategy_policy.json"}
        with open(daily_decision.DECISION_FILE, "w", encoding="utf-8") as f:
            json.dump(d, f)

    def entry(self, cands):
        with open("strategy_policy.json", "w", encoding="utf-8") as f:
            f.write('{"status": "PENDING"}')
        state = dt.default_state()
        with patch.object(dt, "choose_policy_file_reusing_live_tick",
                          return_value=("strategy_policy.json", "reused_today_row")), \
             patch.object(live_p10, "load_policy", return_value={"status": "PENDING"}), \
             patch.object(dt, "_get_live_tick_top10", return_value=([dict(c) for c in cands], 225)):
            dt._try_entry(state, NOW, TODAY)
        return state


def _cand(direction, regime):
    return {"ticker": "9984.T", "direction": direction, "price": 3000.0, "score": 70.0, "up_probability": 10.0,
            "down_probability": 60.0, "top10_rank": 1, "market_regime": regime}


class PendingCarriesTag(TmpCwd, unittest.TestCase):
    def test_bearish_short_on_down_day_is_tagged(self):
        self.write_decision("down")
        p = self.entry([_cand("SHORT", "bearish")])["pending"]
        self.assertEqual(p["ticker"], "9984.T")
        self.assertEqual(p["entry_trend"], "down")
        self.assertEqual(p["watch_tag"], TAG)

    def test_bearish_short_on_up_day_not_tagged(self):
        self.write_decision("up")
        p = self.entry([_cand("SHORT", "bearish")])["pending"]
        self.assertEqual(p["entry_trend"], "up")
        self.assertEqual(p["watch_tag"], "")

    def test_missing_decision_means_no_tag_and_same_choice(self):
        self.write_decision("down", date="2026-10-14")
        p = self.entry([_cand("SHORT", "bearish")])["pending"]
        self.assertIsNone(p["entry_trend"])
        self.assertEqual(p["watch_tag"], "")
        self.assertEqual(p["direction"], "SHORT")

    def test_selection_unchanged_by_tag(self):
        self.write_decision("down")
        cands = [_cand("SHORT", "bearish"), dict(_cand("SHORT", "neutral"), ticker="7203.T", top10_rank=2)]
        p = self.entry(cands)["pending"]
        self.assertEqual(p["ticker"], "9984.T")  # tagged candidate is still chosen (record only)


class HistoryRowCarriesTag(TmpCwd, unittest.TestCase):
    def _pos(self, **extra):
        pos = {"ticker": "9984.T", "direction": "SHORT", "entry_date": TODAY, "entry_time": "10:00",
               "entry_datetime": "2026-10-15T10:00:00", "entry_price": 3000.0, "shares": 100,
               "invested_amount": 300000.0, "tp": 2900.0, "sl": 3050.0, "tp_pct": -3.3, "sl_pct": 1.7,
               "market_regime": "bearish"}
        pos.update(extra)
        return pos

    def _close(self, pos):
        state = dt.default_state()
        state["positions"] = [pos]
        dt._close_position(state, NOW.replace(hour=15, minute=20), 2990.0, "FORCED_EXIT",
                           pd.Timestamp("2026-10-15T15:20:00"))
        return pd.read_csv(dt.HISTORY_FILE, encoding="utf-8-sig").iloc[-1]

    def test_tag_and_trend_written(self):
        row = self._close(self._pos(entry_trend="down", watch_tag=TAG))
        self.assertEqual(row["watch_tag"], TAG)
        self.assertEqual(row["entry_trend"], "down")
        self.assertAlmostEqual(float(row["pnl"]), 1000.0)  # pnl unchanged by the tag

    def test_legacy_position_without_fields(self):
        row = self._close(self._pos())
        self.assertTrue(pd.isna(row["watch_tag"]) or row["watch_tag"] == "")
        self.assertTrue(pd.isna(row["entry_trend"]))


if __name__ == "__main__":
    unittest.main()
