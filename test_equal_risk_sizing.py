"""2026-12-15 OWNER-APPROVED (「明日から組んで」): 1回の損失をそろえる株数決定。

デイトレ: 損切り(ATR×ATR_SL_MULT)時の損失がRISK_PER_TRADE_JPY(既定15,000円)以内の株数
(100株単位)と、従来の予算株数の小さい方。100株でも超える候補は選ばず次の候補へ。
TOP1: 損切り(候補のsl)時の損失が総資産×TOP1_RISK_CAP_PCT(既定3%)以内の株数に抑える。
100株でも超える候補は選ばず次の候補へ。

ネットワークは一切使わない(yfinance/Discordはモック)。
"""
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

import daytrade_tp5000_sl8000_paper as dt  # noqa: E402
import profit_top10_paper as app  # noqa: E402
import run_profit_loop as loop  # noqa: E402

TZ = ZoneInfo("Asia/Tokyo")
NOW = datetime(2026, 9, 25, 9, 51, tzinfo=TZ)
TODAY = "2026-09-25"


def _bars(opens, start):
    idx = pd.date_range(start, periods=len(opens), freq="5min")
    return pd.DataFrame({"Open": opens, "High": [o + 1 for o in opens], "Low": [o - 1 for o in opens],
                         "Close": opens, "Volume": [1000] * len(opens)}, index=idx)


def _daily_bars(range_val, end=TODAY, n=20):
    """ATR(14日のTR平均)がちょうどrange_valになる日足(Close一定)。"""
    idx = pd.bdate_range(end=pd.Timestamp(end) - pd.Timedelta(days=1), periods=n)
    close = [3000.0] * n
    return pd.DataFrame({"Open": close, "High": [c + range_val / 2 for c in close],
                         "Low": [c - range_val / 2 for c in close], "Close": close}, index=idx)


class TmpCwd:
    def setUp(self):
        self._prev = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        dt._DAILY_BARS_CACHE.clear()

    def tearDown(self):
        os.chdir(self._prev)
        self._tmp.cleanup()


# ===================================================================== daytrade
class DaytradeRiskShares(unittest.TestCase):
    def test_default_risk_is_15000(self):
        self.assertEqual(dt.RISK_PER_TRADE_JPY, 15000.0)
        self.assertEqual(dt.SIZING_RULE, "equal_risk_15000")

    def test_shares_from_atr(self):
        self.assertEqual(dt._risk_shares(40.0), 700)    # stop 20円 -> 750株 -> 700株
        self.assertEqual(dt._risk_shares(100.0), 300)   # stop 50円 -> 300株
        self.assertEqual(dt._risk_shares(400.0), 0)     # stop 200円 -> 75株 -> 0(100株でも3万円)
        self.assertEqual(dt._risk_shares(300.0), 100)   # stop 150円 -> ちょうど100株=15,000円

    def test_invalid_atr_means_no_entry(self):
        for bad in (None, 0.0, -5.0, float("nan"), "x"):
            self.assertEqual(dt._risk_shares(bad), 0, bad)


class DaytradeSelection(unittest.TestCase):
    TOP10 = [{"ticker": "A.T", "price": 1000.0, "direction": "SHORT"},
             {"ticker": "B.T", "price": 1000.0, "direction": "SHORT"}]

    def test_high_risk_rank1_skipped_rank2_chosen(self):
        atr = {"A.T": 1000.0, "B.T": 40.0}  # A: 100株でも5万円の損失 -> 見送り
        chosen, skipped = dt._select_top1(self.TOP10, {}, NOW, atr_fn=atr.get)
        self.assertEqual(chosen["ticker"], "B.T")
        self.assertEqual(skipped, [("A.T", "risk")])

    def test_unknown_atr_not_skipped_at_selection(self):
        """ATRが取れない候補は選定では見送らない(約定時に従来どおりNO_ATRで取消)。"""
        chosen, skipped = dt._select_top1(self.TOP10, {}, NOW, atr_fn={"B.T": 40.0}.get)
        self.assertEqual(chosen["ticker"], "A.T")
        self.assertEqual(skipped, [])

    def test_atr_fn_exception_does_not_break_selection(self):
        def boom(_t):
            raise RuntimeError("network down")
        chosen, skipped = dt._select_top1(self.TOP10, {}, NOW, atr_fn=boom)
        self.assertEqual(chosen["ticker"], "A.T")
        self.assertEqual(skipped, [])

    def test_all_too_risky_chooses_nothing(self):
        chosen, skipped = dt._select_top1(self.TOP10, {}, NOW, atr_fn=lambda t: 1000.0)
        self.assertIsNone(chosen)
        self.assertEqual([r for _, r in skipped], ["risk", "risk"])

    def test_without_atr_fn_behavior_unchanged(self):
        chosen, skipped = dt._select_top1(self.TOP10, {}, NOW)
        self.assertEqual(chosen["ticker"], "A.T")
        self.assertEqual(skipped, [])

    def test_live_entry_passes_atr_fn(self):
        """_try_entryは本番のATR(_atr_as_ofと同じ値)でリスク判定する。"""
        import inspect
        src = inspect.getsource(dt._try_entry)
        self.assertIn("atr_fn=lambda t: _atr_for_selection(t, today)", src)


class DaytradeSelectionAtrCache(TmpCwd, unittest.TestCase):
    def test_selection_failure_is_not_cached(self):
        with patch.object(app, "download", side_effect=RuntimeError("down")):
            self.assertIsNone(dt._atr_for_selection("7203.T", TODAY))
        self.assertNotIn("7203.T", dt._DAILY_BARS_CACHE)
        with patch.object(app, "download", return_value=_daily_bars(40.0)):
            self.assertAlmostEqual(dt._atr_as_of("7203.T", TODAY), 40.0)

    def test_selection_value_matches_fill_atr(self):
        with patch.object(app, "download", return_value=_daily_bars(77.0)):
            self.assertAlmostEqual(dt._atr_for_selection("7203.T", TODAY), dt._atr_as_of("7203.T", TODAY))


class DaytradeFillSizing(TmpCwd, unittest.TestCase):
    def _pending(self, budget=1_000_000.0):
        d = pd.Timestamp("2026-09-25 09:31:00")
        return {"ticker": "7203.T", "direction": "BUY", "decision_date": TODAY, "decision_time": d.isoformat(),
                "fill_bar_time": dt._ceil_bar_time(d).isoformat(), "score": 80.0, "up_probability": 60.0,
                "down_probability": 10.0, "market_regime": "neutral", "top10_rank": 1,
                "policy_file": "strategy_policy.json", "policy_source": "reused_today_row", "policy_hash": "abc",
                "model_id": None, "model_version": "legacy-20260912", "budget": budget, "entry_window_start": "09:55"}

    def _fill(self, atr, fill_open):
        state = dt.default_state()
        state["pending"] = self._pending()
        with patch.object(app, "download", return_value=_daily_bars(atr)), \
             patch.object(app, "download_5m", return_value=_bars([fill_open - 10, fill_open], "2026-09-25 09:30")):
            msgs = dt._check_pending_fill(state, NOW, TODAY)
        return state, msgs

    def test_budget_binds_when_risk_allows_more(self):
        state, _ = self._fill(atr=40.0, fill_open=3020.0)   # 予算300株 < リスク700株
        pos = state["positions"][0]
        self.assertEqual(pos["shares"], 300)
        self.assertAlmostEqual(pos["risk_jpy"], 20.0 * 300)
        self.assertEqual(pos["sizing_rule"], "equal_risk_15000")

    def test_risk_binds_for_volatile_stock(self):
        state, _ = self._fill(atr=100.0, fill_open=1000.0)  # 予算1000株 > リスク300株
        pos = state["positions"][0]
        self.assertEqual(pos["shares"], 300)
        self.assertAlmostEqual(pos["risk_jpy"], 15000.0)
        self.assertAlmostEqual(pos["sl"], 1000.0 - 50.0)     # 損切り幅は従来どおりATR×0.5
        self.assertAlmostEqual(pos["tp"], 1000.0 + 100.0)    # 利確幅は従来どおりATR×1.0

    def test_cancelled_when_100_shares_exceed_risk(self):
        state, msgs = self._fill(atr=400.0, fill_open=1000.0)
        self.assertEqual(msgs, [])
        self.assertEqual(state["positions"], [])
        self.assertIsNone(state["pending"])
        log = pd.read_csv(dt.CANCELLED_LOG_FILE)
        self.assertEqual(log.iloc[-1]["reason"], "CANCELLED_NO_FILL_RISK")
        self.assertFalse(os.path.exists(dt.HISTORY_FILE))

    def test_loss_at_stop_never_exceeds_risk(self):
        for atr, px in ((40.0, 3020.0), (100.0, 1000.0), (77.0, 2500.0), (299.0, 900.0), (12.0, 400.0)):
            state, _ = self._fill(atr=atr, fill_open=px)
            if not state["positions"]:
                continue
            pos = state["positions"][0]
            loss_at_stop = abs(pos["entry_price"] - pos["sl"]) * pos["shares"]
            self.assertLessEqual(loss_at_stop, 15000.0 + 1e-6, (atr, px))
            self.assertLessEqual(pos["entry_price"] * pos["shares"], 1_000_000.0, (atr, px))

    def test_history_row_records_sizing(self):
        state, _ = self._fill(atr=100.0, fill_open=1000.0)
        dt._close_position(state, NOW, 1050.0, "TP", pd.Timestamp("2026-09-25 10:30"))
        row = pd.read_csv(dt.HISTORY_FILE).iloc[-1]
        self.assertEqual(row["sizing_rule"], "equal_risk_15000")
        self.assertAlmostEqual(float(row["risk_jpy"]), 15000.0)
        self.assertEqual(int(row["shares"]), 300)


# ===================================================================== TOP1
def _cand(ticker, direction, price, sl):
    return {"ticker": ticker, "company": ticker, "direction": direction, "price": price,
            "tp": price * (0.9 if direction == "SHORT" else 1.1), "sl": sl, "score": 80.0,
            "up_probability": 10.0, "down_probability": 70.0, "flat_probability": 20.0, "data_date": TODAY}


def _state(capital=1_000_000.0):
    return {"capital": capital, "peak": capital, "max_dd": 0.0, "positions": [], "trades_today": 0,
            "trades_by_ticker_today": {}, "last_exit_by_ticker": {}, "daily_start_capital": capital,
            "trade_count_date": TODAY}


class Top1CapShares(unittest.TestCase):
    def test_default_cap_is_3pct(self):
        self.assertEqual(app.TOP1_RISK_CAP_PCT, 0.03)

    def test_cap(self):
        self.assertEqual(app._cap_shares_by_risk(1000, 1000.0, 1100.0, 1_000_000), 300)  # 3万円/100円
        self.assertEqual(app._cap_shares_by_risk(1000, 1000.0, 1001.0, 1_000_000), 1000)  # 予算が先に効く
        self.assertEqual(app._cap_shares_by_risk(1000, 1000.0, 1400.0, 1_000_000), 0)     # 100株でも4万円
        self.assertEqual(app._cap_shares_by_risk(1000, 1000.0, None, 1_000_000), 1000)    # slなし=上限なし


class Top1OpenPositions(unittest.TestCase):
    def _open(self, cand):
        state = _state()
        with patch.object(app, "discord_send", return_value=True):
            opened = loop._original_open(state, {"updated_at": "x", "hold_days": 1}, [cand], TODAY)
        return state, opened

    def test_shares_capped_by_risk(self):
        state, opened = self._open(_cand("1.T", "SHORT", 1000.0, 1100.0))
        self.assertEqual(len(opened), 1)
        p = state["positions"][0]
        self.assertEqual(p["shares"], 300)
        self.assertLessEqual(abs(p["entry_price"] - p["sl"]) * p["shares"], 30_000.0)

    def test_low_risk_candidate_unchanged(self):
        state, opened = self._open(_cand("2.T", "SHORT", 1000.0, 1010.0))
        self.assertEqual(state["positions"][0]["shares"], 1000)  # 従来どおり総資産で買える分

    def test_skipped_when_100_shares_exceed_cap(self):
        state, opened = self._open(_cand("3.T", "SHORT", 1000.0, 1400.0))
        self.assertEqual(opened, [])
        self.assertEqual(state["positions"], [])

    def test_4062_case_is_skipped(self):
        """11/27 イビデン: 建値4,712円・損切り5,411.07円(1株あたり約699円)。旧ルールは200株で
        損切り時-14.1万円。新ルールでは100株でも-7万円(資金の7%)で上限3%を超えるため建てない。"""
        state, opened = self._open(_cand("4062.T", "SHORT", 4712.0, 5411.07))
        self.assertEqual(opened, [])
        self.assertEqual(state["positions"], [])


class Top1Selection(unittest.TestCase):
    def test_high_risk_rank1_skipped_rank2_pending(self):
        cands = [_cand("9.T", "SHORT", 1000.0, 1400.0), _cand("8.T", "SHORT", 1000.0, 1010.0)]
        state = _state()
        with patch.object(loop, "_market_regime", return_value=("bearish", -1.0, -1.0)), \
             patch.object(loop, "_down_day_decision", return_value=True), \
             patch.object(loop, "profit_priority", side_effect=lambda c: list(c)), \
             patch.object(app, "discord_send", return_value=True):
            loop.open_top1_only(state, {"updated_at": "x", "hold_days": 1}, cands, TODAY)
        self.assertEqual(state["pending_entry"]["ticker"], "8.T")
        self.assertEqual(state["pending_entry"].get("skipped_unaffordable"), "9.T")


if __name__ == "__main__":
    unittest.main()
