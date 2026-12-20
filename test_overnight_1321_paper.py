"""2026-12-20 OWNER-APPROVED (記録専用): 1321 overnight-after-rise paper track.
No network: the downloader is always a stub."""
import os
import tempfile
import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import overnight_1321_paper as ov

TZ = ZoneInfo("Asia/Tokyo")


def bars(closes, start="2026-01-05", opens=None):
    idx = pd.bdate_range(start, periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    o = pd.Series(opens if opens is not None else c.shift(1).fillna(c.iloc[0]).values, index=idx, dtype=float)
    return pd.DataFrame({"Open": o, "Close": c})


def trending(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return list(600 * np.cumprod(1 + rng.normal(0, 0.01, n)))


class TmpCwd(unittest.TestCase):
    def setUp(self):
        self._prev = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        self._start = ov.START_DATE

    def tearDown(self):
        ov.START_DATE = self._start
        os.chdir(self._prev)
        self._tmp.cleanup()


class Signal(unittest.TestCase):
    def test_percentile_uses_only_past_values(self):
        d = ov.add_signal(bars(trending()))
        i = 200
        r5 = d["r5"]
        past = r5.iloc[max(0, i - ov.PCT_WINDOW + 1):i].dropna()
        expect = float((past < r5.iloc[i]).mean())
        self.assertAlmostEqual(d["pct"].iloc[i], expect)
        self.assertEqual(bool(d["signal"].iloc[i]), expect >= 0.6)

    def test_strong_rise_turns_signal_on(self):
        c = [600.0] * 200 + [600 * (1.01 ** k) for k in range(1, 8)]
        flat_noise = [x * (1 + 0.001 * ((i % 5) - 2)) for i, x in enumerate(c)]
        d = ov.add_signal(bars(flat_noise))
        self.assertTrue(bool(d["signal"].iloc[-1]))


class CleanBars(unittest.TestCase):
    def test_hundredfold_glitch_dropped(self):
        c = [700.0 + i for i in range(20)]
        b = bars(c)
        b.iloc[10] = [7.1, 7.2]
        b.iloc[11] = [7.15, 7.3]
        out = ov.clean_bars(b)
        self.assertEqual(len(out), 18)
        self.assertTrue((out["Close"] > 100).all())


class BuildAndMerge(TmpCwd):
    def _run(self, df, now):
        return ov.run(now=now, downloader=lambda t: df, path="h.csv")

    def test_no_backfill_before_start(self):
        b = bars(trending(300))
        ov.START_DATE = b.index[-5].strftime("%Y-%m-%d")
        h = self._run(b, datetime(2030, 1, 1, 20, 0, tzinfo=TZ))
        self.assertTrue((h["date"] >= ov.START_DATE).all())
        self.assertEqual(len(h), 5)

    def test_closed_trade_math_and_weekend_nights(self):
        b = bars(trending(300))
        fri = b.index[b.index.dayofweek == 4][-2]
        ov.START_DATE = fri.strftime("%Y-%m-%d")
        d = ov.add_signal(ov.clean_bars(b))
        rows = ov.build_rows(ov.clean_bars(b), datetime(2030, 1, 1, 20, 0, tzinfo=TZ))
        r = [x for x in rows if x["date"] == fri.strftime("%Y-%m-%d")][0]
        if not bool(d.loc[fri, "signal"]):
            self.assertEqual(r["status"], "NO_SIGNAL")
            return
        self.assertEqual(r["status"], "CLOSED")
        self.assertEqual(r["nights"], 3)
        mon = b.index[b.index.get_loc(fri) + 1]
        shares = int(500000 // b.loc[fri, "Close"])
        self.assertEqual(r["shares"], shares)
        self.assertAlmostEqual(r["gross_pnl"], round(shares * (b.loc[mon, "Open"] - b.loc[fri, "Close"]), 1))
        self.assertAlmostEqual(r["interest"], round(shares * b.loc[fri, "Close"] * 0.028 * 3 / 365, 1))

    def test_signal_on_last_bar_is_open_then_completes(self):
        c = [600.0 * (1 + 0.001 * ((i % 5) - 2)) for i in range(200)] + [600 * (1.01 ** k) for k in range(1, 8)]
        b = bars(c)
        last = b.index[-1]
        ov.START_DATE = last.strftime("%Y-%m-%d")
        h1 = self._run(b, datetime(last.year, last.month, last.day, 16, 0, tzinfo=TZ))
        self.assertEqual(list(h1["status"]), ["OPEN"])
        nxt = last + pd.offsets.BDay(1)
        b2 = pd.concat([b, pd.DataFrame({"Open": [c[-1] * 1.005], "Close": [c[-1] * 1.0]}, index=[nxt])])
        h2 = self._run(b2, datetime(nxt.year, nxt.month, nxt.day, 10, 0, tzinfo=TZ))
        row = h2[h2["date"] == last.strftime("%Y-%m-%d")].iloc[0]
        self.assertEqual(row["status"], "CLOSED")
        self.assertGreater(float(row["net_pnl"]), 0)
        self.assertEqual(len(h2), 1)  # today's (10:00) bar is not final yet -> no row

    def test_frozen_rows_never_rewritten(self):
        b = bars(trending(300))
        ov.START_DATE = b.index[-10].strftime("%Y-%m-%d")
        now = datetime(2030, 1, 1, 20, 0, tzinfo=TZ)
        h1 = self._run(b, now)
        b2 = b.copy()
        b2["Close"] = b2["Close"] * 1.05   # Yahoo revises everything
        b2["Open"] = b2["Open"] * 1.05
        h2 = self._run(b2, now)
        frozen = h1[h1["status"].isin(["CLOSED", "NO_SIGNAL"])]
        for _, r in frozen.iterrows():
            r2 = h2[h2["date"] == r["date"]].iloc[0]
            self.assertEqual(str(r2["close"]), str(r["close"]))
            self.assertEqual(str(r2["net_pnl"]), str(r["net_pnl"]))

    def test_today_excluded_before_close_is_final(self):
        b = bars(trending(300))
        last = b.index[-1]
        ov.START_DATE = b.index[-3].strftime("%Y-%m-%d")
        h = self._run(b, datetime(last.year, last.month, last.day, 15, 0, tzinfo=TZ))
        self.assertNotIn(last.strftime("%Y-%m-%d"), list(h["date"]))
        h = self._run(b, datetime(last.year, last.month, last.day, 15, 50, tzinfo=TZ))
        self.assertIn(last.strftime("%Y-%m-%d"), list(h["date"]))

    def test_empty_download_keeps_history(self):
        b = bars(trending(300))
        ov.START_DATE = b.index[-5].strftime("%Y-%m-%d")
        now = datetime(2030, 1, 1, 20, 0, tzinfo=TZ)
        h1 = self._run(b, now)
        h2 = self._run(pd.DataFrame(columns=["Open", "Close"]), now)
        self.assertEqual(len(h1), len(h2))


if __name__ == "__main__":
    unittest.main()
