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


def session_bars(n=300, end="2026-12-22", seed=0):
    """Bars on real TSE sessions (holidays and Dec 31 - Jan 3 excluded)."""
    days = ov.tse_sessions(pd.Timestamp(end) - pd.Timedelta(days=int(n * 1.6)), end)[-n:]
    c = pd.Series(trending(len(days), seed), index=pd.DatetimeIndex(days), dtype=float)
    return pd.DataFrame({"Open": c.shift(1).fillna(c.iloc[0]) * 1.001, "Close": c})


def intraday_of(daily, shift=1.002):
    """60m-like bars (09:00 open, 15:00 close) for the given daily bars, slightly off."""
    rows = []
    for day, r in daily.iterrows():
        rows.append((pd.Timestamp(day).tz_localize(TZ) + pd.Timedelta(hours=9), r["Open"] * shift, r["Open"] * shift))
        rows.append((pd.Timestamp(day).tz_localize(TZ) + pd.Timedelta(hours=15), r["Close"] * shift, r["Close"] * shift))
    return pd.DataFrame(rows, columns=["t", "Open", "Close"]).set_index("t")


class MissingSession(TmpCwd):
    """2026-12-22: Yahoo dropped the 12/21 bar and merged its open into 12/22."""

    def setUp(self):
        super().setUp()
        self.full = session_bars()
        ov.START_DATE = "2026-12-14"
        self.broken = self.full.drop(pd.Timestamp("2026-12-21")).copy()
        self.broken.loc["2026-12-22", "Open"] = self.full.loc["2026-12-21", "Open"]

    def _run(self, df, now, intra=None):
        intra = intra if intra is not None else intraday_of(self.full)
        return ov.run(now=now, downloader=lambda t: df, path="h.csv", intraday_downloader=lambda t: intra)

    def test_calendar_skips_holidays_and_year_end(self):
        s = ov.tse_sessions("2026-12-28", "2027-01-12")
        got = [d.strftime("%m-%d") for d in s]
        self.assertEqual(got, ["12-28", "12-29", "12-30", "01-04", "01-05", "01-06", "01-07", "01-08", "01-12"])

    def test_gap_detected_but_latest_missing_is_not_a_gap(self):
        now = datetime(2026, 12, 22, 18, 0, tzinfo=TZ)
        self.assertEqual(ov.session_gaps(self.broken, now), [pd.Timestamp("2026-12-21")])
        self.assertEqual(ov.session_gaps(self.full.drop(pd.Timestamp("2026-12-22")), now), [])

    def test_recent_gap_writes_nothing(self):
        h = self._run(self.broken, datetime(2026, 12, 23, 2, 0, tzinfo=TZ))
        self.assertEqual(len(h), 0)
        self.assertFalse(os.path.exists("h.csv"))

    def test_old_gap_repaired_from_60m_and_flagged(self):
        later = session_bars(end="2026-12-25")
        broken = later.drop(pd.Timestamp("2026-12-21")).copy()
        broken.loc["2026-12-22", "Open"] = later.loc["2026-12-21", "Open"]
        self.full = later
        h = self._run(broken, datetime(2026, 12, 25, 18, 0, tzinfo=TZ)).set_index("date")
        self.assertIn("2026-12-21", h.index)
        self.assertEqual(h.at["2026-12-21", "data_note"], "repaired_60m")
        self.assertAlmostEqual(float(h.at["2026-12-21", "close"]), later.loc["2026-12-21", "Close"] * 1.002, places=3)
        self.assertEqual(h.at["2026-12-22", "data_note"], "repaired_60m")
        self.assertEqual(h.at["2026-12-17", "data_note"], "")

    def test_old_gap_without_60m_data_is_treated_as_no_trading(self):
        later = session_bars(end="2026-12-25")
        broken = later.drop(pd.Timestamp("2026-12-21"))
        intra = intraday_of(later.drop(pd.Timestamp("2026-12-21")))
        h = self._run(broken, datetime(2026, 12, 25, 18, 0, tzinfo=TZ), intra=intra)
        self.assertNotIn("2026-12-21", list(h["date"]))
        self.assertIn("2026-12-22", list(h["date"]))

    def test_no_gap_unchanged_behaviour(self):
        h = self._run(self.full, datetime(2026, 12, 22, 18, 0, tzinfo=TZ))
        self.assertEqual(list(h["date"])[-1], "2026-12-22")
        self.assertTrue((h["data_note"].fillna("") == "").all())


if __name__ == "__main__":
    unittest.main()
