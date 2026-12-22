#!/usr/bin/env python3
"""1321 overnight-after-rise paper track (RECORD ONLY, owner approved 2026-12-20).

Rule (research 2026-12-20, 1321.T 2010-2026, both halves t>3.5):
  On a TSE trading day t, if 1321's 5-day return (close t / close t-5 - 1) is in
  the top 40% of its previous 249 values (percentile >= 0.6), buy at the close
  of t and sell at the open of the next trading day.

This module never places orders, never sends Discord messages, and never reads
or writes any policy/state file of the other tracks. It only appends rows to
overnight_1321_paper_history.csv.

Design (GitHub schedule runs can be hours late):
  * Each run rebuilds the decisions from Yahoo daily bars, from START_DATE on.
  * A row whose trade is complete (or whose signal was off) is FROZEN: later runs
    never rewrite it, even if Yahoo revises its data.
  * A signal row whose next-day open is not available yet is kept as OPEN and is
    completed by a later run.
  * Today's bar is used only after CLOSE_FINAL_HHMM JST (the close must be final).
  * Bars that are obviously broken (price off by more than BAD_BAR_RATIO from the
    median of the surrounding bars, e.g. Yahoo's 1/100 glitch of 2026-10-05/06)
    are dropped before anything is computed.
  * Missing-session check (2026-12-22, Yahoo dropped the 12/21 1321/1570 daily
    bars and merged that day's open into the 12/22 bar): when a TSE session is
    missing between two bars, the run writes nothing and retries later. After
    REPAIR_AFTER_SESSIONS sessions, the missing day and the next bar are rebuilt
    from 60-minute bars and the rows that use them get data_note=repaired_60m
    (60m values can differ from the official ones by up to ~1.5%).
Note: the live order would use the 15:20 price for the signal; the record uses
the daily close, which is the closest public value.
"""
from __future__ import annotations

import math
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

TICKER = "1321.T"
HISTORY_FILE = "overnight_1321_paper_history.csv"
START_DATE = os.getenv("OVERNIGHT_1321_START_DATE", "2026-12-21")
POSITION_JPY = float(os.getenv("OVERNIGHT_1321_POSITION_JPY", "500000"))
MARGIN_RATE_PER_YEAR = 0.028      # SBI 制度信用 買方金利 (approx.)
LOOKBACK = 5
PCT_WINDOW = 250                  # today + 249 previous values
PCT_MIN_PERIODS = 120
PCT_THRESHOLD = 0.6
BAD_BAR_RATIO = 0.3
CLOSE_FINAL_HHMM = "15:45"
REPAIR_AFTER_SESSIONS = 3
REPAIRED_NOTE = "repaired_60m"
TZ = ZoneInfo("Asia/Tokyo")

COLUMNS = [
    "date", "close", "r5_pct", "r5_percentile", "signal", "status",
    "exit_date", "exit_open", "shares", "nights", "gross_pnl", "interest",
    "net_pnl", "return_pct", "recorded_at", "data_note",
]


def clean_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Keep positive Open/Close bars and drop obviously broken ones."""
    d = df[["Open", "Close"]].copy()
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d = d[(d["Open"] > 0) & (d["Close"] > 0)].dropna()
    if d.empty:
        return d
    ref = d["Close"].rolling(7, center=True, min_periods=3).median()
    bad = ((d["Close"] / ref - 1).abs() > BAD_BAR_RATIO) | ((d["Open"] / ref - 1).abs() > BAD_BAR_RATIO)
    return d[~bad]


def _percentile(x: np.ndarray) -> float:
    """Share of the previous (non-missing) values strictly below the last one."""
    past = x[:-1]
    past = past[~np.isnan(past)]
    if np.isnan(x[-1]) or len(past) < PCT_MIN_PERIODS - 1:
        return float("nan")
    return float((past < x[-1]).mean())


def add_signal(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["r5"] = d["Close"] / d["Close"].shift(LOOKBACK) - 1
    d["pct"] = d["r5"].rolling(PCT_WINDOW, min_periods=PCT_MIN_PERIODS).apply(_percentile, raw=True)
    d["signal"] = d["pct"] >= PCT_THRESHOLD
    return d


def _final_bars(d: pd.DataFrame, now: datetime) -> pd.DataFrame:
    today = pd.Timestamp(now.date())
    if now.strftime("%H:%M") < CLOSE_FINAL_HHMM:
        return d[d.index < today]
    return d[d.index <= today]


def tse_sessions(start, end) -> list[pd.Timestamp]:
    """TSE trading days: weekdays except Japanese holidays and Dec 31 - Jan 3."""
    import jpholiday
    out = []
    for day in pd.bdate_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()):
        if jpholiday.is_holiday(day.date()):
            continue
        if (day.month == 12 and day.day == 31) or (day.month == 1 and day.day <= 3):
            continue
        out.append(day)
    return out


def session_gaps(d: pd.DataFrame, now: datetime) -> list[pd.Timestamp]:
    """Sessions missing BETWEEN bars (a missing latest day is normal lag, not a gap)."""
    final = _final_bars(d, now)
    if final.empty:
        return []
    start = pd.Timestamp(START_DATE) - pd.tseries.offsets.BDay(10)
    have = set(final.index)
    last = final.index.max()
    return [s for s in tse_sessions(start, last) if s not in have]


def intraday_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Daily Open/Close from 60-minute bars (first open, last close per JST day)."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["Open", "Close"])
    x = df[["Open", "Close"]].dropna()
    idx = pd.DatetimeIndex(x.index)
    if idx.tz is not None:
        idx = idx.tz_convert(TZ)
    x = x.copy()
    x.index = idx
    g = x.groupby(pd.to_datetime(idx.date))
    out = pd.DataFrame({"Open": g["Open"].first(), "Close": g["Close"].last()})
    return out[(out["Open"] > 0) & (out["Close"] > 0)]


def verify_bars(d: pd.DataFrame, now: datetime, intraday_downloader) -> tuple[pd.DataFrame | None, set]:
    """Return (bars, repaired dates), or (None, set()) when the run must not write."""
    gaps = session_gaps(d, now)
    if not gaps:
        return d, set()
    sessions_now = tse_sessions(min(gaps), now.date())
    if any(len([s for s in sessions_now if s > g]) < REPAIR_AFTER_SESSIONS for g in gaps):
        print(f"⚠️ missing TSE session(s) {[g.strftime('%Y-%m-%d') for g in gaps]}: not writing, retry later")
        return None, set()
    intra = intraday_daily(intraday_downloader(TICKER))
    fix = set()
    for g in gaps:
        if g not in intra.index:
            # no 60m bars either: treat as a day without trading (e.g. an exchange outage)
            print(f"⚠️ {g.strftime('%Y-%m-%d')}: no daily or 60m bars, treated as no trading")
            continue
        later = d.index[d.index > g]
        fix.add(g)
        if len(later):
            fix.add(later[0])          # its Open was merged from the missing day
    if not fix:
        return d, set()
    if not all(f in intra.index for f in fix):
        print(f"⚠️ cannot repair {sorted(f.strftime('%Y-%m-%d') for f in fix)} from 60m bars: not writing")
        return None, set()
    out = d.copy()
    for f in fix:
        out.loc[f, ["Open", "Close"]] = intra.loc[f, ["Open", "Close"]].values
    print(f"🔧 repaired from 60m bars: {sorted(f.strftime('%Y-%m-%d') for f in fix)}")
    return out.sort_index(), fix


def build_rows(d: pd.DataFrame, now: datetime, repaired: set | None = None) -> list[dict]:
    """Decision rows for every final bar on/after START_DATE."""
    repaired = repaired or set()
    final = _final_bars(add_signal(d), now)
    nxt_open = d["Open"].shift(-1)
    nxt_date = pd.Series(d.index, index=d.index).shift(-1)
    rows = []
    for t, r in final[final.index >= pd.Timestamp(START_DATE)].iterrows():
        if pd.isna(r["pct"]):
            continue
        row = {c: "" for c in COLUMNS}
        row.update(date=t.strftime("%Y-%m-%d"), close=round(float(r["Close"]), 4),
                   r5_pct=round(float(r["r5"]) * 100, 4), r5_percentile=round(float(r["pct"]), 4),
                   signal=bool(r["signal"]), recorded_at=now.strftime("%Y-%m-%dT%H:%M:%S"),
                   data_note=REPAIRED_NOTE if t in repaired else "")
        if not r["signal"]:
            row["status"] = "NO_SIGNAL"
            rows.append(row)
            continue
        shares = int(math.floor(POSITION_JPY / float(r["Close"])))
        row["shares"] = shares
        exit_open = nxt_open.get(t)
        exit_date = nxt_date.get(t)
        if pd.isna(exit_open) or pd.isna(exit_date):
            row["status"] = "OPEN"
            rows.append(row)
            continue
        if exit_date in repaired:
            row["data_note"] = REPAIRED_NOTE
        nights = int((exit_date - t).days)
        gross = shares * (float(exit_open) - float(r["Close"]))
        interest = shares * float(r["Close"]) * MARGIN_RATE_PER_YEAR * nights / 365
        row.update(status="CLOSED", exit_date=exit_date.strftime("%Y-%m-%d"),
                   exit_open=round(float(exit_open), 4), nights=nights,
                   gross_pnl=round(gross, 1), interest=round(interest, 1),
                   net_pnl=round(gross - interest, 1),
                   return_pct=round((float(exit_open) / float(r["Close"]) - 1) * 100, 4))
        rows.append(row)
    return rows


def load_history(path: str = HISTORY_FILE) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def merge(history: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    """Frozen rows (NO_SIGNAL/CLOSED) are never rewritten; OPEN rows may complete."""
    frozen = {r["date"]: r for r in history.to_dict("records") if r.get("status") in ("NO_SIGNAL", "CLOSED")}
    out = {**{r["date"]: r for r in history.to_dict("records")}}
    for r in rows:
        if r["date"] in frozen:
            continue
        out[r["date"]] = {k: ("" if v is None else v) for k, v in r.items()}
    df = pd.DataFrame(list(out.values()), columns=COLUMNS)
    return df.sort_values("date").reset_index(drop=True)


def download(ticker: str = TICKER) -> pd.DataFrame:
    import yfinance as yf
    d = yf.download(ticker, period="3y", interval="1d", auto_adjust=False, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d


def download_intraday(ticker: str = TICKER) -> pd.DataFrame:
    import yfinance as yf
    d = yf.download(ticker, period="60d", interval="60m", auto_adjust=False, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d


def run(now: datetime | None = None, downloader=download, path: str = HISTORY_FILE,
        intraday_downloader=download_intraday) -> pd.DataFrame:
    now = now or datetime.now(TZ)
    bars = clean_bars(downloader(TICKER))
    if bars.empty:
        print("⚠️ 1321 daily bars unavailable; history unchanged")
        return load_history(path)
    bars, repaired = verify_bars(bars, now, intraday_downloader)
    if bars is None:
        return load_history(path)
    merged = merge(load_history(path), build_rows(bars, now, repaired))
    merged.to_csv(path, index=False, encoding="utf-8-sig")
    closed = merged[merged["status"] == "CLOSED"]
    total = pd.to_numeric(closed["net_pnl"], errors="coerce").sum() if len(closed) else 0.0
    print(f"✅ overnight 1321 paper: rows={len(merged)} closed={len(closed)} "
          f"open={(merged['status'] == 'OPEN').sum()} net_total={total:+.0f}")
    return merged


if __name__ == "__main__":
    run()
