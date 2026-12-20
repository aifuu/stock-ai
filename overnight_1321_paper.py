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
TZ = ZoneInfo("Asia/Tokyo")

COLUMNS = [
    "date", "close", "r5_pct", "r5_percentile", "signal", "status",
    "exit_date", "exit_open", "shares", "nights", "gross_pnl", "interest",
    "net_pnl", "return_pct", "recorded_at",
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


def build_rows(d: pd.DataFrame, now: datetime) -> list[dict]:
    """Decision rows for every final bar on/after START_DATE."""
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
                   signal=bool(r["signal"]), recorded_at=now.strftime("%Y-%m-%dT%H:%M:%S"))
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


def run(now: datetime | None = None, downloader=download, path: str = HISTORY_FILE) -> pd.DataFrame:
    now = now or datetime.now(TZ)
    bars = clean_bars(downloader(TICKER))
    if bars.empty:
        print("⚠️ 1321 daily bars unavailable; history unchanged")
        return load_history(path)
    merged = merge(load_history(path), build_rows(bars, now))
    merged.to_csv(path, index=False, encoding="utf-8-sig")
    closed = merged[merged["status"] == "CLOSED"]
    total = pd.to_numeric(closed["net_pnl"], errors="coerce").sum() if len(closed) else 0.0
    print(f"✅ overnight 1321 paper: rows={len(merged)} closed={len(closed)} "
          f"open={(merged['status'] == 'OPEN').sum()} net_total={total:+.0f}")
    return merged


if __name__ == "__main__":
    run()
