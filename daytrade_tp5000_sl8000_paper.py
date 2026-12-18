#!/usr/bin/env python3
"""Day-trade separate paper-trading track: fixed net +5,000 / -8,000 JPY.

Independent of live (profit_top10_paper.py's TOP10/TOP1 track): same
candidate selection rule (reuses paper_fast_entrypoint.scan_progressive_
with_prefilter -> run_profit_loop.scan_candidates_fixed, which is itself
run_profit_loop.profit_priority()'s regime-aware ranking, so this reuses
the exact same disk scan cache written by paper_fast_entrypoint.py in the
same workflow tick -- no extra network calls for candidate selection), but
its own independent capital (fixed 1,000,000 JPY budget per trade, no
compounding, no shared pool with live), its own state/history files, and
(as of 2026-10-15, see the "Exit rule" section below) its own fixed-
multiple ATR exit (TP=1.0x/SL=0.5x the ticker's 14-day daily ATR) for new
positions -- distinct from live's own, separately-configured ATR TP/SL.
A position already open at the time of that change keeps closing under
this track's original exit rule instead: an exact **net-of-fee** profit
of +5,000 JPY or loss of -8,000 JPY (see "TP/SL are solved exactly" below).

Trading rules (see run() / _try_entry() / _check_pending_fill() /
_evaluate_exit() for the exact mechanics):
  - one position at a time; a PENDING decision (see fill rule below)
    counts as the single slot too -- no other entry while pending; after
    an exit, the next tick's TOP1 is considered for re-entry (never
    re-enters within the same tick as an exit)
  - TOP1 = the live TOP1 rule: the same regime-filtered, profit_priority-
    ordered TOP10 that run_profit_loop.scan_candidates_fixed() returns,
    walked in order and skipping tickers under this track's own 30-minute
    same-ticker cooldown or whose price makes even a single 100-share lot
    exceed the budget
  - budget: up to 1,000,000 JPY, in 100-share lots (candidates needing
    more than one lot's worth of budget per share are skipped)
  - decisions only allowed 09:55-14:50 JST; forced exit at 15:20 JST
    regardless of price; no carry-over across days (a leftover position
    or pending decision found at the start of a new day -- should not
    happen given the 15:20 forced exit, but is a safety net for a
    skipped/failed tick -- is force-closed/cancelled immediately)
  - max 30 trades/day (a cancelled pending, see below, does not count)

TP/SL for a position already open under the original yen rule (no
exit_rule field -- see "Exit rule" below) are solved exactly so the
realized **net** P&L (after this track's own round-trip fee rate, charged
on both the entry and exit notional, in the same shape as
profit_top10_paper.mark_and_close's own fee math:
pnl = gross - (entry_price + exit_price) * shares * fee_rate) equals the
target yen amount for a given share count `sh`:
    BUY:   exit = (net/sh + entry_price*(1+fee)) / (1-fee)
    SHORT: exit = (entry_price*(1-fee) - net/sh) / (1+fee)
Because the target is a fixed yen amount rather than a fixed percentage,
the breakeven win rate is fixed (5,000 win / 8,000 loss -> breakeven win
rate = 8000/13000 = 61.5%) but the *percentage* TP/SL distance shrinks as
share count grows (i.e. varies with the stock's price and the resulting
lot count), and fixed 100-share lots structurally bias entries toward
lower-priced stocks (more lots fit in the 1,000,000 JPY budget).

=== Fill rule v2: decision_next_bar_open_v2 (current) ===
yfinance 5-minute data for Japan-listed tickers routinely arrives ~16
minutes (sometimes more) behind wall-clock. The original rule (v1, see
below) filled at wall-clock decision time using whatever bar happened to
be the latest *already available* one -- which, under that delay, is a
bar from *before* the decision, so TP/SL checks starting "after" it could
resolve at a bar timestamp earlier than the decision itself (observed in
production 2026-10-02: 5301.T decided/entered at 09:31 with
entry_price=09:15 close, closed TP at exit_time 09:20 -- before the
decision). That is unrealistic and flatters results, so it is now:

  1. A TOP1 decision at wall time T creates a PENDING entry (ticker,
     direction, rank/score/etc, decision_time=T, intended budget) instead
     of filling immediately. It holds the position slot; no other entry
     is considered while it is pending.
  2. Fill price = Open of the first 5-min bar whose START time is >= T
     (ceiling to the next 5-min boundary, or T itself if T already lands
     exactly on one) -- see _ceil_bar_time(). The fill is confirmed only
     once that bar actually appears in the downloaded data (on whatever
     later tick that happens to be, given the data delay). Shares are
     computed from the fill price within the 1,000,000 JPY budget in
     100-share lots (cancelled if even 100 shares exceeds budget), then
     TP/SL are solved from the fill price (the ATR exit rule for a new
     position, see below; the original yen formulas above for a position
     that predates it).
  3. Exit checks start WITH the fill bar itself (see _fill_bar_exit()):
     since the position enters exactly at that bar's open, only its
     High/Low *after* the open are checked (no gap-at-open rule on this
     bar) -- SL wins if both TP and SL are touched within it. From the
     next bar onward the existing gap-aware order below applies as-is.
  4. The pending entry is CANCELLED (not a trade -- logged to
     CANCELLED_LOG_FILE, never written to HISTORY_FILE) if: the fill bar
     would start at/after 15:20 JST, or the fill bar is still unavailable
     by wall-clock 15:20 JST, or a new trading day has started before it
     filled.
  5. Invariant, asserted in code and covered by tests: for every v2
     trade, exit_time >= fill_bar_time >= decision_time, and
     hold_minutes (>= 0) is computed from the fill time, not the
     decision time.
  6. Every v2 row carries fill_method='decision_next_bar_open_v2',
     decision_time, and fill_bar_time. MFE/MAE are measured from the
     fill price over bars from the fill bar onward.
  7. Every pending/history/cancelled row also carries entry_window_start
     (ENTRY_WINDOW_START as 'HH:MM'), appended as a new LAST column via the
     same safe column-extension mechanism as top10_source/skipped (see
     append_history()); rows written before this field existed are never
     rewritten and read back with an empty value, which is defined to mean
     '09:30' (the entry window start in effect before this field was added).

Rows with no fill_method value (blank/NaN) are legacy v1 rows (see
below) written before this fix; past data is never rewritten.
_update_daily_summary() reports v1/v2 trade counts separately so legacy
rows stay visible rather than silently mixed into the v2 numbers.

=== Fill rule v1: stale_bar_close_v1 (legacy, pre-2026-10-02 fix) ===
Entry price was the latest available 5-minute bar's **close** at wall-
clock decision time (not the scan's own daily-bar-refined price, and not
wall-clock "now" itself); that bar's timestamp was recorded as
price_bar_time, with data_delay_minutes recording how far behind wall-
clock it was. Exit gap-fill checks started from the bar strictly AFTER
price_bar_time. This module keeps running this exact legacy path for any
position already open in state without a fill_method field at the time
of this fix (it will be closed under v1 rules; today's 6302.T is force-
closed at 15:20 regardless), but never creates new v1 positions.

Gap handling (5-minute bars, in this exact order -- SL wins when a single
bar's range touches both TP and SL):
    BUY:   open>=tp -> TP@open; elif open<=sl -> SL@open;
           elif low<=sl -> SL@sl; elif high>=tp -> TP@tp
    SHORT: open<=tp -> TP@open; elif open>=sl -> SL@open;
           elif high>=sl -> SL@sl; elif low<=tp -> TP@tp
For v1 positions this is checked from the bar AFTER price_bar_time
onward; for v2 positions the fill bar itself uses _fill_bar_exit()
instead (no gap-at-open rule on that one bar), then this same order from
the next bar on.

Policy choice (C案, 2026-10): reads the single per-day decision in
daily_decision.json (built once at 08:30 from confirmed closes only, see
daily_decision.py) -- the exact same file the normal TOP10 track reads, so
the two tracks can never run on different policies on the same day. On a
DOWN day with no strategy_policy_down.json the decision falls back to
strategy_policy.json and trades for real (policy_fallback=True; owner
decision 2026-10-08). New entries are blocked when the decision says
entry_allowed=False (e.g. trend data unavailable) or when the policy file
changed after the decision was made; on such a no-trade day the would-be
TOP1 is written to the shadow log only. While the intraday crash brake is
active (sticky for the rest of the day) only new BUY entries are blocked:
_select_top1() skips BUY candidates with reason 'brake_buy' and SHORT
candidates remain selectable (exits always continue).
policy_source on every row is 'daily_decision:<trend_data_as_of>'.

Every row is written with track='daytrade_tp5000_sl8000' and
validation_eligible=False: this track is a separate P&L experiment, not an
input to any OOS/walk-forward validation pipeline.

Fee assumption (owner decision, 2026-10-15): this track assumes a
zero-commission broker and reads its own DAYTRADE_FEE_RATE env var
(default '0'), independent of the live TOP10/TOP1 track's
INTRADAY_FEE_RATE (which stays at 0.00055 and is never read here). Every
pending/position/history row carries the fee_rate in effect when it was
computed as a trailing column (same safe column-extension mechanism as
top10_source/entry_window_start); rows written before this field existed
are untouched and read back empty, which is defined to mean 0.00055 (this
track's fee rate prior to 2026-10-15).

Exit rule (owner decision, 2026-10-15): NEW positions no longer use the
fixed net-yen TP/SL described above -- they use an ATR exit instead. ATR
is the 14-day daily ATR (true-range rolling mean, see _atr_as_of())
computed from the ticker's DAILY bars, using only days strictly BEFORE
the entry date (no look-ahead; daily bars come from
daily_directional_top1.download() via the live_p10.download import,
cached per ticker for the lifetime of this process/tick). BUY: tp =
fill_price + ATR_TP_MULT*atr, sl = fill_price - ATR_SL_MULT*atr; SHORT is
the mirror image. This is solved once at fill time (pending -> fill,
_check_pending_fill()) and stored on the position (atr, atr_tp_mult,
atr_sl_mult, tp, sl); it is never recomputed afterward. If ATR cannot be
computed (no/insufficient daily data, or the result is NaN/<=0), the
pending entry is cancelled (CANCELLED_NO_FILL_NO_ATR, logged like any
other cancel) rather than silently falling back to the old yen targets.
Exit mechanics themselves (fill-bar SL priority, gap-aware TP/SL from the
next bar on, the 15:20 forced exit) are completely unchanged -- only how
tp/sl are computed at fill time differs. A position already open in state
at the time of this change (no exit_rule field) keeps whatever tp/sl it
was given under the old yen rule until it closes; new positions carry a
trailing exit_rule='atr_tp1.0_sl0.5' plus atr/atr_pct columns (same safe
column-extension mechanism as fee_rate/entry_window_start; rows written
before this field existed are untouched and read back empty, defined to
mean 'yen_tp5000_sl8000', this track's exit rule prior to 2026-10-15).

profit_top10_paper.py and run_profit_loop.py are imported read-only and
never modified; see the usual monkeypatch-revert note near the imports
below for why run_profit_loop's import-time side effects on
profit_top10_paper are undone immediately in this module too.
"""
import hashlib
import json
import math
import os
from datetime import datetime, timedelta
from datetime import time as dtime
from zoneinfo import ZoneInfo

import pandas as pd

import profit_top10_paper as live_p10
import run_profit_loop as live_loop

# run_profit_loop.py monkeypatches profit_top10_paper's scan/mark_and_close/
# open_positions/load_model as an import side effect (see run_profit_loop.py's
# own module docstring/bottom). This track must not change the live scan()'s
# behavior as a side effect of merely importing run_profit_loop for its
# profit_priority()/_passes_policy()/_as_aware_jst() helpers, so the
# monkeypatch is undone immediately (mirrors the same fix in
# all_candidates_paper.py). Order matters: this must happen before
# paper_fast_entrypoint is imported below, since paper_fast_entrypoint's own
# import-time code captures loop._original_scan/app.load_model as its bases.
live_p10.scan = live_loop._original_scan
live_p10.mark_and_close = live_loop._original_close
live_p10.open_positions = live_loop._original_open
live_p10.load_model = live_loop._original_load_model

import paper_fast_entrypoint as fast  # noqa: E402
import safe_state  # noqa: E402
import daily_decision  # noqa: E402
from common import is_tse_trading_day  # noqa: E402

TZ = ZoneInfo("Asia/Tokyo")

TRACK = "daytrade_tp5000_sl8000"
STATE_FILE = "daytrade_tp5000_sl8000_state.json"
HISTORY_FILE = "daytrade_tp5000_sl8000_history.csv"
DAILY_FILE = "daytrade_tp5000_sl8000_daily.csv"
CANCELLED_LOG_FILE = "daytrade_tp5000_sl8000_cancelled.csv"

FILL_METHOD_V2 = "decision_next_bar_open_v2"
LEGACY_FILL_METHOD_LABEL = "stale_bar_close_v1"  # documentation only; never written

BUDGET_JPY = float(os.getenv("DAYTRADE_BUDGET_JPY", "1000000"))
LOT_SIZE = 100
TP_NET_JPY = 5000.0
SL_NET_JPY = -8000.0
COOLDOWN_MINUTES = 30
MAX_TRADES_PER_DAY = 30

# ATR exit rule (owner decision, 2026-10-15) -- see module docstring's
# "Exit rule" section. Applies to NEW positions only; see EXIT_RULE_ATR.
ATR_PERIOD = 14
ATR_TP_MULT = 1.0
ATR_SL_MULT = 0.5
EXIT_RULE_ATR = "atr_tp1.0_sl0.5"

# ★追加(2026-12-15 オーナー承認「明日から組んで」): 1回の損失をそろえる株数決定。
# 損切り(ATR×ATR_SL_MULT)に達したときの損失がRISK_PER_TRADE_JPY以内になる株数
# (100株単位で切り捨て)と、従来の予算で買える株数の小さい方を使う。100株でも
# 上限を超える銘柄は選ばず、TOP10の次の候補へ進む(TOP10内の順位に予測力が
# 無いことを12/15の検証で確認済み)。利確・損切りの幅や方向の判定は変えない。
RISK_PER_TRADE_JPY = float(os.getenv("DAYTRADE_RISK_JPY", "15000"))
SIZING_RULE = f"equal_risk_{int(RISK_PER_TRADE_JPY)}"

# ★追加(2026-12-18 オーナー承認・記録専用): 「モデル地合いbearish × 下げ判定日 × 空売り」
# (実取引26件で合計-52,675円)に印を付けて記録する。売買・選定・株数は一切変えない。
WATCH_TAG_BEARISH_DOWNDAY_SHORT = "bearish_downday_short"


def _watch_tag(direction, market_regime, trend):
    """記録専用の監視タグ。該当しなければ空文字(=従来どおり)。"""
    if (str(direction or "").upper() == "SHORT"
            and str(market_regime or "").lower() == "bearish"
            and str(trend or "").lower() == "down"):
        return WATCH_TAG_BEARISH_DOWNDAY_SHORT
    return ""


def _risk_shares(atr_val, risk_jpy=None):
    """損切り(ATR×ATR_SL_MULT)時の損失がrisk_jpy以内に収まる最大株数(100株単位)。
    ATRが不正なら0(=建てない)。"""
    risk = RISK_PER_TRADE_JPY if risk_jpy is None else float(risk_jpy)
    try:
        stop = ATR_SL_MULT * float(atr_val)
    except (TypeError, ValueError):
        return 0
    if not (math.isfinite(stop) and stop > 0):
        return 0
    return (int(risk // stop) // LOT_SIZE) * LOT_SIZE


def _atr_for_selection(ticker, today):
    """選定時のリスク判定用ATR(_atr_as_ofと同じ値)。日足の取得失敗を
    _DAILY_BARS_CACHEに残さない(約定確認時に必ず取り直させるため)。"""
    val = _atr_as_of(ticker, today)
    if val is None and _DAILY_BARS_CACHE.get(ticker) is None:
        _DAILY_BARS_CACHE.pop(ticker, None)
    return val
LEGACY_EXIT_RULE_LABEL = "yen_tp5000_sl8000"  # documentation only; never written

# Daily bars for ATR, keyed by ticker; cleared at the start of every tick
# (run()) -- a fresh process per workflow tick is the natural cache
# boundary in production, this just guards a long-lived process too.
_DAILY_BARS_CACHE = {}


def _read_daytrade_fee_rate():
    """This track owns its own fee-rate variable (DAYTRADE_FEE_RATE),
    separate from the live TOP10/TOP1 track's INTRADAY_FEE_RATE (which this
    module never reads): owner decision 2026-10-14 assumes a zero-commission
    broker for this track only, so the default is 0. Falls back to 0 (with a
    printed warning, never raising) on anything that isn't a non-negative
    float."""
    raw = os.getenv("DAYTRADE_FEE_RATE", "0")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        print(f"⚠️ daytrade: DAYTRADE_FEE_RATE='{raw}' は数値として不正です。0にフォールバックします。")
        return 0.0
    if value < 0:
        print(f"⚠️ daytrade: DAYTRADE_FEE_RATE={value} は負数です。0にフォールバックします。")
        return 0.0
    return value


FEE_RATE = _read_daytrade_fee_rate()

# Change A: this track's TOP10 must be the SAME TOP10 the live tick already
# selected this iteration -- never its own re-scan. ai-stock-scan.yml deletes
# scan_candidates_cache.json at the start of every loop iteration, then runs
# the live tick (which writes it via paper_fast_entrypoint.cached_scan()),
# then this script -- so the file can only ever hold this iteration's live
# result. fast.scan_progressive_with_prefilter()'s own disk-cache check
# (fast._load_disk_scan_cache) enforces a 300s TTL and silently re-scans
# (its own, possibly different, TOP10) past that; this track reads the file
# directly instead, with a looser safety bound (<=15min old, same JST date)
# since staleness here only risks ranking against a slightly-older pool, not
# a wrong one -- and refuses to scan on its own when that bound isn't met.
TOP10_SOURCE_LIVE_TICK_CACHE = "live_tick_cache"
LIVE_TICK_CACHE_MAX_AGE_SECONDS = 15 * 60

ENTRY_WINDOW_START = dtime(9, 55)
ENTRY_WINDOW_END = dtime(14, 50)  # no NEW entries from this time onward
ENTRY_WINDOW_START_STR = ENTRY_WINDOW_START.strftime("%H:%M")
FORCED_EXIT_TIME = dtime(15, 20)
SESSION_START = dtime(9, 0)
SESSION_HARD_STOP = dtime(15, 35)

MODEL_FILE = "directional_model.pkl"
MODEL_META_FILE = "directional_model_meta.json"
LEGACY_MODEL_VERSION = "legacy-20260912"


def discord_send(message):
    """Never raises: a notify failure must never crash the trading tick."""
    label = "\U0001f4b4 【デイトレ別枠 ATR TP1.0×/SL0.5×】"
    text = f"{label}\n{message}"
    webhook = os.getenv("DISCORD_WEBHOOK", "").strip()
    if not webhook:
        print(f"[daytrade] {text}")
        return False
    try:
        import requests
        r = requests.post(webhook, json={"content": text[:1950]}, timeout=30)
        r.raise_for_status()
        return True
    except Exception as exc:
        print(f"⚠️ daytrade Discord通知失敗(無視して続行): {exc}")
        return False


def _red_text(message, limit=1750, head_limit=80):
    """売買(判断・約定・決済)の通知をDiscordで赤文字にする(owner要望 2026-11-09)。
    ```ansi コードブロック内でANSIの赤(31)を各行の先頭に付ける。PC/ブラウザ版の
    Discordで赤表示、スマホアプリは色なしのコードブロック表示(文言は同じ)。
    discord_send()の1950字切り詰めで閉じ```が欠けないよう本文を先にlimitで切る。

    ★変更(2026-11-11): 1行目(売買・銘柄の要点)を大見出し(# )でも出す(owner
    要望「赤文字に加えて大きく」)。Discordは見出しに色を付けられず、赤はコード
    ブロック内でしか出せないため、大見出し(🔴付き)+赤本文の2段構成にした。"""
    body = str(message).replace("```", "'''")[:limit]
    lines = "\n".join(f"\u001b[31m{line}" for line in body.split("\n"))
    block = f"```ansi\n{lines}\n```"
    head = body.split("\n", 1)[0].strip()[:head_limit]
    return f"# \U0001f534 {head}\n{block}" if head else block


def default_state():
    return {"positions": [], "pending": None, "trade_date": None, "trades_today": 0,
            "last_exit_by_ticker": {}, "live_cache_miss_notice_date": None,
            "daily_summary_sent_date": None}


def load_state():
    s = default_state()
    loaded = safe_state.load_json_state(STATE_FILE, notify=discord_send, label=STATE_FILE, validate=lambda d: isinstance(d, dict))
    if loaded is not None:
        s.update(loaded)
    s.setdefault("positions", [])
    s.setdefault("pending", None)
    s.setdefault("last_exit_by_ticker", {})
    return s


def save_state(s):
    safe_state.atomic_write_json(STATE_FILE, s)


def reset_daily(s, today):
    if s.get("trade_date") != today:
        s.update({"trade_date": today, "trades_today": 0})


def append_history(row):
    row = dict(row)
    row["track"] = TRACK
    row["validation_eligible"] = False
    safe_state.safe_append_history(HISTORY_FILE, row, notify=discord_send, label=HISTORY_FILE)


def append_cancelled_log(row):
    """A cancelled PENDING decision is never a trade row -- it is logged
    here instead, separately from HISTORY_FILE."""
    safe_state.safe_append_history(CANCELLED_LOG_FILE, dict(row), notify=discord_send, label=CANCELLED_LOG_FILE)


def current_model_identity(work_dir="."):
    """model_id = sha256(directional_model.pkl bytes)[:16]; model_version =
    directional_model_meta.json's training_date if it exists and its
    model_id matches, else the legacy sentinel (mirrors
    all_candidates_paper.current_model_identity's convention, independently
    computed here since that module must not be imported from this one --
    two separate research tracks, no cross-dependency)."""
    path = os.path.join(work_dir, MODEL_FILE)
    if not os.path.exists(path):
        return None, LEGACY_MODEL_VERSION
    with open(path, "rb") as f:
        model_id = hashlib.sha256(f.read()).hexdigest()[:16]
    model_version = LEGACY_MODEL_VERSION
    meta_path = os.path.join(work_dir, MODEL_META_FILE)
    if os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, dict) and meta.get("model_id") == model_id and meta.get("training_date"):
                model_version = meta["training_date"]
        except Exception:
            pass
    return model_id, model_version


def choose_policy_file_reusing_live_tick(now=None, history_path=None):
    """Returns (policy_file, source) from today's fixed daily_decision.json.

    policy_file is None when new entries are not allowed today; source then
    holds 'blocked:<reason>'. history_path is accepted for backward
    compatibility only and is ignored (the per-day decision file replaced
    the old futures_trend_history.csv reuse).
    """
    now = now or datetime.now(TZ)
    decision = daily_decision.update_crash_brake(now)
    ok, reason = daily_decision.entry_status(decision)
    if not ok:
        print(f"⏸ daytrade: 本日の判断により新規停止: {reason}")
        return None, f"blocked:{reason}"
    policy_file = decision["policy_file"]
    print(f"🗓 daytrade: 本日の判断を使用: trend={decision.get('trend')} policy={policy_file} "
          f"data_as_of={decision.get('trend_data_as_of')}")
    return policy_file, f"daily_decision:{decision.get('trend_data_as_of')}"


def _record_daytrade_shadow(now, state):
    """No-policy day: rank with the shadow policy and log the would-be TOP1."""
    decision = daily_decision.ensure_decision(now)
    if decision.get("entry_allowed") or not decision.get("shadow_policy_file"):
        return
    try:
        policy = live_p10.load_policy(decision["shadow_policy_file"])
        result = _get_live_tick_top10(policy, now, state)
        if not result or not result[0]:
            return
        chosen, _ = _select_top1(result[0], state.setdefault("last_exit_by_ticker", {}), now)
        if chosen is not None:
            daily_decision.record_shadow(decision, chosen, now, track="daytrade_tp5000_sl8000")
    except Exception as exc:
        print(f"⚠️ daytrade: シャドー記録失敗: {exc}")


def _load_live_tick_cache(now):
    """Reads paper_fast_entrypoint.SCAN_CACHE_FILE directly (bypassing its
    own 300s-TTL disk-cache check) and returns (raw, scanned) only if it is
    this same trading day's live tick result within a safety bound:
    age<=LIVE_TICK_CACHE_MAX_AGE_SECONDS and its timestamp's JST date ==
    today. Returns None (missing/corrupt/too old/other date) otherwise --
    the caller must not scan on its own in that case."""
    path = fast.SCAN_CACHE_FILE
    try:
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        ts = float(payload.get("timestamp", 0))
        age = now.timestamp() - ts
        if age < 0 or age > LIVE_TICK_CACHE_MAX_AGE_SECONDS:
            return None
        cache_date = datetime.fromtimestamp(ts, TZ).strftime("%Y-%m-%d")
        if cache_date != now.astimezone(TZ).strftime("%Y-%m-%d"):
            return None
        raw = payload.get("raw")
        if raw is None:
            return None
        return raw, payload.get("scanned")
    except Exception as exc:
        print(f"⚠️ daytrade: live tick cache読込失敗: {exc}")
        return None


def _notify_live_cache_miss_once(state, now):
    """At most one Discord notice per day for the 'live TOP10 unavailable'
    condition, to avoid spamming every 5-minute tick when the cache stays
    stale/missing for a stretch."""
    today = now.strftime("%Y-%m-%d")
    if state.get("live_cache_miss_notice_date") != today:
        state["live_cache_miss_notice_date"] = today
        discord_send("⏸ daytrade: live TOP10未取得のため見送り")


def _rank_via_live_pipeline(raw, scanned, policy):
    """Feeds the live tick's raw candidate pool through the exact same
    live ranking (run_profit_loop.scan_candidates_fixed(), itself
    profit_priority()'s regime-aware ordering) with no network download:
    paper_fast_entrypoint.cached_scan() returns fast._cache['result']
    immediately when it is already set, before it would otherwise fall
    back to its own disk-cache check or a full re-scan."""
    previous = fast._cache.get("result")
    fast._cache["result"] = (raw, scanned)
    try:
        return fast.scan_progressive_with_prefilter(policy)
    finally:
        fast._cache["result"] = previous


def _get_live_tick_top10(policy, now, state):
    """Returns (top10, scanned) ranked from this iteration's live tick
    cache, or None if that cache is unavailable (caller must skip entry
    this tick rather than scanning on its own)."""
    cache = _load_live_tick_cache(now)
    if cache is None:
        print("⏸ daytrade: live TOP10未取得のため見送り")
        _notify_live_cache_miss_once(state, now)
        return None
    raw, scanned = cache
    return _rank_via_live_pipeline(raw, scanned, policy)


def _tp_sl_prices(entry_price, direction, shares):
    sh = max(1, int(shares))
    f = FEE_RATE
    if direction == "BUY":
        tp = (TP_NET_JPY / sh + entry_price * (1 + f)) / (1 - f)
        sl = (SL_NET_JPY / sh + entry_price * (1 + f)) / (1 - f)
    else:
        tp = (entry_price * (1 - f) - TP_NET_JPY / sh) / (1 + f)
        sl = (entry_price * (1 - f) - SL_NET_JPY / sh) / (1 + f)
    tp_pct = (tp - entry_price) / entry_price * 100.0
    sl_pct = (sl - entry_price) / entry_price * 100.0
    return tp, sl, tp_pct, sl_pct


def net_pnl(entry_price, exit_price, shares, direction):
    gross = (exit_price - entry_price) * shares if direction == "BUY" else (entry_price - exit_price) * shares
    return gross - (entry_price + exit_price) * shares * FEE_RATE


def _download_daily_bars(ticker):
    """Daily bars for the ATR exit rule: reuses profit_top10_paper's own
    daily_directional_top1.download() import (live_p10.download) rather
    than opening a separate network path. Cached per ticker for this
    process (see _DAILY_BARS_CACHE; run() clears it every tick). Returns
    None on any download failure/empty result -- never raises."""
    if ticker in _DAILY_BARS_CACHE:
        return _DAILY_BARS_CACHE[ticker]
    try:
        df = live_p10.download(ticker, period="6mo")
    except Exception as exc:
        print(f"⚠️ daytrade: 日次データ取得失敗 {ticker}: {exc}")
        df = None
    _DAILY_BARS_CACHE[ticker] = df
    return df


def _atr_as_of(ticker, entry_date):
    """14-day daily ATR (true-range rolling mean), computed using only
    days strictly BEFORE entry_date -- no look-ahead. Returns None (never
    raises) if daily bars are unavailable, there are fewer than
    ATR_PERIOD+1 prior days, or the result is NaN/<=0; callers must not
    enter on None rather than falling back to any other value."""
    df = _download_daily_bars(ticker)
    if df is None or df.empty:
        return None
    try:
        entry_ts = pd.Timestamp(entry_date).normalize()
        idx_norm = pd.DatetimeIndex(df.index).normalize()
        prior = df[idx_norm < entry_ts]
        if len(prior) < ATR_PERIOD + 1:
            return None
        h, l, c = prior["High"].squeeze(), prior["Low"].squeeze(), prior["Close"].squeeze()
        pc = c.shift(1)
        tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1).dropna()
        if len(tr) < ATR_PERIOD:
            return None
        atr_val = float(tr.tail(ATR_PERIOD).mean())
    except Exception as exc:
        print(f"⚠️ daytrade: ATR計算失敗 {ticker}: {exc}")
        return None
    if not pd.notna(atr_val) or atr_val <= 0:
        return None
    return atr_val


def _atr_tp_sl_prices(entry_price, direction, atr_val):
    """ATR exit rule (owner decision, 2026-10-15): BUY tp/sl are
    entry +/- ATR_TP_MULT/ATR_SL_MULT * atr; SHORT is the mirror image."""
    if direction == "BUY":
        tp = entry_price + ATR_TP_MULT * atr_val
        sl = entry_price - ATR_SL_MULT * atr_val
    else:
        tp = entry_price - ATR_TP_MULT * atr_val
        sl = entry_price + ATR_SL_MULT * atr_val
    tp_pct = (tp - entry_price) / entry_price * 100.0
    sl_pct = (sl - entry_price) / entry_price * 100.0
    return tp, sl, tp_pct, sl_pct


def _gap_fill_exit(direction, bar):
    """Returns (exit_price, reason) or (None, None). SL wins when a single
    bar's range touches both TP and SL (checked before TP in both branches
    below -- see module docstring for the exact rule)."""
    tp, sl = bar["_tp"], bar["_sl"]
    o, hi, lo = float(bar["Open"]), float(bar["High"]), float(bar["Low"])
    if direction == "BUY":
        if o >= tp:
            return o, "TP"
        if o <= sl:
            return o, "SL"
        if lo <= sl:
            return sl, "SL"
        if hi >= tp:
            return tp, "TP"
    else:
        if o <= tp:
            return o, "TP"
        if o >= sl:
            return o, "SL"
        if hi >= sl:
            return sl, "SL"
        if lo <= tp:
            return tp, "TP"
    return None, None


def _fill_bar_exit(direction, bar):
    """Like _gap_fill_exit(), but for the v2 fill bar itself: the position
    enters exactly at this bar's Open, so there is no "gap at open" to
    check against it -- only the High/Low reached after that open matter.
    SL still wins when both TP and SL are touched within the bar."""
    tp, sl = bar["_tp"], bar["_sl"]
    hi, lo = float(bar["High"]), float(bar["Low"])
    if direction == "BUY":
        if lo <= sl:
            return sl, "SL"
        if hi >= tp:
            return tp, "TP"
    else:
        if hi >= sl:
            return sl, "SL"
        if lo <= tp:
            return tp, "TP"
    return None, None


def _ceil_bar_time(t):
    """The first 5-minute bar START time that is >= t: t itself if it
    already lands exactly on a 5-minute boundary, else the next one."""
    t = pd.Timestamp(t)
    floor = t.floor("5min")
    return floor if floor == t else floor + pd.Timedelta(minutes=5)


def _update_mfe_mae(pos, direction, hi, lo):
    ep, sh = float(pos["entry_price"]), int(pos["shares"])
    if direction == "BUY":
        fav, adv = (hi - ep) * sh, (lo - ep) * sh
    else:
        fav, adv = (ep - lo) * sh, (ep - hi) * sh
    pos["mfe_yen"] = max(float(pos.get("mfe_yen", 0.0)), fav)
    pos["mae_yen"] = min(float(pos.get("mae_yen", 0.0)), adv)


def _vwap_deviation_pct(bars, price, window=78):
    """Volume-weighted average price over the last `window` 5-min bars
    (~1 trading day), and price's deviation from it, as a percentage."""
    if bars is None or bars.empty or price <= 0:
        return None
    tail = bars.tail(window)
    vol = tail["Volume"].sum() if "Volume" in tail.columns else 0
    if not vol:
        return None
    vwap = float((tail["Close"] * tail["Volume"]).sum() / vol)
    if vwap <= 0:
        return None
    return (price - vwap) / vwap * 100.0


def _select_top1(top10, cooldowns, now, budget=BUDGET_JPY, block_buy=False, atr_fn=None,
                 block_buy_reason="brake_buy"):
    """Walks the already regime-filtered, profit_priority-ordered TOP10
    (run_profit_loop.scan_candidates_fixed()'s output -- the exact same
    ranking run_profit_loop.open_top1_only() uses) and returns
    (candidate, skipped) where candidate is the first one that is both out
    of this track's own cooldown and affordable in at least one 100-share
    lot (or None if none qualify), and skipped is the ordered list of
    (ticker, reason) pairs for every higher-ranked candidate walked past
    before it (reason is one of 'brake_buy', 'cooldown', 'no_price',
    'budget', 'risk') -- kept for audit on the pending/history row.
    atr_fn(ticker) -> ATR or None: when given (live entries), a candidate whose
    100 shares would already lose more than RISK_PER_TRADE_JPY at the ATR stop
    is skipped as 'risk' (2026-12-15 equal-risk sizing). An unknown ATR (None or
    an exception) is NOT skipped here: _check_pending_fill() enforces the risk
    sizing and cancels on a missing ATR exactly as before. block_buy=True
    (intraday crash brake active) skips every BUY candidate as 'brake_buy';
    SHORT candidates are unaffected.
    """
    skipped = []
    for c in top10:
        ticker = str(c.get("ticker", "")).strip()
        if not ticker:
            continue
        if block_buy and str(c.get("direction", "BUY")).upper() == "BUY":
            skipped.append((ticker, block_buy_reason))
            continue
        raw = cooldowns.get(ticker)
        if raw:
            try:
                remaining = (live_loop._as_aware_jst(raw) + timedelta(minutes=COOLDOWN_MINUTES) - now).total_seconds()
            except Exception:
                remaining = 0.0
            if remaining > 0:
                skipped.append((ticker, "cooldown"))
                continue
        price = float(c.get("price", 0) or 0)
        if price <= 0:
            skipped.append((ticker, "no_price"))
            continue
        if (int(budget // price) // LOT_SIZE) * LOT_SIZE <= 0:
            skipped.append((ticker, "budget"))
            continue
        if atr_fn is not None:
            try:
                atr_val = atr_fn(ticker)
            except Exception:
                atr_val = None
            if atr_val is not None and _risk_shares(atr_val) < LOT_SIZE:
                skipped.append((ticker, "risk"))
                continue
        return c, skipped
    return None, skipped


def _format_top10_compact(top10, chosen_ticker, skipped):
    """Compact 'rank.ticker price tag' listing of the live TOP10 this
    decision chose from, for the PENDING Discord message (auditability)."""
    skip_map = dict(skipped)
    parts = []
    for c in top10:
        ticker = str(c.get("ticker", "")).strip()
        rank = c.get("top10_rank", "?")
        price = float(c.get("price", 0) or 0)
        if ticker == chosen_ticker:
            tag = "選択"
        else:
            tag = skip_map.get(ticker, "-")
        parts.append(f"{rank}.{ticker}{price:,.0f}円{tag}")
    return "TOP10(live): " + " ".join(parts)


def _try_entry(state, now, today):
    """Makes the TOP1 decision and records it as a PENDING entry (never
    fills immediately -- see the v2 fill rule in the module docstring).
    The pending entry holds the single position slot; _check_pending_fill()
    confirms the actual fill on whatever later tick the fill bar's data
    becomes available."""
    policy_file, policy_source = choose_policy_file_reusing_live_tick(now)
    if policy_file is None:
        if policy_source.startswith("blocked:no_approved_policy"):
            _record_daytrade_shadow(now, state)
        return None
    policy = live_p10.load_policy(policy_file)
    result = _get_live_tick_top10(policy, now, state)
    if result is None:
        return None
    top10, scanned = result
    if not top10:
        print("⏸ daytrade: TOP10候補なし")
        return None

    block_buy = daily_decision.todays_crash_brake(now)
    if block_buy:
        print(f"🛑 daytrade: {daily_decision.CRASH_BRAKE_MESSAGE}")
    # ★追加(2026-12-15 オーナー承認): 急騰補助の日(前日確定比>=+1.5%)は新規買いを見送る
    # (空売り候補は従来どおり)。急落ブレーキが無い日だけ理由を"surge_buy"として記録する。
    buy_skip_reason = "brake_buy"
    if not block_buy and daily_decision.todays_surge_assist(now):
        block_buy, buy_skip_reason = True, "surge_buy"
        print("📈 daytrade: 急騰補助の日のため新規買いを見送り(空売りは継続)")
    chosen, skipped = _select_top1(top10, state.setdefault("last_exit_by_ticker", {}), now,
                                   block_buy=block_buy, block_buy_reason=buy_skip_reason,
                                   atr_fn=lambda t: _atr_for_selection(t, today))
    if chosen is None:
        print("⏸ daytrade: cooldown/予算により新規エントリ可能な候補なし")
        return None

    ticker = str(chosen["ticker"]).strip()
    direction = str(chosen.get("direction", "BUY")).upper()
    model_id, model_version = current_model_identity()
    with open(policy_file, "rb") as f:
        policy_hash = hashlib.sha256(f.read()).hexdigest()[:12]

    now_naive = now.replace(tzinfo=None)
    fill_bar_time = _ceil_bar_time(now_naive)
    skipped_str = ",".join(f"{t}:{r}" for t, r in skipped)
    entry_trend = daily_decision.todays_trend(now)

    pending = {
        "ticker": ticker, "direction": direction,
        "decision_date": today, "decision_time": now_naive.isoformat(),
        "fill_bar_time": fill_bar_time.isoformat(),
        "score": chosen.get("score"), "up_probability": chosen.get("up_probability"),
        "down_probability": chosen.get("down_probability"), "market_regime": chosen.get("market_regime"),
        "top10_rank": chosen.get("top10_rank"),
        "top10_source": TOP10_SOURCE_LIVE_TICK_CACHE, "skipped": skipped_str,
        "policy_file": policy_file, "policy_source": policy_source, "policy_hash": policy_hash,
        "model_id": model_id, "model_version": model_version,
        "budget": BUDGET_JPY,
        "entry_window_start": ENTRY_WINDOW_START_STR,
        # new columns appended at the end -- see safe_state.safe_append_history
        # (A案方向ゲート監査用)
        "market_regime_raw": chosen.get("market_regime_raw"),
        "direction_gate": chosen.get("direction_gate"),
        # trailing column, same safe column-extension mechanism as
        # top10_source/entry_window_start -- rows written before this field
        # existed are never rewritten and read back empty, defined to mean
        # 0.00055 (this track's fee rate prior to the 2026-10-15 zero-fee change).
        "fee_rate": FEE_RATE,
        # ★追加(2026-12-18 記録専用): 判断時の当日trendと監視タグ(同じ列追加の仕組み)。
        "entry_trend": entry_trend,
        "watch_tag": _watch_tag(direction, chosen.get("market_regime"), entry_trend),
    }
    state["pending"] = pending
    print(f"⏳ daytrade PENDING: {direction} {ticker} decision={now_naive} fill_bar_time>={fill_bar_time}")
    top10_compact = _format_top10_compact(top10, ticker, skipped)
    return (
        f"⏳ 判断(ペンディング)｜{ticker}｜{'買い' if direction == 'BUY' else '空売り'}\n"
        f"判断時刻 {now_naive.strftime('%H:%M:%S')}｜約定予定バー {fill_bar_time.strftime('%H:%M')}(Open約定)\n"
        f"{top10_compact}"
    )


def _cancel_pending(state, reason, now):
    """Cancels the current PENDING entry (never a trade row -- see
    append_cancelled_log()). No-op if there is no pending entry."""
    pending = state.get("pending")
    if pending is None:
        return None
    row = dict(pending)
    row["reason"] = reason
    row["cancelled_at"] = now.replace(tzinfo=None).isoformat()
    append_cancelled_log(row)
    state["pending"] = None
    print(f"\U0001f6ab daytrade CANCELLED_NO_FILL: {pending.get('ticker')} reason={reason}")
    direction = str(pending.get("direction", "BUY")).upper()
    decision_time = pending.get("decision_time")
    decision_str = pd.Timestamp(decision_time).strftime("%H:%M:%S") if decision_time else "?"
    discord_send(
        f"\U0001f6ab ペンディング取消｜{pending.get('ticker')}｜{'買い' if direction == 'BUY' else '空売り'}\n"
        f"理由 {reason}｜判断時刻 {decision_str}"
    )
    return row


def _check_pending_fill(state, now, today):
    """Confirms the PENDING entry's fill once its fill bar (the first
    5-minute bar whose start is >= decision_time, per _ceil_bar_time())
    actually appears in the downloaded data; cancels it per the rules in
    the module docstring otherwise. Returns a list of zero or one
    notification message."""
    pending = state.get("pending")
    if pending is None:
        return []

    if pending.get("decision_date") != today:
        _cancel_pending(state, "CANCELLED_NO_FILL_NEW_DAY", now)
        return []

    decision_time = pd.Timestamp(pending["decision_time"])
    fill_bar_time = pd.Timestamp(pending["fill_bar_time"])
    if fill_bar_time.time() >= FORCED_EXIT_TIME:
        _cancel_pending(state, "CANCELLED_NO_FILL_TOO_LATE", now)
        return []

    ticker = pending["ticker"]
    bars = live_p10.download_5m(ticker)
    bar = None
    if bars is not None and not bars.empty and fill_bar_time in bars.index:
        bar = bars.loc[fill_bar_time]

    if bar is None:
        if now.time() >= FORCED_EXIT_TIME:
            _cancel_pending(state, "CANCELLED_NO_FILL_DATA_DELAY", now)
        return []

    fill_price = float(bar["Open"])
    if not (math.isfinite(fill_price) and fill_price > 0):
        # 約定予定バーはあるがOpenが欠損/不正(値の付いていない足)。int(budget//NaN)
        # で例外になりtick全体が落ちるのを防ぎ、ペンディングを維持して次tickで
        # 再確認する(15:20以降は上のbar is None経路と同じくDATA_DELAYで取消)。
        if now.time() >= FORCED_EXIT_TIME:
            _cancel_pending(state, "CANCELLED_NO_FILL_DATA_DELAY", now)
        return []
    budget = float(pending.get("budget", BUDGET_JPY))
    shares = (int(budget // fill_price) // LOT_SIZE) * LOT_SIZE
    if shares <= 0:
        _cancel_pending(state, "CANCELLED_NO_FILL_BUDGET", now)
        return []

    direction = pending["direction"]
    atr_val = _atr_as_of(ticker, today)
    if atr_val is None:
        _cancel_pending(state, "CANCELLED_NO_FILL_NO_ATR", now)
        return []
    # ★追加(2026-12-15): 1回の損失をそろえる(RISK_PER_TRADE_JPY参照)。
    shares = min(shares, _risk_shares(atr_val))
    if shares < LOT_SIZE:
        _cancel_pending(state, "CANCELLED_NO_FILL_RISK", now)
        return []
    tp, sl, tp_pct, sl_pct = _atr_tp_sl_prices(fill_price, direction, atr_val)
    now_naive = now.replace(tzinfo=None)
    data_delay_minutes = (now_naive - fill_bar_time).total_seconds() / 60.0

    position = {
        "ticker": ticker, "direction": direction, "entry_date": today,
        "entry_time": fill_bar_time.strftime("%H:%M"), "entry_datetime": fill_bar_time.isoformat(),
        "entry_price": fill_price, "shares": shares, "invested_amount": fill_price * shares,
        "tp": tp, "sl": sl, "tp_pct": tp_pct, "sl_pct": sl_pct,
        "score": pending.get("score"), "up_probability": pending.get("up_probability"),
        "down_probability": pending.get("down_probability"), "market_regime": pending.get("market_regime"),
        "top10_rank": pending.get("top10_rank"),
        "top10_source": pending.get("top10_source"), "skipped": pending.get("skipped"),
        "policy_file": pending.get("policy_file"), "policy_source": pending.get("policy_source"),
        "policy_hash": pending.get("policy_hash"),
        "model_id": pending.get("model_id"), "model_version": pending.get("model_version"),
        "price_bar_time": fill_bar_time.isoformat(), "data_delay_minutes": data_delay_minutes,
        "decision_time": decision_time.isoformat(), "fill_bar_time": fill_bar_time.isoformat(),
        "fill_method": FILL_METHOD_V2,
        "atr_pct": atr_val / fill_price * 100.0, "vwap_deviation_pct": _vwap_deviation_pct(bars, fill_price),
        "mfe_yen": 0.0, "mae_yen": 0.0, "current_price": fill_price,
        "entry_window_start": pending.get("entry_window_start"),
        "market_regime_raw": pending.get("market_regime_raw"),
        "direction_gate": pending.get("direction_gate"),
        "fee_rate": pending.get("fee_rate", FEE_RATE),
        "exit_rule": EXIT_RULE_ATR, "atr": atr_val,
        "atr_tp_mult": ATR_TP_MULT, "atr_sl_mult": ATR_SL_MULT,
        "sizing_rule": SIZING_RULE, "risk_jpy": ATR_SL_MULT * atr_val * shares,
        "entry_trend": pending.get("entry_trend"), "watch_tag": pending.get("watch_tag", ""),
    }
    assert pd.Timestamp(position["fill_bar_time"]) >= pd.Timestamp(position["decision_time"]), (
        "invariant violated: fill_bar_time < decision_time"
    )
    state["positions"] = [position]
    state["pending"] = None
    state["trades_today"] = int(state.get("trades_today", 0)) + 1
    print(f"\U0001f3c6 daytrade FILLED: {direction} {ticker} price={fill_price:.1f} shares={shares} "
          f"tp={tp:.1f} sl={sl:.1f} fill_bar_time={fill_bar_time} delay={data_delay_minutes:.1f}min")
    return [(
        f"\U0001f195 エントリー約定｜{ticker}｜{'買い' if direction == 'BUY' else '空売り'}\n"
        f"約定価格 {fill_price:,.1f}円｜{shares:,}株｜投資額 {fill_price*shares:,.0f}円\n"
        f"利確(ATR×{ATR_TP_MULT:.1f}) {tp:,.1f}｜損切(ATR×{ATR_SL_MULT:.1f}) {sl:,.1f}｜ATR {atr_val:,.1f}"
    )]


def _close_position(state, now, exit_price, reason, exit_ts):
    pos = state["positions"][0]
    ep, sh, direction = float(pos["entry_price"]), int(pos["shares"]), pos["direction"]
    pnl = net_pnl(ep, exit_price, sh, direction)
    invested = float(pos["invested_amount"])
    return_pct = pnl / invested * 100.0 if invested else 0.0
    entry_dt = pd.Timestamp(pos["entry_datetime"])
    exit_dt = pd.Timestamp(exit_ts) if exit_ts is not None else now.replace(tzinfo=None)
    hold_minutes = max(0.0, (exit_dt - entry_dt).total_seconds() / 60.0)
    mfe_yen, mae_yen = float(pos.get("mfe_yen", 0.0)), float(pos.get("mae_yen", 0.0))

    if pos.get("fill_method"):
        fill_bar_time = pd.Timestamp(pos["fill_bar_time"])
        decision_time = pd.Timestamp(pos["decision_time"])
        assert exit_dt >= fill_bar_time >= decision_time, (
            f"invariant violated: exit={exit_dt} fill_bar={fill_bar_time} decision={decision_time}"
        )

    row = {
        "entry_date": pos["entry_date"], "entry_time": pos["entry_time"], "entry_price": ep,
        "exit_date": exit_dt.strftime("%Y-%m-%d"), "exit_time": exit_dt.strftime("%H:%M"), "exit_price": exit_price,
        "ticker": pos["ticker"], "direction": direction, "shares": sh, "invested_amount": invested,
        "tp": pos["tp"], "sl": pos["sl"], "tp_pct": pos["tp_pct"], "sl_pct": pos["sl_pct"],
        "result": reason, "pnl": pnl, "return_pct": return_pct, "hold_minutes": hold_minutes,
        "mfe_yen": mfe_yen, "mae_yen": mae_yen,
        "mfe_pct": (mfe_yen / invested * 100.0) if invested else 0.0,
        "mae_pct": (mae_yen / invested * 100.0) if invested else 0.0,
        "atr_pct": pos.get("atr_pct"), "vwap_deviation_pct": pos.get("vwap_deviation_pct"),
        "score": pos.get("score"), "up_probability": pos.get("up_probability"),
        "down_probability": pos.get("down_probability"), "market_regime": pos.get("market_regime"),
        "top10_rank": pos.get("top10_rank"),
        "policy_file": pos.get("policy_file"), "policy_source": pos.get("policy_source"),
        "policy_hash": pos.get("policy_hash"),
        "model_id": pos.get("model_id"), "model_version": pos.get("model_version"),
        "price_bar_time": pos.get("price_bar_time"), "data_delay_minutes": pos.get("data_delay_minutes"),
        "fill_method": pos.get("fill_method"), "decision_time": pos.get("decision_time"),
        "fill_bar_time": pos.get("fill_bar_time"),
        # new columns appended at the end -- see safe_state.safe_append_history
        # (pd.concat unions columns; existing rows get empty values for these)
        "top10_source": pos.get("top10_source"), "skipped": pos.get("skipped"),
        "entry_window_start": pos.get("entry_window_start"),
        "market_regime_raw": pos.get("market_regime_raw"),
        "direction_gate": pos.get("direction_gate"),
        "fee_rate": pos.get("fee_rate", FEE_RATE),
        # trailing columns, same safe column-extension mechanism as
        # fee_rate/entry_window_start -- rows written before this field
        # existed (incl. a legacy position with no exit_rule field, kept on
        # its old yen TP/SL until close) are never rewritten and read back
        # empty, defined to mean LEGACY_EXIT_RULE_LABEL ('yen_tp5000_sl8000').
        "exit_rule": pos.get("exit_rule"), "atr": pos.get("atr"),
        # ★追加(2026-12-15): 株数決定ルールと損切り時の想定損失(同じ列追加の仕組み)。
        "sizing_rule": pos.get("sizing_rule"), "risk_jpy": pos.get("risk_jpy"),
        # ★追加(2026-12-18 記録専用): 判断時trendと監視タグ(同じ列追加の仕組み)。
        "entry_trend": pos.get("entry_trend"), "watch_tag": pos.get("watch_tag", ""),
    }
    append_history(row)
    state.setdefault("last_exit_by_ticker", {})[pos["ticker"]] = pd.Timestamp(now).isoformat()
    state["positions"] = []
    emoji = "\U0001f7e2" if pnl >= 0 else "\U0001f534"
    return (
        f"{emoji} 決済｜{pos['ticker']}｜{reason}\n"
        f"決済価格 {exit_price:,.1f}円｜確定損益 {pnl:+,.0f}円｜ホールド {hold_minutes:.0f}分"
    )


def _evaluate_exit(state, now):
    """Dispatches to the v2 (fill_method set) or legacy v1 (no
    fill_method -- a position opened before this fix) exit path. See the
    module docstring for why the two differ."""
    pos = state["positions"][0]
    if pos.get("fill_method"):
        return _evaluate_exit_v2(state, now)
    return _evaluate_exit_legacy(state, now)


def _evaluate_exit_legacy(state, now):
    """v1 (stale_bar_close_v1): starts gap-fill checks from the bar AFTER
    price_bar_time (not from wall-clock now), per bar in order; forces an
    exit at the first bar whose timestamp is >= 15:20 JST if no TP/SL
    triggered first. If the 15:20 wall-clock deadline has already passed
    and no bar ever reached it (data delay), forces an exit immediately
    using the best available price rather than leaving the position open
    past the entry window. Kept only for a position already open in state
    without a fill_method field at the time of this fix.
    """
    pos = state["positions"][0]
    direction = pos["direction"]
    bars = live_p10.download_5m(pos["ticker"])
    exit_price = reason = exit_ts = None
    if bars is not None and not bars.empty:
        price_bar_time = pd.Timestamp(pos["price_bar_time"])
        subsequent = bars[bars.index > price_bar_time]
        for ts, b in subsequent.iterrows():
            _update_mfe_mae(pos, direction, float(b["High"]), float(b["Low"]))
            row = {"Open": b["Open"], "High": b["High"], "Low": b["Low"], "Close": b["Close"],
                   "_tp": pos["tp"], "_sl": pos["sl"]}
            x, r = _gap_fill_exit(direction, row)
            if x is not None:
                exit_price, reason, exit_ts = x, r, ts
                break
            if ts.time() >= FORCED_EXIT_TIME:
                exit_price, reason, exit_ts = float(b["Close"]), "FORCED_EXIT", ts
                break
        if exit_price is None and not subsequent.empty:
            pos["current_price"] = float(subsequent["Close"].iloc[-1])

    if exit_price is None and now.time() >= FORCED_EXIT_TIME:
        exit_price = float(pos.get("current_price", pos["entry_price"]))
        reason, exit_ts = "FORCED_EXIT", now.replace(tzinfo=None)

    if exit_price is None:
        return []
    return [_close_position(state, now, exit_price, reason, exit_ts)]


def _evaluate_exit_v2(state, now):
    """v2 (decision_next_bar_open_v2): checks start WITH the fill bar
    itself (index >= price_bar_time, which is set to fill_bar_time for a
    v2 position) using _fill_bar_exit() (no gap-at-open rule on that one
    bar, since entry is at its open); from the next bar on, the regular
    gap-aware _gap_fill_exit() applies. Forced-exit handling mirrors the
    legacy path."""
    pos = state["positions"][0]
    direction = pos["direction"]
    bars = live_p10.download_5m(pos["ticker"])
    exit_price = reason = exit_ts = None
    if bars is not None and not bars.empty:
        fill_bar_time = pd.Timestamp(pos["price_bar_time"])
        relevant = bars[bars.index >= fill_bar_time]
        for ts, b in relevant.iterrows():
            _update_mfe_mae(pos, direction, float(b["High"]), float(b["Low"]))
            row = {"Open": b["Open"], "High": b["High"], "Low": b["Low"], "Close": b["Close"],
                   "_tp": pos["tp"], "_sl": pos["sl"]}
            x, r = (_fill_bar_exit if ts == fill_bar_time else _gap_fill_exit)(direction, row)
            if x is not None:
                exit_price, reason, exit_ts = x, r, ts
                break
            if ts.time() >= FORCED_EXIT_TIME:
                exit_price, reason, exit_ts = float(b["Close"]), "FORCED_EXIT", ts
                break
        if exit_price is None and not relevant.empty:
            pos["current_price"] = float(relevant["Close"].iloc[-1])

    if exit_price is None and now.time() >= FORCED_EXIT_TIME:
        exit_price = float(pos.get("current_price", pos["entry_price"]))
        reason, exit_ts = "FORCED_EXIT", now.replace(tzinfo=None)

    if exit_price is None:
        return []
    return [_close_position(state, now, exit_price, reason, exit_ts)]


def _force_close_late(state, now):
    """Day-boundary safety net: a position whose entry_date isn't today
    (should not happen given the 15:20 forced exit, but a skipped/failed
    tick could leave one open overnight) is closed immediately using the
    best available price -- never carried forward another day."""
    pos = state["positions"][0]
    bars = live_p10.download_5m(pos["ticker"])
    price = float(pos.get("current_price", pos["entry_price"]))
    if bars is not None and not bars.empty:
        price = float(bars["Close"].iloc[-1])
    msg = _close_position(state, now, price, "FORCED_LATE", now.replace(tzinfo=None))
    discord_send(_red_text(f"⚠️ 前日からの持ち越しポジションを強制決済しました\n{msg}"))


def _update_daily_summary(today):
    if not os.path.exists(HISTORY_FILE):
        return
    try:
        hist = pd.read_csv(HISTORY_FILE)
    except Exception as exc:
        print(f"⚠️ daytrade daily集計: history読込失敗: {exc}")
        return
    todays = hist[hist.get("exit_date") == today] if "exit_date" in hist.columns else hist.iloc[0:0]
    trades = len(todays)
    wins = int((pd.to_numeric(todays.get("pnl"), errors="coerce") > 0).sum()) if trades else 0
    net_pnl_total = float(pd.to_numeric(todays.get("pnl"), errors="coerce").sum()) if trades else 0.0
    if trades and "fill_method" in todays.columns:
        is_v2 = todays["fill_method"].astype(str) == FILL_METHOD_V2
        v2_trades = int(is_v2.sum())
        v1_legacy_trades = trades - v2_trades
    else:
        v2_trades, v1_legacy_trades = 0, trades
    row = {
        "date": today, "trades": trades, "wins": wins, "losses": trades - wins,
        "net_pnl": net_pnl_total, "win_rate_pct": (wins / trades * 100.0) if trades else None,
        "v2_trades": v2_trades, "v1_legacy_trades": v1_legacy_trades,
    }
    df = pd.DataFrame([row])
    if os.path.exists(DAILY_FILE):
        try:
            existing = pd.read_csv(DAILY_FILE)
            existing = existing[existing["date"] != today]
            df = pd.concat([existing, df], ignore_index=True).sort_values("date")
        except Exception as exc:
            print(f"⚠️ daytrade daily集計: 既存ファイル読込失敗(今日分のみで上書き): {exc}")
    df.to_csv(DAILY_FILE, index=False, encoding="utf-8-sig")


def _split_for_discord(text, limit=1900):
    """Splits text into <=limit-char chunks on line boundaries (never mid-
    line) so every Discord message this module sends stays under the
    1950-char cap (discord_send() also prefixes a short label, hence the
    headroom below 1950 here)."""
    if len(text) <= limit:
        return [text]
    chunks = []
    current = ""
    for line in text.split("\n"):
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > limit and current:
            chunks.append(current)
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def _build_daily_summary_messages(today):
    """Builds the once-per-day Discord summary (owner's number-before-unit
    display format: '4件 2勝2敗 勝率50.0%' etc, never 'label-then-number').
    Reads HISTORY_FILE/CANCELLED_LOG_FILE directly rather than DAILY_FILE
    (DAILY_FILE only carries the aggregate row, not the v1/v2 split or the
    per-trade lines this message needs)."""
    label = "\U0001f4c5 デイトレ別枠 本日サマリー"

    hist = None
    if os.path.exists(HISTORY_FILE):
        try:
            hist = pd.read_csv(HISTORY_FILE)
        except Exception as exc:
            print(f"⚠️ daytrade daily summary: history読込失敗: {exc}")

    todays = hist[hist["exit_date"] == today] if hist is not None and "exit_date" in hist.columns else pd.DataFrame()

    cancelled_today = 0
    if os.path.exists(CANCELLED_LOG_FILE):
        try:
            canc = pd.read_csv(CANCELLED_LOG_FILE)
            if "decision_date" in canc.columns:
                cancelled_today = int((canc["decision_date"] == today).sum())
        except Exception as exc:
            print(f"⚠️ daytrade daily summary: cancelled読込失敗: {exc}")

    lines = [label]
    trades = len(todays)
    if trades == 0:
        lines.append("本日取引なし")
    else:
        pnl = pd.to_numeric(todays["pnl"], errors="coerce").fillna(0.0)
        wins = int((pnl > 0).sum())
        losses = trades - wins
        win_rate = wins / trades * 100.0
        net_total = float(pnl.sum())
        results = todays["result"].astype(str) if "result" in todays.columns else pd.Series([""] * trades)
        tp_n = int((results == "TP").sum())
        sl_n = int((results == "SL").sum())
        forced_n = int(results.isin(["FORCED_EXIT", "FORCED_LATE"]).sum())
        fill_method = (
            todays["fill_method"].astype(str) if "fill_method" in todays.columns else pd.Series([""] * trades)
        )
        is_v2 = fill_method == FILL_METHOD_V2
        v2_n = int(is_v2.sum())
        v1_n = trades - v2_n

        lines.append(f"{trades}件 {wins}勝{losses}敗 勝率{win_rate:.1f}%")
        lines.append(f"利確{tp_n}回 損切{sl_n}回 強制決済{forced_n}回")
        lines.append(f"合計 {net_total:+,.0f}円")
        for _, row in todays.iterrows():
            direction = "買い" if str(row.get("direction", "")).upper() == "BUY" else "空売り"
            method = row.get("fill_method")
            method = method if isinstance(method, str) and method.strip() else LEGACY_FILL_METHOD_LABEL
            rpnl = float(row.get("pnl", 0) or 0)
            lines.append(
                f"・{row.get('ticker', '')} {direction} {row.get('entry_time', '')}→{row.get('exit_time', '')} "
                f"{row.get('result', '')} {rpnl:+,.0f}円 [{method}]"
            )
        lines.append(f"v2(新方式){v2_n}件 v1(旧方式・参考値){v1_n}件")

    lines.append(f"本日キャンセル {cancelled_today}件")

    if hist is not None and "fill_method" in hist.columns and not hist.empty:
        v2_hist = hist[hist["fill_method"].astype(str) == FILL_METHOD_V2]
        v2_trades_cum = len(v2_hist)
        if v2_trades_cum:
            v2_pnl = pd.to_numeric(v2_hist["pnl"], errors="coerce").fillna(0.0)
            v2_wins_cum = int((v2_pnl > 0).sum())
            v2_win_rate_cum = v2_wins_cum / v2_trades_cum * 100.0
            v2_net_cum = float(v2_pnl.sum())
            breakeven_pct = -SL_NET_JPY / (TP_NET_JPY - SL_NET_JPY) * 100.0
            lines.append(
                f"累計v2 {v2_trades_cum}件 {v2_wins_cum}勝{v2_trades_cum - v2_wins_cum}敗 "
                f"勝率{v2_win_rate_cum:.1f}%(損益分岐{breakeven_pct:.1f}%) 合計{v2_net_cum:+,.0f}円"
            )

    if hist is not None and "exit_rule" in hist.columns and not hist.empty:
        atr_hist = hist[hist["exit_rule"].astype(str) == EXIT_RULE_ATR]
        atr_trades_cum = len(atr_hist)
        if atr_trades_cum:
            atr_pnl = pd.to_numeric(atr_hist["pnl"], errors="coerce").fillna(0.0)
            atr_wins_cum = int((atr_pnl > 0).sum())
            atr_net_cum = float(atr_pnl.sum())
            lines.append(
                f"ATR方式(TP{ATR_TP_MULT:.1f}×/SL{ATR_SL_MULT:.1f}×) 累計 {atr_trades_cum}件 "
                f"{atr_wins_cum}勝{atr_trades_cum - atr_wins_cum}敗 合計 {atr_net_cum:+,.0f}円"
            )

    if hist is not None and "fee_rate" in hist.columns and not hist.empty:
        fee_rate_num = pd.to_numeric(hist["fee_rate"], errors="coerce")
        zero_fee_hist = hist[fee_rate_num == 0.0]
        zero_fee_trades_cum = len(zero_fee_hist)
        if zero_fee_trades_cum:
            zero_fee_pnl = pd.to_numeric(zero_fee_hist["pnl"], errors="coerce").fillna(0.0)
            zero_fee_wins_cum = int((zero_fee_pnl > 0).sum())
            zero_fee_net_cum = float(zero_fee_pnl.sum())
            lines.append(
                f"手数料0円(10/15〜) 累計 {zero_fee_trades_cum}件 "
                f"{zero_fee_wins_cum}勝{zero_fee_trades_cum - zero_fee_wins_cum}敗 "
                f"合計 {zero_fee_net_cum:+,.0f}円"
            )

    return _split_for_discord("\n".join(lines))


def _maybe_send_daily_summary(state, now, today):
    """Sends the once-per-trading-day Discord summary on the first tick
    with now>=15:20 JST and no open position and no pending entry
    (including right after a same-tick forced exit, since that already
    clears state['positions'] earlier in the same run() call). The
    daily_summary_sent_date flag is set right after the one send attempt
    regardless of webhook emptiness/failure (discord_send() never raises),
    so a send failure can never crash the tick nor cause a resend."""
    if now.time() < FORCED_EXIT_TIME:
        return
    if state["positions"] or state.get("pending"):
        return
    if state.get("daily_summary_sent_date") == today:
        return
    for m in _build_daily_summary_messages(today):
        discord_send(m)
    state["daily_summary_sent_date"] = today
    save_state(state)


def run(now=None):
    now = now or datetime.now(TZ)
    today = now.strftime("%Y-%m-%d")
    _DAILY_BARS_CACHE.clear()
    state = load_state()
    reset_daily(state, today)

    if state["positions"] and state["positions"][0].get("entry_date") != today:
        leftover_date = state["positions"][0]["entry_date"]
        _force_close_late(state, now)
        save_state(state)
        _update_daily_summary(leftover_date)

    if state.get("pending") and state["pending"].get("decision_date") != today:
        _cancel_pending(state, "CANCELLED_NO_FILL_NEW_DAY", now)
        save_state(state)

    if not (now.weekday() < 5 and is_tse_trading_day(now.date())):
        print("\U0001f4a4 daytrade: 休場日のためスキップ")
        return
    if not (SESSION_START <= now.time() <= SESSION_HARD_STOP):
        print("\U0001f4a4 daytrade: 市場時間外のためスキップ")
        return

    messages = []
    exited_this_tick = False

    if state.get("pending"):
        fill_msgs = _check_pending_fill(state, now, today)
        messages += fill_msgs
        save_state(state)

    if state["positions"]:
        exit_msgs = _evaluate_exit(state, now)
        if exit_msgs:
            exited_this_tick = True
        messages += exit_msgs
        save_state(state)
        if exit_msgs:
            _update_daily_summary(today)

    if (
        not exited_this_tick and not state["positions"] and not state.get("pending")
        and ENTRY_WINDOW_START <= now.time() < ENTRY_WINDOW_END
        and int(state.get("trades_today", 0)) < MAX_TRADES_PER_DAY
    ):
        opened_msg = _try_entry(state, now, today)
        if opened_msg:
            messages.append(opened_msg)
        save_state(state)

    for m in messages:
        discord_send(_red_text(m))

    _maybe_send_daily_summary(state, now, today)


def main():
    try:
        run()
    except Exception as exc:
        discord_send(f"\U0001f6a8 daytrade失敗: {exc}")
        raise


if __name__ == "__main__":
    main()
