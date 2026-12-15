import hashlib, hmac, json, math, os
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import yfinance as yf
from daily_directional_top1 import TICKERS, NAMES, download, make_nikkei, load_model, features, atr, directional_score
import paper_risk_policy
import daily_decision
import discord_progress
import safe_state
from common import is_tse_trading_day, tse_trading_days_between, count_tse_trading_days

TZ=ZoneInfo('Asia/Tokyo'); POLICY_FILE='strategy_policy.json'; POLICY_FILE_UP='strategy_policy_up.json'; POLICY_FILE_DOWN='strategy_policy_down.json'; STATE_FILE='profit_top10_paper_state.json'; HISTORY_FILE='profit_top10_paper_history.csv'; MONTHLY_FILE='profit_top10_monthly_performance.csv'

def select_policy_file():
    """その日使うpolicyファイルを、daily_decision.json(1日1回だけ固定)から返す。

    ★変更(2026-10, C案): 以前はtickごとにdetect_futures_trend()で当日の未確定足を
    含めて再判定していたため、場中の急落でtrendが反転し、存在しないdown用の代わりに
    strategy_policy.jsonへフォールバックして未検証条件で売買していた。
    今は前日までの確定終値で08:30に1回だけ作った判断を全トラックで共有する。

    戻り値: (policy_file, result)
      policy_file: 実売買に使うpolicy。DOWN日にdown用policyが無い場合は、
        2026-10-08以前と同じくPOLICY_FILEで実売買する(result["policy_fallback"]=True)。
        実売買しない日(entry_allowed=False)は、
        シャドー記録と既存の読み取り専用利用者(ALLトラックの凍結policy対応付け)の
        互換のため、従来どおりPOLICY_FILEを返す。売買可否は必ずresultで判定すること。
      result: daily_decisionの中身+互換キー(reason/source)。
    """
    d = daily_decision.ensure_decision()
    result = dict(d)
    result["reason"] = d.get("trend_reason")
    result["source"] = d.get("trend_source")
    policy_file = d.get("policy_file") if d.get("entry_allowed") else POLICY_FILE
    print(f'📈 本日の判断(固定): trend={d.get("trend")}｜{d.get("trend_reason")}｜確定データ {d.get("trend_data_as_of")}まで｜'
          f'policy={d.get("policy_file")}｜fallback={d.get("policy_fallback")}｜entry_allowed={d.get("entry_allowed")}｜block={d.get("entry_block_reason")}')
    return policy_file, result
INITIAL_CAPITAL=float(os.getenv('AI_INITIAL_CAPITAL','1000000')); TOP_N=10; MAX_TRADES_PER_TICKER_PER_DAY=10; MAX_TOTAL_TRADES_PER_DAY=30; FEE_RATE=float(os.getenv('INTRADAY_FEE_RATE','0.00055')); FORCED_EXIT=dtime(15,25); SHORT_ENABLED=os.getenv('ENABLE_SHORT_PAPER','1').lower() in ('1','true','yes','on'); LOT_SIZE=100

# ★追加(2026-12-15 オーナー承認「明日から組んで」): TOP1の1回の損失上限。損切り(候補のsl)に
# 達したときの損失が総資産×TOP1_RISK_CAP_PCT以内になるよう株数を抑える(100株単位で切り捨て)。
# slが無い/不正な候補(旧データ)には上限をかけない。売買の選定・利確/損切り幅は変えない。
TOP1_RISK_CAP_PCT=float(os.getenv('TOP1_RISK_CAP_PCT','0.03'))

def _cap_shares_by_risk(shares,price,sl,capital):
    try:stop=abs(float(price)-float(sl))
    except (TypeError,ValueError):return shares
    if not(math.isfinite(stop) and stop>0):return shares
    cap=(int(float(capital)*TOP1_RISK_CAP_PCT//stop)//LOT_SIZE)*LOT_SIZE
    return min(int(shares),cap)

def discord_send(message,required=False):
    webhook=os.getenv('DISCORD_WEBHOOK','').strip()
    if not webhook:
        print('❌ DISCORD_WEBHOOK 未設定'); return False
    try:
        import requests; r=requests.post(webhook,json={'content':message[:1950]},timeout=30); r.raise_for_status(); return True
    except Exception as e:
        print(f'❌ Discord通知失敗: {e}')
        if required: raise
        return False

def _canonical(p):
    keys=('status','updated_at','up_threshold','min_score_for_buy','nikkei_filter','atr_tp_multiplier','atr_sl_multiplier','hold_days','validation_signals','validation_avg_month_return','validation_avg_return','validation_pf','validation_dd','oos_signals','oos_avg_month_return','oos_monthly_plus5_ratio','oos_compound_return','oos_avg_return','oos_pf','oos_dd','oos_validation_pf_ratio','mc_sizing','mc_10y_probability','mc_15y_probability','mc_20y_probability','mc_bankruptcy_probability','mc_p90_max_dd','strategy_name','source')
    return json.dumps({k:p.get(k) for k in keys},ensure_ascii=False,sort_keys=True,separators=(',',':'))

def load_policy(policy_file=None):
    path = policy_file or POLICY_FILE
    with open(path,encoding='utf-8') as f:p=json.load(f)
    req=['status','up_threshold','min_score_for_buy','nikkei_filter','atr_tp_multiplier','atr_sl_multiplier','hold_days']; miss=[k for k in req if k not in p]
    if miss: raise RuntimeError('policy不足: '+','.join(miss))
    status=str(p['status']).upper()
    if status=='APPROVED':
        secret=os.getenv('AI_POLICY_SIGNING_SECRET','').strip()
        if not secret or p.get('source')!='adversarial_strategy_validator' or int(p.get('approval_signature_version',0))!=1: raise RuntimeError('承認済みpolicy検証失敗')
        exp=hmac.new(secret.encode(),_canonical(p).encode(),hashlib.sha256).hexdigest()
        if not hmac.compare_digest(str(p.get('approval_signature','')),exp): raise RuntimeError('policy署名不一致')
    elif not(status=='PENDING' and os.getenv('PAPER_TRADE_MODE','1')=='1'): raise RuntimeError(f'policy={status} 新規取引停止')
    p['up_threshold']=float(p['up_threshold']); p['min_score_for_buy']=float(p['min_score_for_buy']); p['nikkei_filter']=str(p['nikkei_filter']).lower() in ('true','1','yes','on'); p['atr_tp_multiplier']=float(p['atr_tp_multiplier']); p['atr_sl_multiplier']=float(p['atr_sl_multiplier']); p['hold_days']=int(p['hold_days']); return p

def default_state(): return {'capital':INITIAL_CAPITAL,'peak':INITIAL_CAPITAL,'max_dd':0.0,'positions':[],'trade_count_date':None,'trades_today':0,'trades_by_ticker_today':{},'daily_start_capital':INITIAL_CAPITAL,'pending_entry':None,'cancelled_entries':[]}
def load_state():
    s=default_state()
    loaded=safe_state.load_json_state(STATE_FILE,notify=lambda m:discord_send(m),label=STATE_FILE,validate=lambda d:isinstance(d,dict))
    if loaded is not None: s.update(loaded)
    s.setdefault('positions',[]); s.setdefault('trades_by_ticker_today',{})
    # ★追加(2026-11, TOP1建値バグ修正): 旧stateファイル(この変更より前に保存)には
    # これらのキーが無いため、無い場合だけデフォルトを補う(既存の値は上書きしない)。
    s.setdefault('pending_entry',None); s.setdefault('cancelled_entries',[])
    return s
def save_state(s):
    safe_state.atomic_write_json(STATE_FILE,s)
def reset_daily(s,today):
    if s.get('trade_count_date')!=today:s.update({'trade_count_date':today,'trades_today':0,'trades_by_ticker_today':{},'daily_start_capital':float(s.get('capital',INITIAL_CAPITAL))})

def append_history(row):
    safe_state.safe_append_history(HISTORY_FILE,row,notify=lambda m:discord_send(m),label=HISTORY_FILE)

def download_5m(t):
    try:
        d=yf.download(t,period='5d',interval='5m',auto_adjust=False,progress=False,threads=False)
        if d is None or d.empty:return None
        if isinstance(d.columns,pd.MultiIndex):d.columns=d.columns.get_level_values(0)
        idx=pd.to_datetime(d.index); idx=idx.tz_convert(TZ).tz_localize(None) if getattr(idx,'tz',None) is not None else idx.tz_localize('UTC').tz_convert(TZ).tz_localize(None); d.index=idx; return d.sort_index()
    except Exception:return None

def trade_reasons(last,up,down,nikkei):
    p=float(last.get('Close',np.nan)); ma25=float(last.get('MA25',last.get('ma25',np.nan))); ma75=float(last.get('MA75',last.get('ma75',np.nan))); rsi=float(last.get('RSI',last.get('rsi',np.nan))); macd=float(last.get('MACD',last.get('macd',np.nan))); vr=float(last.get('vol_ratio',np.nan))
    trend='上昇トレンド' if np.isfinite(p) and np.isfinite(ma25) and np.isfinite(ma75) and p>ma25>ma75 else ('下落トレンド' if np.isfinite(p) and np.isfinite(ma25) and np.isfinite(ma75) and p<ma25<ma75 else 'トレンド中立')
    vals=[]
    if np.isfinite(vr): vals.append(f'出来高{vr:.1f}倍')
    vals += [trend, f'25日線{"上" if np.isfinite(ma25) and p>ma25 else "下"}', f'75日線{"上" if np.isfinite(ma75) and p>ma75 else "下"}', f'MACD{("買い" if macd>0 else "弱い") if np.isfinite(macd) else "判定不可"}', f'RSI{rsi:.1f}' if np.isfinite(rsi) else 'RSI判定不可', f'AI上昇{up:.1f}%/下落{down:.1f}%']
    if nikkei is not None:
        try: vals.append(f'日経{("上昇" if float(nikkei.get("ret5",0))>0 else "下落")}')
        except Exception: pass
    return '｜'.join(vals)

def _tp_sl(price,direction,a,policy):
    if direction=='BUY':
        return price+a*policy['atr_tp_multiplier'],max(.01,price-a*policy['atr_sl_multiplier'])
    return price-a*policy['atr_tp_multiplier'],price+a*policy['atr_sl_multiplier']

def _reward_risk(price,tp,sl,direction):
    if direction=='BUY':
        return ((tp-price)/price*100 if price>0 else 0.0),((price-sl)/price*100 if price>0 else 0.0)
    return ((price-tp)/price*100 if price>0 else 0.0),((sl-price)/price*100 if price>0 else 0.0)

def scan(policy,limit=TOP_N):
    # ★修正(2026-09): paper_fast_entrypoint.pyのcached_scan()は「225銘柄全部を
    # AI分析する」ためにpolicyのUP/SCORE/日経フィルターを一時的に0/OFFにしてこの
    # scan()を呼ぶが、この関数自身が最後にTOP_N=10へ内部で絞ってしまうため、
    # 「緩い条件のexpected_value上位10銘柄」だけが下流のscan_candidates_fixed()に
    # 渡り、そこで承認済みpolicyにより再フィルターされていた。つまり本来
    # 「225銘柄→承認policyで選別→TOP10→TOP1」であるべきところが
    # 「225銘柄→緩い条件でTOP10に切る→その10銘柄だけ承認policyで選別→TOP1」に
    # なっており、本来TOP10に入るはずの承認条件適合銘柄が、最初の緩い基準の
    # 10位以内に入っていないだけで消えていた。呼び出し側がlimit=Noneを渡せば
    # 打ち切らず全件返せるようにし、通常呼び出し(limit省略)は従来通りTOP_N件のまま
    # 互換性を保つ。
    nik,model=make_nikkei(),load_model(); cand=[]; fallback=[]; scanned=0
    if model is None or nik is None: raise RuntimeError('日経またはAIモデル取得失敗')
    cols=list(getattr(model,'feature_names_in_',[])); nikkei_filter_on=bool(policy.get('nikkei_filter'))
    for t in TICKERS:
        d=download(t)
        if d is None or len(d)<150: continue
        scanned+=1; x=features(d,nik).dropna(subset=cols)
        if x.empty: continue
        try:
            last=x.iloc[-1]; pr=model.predict_proba(x[cols].iloc[-1:])[0]; cl=list(model.classes_)
            if not all(c in cl for c in (0,1,2)): continue
            down,up,flat=float(pr[cl.index(0)])*100,float(pr[cl.index(2)])*100,float(pr[cl.index(1)])*100
            ls,ss=directional_score(last,up/100,down/100); a=float(atr(d).iloc[-1])
            if not np.isfinite(a) or a<=0:continue
            # 5分足による価格精緻化は、フィルタ通過済みの候補にだけ後段でまとめて行う
            # (プレフィルター廃止で全225銘柄スキャンになったため、個別ネットワーク
            # 呼び出しが増えすぎないようにする)。
            price=float(d['Close'].iloc[-1])
            nlast=nik.reindex(x.index).ffill().iloc[-1]; nikkei_up=bool(nlast.get('nikkei_uptrend',True))
            reason=trade_reasons(last,up,down,nlast)
            base={'ticker':t,'company':NAMES.get(t,t),'price':price,'up_probability':up,'down_probability':down,'flat_probability':flat,'data_date':str(x.index[-1].date())}
            pending=[]
            for direction,score in [('BUY',float(ls)),('SHORT',float(ss))]:
                tp,sl=_tp_sl(price,direction,a,policy)
                item=dict(base); item.update(direction=direction,score=score,tp=tp,sl=sl,buy_reason=reason)
                reward_pct,risk_pct=_reward_risk(price,tp,sl,direction)
                win_prob,loss_prob=(up/100,down/100) if direction=='BUY' else (down/100,up/100)
                item['expected_value_pct']=win_prob*reward_pct-loss_prob*max(risk_pct,0.0)
                fallback.append(item)
                ok=(up>=policy['up_threshold'] and up>down and flat<50 and score>=policy['min_score_for_buy']) if direction=='BUY' else (SHORT_ENABLED and down>=policy['up_threshold'] and down>up and flat<50 and score>=policy['min_score_for_buy'])
                if ok and nikkei_filter_on and direction=='BUY' and not nikkei_up: ok=False
                if ok and nikkei_filter_on and direction=='SHORT' and nikkei_up: ok=False
                if ok: pending.append((item,win_prob,loss_prob))
            if pending:
                intr=download_5m(t); refined=price
                if intr is not None and not intr.empty: refined=float(intr['Close'].iloc[-1])
                for item,win_prob,loss_prob in pending:
                    if refined>0 and refined!=price:
                        direction=item['direction']
                        tp,sl=_tp_sl(refined,direction,a,policy)
                        reward_pct,risk_pct=_reward_risk(refined,tp,sl,direction)
                        item.update(price=refined,tp=tp,sl=sl,expected_value_pct=win_prob*reward_pct-loss_prob*max(risk_pct,0.0))
                    cand.append(item)
        except Exception as e: print(t,e)
    cand.sort(key=lambda z:(z['expected_value_pct'],z['score']),reverse=True); fallback.sort(key=lambda z:(z['expected_value_pct'],z['score']),reverse=True)
    pool=cand or fallback
    return (pool if limit is None else pool[:limit]),scanned

def fill_pending_entry(state,policy,now,entry_ok,buy_braked):
    """デフォルトは何もしない(no-op)。run_profit_loop.pyがこのモジュールを
    importすると、実装(TOP1 pending entryの次バーOpen約定確認)で上書きする
    (app.scan/app.mark_and_close/app.open_positionsと同じパターン)。
    profit_top10_paper.py単体をimportしただけでも動くようにするためのデフォルト。"""
    return []

def open_positions(s,policy,cands,today):
    active={p['ticker'] for p in s['positions']}; out=[]
    capital=float(s['capital'])
    remaining=capital-sum(float(p.get('invested_amount',0)) for p in s['positions'])
    for c in cands:
        if c['ticker'] in active:continue
        allowed,reason=paper_risk_policy.position_allowed(s,c['ticker'])
        if not allowed:
            if reason.startswith('日次損失上限') or reason.startswith('最大DD'):
                print(f'⛔ リスクポリシーにより新規エントリー全停止: {reason}'); break
            continue
        cnt=int(s.get('trades_by_ticker_today',{}).get(c['ticker'],0))
        if cnt>=MAX_TRADES_PER_TICKER_PER_DAY or int(s.get('trades_today',0))>=MAX_TOTAL_TRADES_PER_DAY: continue
        price=float(c['price'])
        if not math.isfinite(price) or price<=0:
            print(f"⚠️ 不正な価格のため候補をスキップ: {c.get('ticker')} price={price!r}")
            continue
        # ★変更(2026-09): 資産をTOP_Nで分割せず、毎回その時点の総資産を丸ごと
        # 予算として使う(ユーザー承認済みのハイリスク運用)。これにより実質的に
        # 1銘柄集中投資となる(最初に処理される最有力候補が残り現金のほぼ全額を
        # 使うため、同一スキャン内で複数銘柄に新規エントリーすることは通常ない)。
        # 1単元(100株)すら買えない銘柄は、残り資金があれば1単元だけ買う。
        # ★追加(2026-09): ピークからのドローダウンが深まるにつれて予算を段階的に
        # 縮小する(paper_risk_policy.position_size_multiplier、1.0/0.5/0.25)。
        # Fold3のような「どの戦略でも勝てない期間」でも、-30%(MAX_DRAWDOWN)の
        # 完全停止に至る前に資金を大きく減らさず市場回復を待てるようにするため。
        dd_mult=paper_risk_policy.position_size_multiplier(s)
        slot_budget=capital*dd_mult
        if dd_mult<1.0:
            print(f'🛡️ ドローダウンによりポジションサイズを{dd_mult*100:.0f}%に縮小')
        shares=(int(slot_budget//price)//LOT_SIZE)*LOT_SIZE
        if shares<LOT_SIZE:
            shares=LOT_SIZE if remaining>=price*LOT_SIZE else 0
        if shares<=0:continue
        shares=_cap_shares_by_risk(shares,price,c.get('sl'),capital)
        if shares<LOT_SIZE:
            print(f"⏭ 1回の損失上限({TOP1_RISK_CAP_PCT*100:.0f}%)を100株でも超えるため見送り: {c['ticker']}");continue
        invested=shares*price
        if invested>remaining:continue
        remaining-=invested
        # ★追加(2026-11-26 バグ修正・オーナー承認): 建てた時点のpolicyの保有上限を
        # ポジションに記録する(決済判定はこの値を使う。_position_hold_limit参照)。
        s['positions'].append({**c,'entry_date':today,'entry_time':datetime.now(TZ).strftime('%H:%M'),'entry_price':price,'shares':shares,'invested_amount':invested,'allocation':(invested/capital) if capital else 0,'policy_updated_at':policy.get('updated_at'),'hold_days':max(1,int(policy.get('hold_days') or 1)),'current_price':price,'unrealized_pnl':0.0})
        s['trades_today']=int(s.get('trades_today',0))+1; s.setdefault('trades_by_ticker_today',{})[c['ticker']]=cnt+1; active.add(c['ticker']); out.append(s['positions'][-1])
    return out

def _gap_open_exit(direction,o,tp,sl):
    # ★追加(2026-11-10 バグ修正・オーナー承認): 始値の時点で既にSL/TPを越えていた
    # (ギャップで飛び越えた)場合、ラインの価格では約定し得ないので始値で決済する。
    # 例: 10/9 6472.T BUYはSL371.1に対し始値369.3で寄ったのにSL371.1で記録され、
    # 損失が4,439円小さく記録されていた。越えていなければ(None,None)。
    if o is None or not math.isfinite(o) or o<=0:return None,None
    if direction=='BUY':
        if o<=sl:return o,'SL'
        if o>=tp:return o,'TP'
    else:
        if o>=sl:return o,'SL'
        if o<=tp:return o,'TP'
    return None,None

def _official_open(ticker,day):
    # 当日の公式始値(日足Open)。yfinanceの5分足の最初の足は寄付きの約定を含まない
    # ことがある(11/10 8750.T: 日足Open1,789.0 / 5分足最初のOpen1,799.5)ため、
    # 寄りのギャップ判定は日足Openを優先する。取得できなければNone。
    try:
        d=download(ticker,period='5d')
        if d is None or d.empty:return None
        row=d[[pd.Timestamp(t).date()==pd.Timestamp(day).date() for t in d.index]]
        if row.empty:return None
        o=float(row['Open'].iloc[0])
        return o if math.isfinite(o) and o>0 else None
    except Exception:
        return None

def _position_hold_limit(p,default):
    # ★追加(2026-11-26 バグ修正・オーナー承認): 保有上限はエントリー時のpolicyの
    # hold_days(ポジションに記録)で判定する。以前は決済時点(当日)のpolicyを
    # 使っていたため、11/19に下落日policy(hold_days=1)で建てた7532.Tが、11/24は
    # 急騰補助で上昇日policy(hold_days=3)に切り替わったことで決済されず、TOP1枠を
    # 塞いだまま11/25に持ち越された(記録は11/20終値のHOLD_LIMIT)。
    # all_candidates_paper.evaluate_exitsは既にポジションのhold_daysを使っている。
    # hold_daysを持たない旧ポジションは従来どおり当日policyの値を使う。
    try:
        v=int(p.get('hold_days'))
        if v>=1:return v
    except (TypeError,ValueError):
        pass
    return default

def mark_and_close(s,now,policy):
    # policy['hold_days']が示す営業日数だけ保有を許す(以前は毎日15:25に全ポジション
    # 強制決済していたが、検証済み戦略は複数営業日保有を前提としているため一致させる)。
    # まずエントリー翌営業日〜前営業日を日足で遡り、当日のイントラデイ監視を挟めずに
    # TP/SLを踏んでいないか確認(セッション未実行日などの取りこぼし対策)。
    remaining=[]; msgs=[]; policy_hold_limit=max(1,int(policy.get('hold_days') or 1))
    for p in s['positions']:
        hold_limit=_position_hold_limit(p,policy_hold_limit)
        ep=float(p['entry_price']); sh=int(p.get('shares',0)); direction=p.get('direction','BUY'); entry_date=pd.Timestamp(p['entry_date'])
        exit_price=reason=exit_dt=None; rollback_hold_limit=False
        prior_days=tse_trading_days_between(entry_date+pd.Timedelta(days=1),pd.Timestamp(now.date())-pd.Timedelta(days=1))
        if len(prior_days)>0:
            daily=download(p['ticker'],period='3mo')
            if daily is not None and not daily.empty:
                for ts,b in daily[daily.index.normalize().isin(prior_days)].iterrows():
                    hi,lo=float(b['High']),float(b['Low'])
                    exit_price,reason=_gap_open_exit(direction,float(b['Open']) if 'Open' in b.index else None,float(p['tp']),float(p['sl']))
                    if reason:pass
                    elif direction=='BUY':
                        if lo<=p['sl'] and hi>=p['tp']:exit_price,reason=float(p['sl']),'SL'
                        elif hi>=p['tp']:exit_price,reason=float(p['tp']),'TP'
                        elif lo<=p['sl']:exit_price,reason=float(p['sl']),'SL'
                    else:
                        if hi>=p['sl'] and lo<=p['tp']:exit_price,reason=float(p['sl']),'SL'
                        elif lo<=p['tp']:exit_price,reason=float(p['tp']),'TP'
                        elif hi>=p['sl']:exit_price,reason=float(p['sl']),'SL'
                    if reason:exit_dt=ts;break
                    # yfinanceのTSE 5分足には15:25のバーが存在しないため、下の当日
                    # 5分足ループのHOLD_LIMIT判定は実質発火しない。ここでTP/SL未成立の
                    # 日の時点で保有営業日数が上限に達していれば、その日の日足Closeで
                    # 翌営業日にHOLD_LIMIT決済する(all_candidates_paper.evaluate_exits
                    # のrollback分岐と同じ意図・同じexit_dt=その日15:30)。
                    held_at_ts=count_tse_trading_days(entry_date+pd.Timedelta(days=1),ts)
                    if held_at_ts>=hold_limit:
                        exit_price,reason=float(b['Close']),'HOLD_LIMIT'
                        exit_dt=pd.Timestamp.combine(pd.Timestamp(ts).date(),dtime(15,30))
                        rollback_hold_limit=True
                        break
        held=count_tse_trading_days(entry_date+pd.Timedelta(days=1),pd.Timestamp(now.date()))
        # ★追加(2026-11, TOP1建値バグ修正): fill_bar_time(実際に約定した5分足バーの
        # 開始時刻)を持つポジションは、entry_dateが当日分であるそのバーより前の
        # 当日バーでTP/SLを判定してはいけない(約定前の値動きで決済してしまうため)。
        # 約定バー自体はSL優先の既存ロジックでそのまま判定する。fill_bar_timeを
        # 持たない(従来どおりの)ポジションはこの判定を一切行わず、既存どおり動く。
        fill_bar_time=pd.Timestamp(p['fill_bar_time']) if p.get('fill_bar_time') else None
        if exit_price is None:
            d=download_5m(p['ticker'])
            if d is not None and not d.empty:
                bars=d[d.index.date==now.date()]; last=float(bars['Close'].iloc[-1]) if not bars.empty else float(p.get('current_price',ep)); p['current_price']=last
                first_bar=True
                for ts,b in bars.iterrows():
                    if ts.time()<dtime(9,0):continue
                    if fill_bar_time is not None and entry_date.date()==now.date() and ts<fill_bar_time:continue
                    hi,lo=float(b['High']),float(b['Low'])
                    # 寄り(前日から保有)と昼休み明け等の足の始値ギャップ。約定足そのもの
                    # (始値で建てた足)と、当日建てでfill_bar_timeの無い旧形式は対象外。
                    gap_ok=entry_date.date()<now.date() or (fill_bar_time is not None and ts>fill_bar_time)
                    o=float(b['Open']) if 'Open' in b.index else None
                    touched=(lo<=p['sl'] or hi>=p['tp']) if direction=='BUY' else (hi>=p['sl'] or lo<=p['tp'])
                    if gap_ok and first_bar and entry_date.date()<now.date() and touched:
                        oo=_official_open(p['ticker'],now.date())
                        if oo is not None:o=oo
                    first_bar=False
                    exit_price,reason=_gap_open_exit(direction,o,float(p['tp']),float(p['sl'])) if gap_ok else (None,None)
                    if reason:pass
                    elif direction=='BUY':
                        if lo<=p['sl']:exit_price,reason=float(p['sl']),'SL'
                        elif hi>=p['tp']:exit_price,reason=float(p['tp']),'TP'
                    else:
                        if hi>=p['sl']:exit_price,reason=float(p['sl']),'SL'
                        elif lo<=p['tp']:exit_price,reason=float(p['tp']),'TP'
                    if reason:exit_dt=ts;break
                    # 15:25のバーはyfinanceのTSE 5分足データに存在しない(最終バーは
                    # 15:20)ため、このHOLD_LIMIT判定は実質発火しない。実際の決済は
                    # 翌営業日実行時の上の日足rollback分岐(held_at_ts>=hold_limit)で
                    # 行われる。
                    if held>=hold_limit and ts.time()>=FORCED_EXIT:exit_price,reason=float(b['Close']),'HOLD_LIMIT';exit_dt=ts;break
        cur=float(p.get('current_price',ep)); unreal=((cur-ep)*sh if direction=='BUY' else (ep-cur)*sh)-ep*sh*FEE_RATE-cur*sh*FEE_RATE; p['unrealized_pnl']=unreal
        if exit_price is None:remaining.append(p);continue
        gross=(exit_price-ep)*sh if direction=='BUY' else (ep-exit_price)*sh; pnl=gross-(ep+exit_price)*sh*FEE_RATE; s['capital']=float(s['capital'])+pnl; exit_value=exit_price*sh; total=s['capital']
        exit_date_str=str(pd.Timestamp(exit_dt).date()) if exit_dt is not None else str(now.date())
        if exit_dt is not None and pd.Timestamp(exit_dt).date()<now.date():
            # この決済の損益は前営業日に属する(HOLD_LIMITロールバック等)。当日の
            # 日次損失判定(paper_risk_policy.evaluate)が前日分の損益で誤発火しないよう、
            # 当日の基準資産にも同額を反映してから当日分の損益だけを比較対象にする。
            s['daily_start_capital']=float(s.get('daily_start_capital',INITIAL_CAPITAL))+pnl
            print(f'ℹ️ 前日付け決済の損益{pnl:+,.0f}円は当日の日次損失判定から除外')
        exit_time_str=pd.Timestamp(exit_dt).strftime('%H:%M') if rollback_hold_limit and exit_dt is not None else now.strftime('%H:%M')
        append_history({'entry_date':p['entry_date'],'entry_time':p['entry_time'],'exit_date':exit_date_str,'exit_time':exit_time_str,'ticker':p['ticker'],'company':p['company'],'direction':direction,'entry_price':ep,'exit_price':exit_price,'shares':sh,'invested_amount':p['invested_amount'],'exit_value':exit_value,'tp':p['tp'],'sl':p['sl'],'score':p['score'],'up_probability':p['up_probability'],'down_probability':p['down_probability'],'expected_value_pct':p.get('expected_value_pct',0),'return_pct':pnl/p['invested_amount']*100 if p['invested_amount'] else 0,'pnl':pnl,'result':reason,'total_assets':total,'buy_reason':p.get('buy_reason',''),
            # 末尾に追加(安全な列拡張、過去行は空値): A案の方向ゲート監査用。
            'market_regime_raw':p.get('market_regime_raw'),'direction_gate':p.get('direction_gate'),
            # 末尾に追加(安全な列拡張、過去行は空値): TOP1建値バグ修正(2026-11)の
            # 約定(fill)監査用。fill_methodが無い行(この変更以前の全既存行)は
            # 従来どおり「約定時刻=判断時刻」の旧経路として扱う。
            'fill_method':p.get('fill_method'),'decision_time':p.get('decision_time'),'fill_bar_time':p.get('fill_bar_time'),'decision_price':p.get('decision_price')})
        msgs.append(f"{'🟢' if pnl>=0 else '🔴'} 決済｜{p['company']}（{p['ticker']}）｜{direction}\n決済価格 {exit_price:,.1f}円｜{sh:,}株｜投資額 {p['invested_amount']:,.0f}円\n確定損益 {pnl:+,.0f}円｜💰総資産 {total:,.0f}円｜開始100万円から {total-INITIAL_CAPITAL:+,.0f}円")
    s['positions']=remaining
    new_peak=max(float(s.get('peak',s['capital'])),float(s['capital']))
    dd=(new_peak-float(s['capital']))/new_peak*100 if new_peak else 0.0
    s['max_dd']=max(float(s.get('max_dd',0) or 0),dd); s['peak']=new_peak
    return msgs

def _run():
    now=datetime.now(TZ); today=now.strftime('%Y-%m-%d'); policy_file,trend_result=select_policy_file(); policy=load_policy(policy_file); s=load_state(); reset_daily(s,today)
    if not(now.weekday()<5 and is_tse_trading_day(now.date()) and dtime(9,0)<=now.time()<=dtime(15,30)):
        try: discord_progress.notify_progress(f'🤖 PROFIT LOOP｜待機\n{today} {now:%H:%M} JST\n市場時間外｜実注文なし')
        except Exception as e: print(f'⚠️ discord_progress notify_progress失敗: {e}')
        return
    closed=mark_and_close(s,now,policy)
    # 場中急落ブレーキはpolicyを変えず新規の買いだけ止める(空売りは継続、決済は上で継続済み)。
    try: trend_result={**trend_result,**(daily_decision.update_crash_brake(now) or {})}
    except Exception as e: print(f'⚠️ 急落ブレーキ評価失敗(状態維持): {e}')
    entry_ok,block_reason=daily_decision.entry_status(trend_result)
    buy_braked=daily_decision.buy_blocked_by_crash_brake(trend_result)
    # ★追加(2026-11, TOP1建値バグ修正): 新規スキャン/判断の前に、保留中の
    # TOP1約定(pending_entry)があれば先に確認する(次の5分足バーのOpenで約定、
    # または所定条件でキャンセル)。約定したポジションはopenedに含めて既存の
    # エントリー通知/行に合流させる。
    filled=fill_pending_entry(s,policy,now,entry_ok,buy_braked)
    cands,scanned=scan(policy)
    if cands:
        top1=cands[0]
        try:
            if discord_progress.top1_changed(top1.get('ticker',''),top1.get('direction','BUY')):
                discord_progress.notify_selection_start(); discord_progress.notify_top10(cands); discord_progress.notify_top1(top1.get('ticker',''),top1.get('direction','BUY'),float(top1.get('score',0) or 0))
                # ★追加: 1位候補が1単元(100株)すら買えない資金状況の場合、実際の発注は
                # open_positions側で見送られる(FIX: 資金不足はopen_top1_onlyが別候補に
                # フォールバックするが、この通知自体は1位候補基準のため注記を添える)。
                price=float(top1.get('price',0) or 0)
                remaining=float(s['capital'])-sum(float(p.get('invested_amount',0)) for p in s['positions'])
                if not(math.isfinite(price) and price>0 and LOT_SIZE*price<=remaining):
                    discord_send(f"※1位 {top1.get('ticker','')} は資金不足(100株={price*LOT_SIZE:,.0f}円)のため見送り")
        except Exception as e: print(f'⚠️ discord_progress TOP1通知失敗: {e}')
    else:
        try:
            if discord_progress.no_candidates_first_today():
                discord_progress.notify_no_candidates(len(scanned) if hasattr(scanned,'__len__') else scanned)
        except Exception as e: print(f'⚠️ discord_progress 候補なし通知失敗: {e}')
    if entry_ok:
        # 急落ブレーキ中はopen_positions(=open_top1_only)に渡す前に新規BUY候補を除く。
        # SHORT候補はそのまま渡す(日経レジームフィルターは従来どおりopen側で適用)。
        entry_cands=daily_decision.drop_buys_if_braked(trend_result,cands) if buy_braked else cands
        if buy_braked: print(f'🛑 {daily_decision.CRASH_BRAKE_MESSAGE}｜候補 {len(cands)}→{len(entry_cands)}')
        opened=open_positions(s,policy,entry_cands,today)
    else:
        opened=[]
        print(f'⏸ 本日の判断により新規エントリー停止: {block_reason}')
        # 実売買しない日(承認済みpolicyが無いtrend)は「もし買っていたら」だけ記録する。
        # policy差替え検知による停止はシャドー対象外(判断自体は有効な日のため)。
        if cands and not trend_result.get('entry_allowed') and trend_result.get('shadow_policy_file'):
            try: daily_decision.record_shadow(trend_result,cands[0],now,track='profit_top10')
            except Exception as e: print(f'⚠️ シャドー記録失敗: {e}')
    opened=filled+opened
    save_state(s)
    entry_msgs=[
        f"🆕 エントリー｜{p['company']}（{p['ticker']}）｜{'買い' if p['direction']=='BUY' else '空売り'}\n"
        f"取得価格 {p['entry_price']:,.1f}円｜{p['shares']:,}株｜投資額 {p['invested_amount']:,.0f}円\n"
        f"利確 {p['tp']:,.1f}｜損切 {p['sl']:,.1f}｜期待値 {p.get('expected_value_pct',0):+.2f}%\n"
        f"🧠 買った基準: {p.get('buy_reason','')}"
        for p in opened
    ]
    equity=float(s['capital'])+sum(float(p.get('unrealized_pnl',0)) for p in s['positions']); daily=equity-float(s.get('daily_start_capital',INITIAL_CAPITAL)); cum=(equity/INITIAL_CAPITAL-1)*100
    rows=[]
    for i,p in enumerate(s['positions'],1):rows.append(f"{i}. {'買い' if p['direction']=='BUY' else '空売り'} {p['company']}（{p['ticker']}）\n   {p['shares']:,}株｜投資額 {p['invested_amount']:,.0f}円｜取得 {p['entry_price']:,.1f}円｜現在値 {p['current_price']:,.1f}円｜含み損益 {p['unrealized_pnl']:+,.0f}円\n   利確 {p['tp']:,.1f}｜損切 {p['sl']:,.1f}｜期待値 {p.get('expected_value_pct',0):+.2f}%\n   🧠 買った基準: {p.get('buy_reason','')}")
    msg=('🤖 利益優先ループ｜TOP10 ペーパートレード\n━━━━━━━━━━━━━━━━━━\n'
         f'📅 {today} {now:%H:%M} JST｜⚠️ 実注文なし\n対象225銘柄(日経225)｜取得成功 {scanned}｜候補 {len(cands)}｜新規 {len(opened)}件\n'
         f'条件: 確率≥{policy["up_threshold"]:.0f}%｜AIスコア≥{policy["min_score_for_buy"]:.0f}｜TP×{policy["atr_tp_multiplier"]:.1f}｜SL×{policy["atr_sl_multiplier"]:.1f}｜日経フィルター{"ON" if policy.get("nikkei_filter") else "OFF"}｜最大保有{policy["hold_days"]}営業日\n'
         f'📈 本日の判断: {trend_result.get("trend")}｜{trend_result.get("reason")}｜確定データ {trend_result.get("trend_data_as_of")}まで｜使用policy: {policy_file}\n'
         + (f'⛔ 新規停止中: {block_reason}\n' if not entry_ok else '')
         + (f'🛑 {daily_decision.CRASH_BRAKE_MESSAGE}\n' if entry_ok and buy_braked else '') +
         f'💰総資産 {equity:,.0f}円｜本日 {daily:+,.0f}円｜累計 {cum:+.2f}%\n'
         f'📦 保有 {len(s["positions"])}件\n' + ('\n'.join(rows) if rows else 'なし'))
    for m in closed: discord_send(m)
    for m in entry_msgs: discord_send(m)
    try: discord_progress.notify_progress(msg)
    except Exception as e: print(f'⚠️ discord_progress notify_progress失敗: {e}')

def main():
    try:
        _run()
    except Exception as e:
        try: discord_progress.notify_error('main',str(e))
        except Exception: pass
        raise

if __name__=='__main__': main()
