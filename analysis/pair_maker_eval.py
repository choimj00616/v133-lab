"""pair_maker_eval — 오프라인·읽기전용 페어 북 "메이커 체결" 증거 평가기.

배경 (2026-11-16 21:00 Opus 합의안 ①)
    페어 북의 gross는 최근 36시간 +7.9 bps 인데 원장 비용은 테이커 왕복 24 bps라 net -16.
    2초 테이프로 "양 레그 터치 패시브 체결"을 가정하면 gross +18.9, 양쪽 체결률 84%라는
    관측이 나왔다. 메이커 체결이 성립하면 부호가 뒤집힌다는 **가설**을, 큐 선행을 0으로 두는
    낙관 대신 **trade-through 보수 경계**로 판정한다.

이 스크립트는 `src/` · DB · 서비스를 건드리지 않는다 (원장은 SQLite mode=ro).
원장·게이트의 공식 비용은 계속 테이커 기준이며, 메이커 결과는 이 산출물에만 남는다.

사전 고정 규칙 (RULES — sha256 을 게시판에 사전 등록)
  * 진입가: 신호 시각(ts_open) 첫 테이프 호가의 터치. 체결 시점의 mid 가 아니다.
  * 낙관(상한): last 가 내 가격에 닿으면 체결 (queue ahead 0)
  * 보수(하한): last 가 내 가격을 **관통**할 때만 체결 (queue ahead 전부) — 판정은 보수만.
  * 레그리스크: 30초 안에 양쪽이 체결되지 않으면 늦은 쪽을 테이커로 헤지.
  * 미체결(양쪽 120초 내 미체결): 거래 없음(0) — ITT 분모에는 포함.
  * 청산 2안: X1 테이커 / X2 패시브(30초) 후 테이커 폴백 → 판정은 α/2 (각 97.5% CI).
  * 비용: 메이커 2 bps/레그/사이드, 테이커 5.5 bps/레그/사이드, 진입 슬립 1 bps/테이커 레그
    (원장과 동일: 테이커/테이커 = 22 + 2 = 24 bps).
  * 클러스터 = (pair, 30분 버킷). 부트스트랩 2,000회, seed 7.

  python analysis/pair_maker_eval.py --hours 36
  python analysis/pair_maker_eval.py --hours 48 --no-cache
"""
import argparse
import glob
import hashlib
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

BASE = os.environ.get("V133_BASE", "/opt/v133_evo")
DB = "file:%s/db/arena.sqlite?mode=ro" % BASE
TICKS = os.path.join(BASE, "data", "ticks")
CACHE = os.path.join(BASE, "data", "cache")
REPORTS = os.path.join(BASE, "reports")
KST = timezone(timedelta(hours=9))

# ---- 사전 고정 규칙 (바꾸면 sha256 이 바뀐다: 그것이 곧 재등록 사유) -------------
RULES = {
    "entry_price": "touch of the first tape quote at/after ts_open (not the fill-time mid)",
    "optimistic": "last touches my price (queue ahead = 0)",
    "conservative": "last trades THROUGH my price (queue ahead = all) -> the only boundary used for the verdict",
    "entry_window_s": 120.0,
    "leg_hedge_s": 30.0,
    "exit_variants": ["X1_taker", "X2_passive30_taker_fallback"],
    "exit_passive_s": 30.0,
    "maker_fee_bps_side": 2.0,
    "taker_fee_bps_side": 5.5,
    "slip_bps_per_taker_entry_leg": 1.0,
    "itt": "every executed model entry is a signal; unfilled signals count as 0 in the denominator",
    "exit_path": ("H14: taker entry keeps the ledger exit time; a maker/late entry is exited on ITS OWN path: "
                  "tp/sl = first tape time after the last fill at which the position's exit-side return "
                  "reaches the ledger's exit gross level, otherwise (time/trail/other reasons) "
                  "fill time + the ledger's hold; never the ledger's close timestamp"),
    "cluster": "(pair, 30 min bucket)",
    "bootstrap": 2000,
    "seed": 7,
    "alpha": "two exit variants -> each judged at alpha/2 (97.5% CI)",
    "frozen": "2026-11-16 21:00 KST, evaluated 2026-11-17..2026-12-14",
}
TAKER = float(os.environ.get("PAIR_TAKER_BPS_SIDE", "5.5"))
MAKER = float(os.environ.get("PAIR_MAKER_BPS_SIDE", "2.0"))
SLIP = float(os.environ.get("PAIR_SLIP_BPS", "1.0"))
FEE_TT = 4 * TAKER           # 22
FEE_MT = 2 * TAKER + 2 * MAKER   # 15
FEE_MM = 4 * MAKER           # 8


# --------------------------------------------------------------- tape
def _days(t0_ms, t1_ms):
    d0 = datetime.fromtimestamp(t0_ms / 1000, KST).date()
    d1 = datetime.fromtimestamp(t1_ms / 1000, KST).date()
    out, d = [], d0
    while d <= d1:
        p = os.path.join(TICKS, d.isoformat())
        if os.path.isdir(p):
            out.append(p)
        d += timedelta(days=1)
    return out


def load_tape(legs, t0_ms, t1_ms, use_cache=True):
    """(symbol, ts, last, bid1, ask1, mid) 테이프를 leg 종목만 모아 캐시한다."""
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, "pairtape_%d_%d.parquet" % (t0_ms, t1_ms))
    if use_cache and os.path.exists(cp):
        df = pd.read_parquet(cp)
        if set(legs).issubset(set(df.symbol.unique())):
            return df
    legs = set(legs)
    parts = []
    for d in _days(t0_ms, t1_ms):
        for fn in sorted(glob.glob(os.path.join(d, "*.parquet"))):
            try:
                x = pd.read_parquet(fn, columns=["symbol", "ts", "last", "bid1", "ask1", "mid"])
            except Exception:  # noqa: BLE001 — a half-written last file must not kill the run
                continue
            x = x[x.symbol.isin(legs)]
            if len(x):
                parts.append(x)
    if not parts:
        raise SystemExit("no tape rows for the pair legs")
    df = pd.concat(parts, ignore_index=True)
    df = df[(df.ts >= t0_ms - 600_000) & (df.ts <= t1_ms + 3_600_000)]
    df = df.dropna(subset=["bid1", "ask1"])
    df = df[df.bid1 > 0]
    df = df.sort_values(["symbol", "ts"], kind="stable")
    df.to_parquet(cp, index=False)
    return df


class Tapes:
    def __init__(self, df):
        self.by = {}
        for s, g in df.groupby("symbol", sort=False):
            g = g.sort_values("ts", kind="stable")
            self.by[s] = (g.ts.values.astype(np.int64), g.last.values.astype(np.float64),
                          g.bid1.values.astype(np.float64), g.ask1.values.astype(np.float64),
                          g.mid.values.astype(np.float64))

    def has(self, s):
        return s in self.by


# --------------------------------------------------------------- ledger
def load_trades(t0_ms, t1_ms):
    con = sqlite3.connect(DB, uri=True, timeout=60)
    df = pd.read_sql_query(
        "SELECT t.strategy, t.symbol, t.side, t.ts_open, t.ts_close, t.entry_px, t.exit_px, "
        "       t.gross_bps, t.net_bps, t.fee_bps, t.slip_bps, t.hold_sec, t.exit_reason "
        "FROM trades t LEFT JOIN strategies s ON s.name = t.strategy "
        "WHERE s.family = 'pair_arb' AND t.ts_close >= ? AND t.ts_close < ? "
        "ORDER BY t.ts_close", con, params=(t0_ms, t1_ms))
    con.close()
    df = df[df.symbol.str.contains(r"\|", regex=True)].reset_index(drop=True)
    return df


# --------------------------------------------------------------- simulation
def _entry_maker(a, ts0, sgn_buy, conservative, window_ms, delay_ms=0):
    """패시브 진입: 신호 시각 첫 호가의 터치 가격. 그 **다음** 틱부터 체결 여부를 본다."""
    t = a[0]
    i0 = int(np.searchsorted(t, ts0 + delay_ms, side="left"))
    if i0 >= len(t) - 1:
        return None
    px = a[2][i0] if sgn_buy else a[3][i0]      # 매수는 bid, 매도는 ask
    if not np.isfinite(px) or px <= 0:
        return None
    j = int(np.searchsorted(t, ts0 + delay_ms + window_ms, side="right"))
    seg = a[1][i0 + 1:j]                        # 주문 이전 프린트를 체결로 세지 않는다
    if not len(seg):
        return None
    if sgn_buy:      # 내 bid 이하 체결 = 매수 체결
        hit = (seg < px) if conservative else (seg <= px)
    else:            # 내 ask 이상 체결 = 매도 체결
        hit = (seg > px) if conservative else (seg >= px)
    if not hit.any():
        return None
    k = int(np.argmax(hit))
    return {"px": px, "t": int(t[i0 + 1 + k]), "maker": True,
            "half_bps": abs(px - a[4][i0]) / a[4][i0] * 1e4}


def _taker_px(a, ts, sgn_buy, fallback_from=None):
    """시장가: 스프레드를 **건너** 체결 (매수=ask, 매도=bid) + 진입 슬립."""
    t = a[0]
    i = int(np.searchsorted(t, ts, side="left"))
    if i >= len(t):
        i = len(t) - 1
    if fallback_from is not None and i < fallback_from:
        i = fallback_from
    px = a[3][i] if sgn_buy else a[2][i]
    if not np.isfinite(px) or px <= 0:
        return None, int(t[min(i, len(t) - 1)])
    return px, int(t[i])


def _exit_leg(a, ts_exit, sgn_buy, variant, conservative):
    """X1 테이커 청산 / X2 터치 패시브 30초 후 테이커 폴백. -> (px, ts, kind)"""
    if variant == "X1_taker":
        px, tt = _taker_px(a, ts_exit, sgn_buy)
        return (px, tt, "taker") if px else None
    t = a[0]
    i0 = int(np.searchsorted(t, ts_exit, side="left"))
    if i0 >= len(t):
        i0 = len(t) - 1
    px_q = a[2][i0] if sgn_buy else a[3][i0]        # 닫는 주문: 매수=bid, 매도=ask
    j = int(np.searchsorted(t, ts_exit + RULES["exit_passive_s"] * 1000.0, side="right"))
    seg = a[1][i0 + 1:j]
    if np.isfinite(px_q) and px_q > 0 and len(seg):
        if sgn_buy:      # bid 에 걸어 두고 산다: 체결 프린트가 내 가격 **이하**
            hit = (seg < px_q) if conservative else (seg <= px_q)
        else:            # ask 에 걸어 두고 판다: 체결 프린트가 내 가격 **이상**
            hit = (seg > px_q) if conservative else (seg >= px_q)
        if hit.any():
            k = int(np.argmax(hit))
            return px_q, int(t[i0 + 1 + k]), "maker"
    px, tt = _taker_px(a, ts_exit + RULES["exit_passive_s"] * 1000.0, sgn_buy, fallback_from=i0)
    return (px, tt, "taker") if px else None


def own_path_exit_ts(a_tape, b_tape, side, ea, eb, ts_fill, reason, ledger_gross, hold_ms):
    """H14: 마커 진입 포지션이 **자기 경로**에서 청산되는 시각.

    원장의 청산 시각은 신호 시각 테이커 진입 포지션의 경로에서 나온 것이다.  더 늦게(그리고 다른 가격에)
    체결된 마커 포지션에는 그 시각이 의미가 없다.  tp/sl 은 마지막 체결 이후 포지션의 청산측 수익이
    원장 청산 수준(ledger_gross)에 처음 닿는 테이프 시각, 그 외(time/trail/기타)와 미도달은 체결 시각 + 원장
    보유 시간.  -> ts_exit (ms)"""
    deadline = int(ts_fill + hold_ms)
    if reason not in ("tp", "sl") or not np.isfinite(ledger_gross):
        return deadline
    ta, tb = a_tape[0], b_tape[0]
    i0 = int(np.searchsorted(ta, ts_fill, side="right"))
    i1 = int(np.searchsorted(ta, deadline, side="right"))
    if i1 <= i0:
        return deadline
    t = ta[i0:i1]
    jb = np.searchsorted(tb, t, side="right") - 1
    okb = jb >= 0
    if not okb.any():
        return deadline
    t, jb = t[okb], jb[okb]
    ia = np.arange(i0, i1)[okb]
    xa = a_tape[2][ia] if side > 0 else a_tape[3][ia]        # A 를 닫는 쪽: 롱이면 bid, 숏이면 ask
    xb = b_tape[3][jb] if side > 0 else b_tape[2][jb]        # B 를 닫는 쪽: 숏이면 ask, 롱이면 bid
    with np.errstate(invalid="ignore", divide="ignore"):
        path = side * (xa / ea["px"] - 1.0) * 1e4 - side * (xb / eb["px"] - 1.0) * 1e4
    hit = (path >= ledger_gross) if reason == "tp" else (path <= ledger_gross)
    hit &= np.isfinite(path)
    if hit.any():
        return int(t[int(np.argmax(hit))])
    return deadline


def simulate_one(r, tapes, entry_mode, variant):
    """entry_mode: taker | maker_opt | maker_cons."""
    a_sym, b_sym = r.symbol.split("|")
    if not (tapes.has(a_sym) and tapes.has(b_sym)):
        return None
    side = int(r.side)                      # +1: A 롱 / B 숏
    ts0, ts1 = int(r.ts_open), int(r.ts_close)
    win = RULES["entry_window_s"] * 1000.0
    hz = RULES["leg_hedge_s"] * 1000.0
    cons = entry_mode == "maker_cons"
    out = {"pair": r.symbol, "ts_open": ts0, "ts_close": ts1, "exit_reason": r.exit_reason,
           "side": side, "ledger_gross": float(r.gross_bps), "ledger_net": float(r.net_bps),
           "filled_both": False, "leg_risk": False, "half_bps": np.nan}
    if entry_mode == "taker":
        ea = eb = None
        pa, ta = _taker_px(tapes.by[a_sym], ts0, side > 0)
        pb, tb = _taker_px(tapes.by[b_sym], ts0, side < 0)
        ea = {"px": pa, "t": ta, "maker": False} if pa else None
        eb = {"px": pb, "t": tb, "maker": False} if pb else None
        if ea is None or eb is None:
            out.update(gross=0.0, net=0.0, state="no_quote")
            return out
    else:
        ea = _entry_maker(tapes.by[a_sym], ts0, side > 0, cons, win)
        eb = _entry_maker(tapes.by[b_sym], ts0, side < 0, cons, win)
        if ea is None and eb is None:
            out.update(gross=0.0, net=0.0, state="unfilled")
            return out
        if ea is not None and eb is not None and abs(ea["t"] - eb["t"]) > hz:
            # 두 레그 체결이 30초보다 벌어지면 먼저 체결된 쪽이 먼저 노출된다: 늦은 쪽은 테이커 헤지
            if ea["t"] > eb["t"]:
                pa, ta = _taker_px(tapes.by[a_sym], eb["t"] + hz, side > 0)
                ea = {"px": pa, "t": ta, "maker": False} if pa else None
            else:
                pb, tb = _taker_px(tapes.by[b_sym], ea["t"] + hz, side < 0)
                eb = {"px": pb, "t": tb, "maker": False} if pb else None
            out["leg_risk"] = True
        elif ea is None or eb is None:
            # 한쪽만 체결: 30초 안에 다른 쪽을 테이커로 헤지
            out["leg_risk"] = True
            if ea is not None:
                pb, tb = _taker_px(tapes.by[b_sym], ea["t"] + hz, side < 0)
                eb = {"px": pb, "t": tb, "maker": False} if pb else None
            else:
                pa, ta = _taker_px(tapes.by[a_sym], eb["t"] + hz, side > 0)
                ea = {"px": pa, "t": ta, "maker": False} if pa else None
            if ea is None or eb is None:
                out.update(gross=0.0, net=0.0, state="unfilled")
                return out
        else:
            out["filled_both"] = True
            out["half_bps"] = ea.get("half_bps", np.nan) + eb.get("half_bps", np.nan)
    t_fill = max(ea["t"], eb["t"])
    out["fill_lag_s"] = (t_fill - ts0) / 1000.0
    if entry_mode == "taker":
        ts_exit = ts1                           # 테이커 진입은 원장 경로 그대로
    else:
        # H14: 마커 진입은 원장의 (테이커 경로) 청산 시각을 쓰지 않고 자기 경로에서 청산한다.
        hold_ms = float(getattr(r, "hold_sec", np.nan)) * 1000.0
        if not np.isfinite(hold_ms) or hold_ms <= 0:
            hold_ms = float(ts1 - ts0)
        ts_exit = own_path_exit_ts(tapes.by[a_sym], tapes.by[b_sym], side, ea, eb, t_fill,
                                   str(r.exit_reason), float(r.gross_bps), hold_ms)
        out["fill_after_ledger_exit"] = bool(t_fill >= ts1)
        out["ts_exit_model"] = int(ts_exit)
    xa = _exit_leg(tapes.by[a_sym], ts_exit, side < 0, variant, cons)
    xb = _exit_leg(tapes.by[b_sym], ts_exit, side > 0, variant, cons)
    if xa is None or xb is None:
        out.update(gross=0.0, net=0.0, state="no_exit_quote")
        return out
    ret_a = side * (xa[0] / ea["px"] - 1.0) * 1e4
    ret_b = -side * (xb[0] / eb["px"] - 1.0) * 1e4
    gross = ret_a + ret_b
    fee = (MAKER if ea["maker"] else TAKER) + (MAKER if eb["maker"] else TAKER) \
        + (MAKER if xa[2] == "maker" else TAKER) + (MAKER if xb[2] == "maker" else TAKER)
    slip = SLIP * ((0 if ea["maker"] else 1) + (0 if eb["maker"] else 1))
    out.update(gross=gross, net=gross - fee - slip, ret_a=ret_a, ret_b=ret_b, fee=fee, slip=slip,
               state="filled", xa_kind=xa[2], xb_kind=xb[2])
    return out


# --------------------------------------------------------------- stats
def boot(vals, keys, n=RULES["bootstrap"], seed=RULES["seed"], ci=0.95):
    """클러스터 부트스트랩(비율 추정량): 점추정과 CI 중심이 같아진다."""
    d = pd.DataFrame({"v": np.asarray(vals, float), "c": np.asarray(keys)})
    if len(d) == 0:
        return {"n": 0, "mean": None, "ci": None, "n_clusters": 0}
    g = d.groupby("c").v.agg(["sum", "size"])
    if len(g) < 2:
        return {"n": int(len(d)), "mean": float(d.v.mean()), "ci": None, "n_clusters": int(len(g))}
    sums, ns = g["sum"].values, g["size"].values.astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n, len(sums)))
    m = sums[idx].sum(1) / ns[idx].sum(1)
    lo, hi = np.percentile(m, 100 * (1 - ci) / 2), np.percentile(m, 100 * (1 + ci) / 2)
    return {"n": int(len(d)), "mean": float(d.v.mean()), "ci": [float(lo), float(hi)],
            "n_clusters": int(len(g)),
            "judged_nonzero": bool(lo > 0 or hi < 0)}


def _cl(df):
    return (df.pair + "|" + (df.ts_open // 1_800_000).astype(str)).values


def summarize(df, ci=0.975):
    out = {}
    for lab in sorted(df.boundary.unique()):
        d = df[df.boundary == lab]
        c = boot(d.net.values, _cl(d), ci=ci)
        g = boot(d.gross.values, _cl(d), ci=ci)
        c["gross"] = g["mean"]
        c["gross_ci"] = g["ci"]
        out[lab] = c
    return out


# --------------------------------------------------------------- main
def sha256():
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:32]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=36.0)
    ap.add_argument("--end", default=None, help="ISO end time (KST default = now)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t1 = int(datetime.fromisoformat(a.end).timestamp() * 1000) if a.end else int(time.time() * 1000)
    t0 = t1 - int(a.hours * 3_600_000)
    print("window %s .. %s (%s h)" % (datetime.fromtimestamp(t0 / 1000, KST).strftime("%Y-%m-%d %H:%M"),
                                      datetime.fromtimestamp(t1 / 1000, KST).strftime("%Y-%m-%d %H:%M"),
                                      a.hours))
    tr = load_trades(t0, t1)
    legs = sorted({x for s in tr.symbol for x in s.split("|")})
    print("pair trades: %d | legs %d" % (len(tr), len(legs)))
    tape = load_tape(legs, t0, t1, use_cache=not a.no_cache)
    tapes = Tapes(tape)
    miss = [s for s in legs if not tapes.has(s)]
    print("tape rows %d | missing legs: %s" % (len(tape), miss or "none"))

    rows = []
    modes = [("taker", "TT"), ("maker_cons", "cons"), ("maker_opt", "opt")]
    for _, r in tr.iterrows():
        for mode, tag in modes:
            for var in RULES["exit_variants"]:
                x = simulate_one(r, tapes, mode, var)
                if x is None:
                    continue
                x["boundary"] = tag + "|" + var
                rows.append(x)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no simulated rows")
    df.to_parquet(os.path.join(CACHE, "pair_maker_rows_%d.parquet" % t1), index=False)
    print("coverage: %d/%d trades with tape on both legs"
          % (len(df[df.boundary == df.boundary.iloc[0]]), len(tr)))

    rep = {
        "ts": int(time.time()), "window": {"start_ms": t0, "end_ms": t1, "hours": a.hours},
        "script_sha256": sha256(), "rules": RULES,
        "n_trades": int(len(tr)), "legs": legs, "missing_tape_legs": miss,
        "tape_rows": int(len(tape)),
        "cells": summarize(df),
        "cells_ex_xmr_zec": summarize(df[df.pair != "XMRUSDT|ZECUSDT"]),
        "cells_filled_only": summarize(df[df.filled_both]),
        "fill_stats": {}, "per_pair": {}, "by_exit_reason": {}, "selection_bias": {},
        "ledger": {}, "delay_sensitivity": {},
    }
    for tag in ("cons", "opt"):
        c = df[(df.boundary == tag + "|X1_taker")]
        if len(c):
            rep["fill_stats"][tag] = {
                "n_signals": int(len(c)),
                "fill_rate_both": float(c.filled_both.mean()),
                "leg_risk_rate": float(c.leg_risk.mean()),
                "unfilled_rate": float((c.state.isin(["unfilled", "late_fill"])).mean()),
                "median_fill_lag_s": float(c.loc[c.filled_both, "fill_lag_s"].median())
                if c.filled_both.any() else None,
                "median_half_spread_sum_bps": float(c.loc[c.filled_both, "half_bps"].median())
                if c.filled_both.any() else None,
            }
    c = df[(df.boundary == "cons|X1_taker")]
    if len(c):
        g = c.groupby("pair").agg(n=("net", "size"), gross=("gross", "mean"), net=("net", "mean"),
                                  both=("filled_both", "mean")).sort_values("n", ascending=False)
        g["share_pct"] = (100 * g.n / g.n.sum()).round(1)
        rep["per_pair"] = {k: {kk: (float(vv) if kk != "n" else int(vv)) for kk, vv in v.items()}
                           for k, v in g.round(3).to_dict("index").items()}
        rep["by_exit_reason"] = {k: {"n": int(v["n"]), "gross": float(v["gross"]), "net": float(v["net"])}
                                 for k, v in c.groupby("exit_reason").agg(
                                     n=("net", "size"), gross=("gross", "mean"), net=("net", "mean")
                                 ).round(2).to_dict("index").items()}
        unf = c[~c.filled_both]
        fil = c[c.filled_both]
        rep["selection_bias"] = {
            "unfilled_n": int(len(unf)), "filled_n": int(len(fil)),
            "filled_ledger_gross": float(fil.ledger_gross.mean()) if len(fil) else None,
            "unfilled_ledger_gross": float(unf.ledger_gross.mean()) if len(unf) else None,
            "adverse_selection": bool(len(fil) and len(unf)
                                      and unf.ledger_gross.mean() > fil.ledger_gross.mean()),
        }
        rep["ledger"] = {"n": int(len(c)), "ledger_gross": float(c.ledger_gross.mean()),
                         "ledger_net": float(c.ledger_net.mean())}
    rep["delay_sensitivity"] = {str(d): _delay_net(tr, tapes, d) for d in (0, 2, 4, 10, 30)}

    out = a.out or os.path.join(
        REPORTS, "pair_maker_%s.json" % datetime.fromtimestamp(t1 / 1000, KST).strftime("%Y%m%d_%H%M"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False, default=float)
    md = out.replace(".json", ".md")
    write_md(rep, md)
    print("->", out, md)
    return rep


def _delay_net(tr, tapes, delay_s):
    """진입을 delay_s 초 늦춘 뒤 보수 터치 진입(양 레그)했을 때의 net (X1 테이커 청산, 메이커 진입)."""
    out = []
    for _, r in tr.iterrows():
        a_sym, b_sym = r.symbol.split("|")
        if not (tapes.has(a_sym) and tapes.has(b_sym)):
            continue
        side = int(r.side)
        ea = _entry_maker(tapes.by[a_sym], int(r.ts_open), side > 0, True,
                          RULES["entry_window_s"] * 1000, delay_ms=delay_s * 1000)
        eb = _entry_maker(tapes.by[b_sym], int(r.ts_open), side < 0, True,
                          RULES["entry_window_s"] * 1000, delay_ms=delay_s * 1000)
        if ea is None or eb is None:
            out.append(0.0)
            continue
        xa = _exit_leg(tapes.by[a_sym], int(r.ts_close), side < 0, "X1_taker", True)
        xb = _exit_leg(tapes.by[b_sym], int(r.ts_close), side > 0, "X1_taker", True)
        if xa is None or xb is None:
            out.append(0.0)
            continue
        g = side * (xa[0] / ea["px"] - 1) * 1e4 - side * (xb[0] / eb["px"] - 1) * 1e4
        out.append(g - FEE_MT)
    if not out:
        return None
    v = np.array(out)
    return {"n": int(len(v)), "mean": float(v.mean())}


def write_md(rep, path):
    L = ["# 페어 북 메이커 체결 평가 (오프라인·읽기전용)", "",
         "구간: %s .. %s (%.0f시간) · 평가기 sha256 `%s`" % (
             datetime.fromtimestamp(rep["window"]["start_ms"] / 1000, KST).strftime("%Y-%m-%d %H:%M"),
             datetime.fromtimestamp(rep["window"]["end_ms"] / 1000, KST).strftime("%Y-%m-%d %H:%M"),
             rep["window"]["hours"], rep["script_sha256"]), "",
         "판정 규칙: 보수(trade-through) 체결, ITT(미체결=0), 청산 2안 α/2 (97.5% CI). "
         "메이커 2 bps/사이드, 테이커 5.5 bps/사이드, 진입 슬립 1 bps/테이커 레그 "
         "(TT = 24 bps = 원장과 동일).", "",
         "## 경계별 결과 (bp, 페어 명목 대비, ITT)", "",
         "| 경계 | 청산 | n | net | net 97.5% CI | gross |", "|---|---|---|---|---|---|"]
    for lab, d in rep["cells"].items():
        ci = d.get("ci")
        cs = "[%+.1f, %+.1f]" % (ci[0], ci[1]) if ci else "-"
        L.append("| %s | %s | %d | %+.1f | %s | %+.1f |" % (
            lab.split("|")[0], lab.split("|")[1], d["n"],
            d["mean"] if d["mean"] is not None else float("nan"), cs,
            d["gross"] if d["gross"] is not None else float("nan")))
    L += ["", "참고 — **체결된 것만**(비 ITT):", ""]
    for lab, d in rep.get("cells_filled_only", {}).items():
        ci = d.get("ci")
        cs = "[%+.1f, %+.1f]" % (ci[0], ci[1]) if ci else "-"
        L.append("- %s %s: n=%d net %+.1f %s" % (lab.split("|")[0], lab.split("|")[1], d["n"],
                                                 d["mean"] if d["mean"] is not None else float("nan"), cs))
    L += ["", "## XMR|ZEC 제외", "", "| 경계 | 청산 | n | net | net 97.5% CI |", "|---|---|---|---|---|"]
    for lab, d in rep["cells_ex_xmr_zec"].items():
        ci = d.get("ci")
        cs = "[%+.1f, %+.1f]" % (ci[0], ci[1]) if ci else "-"
        L.append("| %s | %s | %d | %+.1f | %s |" % (lab.split("|")[0], lab.split("|")[1], d["n"],
                                                    d["mean"] if d["mean"] is not None else float("nan"), cs))
    L += ["", "## 체결 통계", ""]
    for k, d in rep["fill_stats"].items():
        L.append("- %s: 신호 %d · 양쪽 체결 %.1f%% · 레그리스크 %.1f%% · 미체결 %.1f%% · 중앙 체결지연 %.0fs · "
                 "중앙 반스프레드 합 %.2f bps" % (
                     k, d["n_signals"], 100 * d["fill_rate_both"], 100 * d["leg_risk_rate"],
                     100 * d["unfilled_rate"], d["median_fill_lag_s"] or float("nan"),
                     d["median_half_spread_sum_bps"] or float("nan")))
    L += ["", "## 페어별 (보수 · X1 테이커 청산)", "", "| 페어 | n | 점유% | 양쪽체결% | gross | net |",
          "|---|---|---|---|---|---|"]
    for k, d in rep["per_pair"].items():
        L.append("| %s | %d | %.1f | %.0f%% | %+.1f | %+.1f |" % (
            k, d["n"], d["share_pct"], 100 * d["both"], d["gross"], d["net"]))
    L += ["", "## 진입 지연 민감도 (보수 진입·X1, ITT)", "", "| 지연 | n | net |", "|---|---|---|"]
    for k, d in rep["delay_sensitivity"].items():
        if d:
            L.append("| %ss | %d | %+.1f |" % (k, d["n"], d["mean"]))
    L += ["", "## 선택 편향 (메이커 체결 vs 미체결, 같은 원장 gross 기준)", ""]
    sb = rep.get("selection_bias") or {}
    if sb:
        L.append("체결 %d건 원장 gross %+.1f / 미체결 %d건 원장 gross %+.1f → 역선택 %s" % (
            sb["filled_n"], sb["filled_ledger_gross"], sb["unfilled_n"],
            sb["unfilled_ledger_gross"], "있음" if sb["adverse_selection"] else "없음"))
    L += ["", "## 원장 대조", ""]
    if rep["ledger"]:
        L.append("원장 %d건: gross %+.1f / net %+.1f (테이커 24 bps 회계). 이 표의 메이커 값은 원장·게이트에 "
                 "반영하지 않는다." % (rep["ledger"]["n"], rep["ledger"]["ledger_gross"],
                                     rep["ledger"]["ledger_net"]))
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
