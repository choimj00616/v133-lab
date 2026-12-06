"""실험 E — 채널·기하 전략 전수 스캔 v2 (Opus 코드리뷰 2026-11-17 00:55 반영).

수정: ① 포지션 상태기계(인덱스 ffill, 포지션 인지 청산) ② 그리드 루프에서 홀드아웃 제거
     ③ 구성별 IS 일별 net/gross/turn 을 npz 로 저장(전역 DSR·N_eff 계산용) ④ XS 연속점수·TS 고정 크기
     ⑤ 오류 3건까지만 관용 ⑥ Supertrend 중복 구성 제거.
그리드: 가족 6 × N(시간) 5 × 모드 2 × 청산 3 × 필터 2 = 360/TF (중복 제거 후 실제 시행 수 기록).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feas
import harness as H

FAMILIES = ("donchian", "keltner", "bollinger_sq", "supertrend", "atr_channel", "linreg")
NHOURS = (24, 72, 168, 336, 720)
MODES = ("ts", "xs")
EXITS = ("mid", "turtle", "hold")
FILTERS = ("none", "calm")
Q = 0.2
COST_TAKER = 6.5


def har_vol(rv, bpd, N):
    r = np.maximum(rv, 1e-10)
    f = 0.45 * H.roll_mean(r, max(2, N)) + 0.30 * H.roll_mean(r, max(2, N * 7)) + 0.25 * H.roll_mean(r, max(2, N * 30))
    return 0.5 * np.log(f * bpd + 1e-12)


def calm_filter(hv, bpd, q=0.5):
    mv = np.nanmedian(np.where(np.isfinite(hv), hv, np.nan), axis=1)
    s = pd.Series(mv)
    thr = s.rolling(bpd * 365, min_periods=max(10, bpd * 30)).quantile(q).shift(1).to_numpy()
    return (mv <= thr) & np.isfinite(mv)


def state_machine(entry_l, entry_s, exit_l, exit_s, hold=None):
    """포지션 인지 상태기계(벡터).  같은 봉에서 진입과 청산이 겹치면 진입(돌파) 우선.

    long  = 마지막 진입이 롱이고, 그 뒤에 롱 청산이 없었다.
    short = 마지막 진입이 숏이고, 그 뒤에 숏 청산이 없었다.
    hold  : 진입 후 hold 봉이 지나면 자동 청산.
    """
    T = entry_l.shape[0]
    idx = np.arange(T, dtype=np.float64)[:, None]

    def last(m):
        return pd.DataFrame(np.where(m, idx, np.nan)).ffill().fillna(-1.0).to_numpy()

    eL, eS, xL, xS = last(entry_l), last(entry_s), last(exit_l), last(exit_s)
    long_ = (eL > eS) & ~(xL > eL)
    short_ = (eS > eL) & ~(xS > eS)
    if hold is not None:
        long_ &= (idx - eL) < hold
        short_ &= (idx - eS) < hold
    return long_.astype(np.float32) - short_.astype(np.float32)


def hold_state(entry_l, entry_s, H_bars):
    return state_machine(entry_l, entry_s, np.zeros_like(entry_l, bool), np.zeros_like(entry_s, bool), hold=H_bars)


def build_state(p, fam, N, logc, chancache):
    close, high, low = p.close.astype(np.float64), p.high.astype(np.float64), p.low.astype(np.float64)
    key = (fam, N)
    if key in chancache:
        return chancache[key]
    if fam == "donchian":
        ch = feas.donchian(high, low, close, N)
    elif fam == "keltner":
        ch = feas.keltner(high, low, close, N, k=2.0)
    elif fam == "bollinger_sq":
        bb = feas.bollinger(close, N, k=2.0)
        sq = feas.squeeze(bb["width"], W=max(20, N), q=0.25)
        ch = {"up": bb["up"], "dn": bb["dn"], "mid": bb["mid"], "width": bb["width"],
              "entry_L": bb["entry_L"] & (sq > 0), "entry_S": bb["entry_S"] & (sq > 0),
              "exit_L": close < bb["mid"], "exit_S": close > bb["mid"]}
    elif fam == "supertrend":
        Nst = max(3, min(N, p.bars(120)))
        st = feas.supertrend(high, low, close, N=Nst, m=3.0)
        ch = {"up": st["ub"], "dn": st["lb"], "mid": (st["ub"] + st["lb"]) / 2,
              "entry_L": st["entry_L"], "entry_S": st["entry_S"],
              "exit_L": close < st["lb"], "exit_S": close > st["ub"]}
    elif fam == "atr_channel":
        ch = feas.atr_channel(close, high, low, N, k=2.0)
    else:
        ch = feas.linreg_channel(logc, high, low, close, N, k=2.0)
        ch["entry_L"] = close > ch["up"]
        ch["entry_S"] = close < ch["dn"]
    # 청산 기본: 중앙선 복귀 (donchian 은 터틀 채널 청산도 함께 준비)
    if "exit_L" not in ch:
        ch["exit_L"] = close < ch["mid"]
        ch["exit_S"] = close > ch["mid"]
    exN = max(2, N // 2)
    ch["turtle_L"] = close < H.roll_min_prev(low, exN, 1)
    ch["turtle_S"] = close > H.roll_max_prev(high, exN, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rng = ch["up"] - ch["dn"]
        ch["pos"] = np.where(rng > 0, (close - ch["mid"]) / rng, np.nan)
    chancache[key] = ch
    return ch


def make_state(ch, exitk, N):
    if exitk == "mid":
        return state_machine(ch["entry_L"], ch["entry_S"], ch["exit_L"], ch["exit_S"])
    if exitk == "turtle":
        return state_machine(ch["entry_L"], ch["entry_S"], ch["turtle_L"], ch["turtle_S"])
    return hold_state(ch["entry_L"], ch["entry_S"], max(2, N // 2))


def book(state, ch, U, reb, mode, q=Q):
    """리밸런스 행 목표 → ffill.  TS는 1/N_univ 고정 크기, XS는 연속 점수 순위."""
    T, N = state.shape
    R = np.arange(0, T, reb)
    n_univ = np.maximum(U[R].sum(1, keepdims=True), 1)
    if mode == "ts":
        m = U[R] & np.isfinite(state[R])
        s = (np.where(m, np.sign(np.nan_to_num(state[R])), 0.0) / n_univ).astype(np.float32)
    else:
        base = ch.get("pos") if ch is not None else None
        sc = np.where(U[R], base[R] if base is not None else state[R], np.nan).astype(np.float32)
        r = H.cs_rank(sc)
        lng = (r >= 0.5 - q) & np.isfinite(r)
        sht = (r <= -0.5 + q) & np.isfinite(r)
        nl = np.maximum(lng.sum(1, keepdims=True), 1)
        ns = np.maximum(sht.sum(1, keepdims=True), 1)
        ok = (lng.sum(1, keepdims=True) >= 3) & (sht.sum(1, keepdims=True) >= 3)
        s = np.where(ok, lng / nl - sht / ns, 0.0).astype(np.float32) * 0.5
    idx = np.searchsorted(R, np.arange(T), "right") - 1
    w = np.zeros((T, N), np.float32)
    ok2 = idx >= 0
    w[ok2] = s[idx[ok2]]
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", required=True)
    ap.add_argument("--out", default="/opt/v133_evo/reports")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--univ", type=int, default=150)
    ap.add_argument("--max-configs", type=int, default=0)
    args = ap.parse_args()
    tf = args.tf
    t0 = time.time()
    p = H.P(tf)
    is0, is1, ho0, ho1 = p.regions(1680.0)
    U = p.univ(args.univ)
    close = p.close.astype(np.float64)
    logc = np.log(np.where(close > 0, close, np.nan))
    xret = np.nan_to_num(p.xret)
    fund = np.nan_to_num(p.fund)
    hv = har_vol(p.rv, p.bpd, p.bars(24))
    gate = calm_filter(hv, p.bpd)
    print(f"[{tf}] T={p.T} N={p.N} IS=[{is0},{is1}) HO=[{ho0},{ho1}) "
          f"{pd.to_datetime(p.ts[is0],unit='ms')}..{pd.to_datetime(p.ts[-1],unit='ms')}", flush=True)
    rows, series = [], {}
    seen, dups = set(), 0
    chancache = {}
    errs = 0
    n_done = 0
    for fam in FAMILIES:
        for Nh in NHOURS:
            N = p.bars(Nh)
            if N > p.T // 5:
                continue
            for mode in MODES:
                for exitk in EXITS:
                    for filt in FILTERS:
                        key = (fam, N, mode, exitk, filt)
                        if key in seen:
                            dups += 1
                            continue
                        seen.add(key)
                        try:
                            ch = build_state(p, fam, N, logc, chancache)
                            st = make_state(ch, exitk, N)
                            reb = max(1, min(p.bpd, N // 2))
                            w = book(st, ch if mode == "xs" else None, U, reb, mode)
                            if filt == "calm":
                                w = w * gate[:, None].astype(np.float32)
                            s = H.pnl(w, xret, fund, COST_TAKER)
                            mi = H.metrics(s, p, is0, is1, lags=10)
                            if not mi:
                                continue
                            nm = f"{fam}|{Nh}|{mode}|{exitk}|{filt}"
                            dn = H.daily(s["net"][is0:is1], p.bpd)
                            dg = H.daily(s["gross"][is0:is1], p.bpd)
                            dt = H.daily(s["turn"][is0:is1], p.bpd)
                            series[nm] = np.stack([dn, dg, dt]).astype(np.float32)
                            rows.append({"tf": tf, "family": fam, "N_h": Nh, "N_bars": int(N),
                                         "mode": mode, "exit": exitk, "filt": filt, "reb": int(reb),
                                         "cfg": nm, "is_sr": mi["sr"], "is_sr_bar": mi["sr_bar"],
                                         "is_ret": mi["ret"], "is_turn": mi["turn"],
                                         "is_expo": mi["expo"], "is_gross_sr": mi["gross_sr"],
                                         "is_alpha_t": mi["alpha_t"], "is_beta": mi["beta"],
                                         "breakeven_bps": mi["breakeven_bps_side"], "is_mdd": mi["mdd"],
                                         "alpha_ann": mi["alpha_ann"]})
                            n_done += 1
                        except Exception as e:  # noqa: BLE001
                            errs += 1
                            print(f"[{tf}] {key} ERROR {type(e).__name__}: {e}", flush=True)
                            if errs > 3:
                                raise SystemExit(f"[{tf}] too many errors ({errs}); aborting as instructed")
                        if args.max_configs and n_done >= args.max_configs:
                            break
        print(f"[{tf}] {fam} done ({n_done} configs, {errs} err, {time.time()-t0:.0f}s)", flush=True)
        chancache.clear()
    if not rows:
        print(f"[{tf}] NO ROWS", flush=True)
        return
    df = pd.DataFrame(rows).sort_values("is_sr", ascending=False)
    n_trials = int(len(df))
    var_sr = float(np.var(df["is_sr_bar"].to_numpy(), ddof=1))
    # DSR: 전역 N(=이 TF의 시행 수)으로 계산, N_eff 는 상위 40개 클러스터로 추정
    top = df.head(40).copy()
    n_eff, reps = H.cluster_neff([series[c][0] for c in top["cfg"]], thr=0.9)
    dsrs, dsrs_raw = [], []
    for i, (_, r) in enumerate(top.iterrows()):
        dn = series[r["cfg"]][0]
        dsrs.append(H.dsr(dn, n_eff, var_sr))
        dsrs_raw.append(H.dsr(dn, n_trials, var_sr))
    top["dsr_eff"] = dsrs
    top["dsr_raw"] = dsrs_raw
    top["is_rep"] = [i in set(reps) for i in range(len(top))]
    out = {"tf": tf, "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "n_trials": n_trials,
           "n_dup_skipped": dups, "n_eff_top40": int(n_eff), "var_sr": var_sr,
           "is0": int(is0), "is1": int(is1), "ho0": int(ho0), "ho1": int(ho1),
           "cost_bps_side": COST_TAKER, "univ": args.univ,
           "grid": {"families": FAMILIES, "N_hours": NHOURS, "modes": MODES, "exits": EXITS,
                    "filters": FILTERS},
           "top": top.to_dict("records"),
           "summary": {"median_is_sr": float(np.median(df["is_sr"])),
                       "p90_is_sr": float(np.percentile(df["is_sr"], 90)),
                       "share_is_sr_pos": float((df["is_sr"] > 0).mean()),
                       "best_is_sr": float(df["is_sr"].max()),
                       "median_turn": float(np.median(df["is_turn"])),
                       "by_family": {f: {"median_is_sr": float(np.median(df[df.family == f]["is_sr"])),
                                         "best_is_sr": float(df[df.family == f]["is_sr"].max()),
                                         "best_alpha_t": float(df[df.family == f]["is_alpha_t"].max())}
                                     for f in FAMILIES if (df.family == f).any()}}}
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expE_{tf}_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    np.savez(os.path.join(args.out, f"night_expE_{tf}_{args.tag}_series.npz"),
             **{k: v for k, v in series.items() if k in set(top["cfg"])})
    print(f"[{tf}] wrote {js} trials={n_trials} best_is_sr={df['is_sr'].max():.2f} "
          f"N_eff={n_eff} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
