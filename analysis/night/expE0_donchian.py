"""실험 E0 — 돈치안 '기억' 반증 최소 블록 v2 (Opus 코드리뷰 반영).

T1 기억 재현(1d, 상위 10종): 돈치안 20일 진입 / 10일 터틀 채널 청산, 롱숏, 변동성타깃.
   대조: sign(ret_20d) TSMOM(같은 상태기계·같은 청산), 같은 익스포저 buy&hold.
   판정(Opus 10): alpha_t(NW lag10) ≥ 2  AND  월블록 부트스트랩 95% CI 하한 > 0  AND  2021 제외 알파 > 0.
   diff_t 는 분류용(≥1.5 면 '돈치안 고유 효과', 아니면 '모멘텀 일반 효과').
T2 파라미터 표면: 1d·4h × N ∈ {10,20,40,60,120}일.
T3 실행 현실성: 1봉 지연·13bps·에피소드보존 순환이동 귀무(종목별) + 시프트 귀무.
   통과할 때만 HOLDOUT 1회.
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
import expE_channels as E

OUT = "/opt/v133_evo/reports"


def donchian_state(p, N, exitN):
    logc = np.log(np.where(p.close > 0, p.close.astype(np.float64), np.nan))
    ch = E.build_state(p, "donchian", N, logc, {})
    st = E.state_machine(ch["entry_L"], ch["entry_S"], ch["turtle_L"], ch["turtle_S"])
    return st, ch


def tsmom_state(p, N, exitN):
    ret = H.logret(p.close.astype(np.float64), N)
    en_l = np.nan_to_num(ret) > 0
    en_s = np.nan_to_num(ret) < 0
    logc = np.log(np.where(p.close > 0, p.close.astype(np.float64), np.nan))
    ch = E.build_state(p, "donchian", N, logc, {})
    st = E.state_machine(en_l, en_s, ch["turtle_L"], ch["turtle_S"])
    return st


def book(st, U, reb, p, xret, vt=True):
    w = E.book(st, None, U, reb, "ts")
    if vt:
        w = H.vt_scale(w, xret, p.bpd, 0.10)
    return w


def monthly_bootstrap_alpha_ci(s, p, lo, hi, n=400, seed=3, lags=10):
    """월 블록 부트스트랩으로 베타중립 알파의 95% CI (Opus 10)."""
    x = np.asarray(s["net"][lo:hi], float)
    ts = p.ts[lo:hi]
    y = H.daily(x, p.bpd, ts)
    mk = H.market_daily(p, lo, hi, 10)
    nmin = min(len(y), len(mk))
    if nmin < 60:
        return None
    y, mk = y[-nmin:], mk[-nmin:]
    beta = float(np.cov(y, mk, ddof=1)[0, 1] / np.var(mk, ddof=1))
    a = y - beta * mk
    # 월 블록 = 30일
    rng = np.random.default_rng(seed)
    blocks = [a[i:i + 30] for i in range(0, len(a), 30)]
    mus = []
    for _ in range(n):
        pick = rng.integers(0, len(blocks), len(blocks))
        sample = np.concatenate([blocks[i] for i in pick])
        mus.append(float(np.mean(sample) * 365.0))
    return {"alpha_ann": float(np.mean(a) * 365.0), "ci95": [float(np.percentile(mus, 2.5)),
                                                             float(np.percentile(mus, 97.5))]}


def circulate_placebo(w, p, lo, hi, sr_actual, n=200, seed=5, cost=6.5):
    """에피소드보존 귀무: 종목별 포지션 시계열을 무작위 오프셋만큼 순환이동(타이밍만 깨뜨린다)."""
    rng = np.random.default_rng(seed)
    xr = np.nan_to_num(p.xret[lo:hi])
    fd = np.nan_to_num(p.fund[lo:hi])
    W = w[lo:hi]
    srs = []
    for _ in range(n):
        off = rng.integers(1, max(2, len(W) - 1), size=W.shape[1])
        Ws = np.empty_like(W)
        for j in range(W.shape[1]):
            Ws[:, j] = np.roll(W[:, j], int(off[j]))
        net = (Ws[:-1] * xr[1:]).sum(1) - (Ws[:-1] * fd[1:]).sum(1)
        dw = np.abs(np.diff(Ws, axis=0, prepend=np.zeros((1, Ws.shape[1])))).sum(1)
        net = net - cost / 1e4 * dw[:-1].sum() / max(1, len(net))
        y = H.daily(net, p.bpd, p.ts[lo:hi])
        srs.append(float(y.mean() / y.std() * np.sqrt(365.0)) if y.std() > 0 else 0.0)
    srs = np.array(srs)
    return {"p_value": float((srs >= sr_actual).mean()), "p95": float(np.percentile(srs, 95)),
            "median": float(np.median(srs)), "n": int(n)}


def yearly_alpha(s, p, lo, hi):
    x = np.asarray(s["net"][lo:hi], float)
    ts = p.ts[lo:hi]
    y = pd.Series(H.daily(x, p.bpd, ts), index=pd.to_datetime(
        (ts[::max(1, p.bpd)][:len(H.daily(x, p.bpd, ts))]), unit="ms"))
    mk = H.market_daily(p, lo, hi, 10)
    n = min(len(y), len(mk))
    yv, mv = y.to_numpy()[-n:], mk[-n:]
    beta = float(np.cov(yv, mv, ddof=1)[0, 1] / np.var(mv, ddof=1)) if np.std(mv) > 0 else 0.0
    a = yv - beta * mv
    ser = pd.Series(a, index=y.index[-n:])
    return {int(yr): float(g.mean() * 365.0) for yr, g in ser.groupby(ser.index.year) if len(g) > 30}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M"))
    ap.add_argument("--placebo-n", type=int, default=200)
    args = ap.parse_args()
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": args.tag,
           "prereg": "E0 v2: 돈치안 반증 3단 (Opus 2026-11-17 판정식 적용)"}

    p = H.P("1d")
    is0, is1, ho0, ho1 = p.regions(1680.0, min_names=8)   # 2021년 포함(상위 10종 TSMOM)
    U = p.univ(10)
    xret, fund = np.nan_to_num(p.xret), np.nan_to_num(p.fund)
    N = 20
    st_d, ch = donchian_state(p, N, 10)
    w_d = book(st_d, U, 1, p, xret)
    s_d = H.pnl(w_d, xret, fund, 6.5)
    m_d = H.metrics(s_d, p, is0, is1, lags=10, univ_top=10)
    st_t = tsmom_state(p, N, 10)
    w_t = book(st_t, U, 1, p, xret)
    s_t = H.pnl(w_t, xret, fund, 6.5)
    m_t = H.metrics(s_t, p, is0, is1, lags=10, univ_top=10)
    hold = U.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        hold = hold / np.maximum(hold.sum(1, keepdims=True), 1)
    s_h = H.pnl(hold, xret, fund, 6.5)
    m_h = H.metrics(s_h, p, is0, is1, lags=10, univ_top=10)
    yd = H.daily(s_d["net"][is0:is1], p.bpd, p.ts[is0:is1])
    yt = H.daily(s_t["net"][is0:is1], p.bpd, p.ts[is0:is1])
    nm = min(len(yd), len(yt))
    diff_t, diff_mu = H.nw_t(yd[-nm:] - yt[-nm:], lags=10)
    ci = monthly_bootstrap_alpha_ci(s_d, p, is0, is1)
    ya = yearly_alpha(s_d, p, is0, is1)
    ex2021 = float(np.mean([v for k, v in ya.items() if k != 2021])) if any(k != 2021 for k in ya) else None
    verdict = {
        "alpha_t_ge_2": bool(m_d.get("alpha_t", 0) >= 2.0),
        "boot_ci_lower_gt_0": bool(ci and ci["ci95"][0] > 0),
        "alpha_pos_ex_2021": bool(ex2021 is not None and ex2021 > 0),
        "donchian_specific": bool(diff_t >= 1.5),
    }
    verdict["passes"] = bool(verdict["alpha_t_ge_2"] and verdict["boot_ci_lower_gt_0"] and verdict["alpha_pos_ex_2021"])
    res["T1"] = {"N_days": N, "exit": "turtle 10d", "univ_top": 10, "cost_bps_side": 6.5,
                 "donchian": m_d, "tsmom_sign_ret": m_t, "buyhold": m_h,
                 "diff_ann": float(diff_mu * 365.0), "diff_t": diff_t,
                 "alpha_boot": ci, "yearly_alpha": ya, "alpha_ex2021": ex2021, "verdict": verdict}
    print("T1", json.dumps(verdict, ensure_ascii=False),
          f"alpha_t={m_d.get('alpha_t',0):.2f} SR={m_d.get('sr',0):.2f}", flush=True)

    # ---------------- T2 표면
    surf = []
    for tf, Ns in (("1d", (10, 20, 40, 60, 120)), ("4h", (10, 20, 40, 60, 120))):
        pp = p if tf == "1d" else H.P("4h")
        a0, a1, _, _ = pp.regions(1680.0, min_names=8)
        UU = pp.univ(10)
        xr, fd = np.nan_to_num(pp.xret), np.nan_to_num(pp.fund)
        for Nd in Ns:
            Nb = pp.bars(Nd * 24)
            stt, _ = donchian_state(pp, Nb, max(2, Nb // 2))
            ss = H.pnl(book(stt, UU, 1, pp, xr), xr, fd, 6.5)
            mm = H.metrics(ss, pp, a0, a1, lags=10, univ_top=10)
            if not mm:
                continue
            ww = book(stt, UU, 1, pp, xr)
            lng = np.where(ww > 0, ww, 0)
            sht = np.where(ww < 0, ww, 0)
            gl = float(np.mean((lng[:-1] * xr[1:]).sum(1)[a0:a1]) * 365 * 1e4)
            gs = float(np.mean((sht[:-1] * xr[1:]).sum(1)[a0:a1]) * 365 * 1e4)
            surf.append({"tf": tf, "N_days": Nd, "sr": mm["sr"], "ret": mm["ret"],
                         "alpha_t": mm["alpha_t"], "alpha_ann": mm["alpha_ann"], "beta": mm["beta"],
                         "turn": mm["turn"], "mdd": mm["mdd"],
                         "long_bps_year": gl, "short_bps_year": gs, "yearly_alpha": yearly_alpha(ss, pp, a0, a1)})
            print(f"T2 {tf} N={Nd}d SR={mm['sr']:.2f} alpha_t={mm['alpha_t']:.2f} beta={mm['beta']:.2f}", flush=True)
    res["T2"] = {"surface": surf}
    for tf in ("1d", "4h"):
        rows = [r for r in surf if r["tf"] == tf]
        if not rows:
            continue
        yrs = {}
        for r in rows:
            for y, v in r["yearly_alpha"].items():
                yrs.setdefault(y, []).append(v)
        res["T2"][tf] = {"share_cfg_net_pos": float(np.mean([r["ret"] > 0 for r in rows])),
                         "share_cfg_alpha_pos": float(np.mean([r["alpha_ann"] > 0 for r in rows])),
                         "years_median_alpha_pos": int(sum(1 for y, v in yrs.items() if np.median(v) > 0)),
                         "years": sorted(yrs)}

    # ---------------- T3 실행 현실성 (통과할 때만 HOLDOUT)
    w = book(st_d, U, 1, p, xret)
    s_base = H.pnl(w, xret, fund, 6.5)
    s_lag1 = H.pnl(w, xret, fund, 6.5, lag=1)
    s_c13 = H.pnl(w, xret, fund, 13.0)
    m_base = H.metrics(s_base, p, is0, is1, lags=10, univ_top=10)
    m_lag1 = H.metrics(s_lag1, p, is0, is1, lags=10, univ_top=10)
    m_c13 = H.metrics(s_c13, p, is0, is1, lags=10, univ_top=10)
    klo = max(1, int(round(90 * 24 / p.bar_h)))
    khi = max(klo + 1, int(round(547.5 * 24 / p.bar_h)))
    pl, done = H.ts_shift_placebo_p(w, xret, fund, is0, is1, m_base["sr_bar"], p.bpd, klo, khi, n=100)
    circ = circulate_placebo(w, p, is0, is1, m_base["sr"], n=args.placebo_n)
    t3 = {"base": m_base, "lag1": m_lag1, "cost13": m_c13,
          "lag_keep_share": float(m_lag1.get("sr", 0) / m_base["sr"]) if m_base.get("sr") else None,
          "shift_null_p": pl, "shift_done": done, "circulate_null": circ}
    t3_ok = bool(m_lag1.get("sr", 0) > 0 and (t3["lag_keep_share"] or 0) >= 0.5
                 and circ["p_value"] <= 0.05 and pl <= 0.05)
    t3["passes"] = t3_ok
    if verdict["passes"] and t3_ok:
        t3["holdout"] = H.metrics(s_base, p, ho0, ho1, lags=10, univ_top=10)
        t3["holdout_read"] = True
    else:
        t3["holdout_read"] = False
        t3["holdout_note"] = "T1/T3 미통과 → 사전 등록 규율상 HOLDOUT 읽지 않음"
    res["T3"] = t3
    print("T3 base_sr=%.2f lag1=%.2f c13=%.2f circ_p=%.3f shift_p=%.3f pass=%s" % (
        m_base.get("sr", 0), m_lag1.get("sr", 0), m_c13.get("sr", 0), circ["p_value"], pl, t3_ok), flush=True)

    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expE0_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("wrote", js, flush=True)


if __name__ == "__main__":
    main()
