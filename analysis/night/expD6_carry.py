"""실험 D6 — (a) 펀딩 캐리 팩터, (b) 2023년 돈치안 국면 검정(순환이동 귀무).

(a) 캐리: 7일 평균 펀딩 순위로 롱숏(고펀딩 숏 / 저펀딩 롱). 스팟 헤지 가능 종목만(has_spot)과
    전체를 비교. 4h·1d·1h 레인, 테이커 6.5/side, 연도별 SR.
(b) 2023년만 잘 된 것이 국면 효과인지 우연인지: 2023 구간에서 돈치안(168h·720h, 롱숏·롱온리)의
    SR을, 같은 구간에서 포지션 시계열을 종목별로 순환이동한 귀무 분포와 비교해 p값을 낸다.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import expE_channels as E

OUT = "/opt/v133_evo/reports"


def year_slice(p, year):
    i0 = int(np.searchsorted(p.ts, int(pd.Timestamp(f"{year}-01-01", tz="UTC").timestamp() * 1000), "left"))
    i1 = int(np.searchsorted(p.ts, int(pd.Timestamp(f"{year+1}-01-01", tz="UTC").timestamp() * 1000), "left"))
    return i0, i1


def yearly_sr(s, p, lo, hi):
    net = np.asarray(s["net"][lo:hi], float)
    day = (np.asarray(p.ts[lo:hi], np.int64) // 86_400_000)
    g = pd.Series(net, index=day).groupby(level=0).sum()
    ser = pd.Series(g.to_numpy(), index=pd.to_datetime(g.index, unit="ms"))
    return {int(k): float(g.mean() / g.std() * np.sqrt(365.0)) for k, g in ser.groupby(ser.index.year)
            if len(g) > 20 and g.std() > 0}


def circulate_p(w, p, lo, hi, n=300, seed=11, cost=6.5):
    """같은 구간 안에서 종목별 순환이동 귀무 SR 분포."""
    rng = np.random.default_rng(seed)
    xr = np.nan_to_num(p.xret[lo:hi])
    fd = np.nan_to_num(p.fund[lo:hi])
    W = w[lo:hi]
    srs = []
    for _ in range(n):
        Ws = np.empty_like(W)
        for j in range(W.shape[1]):
            k = int(rng.integers(1, max(2, len(W) - 1)))
            Ws[:, j] = np.roll(W[:, j], k)
        net = (Ws[:-1] * xr[1:]).sum(1) - (Ws[:-1] * fd[1:]).sum(1)
        dw = np.abs(np.diff(Ws, axis=0, prepend=np.zeros((1, W.shape[1])))).sum(1)
        net = net - cost / 1e4 * np.concatenate([[0.0], dw[:-1]])
        y = H.daily(net, p.bpd, p.ts[lo:hi][:len(net)])
        srs.append(float(y.mean() / y.std() * np.sqrt(365.0)) if y.std() > 0 else 0.0)
    return np.array(srs)


def carry_factor(p, spot_only=True, reb=None):
    U = p.univ(150)
    if spot_only and "has_spot" in p.a:
        U = U & p.a["has_spot"]
    apr = H.roll_mean(p.fund.astype(np.float64), p.bars(168)) * p.bpd * 365
    sc = np.where(U, apr, np.nan)                       # 고펀딩 = 숏 후보
    w = E.book(np.nan_to_num(sc, nan=0.0).astype(np.float32), {"pos": sc}, p.univ(150),
               reb or max(1, p.bpd), "xs", q=0.2)
    if spot_only and "has_spot" in p.a:
        w = w * p.a["has_spot"]                          # 헤지 레그가 없는 종목은 보유 금지
    return w, sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "note": "D6: 캐리 팩터 + 2023년 국면 검정(순환이동 귀무). 탐색적 후속."}
    # (a) 캐리
    carry = {}
    for tf in ("1d", "4h", "1h"):
        p = H.P(tf)
        is0, is1, _, _ = p.regions(1680.0)
        xr, fd = np.nan_to_num(p.xret), np.nan_to_num(p.fund)
        for spot_only in (True, False):
            w, _ = carry_factor(p, spot_only)
            s = H.pnl(w, xr, fd, 6.5)
            m = H.metrics(s, p, is0, is1, lags=10)
            key = f"{tf}_{'spot' if spot_only else 'all'}"
            carry[key] = {"sr": m.get("sr"), "alpha_t": m.get("alpha_t"), "ret": m.get("ret"),
                          "turn": m.get("turn"), "beta": m.get("beta"), "mdd": m.get("mdd"),
                          "fund_bps_day": float(np.mean(s["fund"][is0:is1]) * 1e4),
                          "gross_bps_day": float(np.mean(s["gross"][is0:is1]) * 1e4),
                          "yearly": yearly_sr(s, p, is0, is1)}
            print(f"[carry] {key}: SR {m.get('sr',0):+.2f} 알파t {m.get('alpha_t',0):+.2f} "
                  f"펀딩 {carry[key]['fund_bps_day']:+.1f}bps/day gross {carry[key]['gross_bps_day']:+.1f}", flush=True)
    res["carry"] = carry
    # (b) 2023 국면 검정
    p = H.P("1d")
    is0, is1, _, _ = p.regions(1680.0, min_names=10)
    logc = np.log(np.where(p.close > 0, p.close.astype(np.float64), np.nan))
    xr, fd = np.nan_to_num(p.xret), np.nan_to_num(p.fund)
    r23 = {}
    j0, j1 = year_slice(p, 2023)
    for Nh in (168, 720):
        ch = E.build_state(p, "donchian", p.bars(Nh), logc, {})
        st_ls = E.state_machine(ch["entry_L"], ch["entry_S"], ch["turtle_L"], ch["turtle_S"])
        st_lo = np.maximum(st_ls, 0)
        for mode, st in (("long_short", st_ls), ("long_only", st_lo)):
            U = p.univ(50)
            w = H.vt_scale(E.book(st, None, U, 1, "ts"), xr, p.bpd, 0.10)
            s = H.pnl(w, xr, fd, 6.5)
            m = H.metrics(s, p, j0, j1, lags=10)
            sim = circulate_p(w, p, j0, j1, n=250)
            sr23 = m.get("sr", 0)
            r23[f"N{Nh}_{mode}_2023"] = {"sr_2023": sr23, "alpha_t": m.get("alpha_t"),
                                         "null_median": float(np.median(sim)),
                                         "null_p95": float(np.percentile(sim, 95)),
                                         "p_value": float((sim >= sr23).mean())}
            print(f"[2023] N{Nh} {mode}: SR {sr23:+.2f} 귀무중앙 {np.median(sim):+.2f} "
                  f"p95 {np.percentile(sim,95):+.2f} p {(sim>=sr23).mean():.3f}", flush=True)
    res["y2023"] = r23
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expD6_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("wrote", js, flush=True)


if __name__ == "__main__":
    main()
