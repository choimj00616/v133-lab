"""실험 F — Opus 턴4 마지막 판정 실험 (F1 생존검정 / F2 2023 우연검정 / F3 캐리 축).

F1: bollinger 720h XS(유일한 양(+) 신호)가 신규상장·비유동·펀딩을 빼도 살아남는가.
F2: 2023년 돈치안 양(+)이 상승장 베타·우연인가(순환이동 귀무의 연도별 최대 SR 분포).
F3: 펀딩 캐리를 독립 축으로(가격 다리와 분리, 1봉 지연 정렬, 계층 비용).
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
TIERS = [(4, 4.2), (20, 6.2), (50, 13.0), (150, 20.0), (10 ** 9, 30.0)]


def tier_cost_map(p):
    m = np.full(p.liq_rank.shape, TIERS[-1][1], np.float32)
    prev = 0
    for cut, c in TIERS:
        m[(p.liq_rank >= prev) & (p.liq_rank < cut)] = c
        prev = cut
    return m


def pnl_costmap(w, p, cmap):
    xr = np.nan_to_num(p.xret)
    fd = np.nan_to_num(p.fund)
    T = len(w)
    gross = np.zeros(T)
    fnd = np.zeros(T)
    gross[1:] = (w[:-1] * xr[1:]).sum(1)
    fnd[1:] = -(w[:-1] * fd[1:]).sum(1)
    dw = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, w.shape[1]), w.dtype)))
    cost = -(dw * cmap / 1e4).sum(1)
    return {"net": gross + fnd + cost, "gross": gross, "fund": fnd, "cost": cost,
            "turn": dw.sum(1), "expo": np.abs(w).sum(1)}


def bb720(p):
    close = p.close.astype(np.float64)
    N = p.bars(720)
    bb = feas.bollinger(close, N, 2.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pos = (close - bb["mid"]) / np.where(bb["up"] - bb["dn"] > 0, bb["up"] - bb["dn"], np.nan)
    return pos, N


def ret720(p):
    return H.logret(p.close.astype(np.float64), p.bars(720))


def xs_w(score, U, reb, q=0.2):
    st = np.nan_to_num(score, nan=0.0).astype(np.float32)
    return E.book(st, {"pos": score}, U, reb, "xs", q=q)


def metrics_block(s, p, lo, hi):
    m = H.metrics(s, p, lo, hi, lags=10)
    if not m:
        return {}
    return {"sr": m["sr"], "alpha_t": m["alpha_t"], "ret": m["ret"], "turn": m["turn"],
            "mdd": m["mdd"], "beta": m["beta"], "gross_bps_day": m["gross_bps_day"],
            "cost_bps_day": m["cost_bps_day"], "expo": m["expo"]}


def spanning_alpha(y, x):
    """y = a + b·x + e → 잔차 알파 a의 NW t."""
    X = np.column_stack([np.ones(len(x)), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    se = np.std(e, ddof=1) / np.sqrt(len(e))
    return float(b[0] * 365), float(b[0] / se) if se > 0 else 0.0, float(b[1])


def f1(tf):
    p = H.P(tf)
    lo, hi, _, _ = p.regions(1680.0)
    pos, N = bb720(p)
    r720 = ret720(p)
    reb = max(1, min(p.bpd, p.bars(720) // 2))
    U150 = p.univ(150)
    U50 = p.univ(50)
    age90 = p.age_bars >= 90 * p.bpd
    cmap = tier_cost_map(p)
    out = {}

    def run(tag, U, score, costmap=None, fund_override=None):
        w = xs_w(score, U, reb)
        if fund_override is None:
            s = pnl_costmap(w, p, costmap) if costmap is not None else H.pnl(
                w, np.nan_to_num(p.xret), np.nan_to_num(p.fund), 6.5)
        else:
            xr = np.nan_to_num(p.xret)
            fd = np.nan_to_num(fund_override)
            gross = np.zeros(len(w))
            fnd = np.zeros(len(w))
            gross[1:] = (w[:-1] * xr[1:]).sum(1)
            fnd[1:] = -(w[:-1] * fd[1:]).sum(1)
            dw = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, w.shape[1]), w.dtype)))
            c = -(dw * (costmap if costmap is not None else 6.5) / 1e4).sum(1)
            s = {"net": gross + fnd + c, "gross": gross, "fund": fnd, "cost": c,
                 "turn": dw.sum(1), "expo": np.abs(w).sum(1)}
        out[tag] = metrics_block(s, p, lo, hi)
        # ret_720 스패닝
        y = H.daily(np.asarray(s["net"][lo:hi]), p.bpd, p.ts[lo:hi])
        w7 = xs_w(r720, U, reb)
        s7 = H.pnl(w7, np.nan_to_num(p.xret), np.nan_to_num(p.fund), 6.5)
        y7 = H.daily(np.asarray(s7["net"][lo:hi]), p.bpd, p.ts[lo:hi])
        n = min(len(y), len(y7))
        a, t, b = spanning_alpha(y[-n:], y7[-n:])
        out[tag]["span_alpha_ann"] = a
        out[tag]["span_alpha_t"] = t
        out[tag]["span_beta"] = b
        return s

    run("base_6.5", U150, pos)
    run("age90", U150 & age90, pos)
    run("top50", U50, pos)
    run("tier_cost", U150, pos, costmap=cmap)
    run("nofund", U150, pos, fund_override=np.zeros_like(p.fund))
    fund_lag = np.vstack([np.zeros((1, p.fund.shape[1])), p.fund[:-1]])
    run("fundlag1", U150, pos, fund_override=fund_lag)
    run("all_age90_top50_tier", U50 & age90, pos, costmap=cmap)
    run("all_nofund", U50 & age90, pos, costmap=cmap, fund_override=np.zeros_like(p.fund))
    # plain ret_720 기준선(같은 조건)
    out["plain_ret720_all"] = {}
    run("plain_ret720_base", U150, r720)
    return out


def f2(tf, n=200):
    p = H.P(tf)
    lo, hi, _, _ = p.regions(1680.0, min_names=10)
    logc = np.log(np.where(p.close > 0, p.close.astype(np.float64), np.nan))
    xr, fd = np.nan_to_num(p.xret), np.nan_to_num(p.fund)
    out = {}
    for Nh in (168, 720):
        ch = E.build_state(p, "donchian", p.bars(Nh), logc, {})
        for mode, st in (("long_short", E.state_machine(ch["entry_L"], ch["entry_S"], ch["turtle_L"], ch["turtle_S"])),
                         ("long_only", np.maximum(E.state_machine(ch["entry_L"], ch["entry_S"], ch["turtle_L"], ch["turtle_S"]), 0))):
            U = p.univ(50)
            w = H.vt_scale(E.book(st, None, U, 1, "ts"), xr, p.bpd, 0.10)
            s = H.pnl(w, xr, fd, 6.5)
            y = H.daily(np.asarray(s["net"][lo:hi]), p.bpd, p.ts[lo:hi])
            idx = pd.to_datetime(np.asarray(p.ts[lo:hi])[::max(1, p.bpd)][:len(y)] if p.bpd > 1 else np.asarray(p.ts[lo:hi]), unit="ms")
            if len(idx) != len(y):
                day = (np.asarray(p.ts[lo:hi], np.int64) // 86_400_000)
                g = pd.Series(np.asarray(s["net"][lo:hi]), index=day).groupby(level=0).sum()
                y = g.to_numpy()
                idx = pd.to_datetime(g.index.values * 86_400_000, unit="ms")
            ser = pd.Series(y, index=idx)
            yearly = {int(k): float(g.mean() / g.std() * np.sqrt(365.0)) for k, g in ser.groupby(ser.index.year)
                      if len(g) > 20 and g.std() > 0}
            # 순환이동 귀무: 연도별 최대 SR 분포
            rng = np.random.default_rng(5)
            W = w[lo:hi]
            yy = np.zeros_like(y)
            maxes, sr23 = [], []
            for _ in range(n):
                Ws = np.empty_like(W)
                for j in range(W.shape[1]):
                    Ws[:, j] = np.roll(W[:, j], int(rng.integers(1, max(2, len(W) - 1))))
                net = (Ws[:-1] * xr[lo + 1:hi]).sum(1) - (Ws[:-1] * fd[lo + 1:hi]).sum(1)
                dw = np.abs(np.diff(Ws, axis=0, prepend=np.zeros((1, W.shape[1])))).sum(1)
                net = net - 6.5 / 1e4 * dw[:-1]
                day = (np.asarray(p.ts[lo:hi], np.int64) // 86_400_000)[:len(net)]
                g = pd.Series(net, index=day).groupby(level=0).sum()
                ser2 = pd.Series(g.to_numpy(), index=pd.to_datetime(g.index.values * 86_400_000, unit="ms"))
                yr = {int(k): float(gg.mean() / gg.std() * np.sqrt(365.0)) for k, gg in ser2.groupby(ser2.index.year)
                      if len(gg) > 20 and gg.std() > 0}
                if yr:
                    maxes.append(max(yr.values()))
                if 2023 in yr:
                    sr23.append(yr[2023])
            out[f"N{Nh}_{mode}"] = {
                "yearly_sr": yearly,
                "null_max_year_sr": {"median": float(np.median(maxes)) if maxes else None,
                                     "p95": float(np.percentile(maxes, 95)) if maxes else None},
                "p_best_year_ge_actual": float(np.mean(np.array(maxes) >= max(yearly.values()))) if maxes and yearly else None,
                "null_2023_sr": {"median": float(np.median(sr23)) if sr23 else None,
                                 "p95": float(np.percentile(sr23, 95)) if sr23 else None},
                "p_2023": float(np.mean(np.array(sr23) >= yearly.get(2023, -99))) if sr23 else None}
            _y23 = yearly.get(2023)
            _p95 = float(np.percentile(sr23, 95)) if sr23 else None
            _p = out[f"N{Nh}_{mode}"]["p_2023"]
            _pm = out[f"N{Nh}_{mode}"]["p_best_year_ge_actual"]
            print(f"[F2 {tf}] N{Nh} {mode}: 2023 SR {_y23 if _y23 is None else round(_y23,2)} "
                  f"귀무 p95 {None if _p95 is None else round(_p95,2)} "
                  f"p {None if _p is None else round(_p,3)} | 연도최대 p {None if _pm is None else round(_pm,3)}",
                  flush=True)
    return out


def f3(tf):
    p = H.P(tf)
    lo, hi, _, _ = p.regions(1680.0)
    xr, fd = np.nan_to_num(p.xret), np.nan_to_num(p.fund)
    cmap = tier_cost_map(p)
    age90 = p.age_bars >= 90 * p.bpd
    out = {}
    for win_h in (72, 168):
        apr = H.roll_mean(p.fund.astype(np.float64), p.bars(win_h)) * p.bpd * 365
        for top in (20, 50, 150):
            U = p.univ(top) & age90
            for tag, score in ((f"short_high_f{win_h}h", -apr), (f"long_high_f{win_h}h", apr)):
                w = xs_w(score, U, max(1, p.bpd), q=0.2)
                s = pnl_costmap(w, p, cmap)
                m = metrics_block(s, p, lo, hi)
                s_nf = pnl_costmap(w, p, cmap)
                m["fund_bps_day"] = float(np.mean(s_nf["fund"][lo:hi]) * 1e4)
                m["price_bps_day"] = float(np.mean(s_nf["gross"][lo:hi]) * 1e4)
                out[f"{tag}_top{top}"] = m
                print(f"[F3 {tf}] {tag} top{top}: SR {m['sr']:+.2f} 알파t {m['alpha_t']:+.2f} "
                      f"펀딩 {m['fund_bps_day']:+.1f} 가격 {m['price_bps_day']:+.1f} bps/day", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="F1")
    ap.add_argument("--tf", default="1d")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "tf": args.tf}
    parts = args.parts.split(",")
    if "F1" in parts:
        res["F1"] = f1(args.tf)
        for k, v in res["F1"].items():
            print(f"[F1 {args.tf}] {k}: SR {v.get('sr',0):+.2f} 알파t {v.get('alpha_t',0):+.2f} "
                  f"스패닝t {v.get('span_alpha_t',0):+.2f} 회전 {v.get('turn',0):.0f}", flush=True)
    if "F2" in parts:
        res["F2"] = f2(args.tf)
    if "F3" in parts:
        res["F3"] = f3(args.tf)
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expF_{args.tf}_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("wrote", js, flush=True)


if __name__ == "__main__":
    main()
