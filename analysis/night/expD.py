"""실험 D — Opus 턴3 설계의 후속·반증 (탐색적 후속, 사전 등록 아님).

D1: E 1d 상위 구성의 수익 분해(모멘텀·펀딩 캐리·저변동·시장) + 펀딩 정렬 결함 점검
D3: 돈치안을 메이저 롱-플랫으로 (기억이 '낙폭 제어'였는지) + 낙관적 체결 아티팩트 진단
D5: 변동성 요인이 실제로 거래 가능한가(분위 롱숏, 베타헤지, 상장 90일 필터)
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


# ---------------------------------------------------------------- helpers
def xs_book(score, U, reb=1, q=0.2):
    st = np.nan_to_num(score, nan=0.0).astype(np.float32)
    return E.book(st, {"pos": score}, U, reb, "xs", q=q)


def ls_factor(name, p, U, lo, hi, reb=1, q=0.2):
    """간단한 횡단면 팩터의 일별 net."""
    close = p.close.astype(np.float64)
    if name == "mom720":
        sc = H.logret(close, p.bars(720))
    elif name == "fund7d":
        sc = H.roll_mean(p.fund.astype(np.float64), p.bars(168))
    elif name == "vol24":
        sc = -np.sqrt(H.roll_sum(np.maximum(p.rv.astype(np.float64), 1e-12), p.bars(24)))
    else:
        raise ValueError(name)
    w = xs_book(sc, U, reb, q)
    s = H.pnl(w, np.nan_to_num(p.xret), np.nan_to_num(p.fund), 6.5)
    return H.daily(s["net"][lo:hi], p.bpd, p.ts[lo:hi]), s


def regress(y, X):
    """OLS: y = a + X b + e.  잔차 알파 a와 NW t."""
    X = np.column_stack([np.ones(len(y))] + [x for x in X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    # 잔차 평균의 NW t (절편 포함 회귀의 잔차 알파 ≈ b[0])
    a = float(b[0])
    se = np.std(e, ddof=1) / np.sqrt(len(e))
    t_alpha = float(a / se) if se > 0 else 0.0
    return {"alpha_ann": a * 365.0, "t": t_alpha, "r2": float(1 - np.var(e) / np.var(y)) if np.var(y) > 0 else 0.0,
            "betas": [float(x) for x in b[1:]]}


def block_ci(x, block=30, n=400, seed=7):
    x = np.asarray(x, float)
    blocks = [x[i:i + block] for i in range(0, len(x), block)]
    rng = np.random.default_rng(seed)
    mus = [float(np.mean(np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])) * 365.0)
           for _ in range(n)]
    return [float(np.percentile(mus, 2.5)), float(np.percentile(mus, 97.5))]


# ---------------------------------------------------------------- D1
def d1(p, U, lo, hi):
    z = np.load(os.path.join(OUT, "night_expE_1d_v1_series.npz"))
    cfg = "bollinger_sq|720|xs|hold|none"
    if cfg not in z.files:
        cands = [k for k in z.files if "|720|xs|" in k]
        cfg = cands[0] if cands else None
    out = {"cfg": cfg}
    if cfg is None:
        return out
    net_d, gross_d, turn_d = z[cfg]
    n = len(net_d)
    mk = H.market_daily(p, lo, hi, 150)
    m720, _ = ls_factor("mom720", p, U, lo, hi)
    f7, _ = ls_factor("fund7d", p, U, lo, hi)
    v24, _ = ls_factor("vol24", p, U, lo, hi)
    n = min(n, len(mk), len(m720), len(f7), len(v24))
    y = net_d[-n:]
    X = [mk[-n:], m720[-n:], f7[-n:], v24[-n:]]
    out["regression"] = regress(y, X)
    out["regression"]["regressors"] = ["market_ew", "xs_mom_720h", "xs_fund_7d", "xs_vol_ls"]
    # 펀딩 정렬 점검: 펀딩을 1봉 지연하면 수입이 얼마나 줄어드나
    sc720 = H.logret(p.close.astype(np.float64), p.bars(720))
    s0 = H.pnl(xs_book(sc720, U, 1, 0.2), np.nan_to_num(p.xret), np.nan_to_num(p.fund), 6.5)
    fund_share = float(np.mean(s0["fund"][lo:hi]) / max(abs(np.mean(s0["gross"][lo:hi])), 1e-12))
    out["fund_share_of_gross"] = fund_share
    out["gross_bps_day"] = float(np.mean(s0["gross"][lo:hi]) * 1e4)
    out["fund_bps_day"] = float(np.mean(s0["fund"][lo:hi]) * 1e4)
    # 펀딩 1봉 지연
    fd_lag = np.vstack([np.zeros((1, p.fund.shape[1])), p.fund[:-1]])
    s1 = H.pnl(xs_book(sc720, U, 1, 0.2), np.nan_to_num(p.xret), np.nan_to_num(fd_lag), 6.5)
    out["fund_bps_day_lag1"] = float(np.mean(s1["fund"][lo:hi]) * 1e4)
    out["fund_kept_share"] = float(out["fund_bps_day_lag1"] / out["fund_bps_day"]) if out["fund_bps_day"] else None
    out["accounting_flag"] = bool(out["fund_kept_share"] is not None and out["fund_kept_share"] < 0.5)
    return out


# ---------------------------------------------------------------- D3
def d3(p, U10, lo, hi, allowed_majors=("BTCUSDT", "ETHUSDT")):
    close = p.close.astype(np.float64)
    high = p.high.astype(np.float64)
    low = p.low.astype(np.float64)
    logc = np.log(np.where(close > 0, close, np.nan))
    ch = E.build_state(p, "donchian", p.bars(480), logc, {})   # 20일 = 480h
    st_long = E.state_machine(ch["entry_L"], np.zeros_like(ch["entry_S"]), ch["turtle_L"], np.zeros_like(ch["turtle_S"]))
    st_ls = E.state_machine(ch["entry_L"], ch["entry_S"], ch["turtle_L"], ch["turtle_S"])
    U = p.univ(4)
    maj = np.zeros_like(U)
    for s in allowed_majors:
        if s in p.symbols:
            maj[:, p.symbols.index(s)] = True
    U = (U & maj) if maj.any() else U
    if U.sum(0).max() == 0:
        U = p.univ(4)
    xr, fd = np.nan_to_num(p.xret), np.nan_to_num(p.fund)
    res = {"n_names_last": int(U[-1].sum()), "names": [p.symbols[j] for j in np.nonzero(U[-1])[0]]}
    for cost, label in ((6.5, "taker6.5"), (4.2, "maker_avg4.2")):
        for st, kind in ((st_long, "long_flat"), (st_ls, "long_short")):
            w = H.vt_scale(E.book(st, None, U, 1, "ts"), xr, p.bpd, 0.10)
            s = H.pnl(w, xr, fd, cost)
            m = H.metrics(s, p, lo, hi, lags=10, univ_top=4)
            res[f"{kind}_{label}"] = m
    hold = U.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        hold = hold / np.maximum(hold.sum(1, keepdims=True), 1)
    s_h = H.pnl(hold, xr, fd, 6.5)
    res["buyhold"] = H.metrics(s_h, p, lo, hi, lags=10, univ_top=4)
    # 낙관적 체결(장중 채널가 체결) 진단: 디버그 플래그만
    res["artifact_note"] = ("낙관적 체결 버전은 당봉 고가가 채널가를 넘으면 그 가격에 체결됐다고 가정해야 하는데, "
                            "패널에 분봉 실행가가 없어 1d 에서는 근사만 가능하다. E0 정직한 버전(지연·비용 포함) 결과를 기준으로 한다.")
    lo_, ls_ = res.get("long_flat_taker6.5", {}), res.get("buyhold", {})
    if lo_ and ls_:
        d = np.asarray([0.0])
        res["verdict"] = {"mdd_reduction_share": float(1 - lo_["mdd"] / ls_["mdd"]) if ls_["mdd"] else None,
                          "sr_diff": float(lo_["sr"] - ls_["sr"]),
                          "alpha_t": lo_.get("alpha_t")}
    return res


# ---------------------------------------------------------------- D5
def d5(p, lo, hi):
    close = p.close.astype(np.float64)
    out = {}
    for top in (50, 150):
        U = p.univ(top)
        for min_age in (30, 90):
            U2 = U & (p.age_bars >= min_age * p.bpd)
            for sign_label, sc in (("low_vol_long", -np.sqrt(H.roll_sum(np.maximum(p.rv.astype(np.float64), 1e-12), p.bars(24)))),
                                   ("high_vol_long", np.sqrt(H.roll_sum(np.maximum(p.rv.astype(np.float64), 1e-12), p.bars(24))))):
                w = xs_book(sc, U2, 1, 0.2)
                xr, fd = np.nan_to_num(p.xret), np.nan_to_num(p.fund)
                s = H.pnl(w, xr, fd, 6.5)
                m = H.metrics(s, p, lo, hi, lags=10, univ_top=top)
                if not m:
                    continue
                key = f"top{top}_age{min_age}_{sign_label}"
                out[key] = {"sr": m["sr"], "alpha_t": m["alpha_t"], "ret": m["ret"], "beta": m["beta"],
                            "turn": m["turn"], "mdd": m["mdd"], "expo": m["expo"],
                            "gross_bps_day": m["gross_bps_day"], "cost_bps_day": m["cost_bps_day"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M"))
    ap.add_argument("--only", default="D1,D3,D5")
    args = ap.parse_args()
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": args.tag,
           "note": "탐색적 후속(결과를 본 뒤 설계). DSR 은 N = E의 N_eff 23 + D 시행 수로 계산."}
    do = set(args.only.split(","))
    p1 = H.P("1d")
    lo1, hi1 = p1.regions(1680.0, min_names=25)[0], p1.regions(1680.0, min_names=25)[1]
    U1 = p1.univ(150)
    if "D1" in do:
        res["D1"] = d1(p1, U1, lo1, hi1)
        print("D1", json.dumps(res["D1"], ensure_ascii=False)[:600], flush=True)
    if "D3" in do:
        for tf in ("1d", "4h"):
            pp = p1 if tf == "1d" else H.P("4h")
            a0, a1 = pp.regions(1680.0, min_names=8)[:2]
            res[f"D3_{tf}"] = d3(pp, pp.univ(10), a0, a1)
            print(f"D3 {tf}", json.dumps(res[f"D3_{tf}"].get("verdict", {}), ensure_ascii=False), flush=True)
    if "D5" in do:
        for tf in ("4h", "1d"):
            pp = p1 if tf == "1d" else H.P("4h")
            a0, a1 = pp.regions(1680.0)[:2]
            res[f"D5_{tf}"] = d5(pp, a0, a1)
            print(f"D5 {tf}", json.dumps({k: round(v['sr'], 2) for k, v in res[f'D5_{tf}'].items()}, ensure_ascii=False), flush=True)
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expD_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("wrote", js, flush=True)


if __name__ == "__main__":
    main()
