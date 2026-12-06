"""실험 D4/D5b — IC 기간구조 지도 + 분위(달러) 롱숏 검증.

D4: 피처 ret_L, bb_pos_L (L=72·168·336·720·1440h) × 호라이즌 h=1·3·7·14일의 Rank IC.
    · 겹침을 피하려고 호라이즌 간격으로 표본 추출(step=h bars).
    · 변동성·상장경과일 중립화 IC도 함께(잔차 IC).
D5b: IC가 가장 강한 피처들이 **달러 기준**으로도 돈이 되는지 — 분위 롱숏(상·하위 20%),
    일 단위 리밸런스, 테이커 6.5/side, 베타헤지, 상장 90일 필터 4가지 조건.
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
LS = (72, 168, 336, 720, 1440)


def feats_for(p, hours_list):
    close = p.close.astype(np.float64)
    high = p.high.astype(np.float64)
    low = p.low.astype(np.float64)
    out = {}
    for L in hours_list:
        N = p.bars(L)
        out[f"ret_{L}"] = H.logret(close, N)
        bb = feas.bollinger(close, N, 2.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"bbpos_{L}"] = (close - bb["mid"]) / np.where(bb["up"] - bb["dn"] > 0, bb["up"] - bb["dn"], np.nan)
        out[f"vol_{L}"] = np.sqrt(H.roll_sum(np.maximum(p.rv.astype(np.float64), 1e-12), N))
        out[f"range_{L}"] = H.roll_mean(np.log(high / low), N)
    return out


def neutralize(feat, p, U):
    """변동성(log vol_24h)·상장경과일 순위를 제거한 잔차 피처."""
    rv = np.log(np.sqrt(H.roll_sum(np.maximum(p.rv.astype(np.float64), 1e-12), p.bars(24))) + 1e-12)
    age = np.log(np.maximum(p.age_bars, 1))
    F = np.nan_to_num(feat, nan=np.nan)
    X1 = np.nan_to_num(rv)
    X2 = np.nan_to_num(age)
    out = np.full(feat.shape, np.nan, np.float32)
    for t in range(feat.shape[0]):
        m = U[t] & np.isfinite(feat[t]) & np.isfinite(X1[t]) & np.isfinite(X2[t])
        if m.sum() < 15:
            continue
        y = feat[t][m]
        X = np.column_stack([np.ones(m.sum()), X1[t][m], X2[t][m]])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        out[t][m] = (y - X @ b).astype(np.float32)
    return out


def quint_ls(p, feat, U, lo, hi, cost=6.5, reb=1, q=0.2):
    """분위 롱숏(상위 q 롱·하위 q 숏) — 달러 기준 net/SR/왜도."""
    st = np.nan_to_num(feat, nan=0.0).astype(np.float32)
    w = E.book(st, {"pos": feat}, U, reb, "xs", q=q)
    s = H.pnl(w, np.nan_to_num(p.xret), np.nan_to_num(p.fund), cost)
    m = H.metrics(s, p, lo, hi, lags=10)
    x = H.daily(s["net"][lo:hi], p.bpd, p.ts[lo:hi])
    if not m:
        return {}
    sk = float(pd.Series(x).skew()) if len(x) > 20 else None
    return {"sr": m["sr"], "ret_ann": m["ret"], "alpha_t": m["alpha_t"], "beta": m["beta"],
            "turn": m["turn"], "mdd": m["mdd"], "gross_bps_day": m["gross_bps_day"],
            "cost_bps_day": m["cost_bps_day"], "skew_daily": sk,
            "mean_bps_day": float(np.mean(x) * 1e4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", required=True)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()
    p = H.P(args.tf)
    is0, is1, ho0, ho1 = p.regions(1680.0)
    U = p.univ(150)
    F = feats_for(p, LS)
    print(f"[{args.tf}] features {len(F)} built", flush=True)
    xpx = p.xpx.astype(np.float64)
    rows = []
    for nm, arr in F.items():
        for hd in (1, 3, 7, 14):
            hb = p.bars(hd * 24)
            fwd = H.fwd_ret(xpx, hb)
            st = H.rank_ic(arr, fwd, U, is0, is1, bpd=p.bpd, min_names=20, step=max(1, hb))
            if st["ic"] is None:
                continue
            rows.append({"feature": nm, "h_days": hd, **st})
    # 중립화: 대표 조합 몇 개만(비용 큼)
    neut = []
    for nm in (f"bbpos_{LS[0]}", f"bbpos_{LS[3]}", f"ret_{LS[0]}", f"ret_{LS[3]}"):
        if nm not in F:
            continue
        arr = neutralize(F[nm], p, U)
        for hd in (1, 7):
            fwd = H.fwd_ret(xpx, p.bars(hd * 24))
            st = H.rank_ic(arr, fwd, U, is0, is1, bpd=p.bpd, min_names=20, step=max(1, p.bars(hd * 24)))
            if st["ic"] is not None:
                neut.append({"feature": nm, "h_days": hd, **st, "neutralized": True})
    # 달러 롱숏: 강한 피처 몇 개
    cand = {
        "vol_24h_short": -np.sqrt(H.roll_sum(np.maximum(p.rv.astype(np.float64), 1e-12), p.bars(24))),
        "range_24h_short": -H.roll_mean(np.log(p.high.astype(np.float64) / p.low.astype(np.float64)), p.bars(24)),
        f"bbpos_{LS[0]}_short": -F.get(f"bbpos_{LS[0]}", np.full((p.T, p.N), np.nan)),
        f"ret_{LS[3]}_long": F.get(f"ret_{LS[3]}", np.full((p.T, p.N), np.nan)),
    }
    dq = {"all": {}, "age90": {}}
    U90 = U & (p.age_bars >= 90 * p.bpd)
    for nm, arr in cand.items():
        dq["all"][nm] = quint_ls(p, arr, U, is0, is1)
        dq["age90"][nm] = quint_ls(p, arr, U90, is0, is1)
        print(f"[{args.tf}] {nm}: SR {dq['all'][nm].get('sr',0):+.2f} alpha_t {dq['all'][nm].get('alpha_t',0):+.2f} "
              f"| age90 SR {dq['age90'][nm].get('sr',0):+.2f}", flush=True)
    out = {"tf": args.tf, "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "is0": int(is0), "is1": int(is1), "ho0": int(ho0), "ho1": int(ho1),
           "ic_map": rows, "ic_map_neutralized": neut, "dollar_ls": dq,
           "neff": len(LS) * 4 * 2}
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expD4_{args.tf}_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    df = pd.DataFrame(rows).sort_values("t", key=lambda s: -s.abs())
    print(df.head(12).to_string(index=False), flush=True)
    print("wrote", js, flush=True)


if __name__ == "__main__":
    main()
