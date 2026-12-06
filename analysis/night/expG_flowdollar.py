"""실험 G — TERMS_V2 체결 피처의 달러 롱숏 검증(1h, 60종, 2025-05~2026-11).

B2에서 IS/홀드아웃 모두 유의했던 avg_size(+), kyle(-)를 분위 롱숏으로 만들어
테이커 6.5 bps/side에서 net SR·알파 t·회전을 본다. 리밸런스 24h(1일).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/opt/v133_evo/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H  # noqa: E402
import expB2_flow as B2  # noqa: E402

OUT = "/opt/v133_evo/reports"


def build():
    files = sorted(B2.glob.glob(os.path.join(B2.FLOW, "*.parquet")))
    per, tsset = {}, None
    for p in files:
        sym = os.path.basename(p)[:-8]
        f = B2.load_flow(sym)
        if f is None:
            continue
        k = B2.load_close(sym)
        if k is None:
            continue
        ts, feats = B2.features(f)
        kts, kc = k
        j = np.searchsorted(kts, ts)
        ok = (j < len(kts))
        ok &= np.isin(kts[np.minimum(j, len(kts) - 1)], ts)
        if ok.sum() < 500:
            continue
        per[sym] = {"ts": ts, "close": kc[np.minimum(j, len(kc) - 1)], "feats": feats}
        tsset = set(ts.tolist()) if tsset is None else (tsset | set(ts.tolist()))
    syms = sorted(per)
    grid = np.array(sorted(tsset), np.int64)
    T, N = len(grid), len(syms)
    C = np.full((T, N), np.nan)
    names = list(per[syms[0]]["feats"].keys())
    FE = {nm: np.full((T, N), np.nan) for nm in names}
    for j, sym in enumerate(syms):
        d = per[sym]
        pos = {t: i for i, t in enumerate(d["ts"].tolist())}
        idx = np.array([pos.get(int(t), -1) for t in grid])
        m = idx >= 0
        C[m, j] = d["close"][idx[m]]
        for nm in names:
            FE[nm][m, j] = d["feats"][nm][idx[m]]
    return grid, syms, C, FE


def metrics_hourly(net, ts_grid, bpd=24):
    day = (ts_grid // 86_400_000)
    g = pd.Series(net, index=day).groupby(level=0).sum()
    y = g.to_numpy()
    if len(y) < 40 or y.std() == 0:
        return {}
    sr = float(y.mean() / y.std() * np.sqrt(365))
    t, mu = H.nw_t(y, lags=10)
    eq = np.cumsum(y)
    return {"sr": sr, "nw_t": t, "ret_ann": float(mu * 365), "mdd": float(np.max(np.maximum.accumulate(eq) - eq)),
            "days": int(len(y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--reb_h", type=int, default=24)
    ap.add_argument("--cost", type=float, default=6.5)
    args = ap.parse_args()
    grid, syms, C, FE = build()
    T, N = C.shape
    print("grid", T, "x", N, pd.to_datetime(grid[0], unit="ms"), "..", pd.to_datetime(grid[-1], unit="ms"), flush=True)
    is_end = int(np.searchsorted(grid, H.IS_END_MS, "left"))
    xr = np.full((T, N), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        xr[1:] = C[1:] / C[:-1] - 1.0
    U = np.isfinite(C)
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "reb_h": args.reb_h, "cost_bps_side": args.cost,
           "is_end": int(is_end), "T": int(T), "N": int(N), "rows": {}}
    for nm, sign in (("avg_size", +1), ("kyle", -1), ("vpin", +1), ("net_ratio", -1), ("ntr_shock", -1)):
        sc = sign * FE[nm]
        for q in (0.2,):
            w = np.zeros((T, N), np.float32)
            for t in range(0, T, args.reb_h):
                m = U[t] & np.isfinite(sc[t])
                if m.sum() < 15:
                    continue
                row = np.where(m, sc[t], np.nan).astype(np.float32)[None, :]
                r = H.cs_rank(row)[0]
                lng = (r >= 0.5 - q) & np.isfinite(r)
                sht = (r <= -0.5 + q) & np.isfinite(r)
                nl, ns = max(lng.sum(), 1), max(sht.sum(), 1)
                if lng.sum() < 3 or sht.sum() < 3:
                    continue
                w[t:t + args.reb_h] = (lng / nl - sht / ns).astype(np.float32) * 0.5
            net = np.zeros(T)
            net[1:] = (w[:-1] * np.nan_to_num(xr[1:])).sum(1)
            dw = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, N), w.dtype))).sum(1)
            net = net - args.cost / 1e4 * np.concatenate([[0.0], dw[:-1]])
            is_m = metrics_hourly(net[:is_end], grid[:is_end])
            ho_m = metrics_hourly(net[is_end:], grid[is_end:])
            turn = float(dw[:is_end].sum() / max(1, is_end) * 24 * 365)
            res["rows"][f"{nm}_{'pos' if sign>0 else 'neg'}"] = {"is": is_m, "holdout": ho_m, "turn_ann": turn}
            print(f"{nm} sign{sign:+d}: IS SR {is_m.get('sr',0):+.2f}(t {is_m.get('nw_t',0):+.1f}, {is_m.get('days')}d) "
                  f"| HO SR {ho_m.get('sr',0):+.2f}(t {ho_m.get('nw_t',0):+.1f}) | turn {turn:.0f}/yr", flush=True)
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expG_flowdollar_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("wrote", js, flush=True)


if __name__ == "__main__":
    main()
