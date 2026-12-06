"""실험 G2 — 체결 피처의 유동성 중립화 후 달러 롱숏 (avg_size, kyle).

G에서 IC와 달러 부호가 갈린 원인이 유동성(규모) 요인이라면, 유동성 5구간 안에서
순위를 매기는 중립화로 달러 손실이 사라져야 한다.
"""
import sys
import os
import json
import numpy as np
import pandas as pd

sys.path.insert(0, "/opt/v133_evo/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H  # noqa: E402
import expG_flowdollar as G  # noqa: E402

OUT = "/opt/v133_evo/reports"


def bucket_rank(x, b, k_buckets=5):
    out = np.full(x.shape, np.nan, np.float32)
    for k in range(k_buckets):
        m = (b == k) & np.isfinite(x)
        if m.sum() < 3:
            continue
        r = H.cs_rank(np.where(m, x, np.nan)[None, :])[0]
        out[m] = r[m]
    return out


def main():
    grid, syms, C, FE = G.build()
    T, N = C.shape
    xr = np.full((T, N), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        xr[1:] = C[1:] / C[:-1] - 1.0
    U = np.isfinite(C)
    is_end = int(np.searchsorted(grid, H.IS_END_MS, "left"))
    size = pd.DataFrame(np.nan_to_num(FE["avg_size"])).rolling(720, min_periods=24).mean().to_numpy()
    buck = np.full((T, N), -1, np.int32)
    for t in range(0, T, 24):
        m = np.isfinite(size[t])
        if m.sum() < 10:
            continue
        r = H.cs_rank(np.where(m, size[t], np.nan)[None, :].astype(np.float32))[0]
        buck[t:t + 24] = np.where(m, np.clip(((np.nan_to_num(r) + 0.5) * 5).astype(int), 0, 4), -1)
    res = {"generated": pd.Timestamp.utcnow().isoformat(), "note": "유동성 5구간 중립화 후 달러 롱숏"}
    for nm, sign in (("avg_size", +1), ("kyle", -1)):
        for label in ("raw", "liq_neutral"):
            w = np.zeros((T, N), np.float32)
            for t in range(0, T, 24):
                m = U[t] & np.isfinite(FE[nm][t])
                if m.sum() < 20:
                    continue
                s = np.where(m, sign * FE[nm][t], np.nan)
                if label == "liq_neutral":
                    s = bucket_rank(s, buck[t])
                r = H.cs_rank(s[None, :].astype(np.float32))[0]
                lng = (r >= 0.3) & np.isfinite(r)
                sht = (r <= -0.3) & np.isfinite(r)
                if lng.sum() < 3 or sht.sum() < 3:
                    continue
                w[t:t + 24] = (lng / max(lng.sum(), 1) - sht / max(sht.sum(), 1)).astype(np.float32) * 0.5
            net = np.zeros(T)
            net[1:] = (w[:-1] * np.nan_to_num(xr[1:])).sum(1)
            dw = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, N), w.dtype))).sum(1)
            net = net - 6.5 / 1e4 * np.concatenate([[0.0], dw[:-1]])
            a = G.metrics_hourly(net[:is_end], grid[:is_end])
            b = G.metrics_hourly(net[is_end:], grid[is_end:])
            res[f"{nm}_{label}"] = {"is": a, "holdout": b}
            print(f"{nm:9s} {label:12s} IS SR {a.get('sr',0):+.2f}(t {a.get('nw_t',0):+.1f}, {a.get('days')}d) | "
                  f"HO SR {b.get('sr',0):+.2f}(t {b.get('nw_t',0):+.1f})", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "night_expG2_neutral_v1.json"), "w"), ensure_ascii=False, indent=1, default=float)
    print("wrote")


if __name__ == "__main__":
    main()
