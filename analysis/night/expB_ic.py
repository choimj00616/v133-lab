"""실험 B — 5TF 피처 IC·알파 전수 스캔 (벡터화 Rank IC, IS/HOLDOUT 분리).

피처: mh V1 터미널 상당(모멘텀·변동·펀딩·OI·유동성) + 채널 위치 + 기하(추세 직선성·압축·캔들·피벗).
측정: 횡단면 Rank IC (h=1, h=6봉 선행수익; 5m은 skip-1 라벨 추가) → 일별 평균 → NW t.
판정: BH(벤자미니-호흐버그)와 BY(벤자미니-예쿠티엘리) 임계 동시 보고. 홀드아웃은 IS에서 |t|≥3 인 피처만 1회 확인.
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


def rowrank(x):
    m = np.isfinite(x)
    xf = np.where(m, x, np.inf)
    o = np.argsort(xf, axis=1, kind="stable")
    r = np.empty(x.shape, np.float32)
    np.put_along_axis(r, o, np.broadcast_to(np.arange(1, x.shape[1] + 1, dtype=np.float32), x.shape), axis=1)
    return r, m


def ic_series(feat, fwd, U, r0, r1, step=1, min_names=15):
    """행별 Rank IC (벡터화).  반환: (행 인덱스, ic)."""
    idx, ics = [], []
    for a in range(r0, r1, max(1, step * 500)):
        b = min(a + 500 * max(1, step), r1)
        for s in range(0, b - a, step):
            pass
        sl = slice(a, b, step)
        F = feat[sl]
        Y = fwd[sl]
        M = U[sl] & np.isfinite(F) & np.isfinite(Y)
        cnt = M.sum(1)
        rf, mf = rowrank(np.where(M, F, np.nan))
        ry, my = rowrank(np.where(M, Y, np.nan))
        n = np.maximum(cnt, 1).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            m1 = (rf * M).sum(1) / n
            m2 = (ry * M).sum(1) / n
            df_ = np.where(M, rf - m1[:, None], 0.0)
            dy_ = np.where(M, ry - m2[:, None], 0.0)
            cov = (df_ * dy_).sum(1) / n
            sx = np.sqrt((df_ * df_).sum(1) / n)
            sy = np.sqrt((dy_ * dy_).sum(1) / n)
            ic = cov / np.maximum(sx * sy, 1e-12)
        ok = (cnt >= min_names) & np.isfinite(ic)
        rows = np.arange(a, b, step)[ok]
        idx.extend(rows.tolist())
        ics.extend(ic[ok].tolist())
    return np.array(idx, dtype=np.int64), np.array(ics, dtype=np.float64)


def ic_stats(p, feat, fwd, U, r0, r1):
    idx, ic = ic_series(feat, fwd, U, r0, r1)
    if len(ic) < 60:
        return {"ic": None, "t": 0.0, "n": int(len(ic)), "n_days": 0}
    d = pd.Series(ic, index=idx // p.bpd).groupby(level=0).mean().to_numpy()
    t, mu = H.nw_t(d, lags=max(5, int(np.sqrt(len(d)))))
    return {"ic": float(np.mean(ic)), "ic_daily": float(mu), "t": t, "n": int(len(ic)),
            "n_days": int(len(d)), "hit": float((ic > 0).mean())}


def feature_set(p):
    """피처 이름 → (T,N) 배열.  모든 값은 bar t 종가까지의 정보."""
    close = p.close.astype(np.float64)
    high = p.high.astype(np.float64)
    low = p.low.astype(np.float64)
    logc = np.log(np.where(close > 0, close, np.nan))
    out = {}
    b = p.bars
    # --- 모멘텀 / 역모멘텀
    for h in (1, 24, 168, 720):
        out[f"ret_{h}h"] = H.logret(close, b(h))
    out["ret_1bar"] = H.logret(close, 1)
    # --- 변동성
    rv = np.maximum(p.rv.astype(np.float64), 1e-12)
    out["vol_24h"] = np.sqrt(H.roll_sum(rv, b(24)))
    out["vol_ratio"] = np.log(np.sqrt(H.roll_sum(rv, b(24))) / np.sqrt(H.roll_sum(rv, b(720))))
    out["range_24h"] = H.roll_mean(np.log(high / low), b(24))
    w7 = max(8, b(168))
    out["skew_7d"] = pd.DataFrame(H.logret(close, 1)).rolling(w7, min_periods=max(5, w7 // 2)).skew().to_numpy()
    out["updown_7d"] = H.roll_mean(np.sign(np.nan_to_num(H.logret(close, 1))), b(168))
    # --- 펀딩 / OI / 프리미엄
    out["fund_last"] = p.fund_last.astype(np.float64)
    out["fund_1d"] = H.roll_mean(p.fund.astype(np.float64), b(24))
    out["oi_chg_1d"] = H.logret(p.oi.astype(np.float64), b(24))
    out["prem"] = p.prem.astype(np.float64)
    # --- 유동성
    out["size"] = np.log(H.roll_mean(p.turnover.astype(np.float64), b(720)) + 1)
    out["amihud"] = H.roll_mean(np.abs(H.logret(close, 1)) / (p.turnover.astype(np.float64) + 1), b(168))
    # --- 채널 위치 (다중 룩백)
    for Nh in (24, 168):
        N = b(Nh)
        ch = feas.donchian(high, low, close, N)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"don_pos_{Nh}h"] = (close - ch["mid"]) / np.where(ch["up"] - ch["dn"] > 0, ch["up"] - ch["dn"], np.nan)
        kc = feas.keltner(high, low, close, N, 2.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"kelt_pos_{Nh}h"] = (close - kc["mid"]) / np.where(kc["up"] - kc["dn"] > 0, kc["up"] - kc["dn"], np.nan)
    bb = feas.bollinger(close, b(168), 2.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["bb_pos"] = (close - bb["mid"]) / np.where(bb["up"] - bb["dn"] > 0, bb["up"] - bb["dn"], np.nan)
    out["bb_width"] = bb["width"]
    out["squeeze"] = feas.squeeze(bb["width"], W=max(20, b(168)), q=0.25)
    # --- 기하
    g = feas.geometry(high, low, close, b(168))
    out.update(g)
    return out


def bh_by(pvals, q=0.05):
    """BH 와 BY 임계값(보수적, 상관 강한 피처용)."""
    p = np.sort(np.asarray([x if np.isfinite(x) else 1.0 for x in pvals]))
    m = len(p)
    hm = np.sum(1.0 / np.arange(1, m + 1))
    out = {}
    for name, mult in (("BH", 1.0), ("BY", hm)):
        k = np.arange(1, m + 1)
        thr = q * k / (m * mult)
        ok = p <= thr
        out[name] = float(p[ok].max()) if ok.any() else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", required=True)
    ap.add_argument("--out", default="/opt/v133_evo/reports")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--univ", type=int, default=150)
    ap.add_argument("--horizons", default="1,6")
    args = ap.parse_args()
    p = H.P(args.tf)
    is0, is1, ho0, ho1 = p.regions(1680.0)
    U = p.univ(args.univ)
    hs = [int(x) for x in args.horizons.split(",")]
    print(f"[{args.tf}] T={p.T} N={p.N} IS=[{is0},{is1}) HO=[{ho0},{ho1}) "
          f"UNIV={args.univ} horizons={hs}", flush=True)
    t0 = time.time()
    F = feature_set(p)
    print(f"[{args.tf}] {len(F)} features built in {time.time()-t0:.0f}s", flush=True)
    xpx = p.xpx.astype(np.float64)
    rows = []
    labels = [("fwd", None)]
    if args.tf == "5m":                       # 호가 반등(bid-ask bounce) 점검용 skip-1 라벨(h≥2 만)
        labels.append(("skip1", "skip"))
    for h in hs:
        fwd = H.fwd_ret(xpx, h)
        skip = np.full(xpx.shape, np.nan)
        if args.tf == "5m" and h < len(xpx) - 1:
            skip[:-h] = xpx[h:] / xpx[1:len(xpx) - h + 1] - 1.0     # t+1 → t+h
        for lab, kind in labels:
            if lab == "skip1" and h < 2:
                continue                      # h=1 skip 라벨은 항등적으로 0 → 잡음 상관이 된다
            lab_fwd = skip if kind == "skip" else fwd
            if np.nanstd(lab_fwd) <= 1e-12:
                continue
            for name, arr in F.items():
                st = ic_stats(p, arr, lab_fwd, U, is0, is1)
                if st["ic"] is None:
                    continue
                rows.append({"tf": args.tf, "feature": name, "h": h, "label": lab, **st})
    if not rows:
        print("no rows"); return
    df = pd.DataFrame(rows)
    # p 값: t → 양측 정규근사
    from math import erfc, sqrt
    df["p"] = [erfc(abs(t) / sqrt(2)) for t in df["t"]]
    thr = bh_by(df["p"].tolist(), q=0.05)
    # 방향 일관성: IS 부호와 홀드아웃 부호(IS |t|≥3 만 홀드아웃 확인 = 읽기 최소화)
    conf = []
    for _, r in df.sort_values("t", key=lambda s: -s.abs()).iterrows():
        if abs(r["t"]) < 3.0:
            continue
        fwd = H.fwd_ret(p.xpx.astype(np.float64), int(r["h"]))
        if r.get("label") == "skip1":
            fwd = np.full_like(fwd, np.nan)
            hh = int(r["h"])
            fwd[:-hh] = p.xpx[hh:] / p.xpx[1:len(p.xpx) - hh + 1] - 1.0
        st = ic_stats(p, F[r["feature"]], fwd, U, ho0, ho1)
        conf.append({"tf": r["tf"], "feature": r["feature"], "h": int(r["h"]), "label": r.get("label", "fwd"),
                     "is_ic": r["ic"], "is_t": r["t"], "ho_ic": st["ic"], "ho_t": st["t"],
                     "same_sign": bool(st["ic"] is not None and np.sign(st["ic"]) == np.sign(r["ic"]))})
    out = {"tf": args.tf, "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "n_features": len(F), "n_trials": int(len(df)),
           "is0": int(is0), "is1": int(is1), "ho0": int(ho0), "ho1": int(ho1), "univ": args.univ,
           "thresholds": thr, "rows": df.sort_values("t", key=lambda s: -s.abs()).to_dict("records"),
           "holdout_confirmation": conf}
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expB_{args.tf}_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(f"[{args.tf}] wrote {js} trials={len(df)} BH={thr['BH']:.2e} BY={thr['BY']:.2e} "
          f"({time.time()-t0:.0f}s)", flush=True)
    top = df.iloc[0]
    print(df[["feature", "h", "ic", "t"]].head(8).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
