"""실험 B2 — TERMS_V2 체결 아카이브(flow_60) 피처 IC (탐색적, 홀드아웃 구간 전용).

주의(사전 등록 규율): flowhist 백필이 2026-08-22~11-16 만 덮으므로 표본 전체가
**잠금 홀드아웃 구간**이다. 따라서 이 스캔은 "선택"이 아니라 **서술·탐색**이며,
11-20 TERMS_V2 동결 이후 IS 창이 확보되기 전에는 승격 근거로 쓸 수 없다.
이 사실을 결과 JSON 에 명시한다(Opus 설계검토 2026-11-16 지적 반영).

피처(1h): vpin, 순체결 불균형(net/notional), 대량체결 불균형(bignet/notional),
체결건수 쇼크(log ntr - 30d mean), 평균체결 크기, Kyle λ(일별).
라벨: kline_60 종가 기준 h=1,3시간 선행 로그수익(체결시각 정렬).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/opt/v133_evo/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H  # noqa: E402

FLOW = "/opt/v133_evo/data/hist/flow_60"
KL = "/opt/v133_evo/data/hist/kline_60"
OUT = "/opt/v133_evo/reports"


def load_flow(sym):
    p = os.path.join(FLOW, f"{sym}.parquet")
    if not os.path.exists(p):
        return None
    try:
        f = pd.read_parquet(p)
    except Exception:
        return None
    if not len(f):
        return None
    f = f.sort_values("ts")
    ts = f.ts.to_numpy(np.int64)
    keep = ts < H.H2_START_MS          # H2 봉인
    f = f[keep]
    if len(f) < 200:
        return None
    return f


def load_close(sym):
    p = os.path.join(KL, f"{sym}.parquet")
    if not os.path.exists(p):
        return None
    try:
        k = pd.read_parquet(p, columns=["ts", "close"])
    except Exception:
        return None
    k = k.sort_values("ts")
    return k.ts.to_numpy(np.int64), k.close.to_numpy(np.float64)


def features(f):
    ts = f.ts.to_numpy(np.int64)
    notional = f.notional.to_numpy(np.float64)
    net = f.net.to_numpy(np.float64)
    ntr = f.ntr.to_numpy(np.float64)
    bignet = f.bignet.to_numpy(np.float64)
    vpin = f.vpin.to_numpy(np.float64)
    kyle = f.kyle.to_numpy(np.float64)
    out = {"vpin": vpin}
    with np.errstate(invalid="ignore", divide="ignore"):
        out["net_ratio"] = net / np.where(notional > 0, notional, np.nan)
        out["big_ratio"] = bignet / np.where(notional > 0, notional, np.nan)
        out["ntr"] = np.log(ntr + 1)
        out["avg_size"] = np.log(np.where(ntr > 0, notional / np.where(ntr > 0, ntr, np.nan), np.nan) + 1e-9)
    s = pd.Series(out["ntr"])
    out["ntr_shock"] = (s - s.rolling(720, min_periods=24).mean()).to_numpy()
    out["kyle"] = pd.Series(kyle).ffill().to_numpy()
    return ts, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--max-symbols", type=int, default=80)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(FLOW, "*.parquet")))[:args.max_symbols]
    print("flow files", len(files), flush=True)
    # 1) 시각 격자: flow ts (1h close time) 기준
    per = {}
    tsset = None
    for p in files:
        sym = os.path.basename(p)[:-8]
        f = load_flow(sym)
        if f is None:
            continue
        k = load_close(sym)
        if k is None:
            continue
        ts, feats = features(f)
        kts, kc = k
        j = np.searchsorted(kts, ts)
        ok = (j < len(kts)) & (np.minimum(j, len(kts) - 1) >= 0)
        ok &= np.isin(kts[np.minimum(j, len(kts) - 1)], ts)
        if ok.sum() < 200:
            continue
        per[sym] = {"ts": ts, "close": kc[np.minimum(j, len(kc) - 1)], "feats": feats}
        if tsset is None:
            tsset = set(ts.tolist())
        else:
            tsset |= set(ts.tolist())        # 교집합이 아니라 합집합(종목별 공백 허용)
    syms = sorted(per)
    if len(syms) < 8:
        print("not enough symbols", len(syms)); return
    grid = np.array(sorted(tsset), np.int64)
    print("grid", len(grid), pd.to_datetime(grid[0], unit="ms"), "..", pd.to_datetime(grid[-1], unit="ms"),
          "symbols", len(syms), flush=True)
    names = list(per[syms[0]]["feats"].keys())
    T, N = len(grid), len(syms)
    C = np.full((T, N), np.nan)
    FE = {nm: np.full((T, N), np.nan) for nm in names}
    for j, sym in enumerate(syms):
        d = per[sym]
        pos = {t: i for i, t in enumerate(d["ts"].tolist())}
        idx = np.array([pos.get(int(t), -1) for t in grid])
        m = idx >= 0
        C[m, j] = d["close"][idx[m]]
        for nm in names:
            FE[nm][m, j] = d["feats"][nm][idx[m]]
    rows = []
    # IS(2026-07-18 이전) / HOLDOUT(이후) 분리 — flow 커버리지가 2025-05~11-16 로 늘어 IS가 생겼다
    is_end = int(np.searchsorted(grid, H.IS_END_MS, "left"))
    for h in (1, 3):
        fwd = np.full((T, N), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            fwd[:-h] = C[h:] / C[:-h] - 1.0
        U = np.isfinite(C) & np.isfinite(fwd)
        for nm in names:
            for seg, (a, b) in (("IS", (0, is_end)), ("HOLDOUT", (is_end, T))):
                if b - a < 500:
                    continue
                idx, ic = H.rank_ic(FE[nm], fwd, U, a, b, bpd=24, min_names=8) if False else (None, None)
                # rank_ic 는 집계값만 주므로 구간별로 직접 호출
                st = H.rank_ic(FE[nm], fwd, U, a, b, bpd=24, min_names=8)
                if st["ic"] is None:
                    continue
                rows.append({"feature": nm, "h": h, "seg": seg, **st})
    df = pd.DataFrame(rows).sort_values("t", key=lambda s: -s.abs())
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "coverage": {"start": str(pd.to_datetime(grid[0], unit="ms")),
                        "end": str(pd.to_datetime(grid[-1], unit="ms")),
                        "hours": int(T), "symbols": len(syms)},
           "discipline_note": ("flowhist 1차 백필 완료(2025-05-30~2026-11-16, 60종)로 IS 구간이 생겼다. "
                               "IS/HOLDOUT 분리 보고. 홀드아웃은 이미 B2 1차와 bollinger 후보에서 사용 이력이 있으므로 참고용."),
           "rows": df.to_dict("records")}
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expB2_flow_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(df.head(10).to_string(index=False), flush=True)
    print("wrote", js, flush=True)


if __name__ == "__main__":
    main()
