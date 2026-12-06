"""V3 터미널 선별 — IC · NW t · 6폴드 동부호 · 기존 V1 47터미널과의 순위상관 · PIT 4종.

사전 고정 기준(2026-11-17, 이 레인 개시 시점에 고정; 결과를 본 뒤 조정하지 않는다):
  * |t| >= 3 (1h 또는 1d 중 하나)
  * 6폴드 중 5폴드 이상 동부호
  * 기존 V1 47터미널과 |Spearman ρ| < 0.75 (브리프)
  * PIT 4종 통과(자르기·미래교란·워밍업·정렬)
"""
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/opt/v133_evo/src")
# D12: 직접 실행해도 v3ind 레인 태그 아래에서 돈다(mhconfig/validate 를 import 하기 전에).
os.environ["MH_LANE_TAG"] = "v3ind"
from mh import feats as F           # noqa: E402
from mh import mhconfig as C       # noqa: E402
from mh import panel as PN         # noqa: E402
from mh import validate as V       # noqa: E402

BASE = "/opt/v133_evo"
HIST = os.path.join(BASE, "data", "hist")
IND = os.path.join(HIST, "v3ind_feat_1h.npz")
GEO = os.path.join(HIST, "v3ind_geom_1h.npz")
OUT_JSON = os.path.join(BASE, "reports", "v3ind_selection.json")
OUT_MD = os.path.join(BASE, "reports", "v3ind_selection.md")
MS_FROM = 1_677_628_800_000        # 2023-03-01
BAR_MS = 3_600_000
D1 = 24
T_MIN = 3.0
FOLDS = 6
RHO_MAX = 0.75


ALPHA = 0.05              # H3: 후보 x 기간 전체(가족)에 대한 Holm 보정 유의수준


def nw_lag(horizon):
    """겹치는 목표(예측 기간 horizon 봉)의 자기상관을 덮는 Newey-West 지연.
    목표가 horizon 봉 겹치면 IC 열은 약 horizon-1 지연까지 상관이므로 최소 horizon 이상을 쓰고
    (여유 1.5배), 단봉 목표도 기존 5 아래로는 내리지 않는다."""
    return max(5, int(math.ceil(1.5 * max(1, int(horizon)))))


def p_two(t):
    """정규 근사 양측 p (NW t 는 점근 정규)."""
    if t is None or not np.isfinite(t):
        return 1.0
    return float(math.erfc(abs(t) / math.sqrt(2.0)))


def holm_adjust(pvals):
    """{id: p} -> {id: 보정 p}.  Holm 단계 하강(가족 오류율 통제)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, pv) in enumerate(items):
        run = max(run, min(1.0, (m - i) * pv))
        out[k] = run
    return out


def nw_t(x, lag=5):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 30:
        return float("nan"), float("nan"), n
    m, d = x.mean(), x - x.mean()
    s = (d * d).mean()
    for l in range(1, lag + 1):
        s += 2.0 * (1.0 - l / (lag + 1.0)) * (d[l:] * d[:-l]).mean()
    se = math.sqrt(max(s, 0.0) / n)
    return float(m), (float(m / se) if se > 0 else float("nan")), n


def rank_rows(a):
    out = np.full(a.shape, np.nan)
    for i in range(a.shape[0]):
        r = a[i]
        ok = np.isfinite(r)
        if ok.sum() < 5:
            continue
        v = r[ok]
        order = np.argsort(v, kind="mergesort")
        rk = np.empty(len(v))
        rk[order] = np.arange(len(v), dtype=float)
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        if (cnt > 1).any():
            rk = (np.bincount(inv, weights=rk) / cnt)[inv]
        out[i, ok] = rk
    return out


def cs_ic(f, y, mask):
    a = rank_rows(np.where(mask, f, np.nan))
    b = rank_rows(np.where(mask, y, np.nan))
    ok = np.isfinite(a) & np.isfinite(b)
    n = ok.sum(1)
    am = np.where(ok, a, np.nan)
    bm = np.where(ok, b, np.nan)
    am = am - np.nanmean(am, axis=1, keepdims=True)
    bm = bm - np.nanmean(bm, axis=1, keepdims=True)
    num = np.nansum(np.where(ok, am * bm, 0.0), axis=1)
    den = np.sqrt(np.nansum(np.where(ok, am * am, 0.0), axis=1)
                  * np.nansum(np.where(ok, bm * bm, 0.0), axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= 8, num / den, np.nan)


def pooled_spearman(a, b, mask):
    m = mask & np.isfinite(a) & np.isfinite(b)
    if m.sum() < 500:
        return float("nan"), int(m.sum())
    x = a[m].astype(np.float64)
    y = b[m].astype(np.float64)
    rx = rank_rows(x[None, :])[0]
    ry = rank_rows(y[None, :])[0]
    rx = rx - np.nanmean(rx)
    ry = ry - np.nanmean(ry)
    return float(np.nansum(rx * ry) / math.sqrt(np.nansum(rx * rx) * np.nansum(ry * ry))), int(m.sum())


def ic_block(X, Y, U, horizon=1):
    ic = cs_ic(X, Y, U & np.isfinite(Y))
    m, t, n = nw_t(ic, lag=nw_lag(horizon))
    okx = np.nonzero(np.isfinite(ic))[0]
    folds = [float(np.nanmean(ic[pp])) for pp in np.array_split(okx, FOLDS)] if len(okx) >= 60 else []
    pos = int(sum(1 for v in folds if v > 0))
    return dict(ic=m, t=t, n=n, nw_lag=nw_lag(horizon), folds=len([f for f in folds if np.isfinite(f)]), pos=pos,
                fold_vals=[round(f, 5) for f in folds])


MIN_SCREEN_BARS = 90 * 24     # 1h 격자 기준 최소 선별 구간(90일) — 폴드 6개에 각 15일


def screen_bounds(ts, gp_start_idx, ms_from=MS_FROM, buffer=D1 + 1, min_bars=MIN_SCREEN_BARS):
    """D12: 선별 구간 [lo, hi) 은 GP 선택 폴드(``gp_start_idx`` 부터)보다 **앞서고 겹치지 않는다**.
    hi = gp_start_idx - buffer (1d 목표가 GP 구간 가격을 보지 않도록 D1+1 봉 비운다).
    구간이 min_bars 보다 짧으면 선별을 하지 않고 중단한다(fail closed)."""
    ts = np.asarray(ts, np.int64)
    lo = int(np.searchsorted(ts, int(ms_from), side="left"))
    hi = int(gp_start_idx) - int(buffer)
    if hi - lo < min_bars:
        raise SystemExit(
            f"선별 구간 부족: GP 선택 구간 시작 행 {int(gp_start_idx)} 앞에서 사용할 수 있는 봉이 "
            f"{max(0, hi - lo)} 개(< {min_bars}). 선별은 GP 폴드와 겹치지 않는 앞선 구간에서만 하므로 "
            f"중단한다. GP 선택 시작을 늦추려면 mhconfig 의 SELECTION_START_MS 를 정하고 "
            f"validate.regions 가 같은 값을 쓰게 하라(선별·GP 가 같은 경계를 읽어야 한다).")
    return lo, hi


def apply_multiplicity(out):
    """H3/H7: 후보 x 두 기간 전체를 한 가족으로 Holm 보정한다.  기존 |t|>=3 은 그대로 필요조건이고
    (느슨해지지 않는다), 보정 p 가 ALPHA 를 넘으면 탈락한다.  선별에 쓴 검정 수를 ``n_screen_trials`` 로
    남겨 시행 원장 요청(lane.py 가 읽는다)에 쓴다."""
    pv = {}
    for k, d in out["terminals"].items():
        for hz in ("h1", "d1"):
            pv[(k, hz)] = p_two(d[hz]["t"])
    adj = holm_adjust(pv)
    for k, d in out["terminals"].items():
        d["p_adj_h1"] = adj[(k, "h1")]
        d["p_adj_d1"] = adj[(k, "d1")]
        d["p_adj_min"] = min(d["p_adj_h1"], d["p_adj_d1"])
        d["pass_t"] = bool(d["pass_t_raw"] and d["p_adj_min"] <= ALPHA)
        d["pass_all"] = False
    out["n_screen_trials"] = int(len(pv))
    out["multiplicity"] = dict(method="holm", family=len(pv), alpha=ALPHA, nw_lag_h1=nw_lag(1),
                               nw_lag_d1=nw_lag(D1))
    out["screen_window_note"] = ("D12: 선별 구간은 GP 선택 폴드보다 앞서고 겹치지 않는다(window 필드 참조). "
                                 "검정 수(n_screen_trials)는 그래도 시행 원장에 가산한다.")
    return out


def align_to_panel(z, ts, names, prefix="v3"):
    """피처 npz -> 패널 격자(ts)·종목 이름(names)에 맞춘 {피처: (len(ts), len(names)) float32}.

    H6: 행은 ts(searchsorted), 열은 **종목 이름**으로 맞춘다(lane._align_feats 와 같은 규칙).
    위치 인덱스(``zi[k][lo:hi][:, gi]``)로 붙이면 패널이 재생성되어 행이 늘거나 종목 순서가 바뀔 때
    피처가 다른 종목·다른 시각에 조용히 붙는다.  lane.py 는 import 시 환경변수를 바꾸므로 여기서
    복제해 쓴다.  -> (feats, covered_cols: 값이 채워질 수 있는 패널 열 번호, info)"""
    src_syms = [str(x) for x in z["symbols"]]
    if len(set(src_syms)) != len(src_syms):
        raise ValueError("피처 파일 종목 이름이 중복이다")
    src_ts = np.asarray(z["ts"], np.int64).reshape(-1)
    if len(src_ts) > 1 and np.any(np.diff(src_ts) <= 0):
        raise ValueError("피처 ts 가 단조증가가 아니다")
    pn = np.asarray(ts, np.int64).reshape(-1)
    pos = np.searchsorted(pn, src_ts, side="left")
    okp = pos < len(pn)
    pos = np.where(okp, pos, 0)
    okp &= pn[pos] == src_ts
    rows = np.nonzero(okp)[0]
    dst = pos[rows]
    where = {nm: i for i, nm in enumerate(src_syms)}
    cmap = np.array([where.get(nm, -1) for nm in names], np.int64)
    if "cols" in z.files:                      # 값이 실제로 채워진 소스 열만
        filled = np.zeros(len(src_syms), bool)
        filled[np.asarray(z["cols"], np.int64).reshape(-1)] = True
        cmap = np.where((cmap >= 0) & filled[np.maximum(cmap, 0)], cmap, -1)
    tgt = np.nonzero(cmap >= 0)[0]
    feats = {}
    for k in z.files:
        if not k.startswith(prefix):
            continue
        src = z[k]
        if src.ndim != 2 or src.shape[0] != len(src_ts) or src.shape[1] != len(src_syms):
            raise ValueError(f"{k}: 소스 모양 {src.shape} 가 ts {len(src_ts)} · symbols {len(src_syms)} 와 맞지 않는다")
        a = np.full((len(pn), len(names)), np.nan, np.float32)
        if len(rows) and len(tgt):
            a[np.ix_(dst, tgt)] = src[np.ix_(rows, cmap[tgt])]
        feats[k] = a
    return feats, tgt, {"rows": int(len(rows)), "dropped_rows": int(len(src_ts) - len(rows)),
                        "missing_syms": int(np.sum(cmap < 0))}


def main():
    t0 = time.time()
    z = np.load(os.path.join(HIST, "panel_1h.npz"), allow_pickle=False)
    ts = z["ts"].astype(np.int64)
    symbols = [str(s) for s in z["symbols"]]
    arr = {k[2:]: z[k] for k in z.files if k.startswith("a_")}
    p = PN.Panel(ts, symbols, arr, z["liq_rank"], z["age_bars"], spot_first_ms=z["spot_first_ms"])
    # D12: GP 선택 폴드 구간의 시작을 validate/mhconfig API 에서 읽어, 그보다 앞선 겹치지 않는 구간에서만
    # 선별한다.  (홀드아웃·GP 폴드 어느 쪽도 선별에 쓰이지 않는다.)
    if getattr(C, "LANE_TAG", "") != "v3ind":
        raise SystemExit("MH_LANE_TAG=v3ind 가 아니다(mhconfig 가 이미 다른 태그로 import 됨) - 중단")
    s0, _sel_end, _T = V.regions(p)        # 태그가 있으면 저장된 분할 시각 이후, 미해결이면 EpochError(fail closed)
    sel_start_ms = int(getattr(C, "SELECTION_START_MS", 0) or 0)
    if sel_start_ms:
        s0 = max(int(s0), int(np.searchsorted(ts, sel_start_ms, side="left")))
    lo, hi = screen_bounds(ts, s0)
    print(f"선별 구간 [{lo},{hi}) = {hi - lo}봉, GP 선택 시작 행 {s0}", flush=True)

    # ---- feature arrays on the common grid (H6: ts · 종목 이름으로 정렬)
    zi = np.load(IND, allow_pickle=False)
    zg = np.load(GEO, allow_pickle=False)
    Fi, tgt_i, info_i = align_to_panel(zi, ts, symbols)
    Fg, tgt_g, info_g = align_to_panel(zg, ts, symbols)
    gi = np.asarray(sorted(set(tgt_i.tolist())), np.int64)        # 지표 추출이 덮은 패널 열
    X = {k: a[lo:hi][:, gi].astype(np.float32) for k, a in Fi.items()}
    ggi = set(tgt_g.tolist())
    for k, a in Fg.items():
        b = a[lo:hi][:, gi].astype(np.float32)
        # 지오메트리가 덮지 않는 열은 NaN 으로 둔다(이름 정렬 결과)
        b[:, [j for j, c in enumerate(gi) if int(c) not in ggi]] = np.nan
        X[k] = b
    del Fi, Fg
    cols = [symbols[i] for i in gi]
    Tm, N = X[list(X)[0]].shape
    print(f"특징 {len(X)} · 격자 {Tm}행 · 종목 {N} · 정렬 {info_i} / {info_g}", flush=True)

    Uk = np.stack([p.liq_rank[lo:hi, i] < 50 for i in gi], 1)
    age = np.stack([p.age_bars[lo:hi, i] >= 30 * 24 for i in gi], 1)
    fin = np.stack([np.isfinite(p.a["close"][lo:hi, i]) for i in gi], 1)
    U = Uk & age & fin

    xpx = np.stack([p.a["xpx"][:, i] for i in gi], 1).astype(np.float64)
    lx = np.log(np.where(xpx > 0, xpx, np.nan))
    Y1 = np.full((p.T, N), np.nan)
    Y1[:-1] = lx[1:] - lx[:-1]
    YD = np.full((p.T, N), np.nan)
    YD[:-D1 - 1] = lx[D1 + 1:] - lx[1:-D1]
    Y1h, Y1d = Y1[lo:hi].copy(), YD[lo:hi].copy()
    # 선별 구간 끝 부근 행의 목표는 홀드아웃 구간 가격을 쓴다: 그 행들을 제외한다(봉인 보호).
    Y1h[-1:] = np.nan
    Y1d[-(D1 + 1):] = np.nan

    # ---- base V1 terminals (47) on the same grid
    base = {}
    for nm in list(F.TERMINALS):
        try:
            a = F.terminal(p, nm)[lo:hi][:, gi]
        except Exception:  # noqa: BLE001
            continue
        if np.isfinite(a).sum() < 1000:
            continue
        base[nm] = a.astype(np.float32)
    print(f"기준 터미널 {len(base)} · {time.time()-t0:.0f}s", flush=True)

    sub = np.arange(0, Tm, 4)               # 상관 계산은 4봉 간격 표본(4h)
    out = dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"), rows=int(Tm), cols=int(N),
               window=[int(ts[lo]), int(ts[hi - 1])], criteria=dict(t=T_MIN, folds=FOLDS,
               rho=RHO_MAX, pit=4), terminals={})
    for k in sorted(X):
        d = dict(cov=float(np.isfinite(X[k]).mean()))
        d["h1"] = ic_block(X[k], Y1h, U, horizon=1)
        d["d1"] = ic_block(X[k], Y1d, U, horizon=D1)
        rho = {}
        sub_ok = U[sub]
        for nm, a in base.items():
            r, _cnt = pooled_spearman(X[k][sub], a[sub], sub_ok)
            if np.isfinite(r):
                rho[nm] = round(r, 3)
        top = sorted(rho.items(), key=lambda kv: -abs(kv[1]))[:5]
        d["max_abs_rho"] = float(abs(top[0][1])) if top else None
        d["top_rho"] = top
        d["n_base"] = len(base)
        b1, b2 = d["h1"], d["d1"]
        d["pass_t_raw"] = bool(max(abs(b1["t"]) if np.isfinite(b1["t"]) else 0,
                                   abs(b2["t"]) if np.isfinite(b2["t"]) else 0) >= T_MIN)
        d["pass_t"] = d["pass_t_raw"]            # 아래에서 Holm 보정 결과로 AND 한다
        d["pass_folds"] = bool(max(max(b1["pos"], FOLDS - b1["pos"]) if b1["folds"] == FOLDS else 0,
                                   max(b2["pos"], FOLDS - b2["pos"]) if b2["folds"] == FOLDS else 0) >= 5)
        d["pass_rho"] = bool(d["max_abs_rho"] is None or d["max_abs_rho"] < RHO_MAX)
        d["nonlin_ic_sign"] = int(np.sign(b1["ic"])) if np.isfinite(b1["ic"]) else 0
        d["pit_pass"] = None
        d["pass_all"] = False      # PIT 4종 통과 후 pit.py 가 갱신한다
        out["terminals"][k] = d
        print(f"  {k:16s} cov={d['cov']:.2f} IC1h={b1['ic']:+.4f} t={b1['t']:+.2f} "
              f"pos={b1['pos']}/{b1['folds']} IC1d={b2['ic']:+.4f} t={b2['t']:+.2f} "
              f"rho={d['max_abs_rho']} t_ok={d['pass_t']} f_ok={d['pass_folds']} r_ok={d['pass_rho']}",
              flush=True)
    apply_multiplicity(out)
    json.dump(out, open(OUT_JSON, "w"), indent=1, ensure_ascii=False)
    print(f"저장 {OUT_JSON} · {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
