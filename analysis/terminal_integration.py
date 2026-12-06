"""터미널 통합 테스트 — V133 재현 지표 + 채널 + 기하 터미널을 **같은 4h 결정 격자/같은 PIT 계약**으로.

사전 정의(2026-11-17 21:00 Opus 합의, V2.5 후보 3개 · GP 투입은 12-15 판정 이후):
  1) `vprof_poc_dist` : (ln 종가 − ln 전일 POC) / vol_6h.  POC = 전일 5m 봉 50등폭 거래대금 프로파일 최대 빈.
  2) `ltz1_dist`      : ln(종가 / 중앙값(일봉 FIB 15 EMA 리본)) / vol_180h.  (사이트 원 정의의 "미정의 EMA=0"
                        은 상장일 대리변수가 되므로 의도적으로 다르게 둔다 — 사전등록에 적힌 대로)
  3) `clu_zone_dist_15m` : [ln(저항까지 거리+ε) − ln(지지까지 거리+ε)] / (19.5 · RMA(TR, 987)) — 15m 프랙털 존.

통과 기준(사전 고정): |NW t| ≥ 3 · 6폴드 중 5폴드 동부호 · 기존 V1 단일 터미널과 |Spearman ρ| ≤ 0.7 · PIT 테스트 4종.
  PIT1 자르기 불변(원자료를 T에서 자르면 T 이전 값 동일)
  PIT2 미래 교란 불변( T 이후 봉을 ×1.5 로 바꿔도 T 이전 값 동일)
  PIT3 워밍업/NaN(데이터 시작 이전 NaN, 첫 유한값이 요구 워밍업 이후)
  PIT4 정렬(각 격자점이 쓰는 원자료 봉의 종료시각 ≤ 격자점)

V133 재현 지표는 `ind_local.compute(..., ctx={"end_ms": ...})` 로 **같은 PIT 계약**에서 상태를 만들 수 있는지
스모크 테스트한다(전수 516종 재현은 11-19 이후 사전계산 잡의 몫).
읽기 전용: 패널 캐시 load, parquet 읽기, 리포트 2개만 쓴다.
"""
import concurrent.futures as cf
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/opt/v133_evo/src")
from mh import feats as F           # noqa: E402
from mh import mhconfig as C       # noqa: E402
from mh import panel as PN         # noqa: E402

BASE = "/opt/v133_evo"
HIST = os.path.join(BASE, "data", "hist")
OUT_JSON = os.path.join(BASE, "reports", "terminal_integration.json")
OUT_MD = os.path.join(BASE, "reports", "terminal_integration.md")
MS_20231101 = 1_698_796_800_000
MS_FROM = 1_677_628_800_000        # 2023-03-01 (워밍업 확보)
MS_TO = 1_784_500_000_000          # 2026-07-25
H_MS = 3_600_000
FIB_D = (5, 8, 13, 21, 34, 55, 89, 144, 233)      # 일봉 EMA 스팬(>233일은 상장 이력이 없어 233에서 멈춤)
PIV = 12                                            # 15m 프랙털 좌우 폭
WORKERS = int(os.environ.get("TI_WORKERS", "4"))


# ------------------------------------------------------------------ helpers
def _bars(sym, kind, from_ms=MS_FROM, to_ms=MS_TO, cut_ms=None, perturb_ms=None, factor=1.5):
    """cut_ms: 이 시각 이후 봉을 **없앤다**(자르기 PIT).  perturb_ms: 이후 봉 가격을 ×factor(미래 교란 PIT)."""
    p = os.path.join(HIST, kind, f"{sym}.parquet")
    if not os.path.exists(p):
        return None
    b = pd.read_parquet(p, columns=["ts", "open", "high", "low", "close", "turnover"])
    t = b.ts.values.astype(np.int64)
    b = b[(t >= from_ms) & (t < to_ms)].reset_index(drop=True)
    if cut_ms is not None:
        b = b[(b.ts.values.astype(np.int64) < int(cut_ms))].reset_index(drop=True)
    if perturb_ms is not None:
        m = b.ts.values.astype(np.int64) >= int(perturb_ms)
        for col in ("open", "high", "low", "close"):
            b.loc[m, col] = b.loc[m, col] * factor
        b.loc[m, "turnover"] = b.loc[m, "turnover"] * factor * factor
    return b if len(b) else None


def _rv(logret2, w, cs):
    w = max(1, int(round(w)))
    lo = np.maximum(np.arange(len(logret2)) - w + 1, 0)
    v = cs[np.arange(len(logret2)) + 1] - cs[lo]
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.where(np.arange(len(logret2)) + 1 >= w, v, np.nan))


def _sample(end_ms, vals, grid, extra=0.0):
    """각 격자점 이하에서 끝나는 마지막 원자료 봉의 값 + 그 봉의 종료시각(PIT4 검사)."""
    k = np.searchsorted(end_ms + extra, grid, side="right") - 1
    ok = k >= 0
    out = np.full(len(grid), np.nan)
    used_end = np.full(len(grid), -1, np.int64)
    if ok.any():
        kk = np.minimum(k[ok], len(vals) - 1)
        out[ok] = vals[kk]
        used_end[ok] = end_ms[kk]
    return out, used_end


def term_poc(sym, grid, **kw):
    """vprof_poc_dist: 5m 전일 POC 거리 / vol_6h."""
    b = _bars(sym, "kline_5", **kw)
    if b is None or len(b) < 200:
        return None, None
    ts = b.ts.values.astype(np.int64)
    cl = b.close.values.astype(np.float64)
    hi = b.high.values.astype(np.float64)
    lo = b.low.values.astype(np.float64)
    tu = np.nan_to_num(b.turnover.values.astype(np.float64))
    end = ts + 300_000
    lr2 = np.nan_to_num(np.diff(np.log(cl), prepend=np.nan) ** 2)
    cs = np.concatenate([[0.0], np.cumsum(lr2)])
    s6 = _rv(lr2, 72, cs)                                  # 6h = 72 × 5m
    day = ts // 86_400_000
    ud, inv = np.unique(day, return_inverse=True)
    pocs = np.full(len(ud), np.nan)
    for i in range(len(ud) - 1):
        sel = inv == i
        h_, l_, t_ = hi[sel], lo[sel], tu[sel]
        ok = np.isfinite(h_) & np.isfinite(l_)
        if ok.sum() < 3:
            continue
        e = np.linspace(np.nanmin(l_[ok]), np.nanmax(h_[ok]), 51)
        if not np.isfinite(e).all() or e[-1] <= e[0]:
            continue
        ilo = np.clip(np.searchsorted(e, l_[ok], side="right") - 1, 0, 49)
        ihi = np.clip(np.searchsorted(e, h_[ok], side="right") - 1, 0, 49)
        k = ihi - ilo + 1
        tot = int(k.sum())
        if tot <= 0:
            continue
        pos = np.repeat(ilo, k) + (np.arange(tot) - np.repeat(np.cumsum(k) - k, k))
        w = np.repeat(t_[ok] / np.maximum(k, 1), k)
        hist = np.bincount(pos, weights=w, minlength=50)
        if hist.sum() > 0:
            b_i = int(np.argmax(hist))
            pocs[i] = (e[b_i] + e[b_i + 1]) / 2.0
    # 전일 POC: 그 봉이 속한 날의 **전날** POC 를 쓴다(같은 날 POC 는 그 날 뒤 봉을 포함 → 누출).
    prev = np.full(len(ts), np.nan)
    m_ = inv >= 1
    prev[m_] = pocs[inv[m_] - 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.log(cl / prev) / s6
    return _sample(end, v, grid)


def term_ltz(sym, grid, **kw):
    """ltz1_dist: 일봉 FIB EMA 리본 중앙값 거리 / vol_180h (일봉은 1h 에서 집계)."""
    b = _bars(sym, "kline_60", **kw)
    if b is None or len(b) < 400:
        return None, None
    ts = b.ts.values.astype(np.int64)
    g = ts // 86_400_000
    d = pd.DataFrame({"d": g, "close": b.close.values, "high": b.high.values, "low": b.low.values})
    dd = d.groupby("d", as_index=False).agg(close=("close", "last"), high=("high", "max"),
                                            low=("low", "min"))
    end = (dd.d.values + 1) * 86_400_000
    cl = dd.close.values.astype(np.float64)
    rib = np.vstack([pd.Series(cl).ewm(span=s, adjust=False, min_periods=1).mean().values
                     for s in FIB_D])
    med = np.nanmedian(rib, axis=0)
    # vol_180h: 일봉 rv 를 7.5일 창으로 (180h)
    lr2 = np.nan_to_num(np.diff(np.log(cl), prepend=np.nan) ** 2)
    cs = np.concatenate([[0.0], np.cumsum(lr2)])
    s180 = _rv(lr2, 7.5, cs)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.log(cl / med) / s180
    return _sample(end, v, grid)


def term_zone(sym, grid, **kw):
    """clu_zone_dist_15m: 15m 프랙털 지지/저항까지 거리 비 / (19.5 · RMA(TR,987))."""
    b = _bars(sym, "kline_15", **kw)
    if b is None or len(b) < 3000:
        return None, None
    ts = b.ts.values.astype(np.int64)
    cl = b.close.values.astype(np.float64)
    hi = b.high.values.astype(np.float64)
    lo = b.low.values.astype(np.float64)
    pc = np.concatenate([[cl[0]], cl[:-1]])
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - pc), np.abs(lo - pc)))
    tr = np.where(np.isfinite(tr), tr, np.nan)
    atr = pd.Series(tr).ewm(alpha=1.0 / 987, adjust=False, min_periods=50).mean().values
    n = len(ts)
    # 프랙털: 좌우 PIV 봉보다 높은 고점 / 낮은 저점 (확인봉 PIV 개 뒤에 확정)
    pivh = np.full(n, np.nan)
    pivl = np.full(n, np.nan)
    win = 2 * PIV + 1
    if n > win:
        from numpy.lib.stride_tricks import sliding_window_view as swv
        hw = swv(hi, win)
        lw = swv(lo, win)
        ish = np.argmax(hw, axis=1) == PIV
        isl = np.argmin(lw, axis=1) == PIV
        idx = np.arange(len(hw)) + PIV                 # 창 중심 = 확정 봉
        pivh[idx[ish]] = hi[idx[ish]]
        pivl[idx[isl]] = lo[idx[isl]]
    # 확인 지연: 중심봉 + PIV 봉 뒤에야 알 수 있다 → 그 위치로 옮긴다
    ph = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    if n > PIV:
        ph[PIV:] = pivh[:-PIV]
        pl[PIV:] = pivl[:-PIV]
    sup = np.full(n, np.nan)
    res = np.full(n, np.nan)
    cur_s = np.nan
    cur_r = np.nan
    for i in range(n):
        if np.isfinite(pl[i]) and (not np.isfinite(cur_s) or pl[i] <= cl[i]):
            cur_s = pl[i]
        if np.isfinite(ph[i]) and (not np.isfinite(cur_r) or ph[i] >= cl[i]):
            cur_r = ph[i]
        sup[i] = cur_s
        res[i] = cur_r
    eps = 1e-9
    with np.errstate(invalid="ignore", divide="ignore"):
        d_sup = np.log(np.maximum(cl - sup, eps) + eps)
        d_res = np.log(np.maximum(res - cl, eps) + eps)
        v = (d_res - d_sup) / (19.5 * atr)
    end = ts + 900_000
    return _sample(end, v, grid)


TERMS = {"vprof_poc_dist": (term_poc, 24 * 12, "5m"),        # 워밍업: 1일(5m)
         "ltz1_dist": (term_ltz, 233, "1d"),                  # 워밍업: 233일
         "clu_zone_dist_15m": (term_zone, 987, "15m")}        # 워밍업: 987봉(10.3일)


def worker(args):
    sym, grid, which = args
    fn = TERMS[which][0]
    try:
        v, used = fn(sym, grid)
    except Exception as e:  # noqa: BLE001
        print(f"  {sym} {which} failed: {e}", flush=True)
        return sym, which, None, None
    return sym, which, v, used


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
    """격자 전체에서 유한 쌍만 모아 순위 상관(쌍별)."""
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


def pit_tests(which, sym, grid):
    """PIT 4종.  원자료를 자르거나 미래를 교란해 **과거 값이 변하지 않는지** 직접 본다."""
    fn = TERMS[which][0]
    grid = np.asarray(grid, np.int64)
    v_full, used = fn(sym, grid)
    if v_full is None:
        return None
    fin = np.isfinite(v_full)
    if not fin.any():
        return dict(pit1_trunc=False, pit2_future=False, pit3_warmup=-1, pit4_align=False, ok=False)
    res = {}
    # PIT4 정렬: 각 격자점이 쓴 원자료 봉의 종료시각 ≤ 격자점
    res["pit4_align"] = bool(np.all(used[fin] <= grid[fin]))
    # PIT3 워밍업: 첫 유한값이 원자료 시작 + 요구 워밍업 이후
    b0 = _bars(sym, {"vprof_poc_dist": "kline_5", "ltz1_dist": "kline_60",
                     "clu_zone_dist_15m": "kline_15"}[which])
    first_bar = int(b0.ts.values[0]) if b0 is not None and len(b0) else 0
    warm_h = {"vprof_poc_dist": 24.0, "ltz1_dist": 233 * 24.0, "clu_zone_dist_15m": 987 * 0.25}[which]
    first_ok_ms = int(grid[int(np.argmax(fin))])
    res["pit3_warmup_h"] = round((first_ok_ms - first_bar) / H_MS, 1)
    res["pit3_ok"] = bool(first_ok_ms >= first_bar + 0.9 * warm_h * H_MS)
    # PIT1 자르기: 원자료를 격자 중간에서 자르고 다시 계산 → 그 이전 값 동일
    cut = int(grid[len(grid) // 2])
    v_cut, _ = fn(sym, grid, cut_ms=cut)
    ok1 = v_cut is not None and bool(np.allclose(v_full[grid < cut], v_cut[grid < cut], equal_nan=True))
    res["pit1_trunc"] = bool(ok1)
    # PIT2 미래 교란: 자른 시점 이후 봉 가격 ×1.5 → 그 이전 값 동일
    v_per, _ = fn(sym, grid, perturb_ms=cut)
    ok2 = v_per is not None and bool(np.allclose(v_full[grid < cut], v_per[grid < cut], equal_nan=True))
    res["pit2_future"] = bool(ok2)
    res["ok"] = bool(res["pit1_trunc"] and res["pit2_future"] and res["pit3_ok"] and res["pit4_align"])
    return res


def main():
    t0 = time.time()
    p = PN.load()
    if p is None:
        raise SystemExit("no 4h panel cache")
    sel = (p.ts >= MS_20231101) & (p.ts < C.HOLDOUT_START_MS)
    lo, hi = int(np.nonzero(sel)[0][0]), int(np.nonzero(sel)[0][-1]) + 1
    grid = np.asarray(p.ts[lo:hi], np.int64)
    U = p.universe(50)[lo:hi]
    T, N = hi - lo, p.N
    print(f"격자 {T}바 · 종목 {N} · 유니버스 평균 {U.sum(1).mean():.1f}종", flush=True)

    xpx = np.asarray(p.a["xpx"], np.float64)
    lx = np.log(np.where(xpx > 0, xpx, np.nan))
    d4 = np.full((p.T, N), np.nan)
    d4[:-1] = lx[1:] - lx[:-1]
    d1 = np.full((p.T, N), np.nan)
    d1[:-6] = lx[6:] - lx[:-6]
    Y4 = d4[lo:hi]
    Y1 = d1[lo:hi]

    resid = U.mean(0)
    syms = [p.symbols[j] for j in np.nonzero(resid > 0)[0]]
    jobs = [(s, grid, w) for w in TERMS for s in syms]
    print(f"터미널 계산 {len(jobs)}건 (종목 {len(syms)} × 터미널 3), workers={WORKERS}", flush=True)
    V = {w: np.full((T, N), np.nan, np.float32) for w in TERMS}
    USED = {w: np.full((T, N), -1, np.int64) for w in TERMS}
    idx_of = {s: j for j, s in enumerate(p.symbols)}
    done = 0
    with cf.ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for sym, which, v, used in ex.map(worker, jobs, chunksize=1):
            done += 1
            if v is not None:
                V[which][:, idx_of[sym]] = v
                if used is not None:
                    USED[which][:, idx_of[sym]] = used
            if done % 40 == 0:
                print(f"  {done}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)

    out = dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"), T=int(T), symbols=len(syms),
               window=[int(grid[0]), int(grid[-1])], terms={})
    for w in TERMS:
        v = V[w]
        cov = np.isfinite(v).mean()
        ics = {}
        for tname, Y in (("4h", Y4), ("1d", Y1)):
            ic = cs_ic(v, Y, U & np.isfinite(Y))
            m, t, n = nw_t(ic)
            folds = []
            okx = np.nonzero(np.isfinite(ic))[0]
            if len(okx) >= 60:
                folds = [float(np.nanmean(ic[pp])) for pp in np.array_split(okx, 6)]
            ics[tname] = dict(ic=m, t=t, n=n, folds=folds,
                              fold_pos=int(sum(1 for x in folds if x > 0)))
        out["terms"][w] = dict(cov=float(cov), ic=ics)

    # 기존 V1 터미널 47개와의 순위 상관
    names = list(F.TERMINALS)          # dict name -> (fn, islands)
    print(f"기존 V1 터미널 {len(names)}개와 상관 계산", flush=True)
    base = {}
    for nm in names:
        try:
            a = F.terminal(p, nm)[lo:hi]
        except Exception:  # noqa: BLE001
            continue
        if np.isfinite(a).sum() < 1000:
            continue
        base[nm] = a
    for w in TERMS:
        rho = {}
        for nm, a in base.items():
            r, cnt = pooled_spearman(V[w], a, U)
            if np.isfinite(r):
                rho[nm] = round(r, 3)
        top = sorted(rho.items(), key=lambda kv: -abs(kv[1]))[:8]
        out["terms"][w]["max_abs_rho"] = float(abs(top[0][1])) if top else None
        out["terms"][w]["top_rho"] = top
        out["terms"][w]["n_base"] = len(base)

    # PIT 4종: 대표 종목 3개
    rep = [s for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT") if s in idx_of] or syms[:3]
    for w in TERMS:
        res = []
        for s in rep:
            r = pit_tests(w, s, grid)
            if r:
                res.append(r)
        out["terms"][w]["pit"] = res
        out["terms"][w]["pit_pass"] = bool(res) and all(r["ok"] for r in res)

    # 판정
    for w, d in out["terms"].items():
        best = max(d["ic"]["4h"]["t"] if np.isfinite(d["ic"]["4h"]["t"]) else 0,
                   d["ic"]["1d"]["t"] if np.isfinite(d["ic"]["1d"]["t"]) else 0,
                   key=abs)
        d["pass_t"] = bool(abs(best) >= 3.0)
        # 동부호 폴드 수(음의 IC 터미널이면 부호가 반대이므로 양방향으로 센다)
        d["pass_folds"] = bool(max(max(d["ic"][t]["fold_pos"], 6 - d["ic"][t]["fold_pos"])
                                   for t in ("4h", "1d")) >= 5)
        d["pass_rho"] = bool(d["max_abs_rho"] is None or d["max_abs_rho"] <= 0.7)
        d["pass_all"] = bool(d["pass_t"] and d["pass_folds"] and d["pass_rho"] and d["pit_pass"])

    # V133 재현 지표 스모크 (ind_local, PIT end_ms)
    smoke = []
    try:
        sys.path.insert(0, "/opt/v133/v133_repo/server")
        from ind_local.registry_g1 import compute as g1c, REGISTRY as G1R
        from ind_local.registry_g2 import REGISTRY as G2R
        from ind_local.registry_g3 import REGISTRY as G3R
        have = sorted(set(G1R) | set(G2R) | set(G3R))
        out["ind_local"] = dict(n_modules=len(have), ids=have[:60])
        for ind in ("bb_multi", "liner", "ult_ltzone"):
            for s in ("BTC", "ETH"):
                for end_ms in (int(grid[-200]), int(grid[-20])):
                    try:
                        pl = g1c(ind, s, "240", ctx={"end_ms": end_ms})
                        ok = isinstance(pl, dict) and bool(pl.get("lines") or pl.get("boxes")
                                                          or pl.get("labels"))
                        smoke.append(dict(ind=ind, sym=s, end_ms=end_ms, ok=ok))
                    except Exception as e:  # noqa: BLE001
                        smoke.append(dict(ind=ind, sym=s, end_ms=end_ms, ok=False, err=str(e)[:120]))
    except Exception as e:  # noqa: BLE001
        out["ind_local"] = dict(error=str(e)[:200])
    out["ind_local_smoke"] = smoke
    np.savez_compressed(os.path.join(BASE, "reports", "terminal_features.npz"),
                        ts=grid, symbols=np.array(list(p.symbols)), U=U,
                        Y4=Y4.astype(np.float32), Y1=Y1.astype(np.float32),
                        **{w: V[w].astype(np.float32) for w in TERMS})
    out["seconds"] = round(time.time() - t0, 1)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    L = ["# 터미널 통합 테스트 — V133 재현 + 채널 + 기하 (4h 결정 격자)", "",
         f"생성 {out['generated']} · 격자 {T}바({pd.to_datetime(grid[0], unit='ms', utc=True)}~"
         f"{pd.to_datetime(grid[-1], unit='ms', utc=True)}) · PIT top50", "",
         "| 터미널 | 커버리지 | IC(4h) | t | 폴드+ | IC(1d) | t | 최대 |ρ| (기존 47) | PIT 4종 | 판정 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for w, d in out["terms"].items():
        i4, i1 = d["ic"]["4h"], d["ic"]["1d"]
        L.append(f"| `{w}` | {d['cov']:.2f} | {i4['ic']:+.4f} | {i4['t']:+.2f} | {i4['fold_pos']}/6 | "
                 f"{i1['ic']:+.4f} | {i1['t']:+.2f} | "
                 f"{('—' if d['max_abs_rho'] is None else format(d['max_abs_rho'], '.2f'))} | "
                 f"{'통과' if d['pit_pass'] else '실패'} | {'**통과**' if d['pass_all'] else '-'} |")
    L += ["", "기준: |t|≥3 · 5/6 폴드 동부호 · |ρ|≤0.7 · PIT 4종. 미달 시 GP 투입 금지, 결과 본 뒤 파라미터 조정 금지.", ""]
    for w, d in out["terms"].items():
        L.append(f"- `{w}` 최대 상관: " + ", ".join(f"{k} ρ={v:+.2f}" for k, v in d["top_rho"][:5]))
    if smoke:
        okc = sum(1 for s in smoke if s.get("ok"))
        L += ["", f"**V133 재현(ind_local) 스모크**: {okc}/{len(smoke)} 호출 성공, "
                  f"모듈 {out.get('ind_local', {}).get('n_modules', '?')}종. "
                  f"PIT 는 `ctx={{'end_ms': ...}}` 로 격자점마다 고정(전수 516종은 11-19 사전계산 잡)."]
    with open(OUT_MD, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:12]), flush=True)
    print(f"saved {OUT_MD} ({out['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
