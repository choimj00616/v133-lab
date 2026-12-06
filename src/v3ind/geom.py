"""채널·기하 3 터미널(사전 정의 그대로) 을 1h 결정 격자에 추출한다.

`vprof_poc_dist` · `ltz1_dist` · `clu_zone_dist_15m` — 2026-11-17 21:00 Opus 합의안의 정의를
그대로 쓰고(파라미터 조정 금지), 격자만 1h 로 바꾼다. 4h 격자 판정(11-17 22:22)과 같은 계약:
PIT1 자르기 · PIT2 미래교란 · PIT3 워밍업 · PIT4 종료시각 정렬.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

BASE = "/opt/v133_evo"
HIST = os.path.join(BASE, "data", "hist")
PANEL = os.path.join(HIST, "panel_1h.npz")
OUT = os.path.join(HIST, "v3ind_geom_1h.npz")
BAR_MS = 3_600_000
MS_FROM = 1_677_628_800_000        # 2023-03-01 (워밍업 확보)
H_MS = 3_600_000
FIB_D = (5, 8, 13, 21, 34, 55, 89, 144, 233)
PIV = 12
EPS = 1e-9


def _bars(sym, kind, cut_ms=None, perturb_ms=None, factor=1.5):
    p = os.path.join(HIST, kind, f"{sym}.parquet")
    if not os.path.exists(p):
        return None
    b = pd.read_parquet(p, columns=["ts", "open", "high", "low", "close", "turnover"])
    t = b.ts.values.astype(np.int64)
    b = b[t >= MS_FROM].reset_index(drop=True)
    if cut_ms is not None:
        b = b[b.ts.values.astype(np.int64) < int(cut_ms)].reset_index(drop=True)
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
    s6 = _rv(lr2, 72, cs)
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
    prev = np.full(len(ts), np.nan)
    m_ = inv >= 1
    prev[m_] = pocs[inv[m_] - 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.log(cl / prev) / s6
    return _sample(end, v, grid)


def term_ltz(sym, grid, **kw):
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
    lr2 = np.nan_to_num(np.diff(np.log(cl), prepend=np.nan) ** 2)
    cs = np.concatenate([[0.0], np.cumsum(lr2)])
    s180 = _rv(lr2, 7.5, cs)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.log(cl / med) / s180
    return _sample(end, v, grid)


def term_zone(sym, grid, **kw):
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
    pivh = np.full(n, np.nan)
    pivl = np.full(n, np.nan)
    win = 2 * PIV + 1
    if n > win:
        from numpy.lib.stride_tricks import sliding_window_view as swv
        hw = swv(hi, win)
        lw = swv(lo, win)
        ish = np.argmax(hw, axis=1) == PIV
        isl = np.argmin(lw, axis=1) == PIV
        idx = np.arange(len(hw)) + PIV
        pivh[idx[ish]] = hi[idx[ish]]
        pivl[idx[isl]] = lo[idx[isl]]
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
    with np.errstate(invalid="ignore", divide="ignore"):
        d_sup = np.log(np.maximum(cl - sup, EPS) + EPS)
        d_res = np.log(np.maximum(res - cl, EPS) + EPS)
        v = (d_res - d_sup) / (19.5 * atr)
    return _sample(ts + 900_000, v, grid)


TERMS = {"v3g_poc": (term_poc, "kline_5"),
         "v3g_ltz": (term_ltz, "kline_60"),
         "v3g_zone": (term_zone, "kline_15")}
_GRID = {}


def w_init(grid):
    _GRID["g"] = grid


def w_one(args):
    sym, i, which = args
    fn = TERMS[which][0]
    try:
        v, used = fn(sym, _GRID["g"])
    except Exception as e:  # noqa: BLE001
        return i, which, None, f"{type(e).__name__}: {e}"[:120]
    return i, which, v, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    t0 = time.time()
    z = np.load(PANEL, allow_pickle=False)
    ts = z["ts"].astype(np.int64)
    symbols = [str(s) for s in z["symbols"]]
    lr = z["liq_rank"]
    keep = np.nonzero((lr < 50).mean(0) > 0.25)[0]
    keep = sorted(set(int(i) for i in keep) | ({symbols.index("BTCUSDT")} if "BTCUSDT" in symbols else set()))
    sel = ts >= MS_FROM
    grid = ts[sel]
    print(f"심볼 {len(keep)} · 격자 {len(grid)}행 {pd.to_datetime(grid[0], unit='ms', utc=True)}~"
          f"{pd.to_datetime(grid[-1], unit='ms', utc=True)}", flush=True)
    jobs = [(symbols[i], i, w) for w in TERMS for i in keep]
    V = {w: np.full((len(grid), len(symbols)), np.nan, np.float32) for w in TERMS}
    errs = []
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers, initializer=w_init, initargs=(grid,)) as pool:
        done = 0
        for i, w, v, e in pool.imap_unordered(w_one, jobs, chunksize=1):
            done += 1
            if e:
                errs.append((symbols[i], w, e))
            if v is not None:
                V[w][:, i] = v.astype(np.float32)
            if done % 30 == 0:
                print(f"  {done}/{len(jobs)} · {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(a.out, ts=grid, symbols=np.array(symbols), cols=np.asarray(keep, np.int32),
                        **V)
    print(f"저장 {a.out} · {time.time()-t0:.0f}s · 오류 {len(errs)}", flush=True)
    for s, w, e in errs[:10]:
        print("  ERR", s, w, e, flush=True)
    json.dump({"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": int(len(grid)),
               "symbols": len(keep), "cov": {k: float(np.isfinite(v).mean()) for k, v in V.items()},
               "errors": errs[:20], "seconds": round(time.time() - t0, 1)},
              open(os.path.join(BASE, "reports", "v3ind_geom.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
