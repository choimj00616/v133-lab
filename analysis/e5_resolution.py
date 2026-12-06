"""E5 — 사용자 가설 "지표는 최소 5분봉부터 신뢰도가 생긴다"의 직접 검정.

설계(2026-11-17 21:00 Opus 합의, 사전 고정):
  지표 3종 × 해상도 4개(5m/15m/1h/4h). 결정은 4h 격자, 타깃은 4h·1d 전방 수익의 횡단면 순위.
  구간: 2023-11-01 ~ 2026-07-18(=HOLDOUT_START, 잠금 홀드아웃 제외), 유니버스 PIT top50(liq_rank<50, 상장 30일+).
  판정: ΔIC(5m−1h) 의 Newey-West t ≥ 2.64 이고 6폴드 중 5폴드 동부호 인 지표가 **2종 이상**이면 5m 우위.

지표 정의(시간 창 고정, 해상도만 변경 — 같은 대상을 더 촘촘히 표본)
  1) `poc_dist`   : ln(종가 / 전일 POC) / σ6h.  POC = 전일(UTC 24h) 봉의 50등폭 가격 프로파일에서
                    거래대금 최대 빈의 중심. 각 봉의 거래대금은 그 봉의 [저가, 고가] 가 걸치는 빈에 균등분배
                    (사이트 vprof 의 approx=1 과 같은 근사).
  2) `fibr_dist`  : ln(종가 / 중앙값(EMA 리본)) / σ180h. 리본 = 15개 EMA, 스팬(h) =
                    (12,24,48,72,120,168,240,360,504,720,1080,1560,2160,3000,4200) → 해상도별 봉 수로 환산.
  3) `zz_dist`    : (종가 − 마지막 지그재그 피벗) / 피벗, ÷ σ12h. 지그재그는 σ12h 의 1.0배 역전으로 피벗 갱신.
  σW = sqrt(직전 W시간 로그수익률 제곱합) — W시간을 해상도별 봉 수로 환산(같은 시간 창).

읽기 전용: 패널 캐시는 `PN.load`(저장 없음), parquet 만 읽고 아무것도 쓰지 않는다(리포트 2개만).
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
from mh import mhconfig as C          # noqa: E402
from mh import panel as PN            # noqa: E402

BASE = "/opt/v133_evo"
WORKERS = int(os.environ.get("E5_WORKERS", "4"))
MIN_RESIDENCY = 0.05                   # 선택구간에서 PIT top50 에 5% 이상 머문 종목만 계산(계산 예산)

HIST = os.path.join(BASE, "data", "hist")
OUT_JSON = os.path.join(BASE, "reports", "e5_resolution.json")
OUT_MD = os.path.join(BASE, "reports", "e5_resolution.md")
MS_20231101 = 1_698_796_800_000
H_MS = 3_600_000
RES = {"5m": 5, "15m": 15, "1h": 60, "4h": 240}          # 분
FIB_H = (12, 24, 48, 72, 120, 168, 240, 360, 504, 720, 1080, 1560, 2160, 3000, 4200)
POC_BINS = 50


# ---------------------------------------------------------------- indicators
def _sigma(logret2, hours, bar_h, cs):
    """직전 W시간 실현변동: sqrt(Σ r²), 봉 수 = hours/bar_h."""
    w = max(1, int(round(hours / bar_h)))
    lo = np.maximum(np.arange(len(logret2)) - w + 1, 0)
    v = cs[np.arange(len(logret2)) + 1] - cs[lo]
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.where(np.arange(len(logret2)) + 1 >= w, v, np.nan))


def poc_of_day(high, low, turn, edges):
    """하루치 봉 → 50등폭 프로파일(각 봉 거래대금을 [저가,고가] 구간 빈에 균등분배) → POC 가격."""
    idx_lo = np.clip(np.searchsorted(edges, low, side="right") - 1, 0, POC_BINS - 1)
    idx_hi = np.clip(np.searchsorted(edges, high, side="right") - 1, 0, POC_BINS - 1)
    k = idx_hi - idx_lo + 1
    tot = int(k.sum())
    if tot <= 0 or not np.isfinite(turn).any():
        return np.nan
    offs = np.arange(tot) - np.repeat(np.cumsum(k) - k, k)
    pos = np.repeat(idx_lo, k) + offs
    w = np.repeat(turn / np.maximum(k, 1), k)
    hist = np.bincount(pos, weights=w, minlength=POC_BINS)
    if not np.isfinite(hist).any() or hist.sum() <= 0:
        return np.nan
    b = int(np.argmax(np.nan_to_num(hist)))
    return float((edges[b] + edges[b + 1]) / 2.0)


def features(bars, bar_min):
    """봉(start ts, high, low, close, turnover) → (end_ms, poc_dist, fibr_dist, zz_dist) 각 봉 시점 값."""
    ts = bars.ts.values.astype(np.int64)
    hi = bars.high.values.astype(np.float64)
    lo = bars.low.values.astype(np.float64)
    cl = bars.close.values.astype(np.float64)
    tu = np.nan_to_num(bars.turnover.values.astype(np.float64))
    n = len(ts)
    bar_h = bar_min / 60.0
    bar_ms = int(bar_min * 60_000)
    end = ts + bar_ms
    lr = np.diff(np.log(cl), prepend=np.nan)
    lr2 = np.nan_to_num(lr * lr)
    cs = np.concatenate([[0.0], np.cumsum(lr2)])
    s6 = _sigma(lr2, 6, bar_h, cs)
    s12 = _sigma(lr2, 12, bar_h, cs)
    s180 = _sigma(lr2, 180, bar_h, cs)

    # --- POC: 전일 프로파일 (UTC 일 단위, 그 날 봉들로 만든 POC 를 다음 날에 사용)
    day = ts // 86_400_000
    ud, inv = np.unique(day, return_inverse=True)
    pocs = np.full(len(ud), np.nan)
    for i in range(len(ud) - 1):                      # 마지막 날은 다음 날이 없어 쓸 수 없다
        sel = inv == i
        h_, l_, t_ = hi[sel], lo[sel], tu[sel]
        ok = np.isfinite(h_) & np.isfinite(l_)
        if ok.sum() < 3:
            continue
        e = np.linspace(np.nanmin(l_[ok]), np.nanmax(h_[ok]), POC_BINS + 1)
        if not np.isfinite(e).all() or e[-1] <= e[0]:
            continue
        pocs[i] = poc_of_day(h_[ok], l_[ok], t_[ok], e)
    # 전일 POC: 그 봉이 속한 날의 **전날** POC 를 쓴다(같은 날 POC 는 그 날 뒤 봉을 포함 → 누출).
    prev = np.full(len(ts), np.nan)
    m_ = inv >= 1
    prev[m_] = pocs[inv[m_] - 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        poc_dist = np.log(cl / prev) / s6

    # --- FIB 리본: 15 EMA (스팬 = 시간 → 봉 수)
    s = pd.Series(cl)
    rib = np.vstack([s.ewm(span=max(1, int(round(h / bar_h))), adjust=False, min_periods=1).mean().values
                     for h in FIB_H])
    med = np.nanmedian(rib, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        fibr_dist = np.log(cl / med) / s180

    # --- 지그재그 피벗 (σ12h 1.0배 역전)
    zz = np.full(n, np.nan)
    pivot = np.nan
    ext = np.nan
    up = True
    for i in range(n):
        c = cl[i]
        thr = 1.0 * s12[i] if np.isfinite(s12[i]) else np.nan
        if not np.isfinite(c):
            continue
        if not np.isfinite(ext):
            ext, up = c, True
            continue
        if up:
            if c > ext:
                ext = c
            elif np.isfinite(thr) and c < ext * (1.0 - thr):
                pivot, up, ext = ext, False, c
        else:
            if c < ext:
                ext = c
            elif np.isfinite(thr) and c > ext * (1.0 + thr):
                pivot, up, ext = ext, True, c
        if np.isfinite(pivot) and np.isfinite(thr) and thr > 0:
            zz[i] = (c - pivot) / pivot / thr
    return end, poc_dist, fibr_dist, zz


WIN_FROM_MS = 1_677_628_800_000        # 2023-03-01 UTC — 4200h(175일) 워밍업을 2023-11-01 앞에 확보
WIN_TO_MS = 1_784_500_000_000          # 2026-07-25 UTC — 선택구간 끝 + 타깃 1일


def load_bars(sym, bar_min):
    kind = {5: "kline_5", 15: "kline_15", 60: "kline_60"}.get(bar_min)
    cols = ["ts", "high", "low", "close", "turnover"]
    if kind:
        p = os.path.join(HIST, kind, f"{sym}.parquet")
        if not os.path.exists(p):
            return None
        b = pd.read_parquet(p, columns=cols)
        t = b.ts.values.astype(np.int64)
        return b[(t >= WIN_FROM_MS) & (t < WIN_TO_MS)].reset_index(drop=True)
    # 4h: 1h 를 6개씩 집계 (UTC 정렬)
    p = os.path.join(HIST, "kline_60", f"{sym}.parquet")
    if not os.path.exists(p):
        return None
    b = pd.read_parquet(p, columns=cols)
    t = b.ts.values.astype(np.int64)
    keep_t = (t >= WIN_FROM_MS) & (t < WIN_TO_MS)
    b = b[keep_t]
    g = (b.ts.values.astype(np.int64) // (4 * H_MS)).astype(np.int64)
    out = pd.DataFrame({"ts": (g * 4 * H_MS).astype(np.int64),
                        "high": b.high.values, "low": b.low.values,
                        "close": b.close.values, "turnover": b.turnover.values})
    # 4h 봉은 6개 1h 가 모두 있어야 완결 — 개수로 걸러낸다
    cnt = out.groupby("ts").size()
    keep = set(cnt[cnt == 4].index)                      # 4h 버킷 = 1h 봉 4개
    out = out[out.ts.isin(keep)]
    out = out.groupby("ts", as_index=False).agg(high=("high", "max"), low=("low", "min"),
                                                close=("close", "last"), turnover=("turnover", "sum"))
    return out


def symbol_features(args):
    """한 종목 × 4해상도 → 4h 격자에 샘플한 (T,3) 배열 (워커 프로세스)."""
    sym, grid_ts = args
    out = {}
    for rname, mins in RES.items():
        b = load_bars(sym, mins)
        if b is None or len(b) < 100:
            continue
        try:
            end, poc, fibr, zz = features(b, mins)
        except Exception as e:  # noqa: BLE001
            print(f"  {sym} {rname} failed: {e}", flush=True)
            continue
        k = np.searchsorted(end, grid_ts, side="right") - 1
        okk = k >= 0
        arr = np.full((len(grid_ts), 3), np.nan, np.float32)
        if okk.any():
            idx = np.minimum(k[okk], len(end) - 1)
            arr[okk, 0] = poc[idx]
            arr[okk, 1] = fibr[idx]
            arr[okk, 2] = zz[idx]
        out[rname] = arr
    return sym, out


def _fill(F, got, j):
    for rname, arr in got.items():
        for k, name in enumerate(("poc", "fibr", "zz")):
            F[(name, rname)][:, j] = arr[:, k]


def rank_rows(a):
    """행별 순위(0..n-1), NaN 은 NaN."""
    out = np.full(a.shape, np.nan)
    for i in range(a.shape[0]):
        r = a[i]
        ok = np.isfinite(r)
        if ok.sum() < 5:
            continue
        v = r[ok]
        order = np.argsort(v, kind="mergesort")
        rk = np.empty(len(v), float)
        rk[order] = np.arange(len(v), dtype=float)
        # 동률 평균
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        if (cnt > 1).any():
            sums = np.bincount(inv, weights=rk)
            rk = (sums / cnt)[inv]
        out[i, ok] = rk
    return out


def cs_ic(f, y, mask):
    """행별 횡단면 Spearman IC (Pearson of ranks)."""
    a = rank_rows(np.where(mask, f, np.nan))
    b = rank_rows(np.where(mask, y, np.nan))
    ok = np.isfinite(a) & np.isfinite(b)
    n = ok.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        am = np.where(ok, a, np.nan)
        bm = np.where(ok, b, np.nan)
        am = am - np.nanmean(am, axis=1, keepdims=True)
        bm = bm - np.nanmean(bm, axis=1, keepdims=True)
        num = np.nansum(np.where(ok, am * bm, 0.0), axis=1)
        den = np.sqrt(np.nansum(np.where(ok, am * am, 0.0), axis=1)
                      * np.nansum(np.where(ok, bm * bm, 0.0), axis=1))
        ic = np.where(n >= 8, num / den, np.nan)
    return ic


def nw_t(x, lag=5):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 30:
        return float("nan"), float("nan"), n
    m = x.mean()
    d = x - m
    s = (d * d).mean()
    for l in range(1, lag + 1):
        g = (d[l:] * d[:-l]).mean()
        s += 2.0 * (1.0 - l / (lag + 1.0)) * g
    se = math.sqrt(max(s, 0.0) / n)
    return float(m), (float(m / se) if se > 0 else float("nan")), n


def folds_of(ic, k=6):
    x = np.asarray(ic, float)
    ok = np.isfinite(x)
    idx = np.nonzero(ok)[0]
    if len(idx) < 60:
        return []
    parts = np.array_split(idx, k)
    return [float(np.nanmean(x[p])) for p in parts]


def main():
    t0 = time.time()
    lim = None
    if len(sys.argv) > 1:
        lim = int(sys.argv[1])
    p = PN.load()
    if p is None:
        raise SystemExit("no 4h panel cache")
    tsel = (p.ts >= MS_20231101) & (p.ts < C.HOLDOUT_START_MS)
    lo, hi = int(np.nonzero(tsel)[0][0]), int(np.nonzero(tsel)[0][-1]) + 1
    print(f"panel T={p.T} N={p.N} 선택구간 [{lo},{hi}) = {hi - lo}바", flush=True)
    U = p.universe(50)[lo:hi]
    syms_all = list(p.symbols)
    resid = U.mean(0)
    need = sorted({syms_all[j] for j in np.nonzero(resid >= MIN_RESIDENCY)[0]})
    print(f"거주율≥{MIN_RESIDENCY:.0%} 종목 {len(need)}개 (union {int((resid > 0).sum())}개)", flush=True)
    env_syms = os.environ.get("E5_SYMS", "").strip()
    if env_syms:
        keep = {x.strip() for x in env_syms.split(",") if x.strip()}
        need = [s for s in need if s in keep]
    if lim:
        need = need[:lim]
    print(f"PIT top50 유니버스에 한 번이라도 든 종목 {len(need)}개: {need[:6]}...", flush=True)

    # 타깃: 4h / 1d 전방 로그수익 (실행가 xpx 기준, 4h 판넬)
    xpx = np.asarray(p.a["xpx"], np.float64)
    lx = np.log(np.where(xpx > 0, xpx, np.nan))
    fwd4 = np.full((p.T, p.N), np.nan)
    fwd4[:-1] = lx[1:] - lx[:-1]
    fwd1d = np.full((p.T, p.N), np.nan)
    fwd1d[:-6] = lx[6:] - lx[:-6]
    T = hi - lo
    Y4 = np.full((T, p.N), np.nan)
    Y1 = np.full((T, p.N), np.nan)
    Y4[:] = fwd4[lo:hi]
    Y1[:] = fwd1d[lo:hi]

    F = {(ind, r): np.full((T, p.N), np.nan, np.float32)
         for ind in ("poc", "fibr", "zz") for r in RES}
    grid_ts = np.asarray(p.ts[lo:hi], np.int64)
    idx_of = {s2: j for j, s2 in enumerate(syms_all)}
    jobs = [(s2, grid_ts) for s2 in need if U[:, idx_of[s2]].any()]
    print(f"피처 계산 대상 {len(jobs)}종목 × 4해상도, workers={WORKERS}", flush=True)
    used = 0
    if WORKERS <= 1:
        it = map(symbol_features, jobs)
        for sym, got in it:
            _fill(F, got, idx_of[sym])
            used += 1
            if used % 5 == 0:
                print(f"  {used}/{len(jobs)} symbols, {time.time() - t0:.0f}s", flush=True)
    else:
        with cf.ProcessPoolExecutor(max_workers=WORKERS) as ex:
            for sym, got in ex.map(symbol_features, jobs, chunksize=1):
                _fill(F, got, idx_of[sym])
                used += 1
                if used % 10 == 0:
                    print(f"  {used}/{len(jobs)} symbols, {time.time() - t0:.0f}s", flush=True)

    res = {}
    for ind in ("poc", "fibr", "zz"):
        for rname in RES:
            for tname, Y in (("4h", Y4), ("1d", Y1)):
                f = F[(ind, rname)][:, :]
                mask = U & np.isfinite(Y)
                ic = cs_ic(f, Y, mask)
                m, t, n = nw_t(ic)
                res[f"{ind}|{rname}|{tname}"] = dict(
                    ic_mean=m, nw_t=t, n=n, folds=folds_of(ic),
                    cov=float(np.isfinite(f).mean()), ic_series=ic)
                print(f"  {ind:4s} {rname:4s} {tname:2s} IC={m:+.4f} t={t:+.2f} n={n} "
                      f"cov={res[f'{ind}|{rname}|{tname}']['cov']:.2f}", flush=True)

    # 피처 행렬 저장(재분석용, 12MB)
    np.savez_compressed(os.path.join(BASE, "reports", "e5_features.npz"),
                        ts=p.ts[lo:hi], symbols=np.array(list(p.symbols)),
                        U=U, Y4=Y4.astype(np.float32), Y1=Y1.astype(np.float32),
                        **{f"{k[0]}|{k[1]}": v.astype(np.float32) for k, v in F.items()})

    # ΔIC(5m − 1h) 페어
    summary = {}
    for ind in ("poc", "fibr", "zz"):
        for tname in ("4h", "1d"):
            a = res[f"{ind}|5m|{tname}"]["ic_series"]
            b = res[f"{ind}|1h|{tname}"]["ic_series"]
            d = a - b
            m, t, n = nw_t(d)
            fd = folds_of(d)
            pos = int(sum(1 for x in fd if x > 0))
            a4 = res[f"{ind}|4h|{tname}"]["ic_series"]
            d4 = a - a4
            m4, t4, _ = nw_t(d4)
            f4 = folds_of(d4)
            summary[f"{ind}|{tname}"] = dict(dic_mean=m, nw_t=t, n=n, fold_pos=pos,
                                            folds=fd, ic5=res[f'{ind}|5m|{tname}']['ic_mean'],
                                            ic1=res[f'{ind}|1h|{tname}']['ic_mean'],
                                            ic4=res[f'{ind}|4h|{tname}']['ic_mean'],
                                            dic_vs4h=m4, nw_t_vs4h=t4,
                                            fold_pos_vs4h=int(sum(1 for x in f4 if x > 0)),
                                            pass_=(bool(np.isfinite(t) and t >= 2.64 and pos >= 5)))
            print(f"  ΔIC(5m-1h) {ind:4s} {tname:2s} = {m:+.4f} t={t:+.2f} 폴드+ {pos}/6 | "
                  f"ΔIC(5m-4h) = {m4:+.4f} t={t4:+.2f}", flush=True)

    npass = sum(1 for v in summary.values() if v["pass_"])
    out = dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"), T=int(T), N=int(len(need)),
               window=[int(p.ts[lo]), int(p.ts[hi])], symbols=need,
               results={k: {kk: vv for kk, vv in v.items() if kk != "ic_series"} for k, v in res.items()},
               delta=summary, n_pass=npass,
               verdict=("5m 우위 (2종 이상 통과)" if npass >= 2 else "5m 우위 아님(1종 이하 통과)"),
               seconds=round(time.time() - t0, 1))
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    L = ["# E5 — 5m vs 1h 정보 해상도 (지표 3종 × 해상도 4개)", "",
         f"생성 {out['generated']} · 선택구간 {hi - lo}바(2023-11-01~2026-07-18) · PIT top50 · "
         f"종목 {len(need)} · 결정 4h 격자 · 타깃 4h/1d 전방 로그수익", "",
         "| 지표 | 해상도 | IC(4h) | t | IC(1d) | t |", "|---|---|---|---|---|---|"]
    for ind in ("poc", "fibr", "zz"):
        for rname in RES:
            a = res[f"{ind}|{rname}|4h"]
            c = res[f"{ind}|{rname}|1d"]
            L.append(f"| {ind} | {rname} | {a['ic_mean']:+.4f} | {a['nw_t']:+.2f} | "
                     f"{c['ic_mean']:+.4f} | {c['nw_t']:+.2f} |")
    L += ["", "## ΔIC(5m − 1h)  ·  ΔIC(5m − 4h)", "",
          "| 지표 | 타깃 | IC(5m) | IC(1h) | ΔIC(5m−1h) | t | 폴드+ | IC(4h) | ΔIC(5m−4h) | t | 판정 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in summary.items():
        ind, tname = k.split("|")
        L.append(f"| {ind} | {tname} | {v['ic5']:+.4f} | {v['ic1']:+.4f} | {v['dic_mean']:+.4f} | "
                 f"{v['nw_t']:+.2f} | {v['fold_pos']}/6 | {v['ic4']:+.4f} | {v['dic_vs4h']:+.4f} | "
                 f"{v['nw_t_vs4h']:+.2f} | {'통과' if v['pass_'] else '-'} |")
    L += ["", f"**판정**: 통과 {npass}종 (기준 2종 이상) → **{out['verdict']}**", "",
          "기준(사전 고정): ΔIC(5m−1h) NW-t ≥ 2.64 **그리고** 6폴드 중 5폴드 이상 동부호."]
    with open(OUT_MD, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[-3:]), flush=True)
    print(f"saved {OUT_JSON} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
