"""V3 격리 연구 레인 — ind_local(V133 재현) · 채널 · 기하 터미널 추출기.

규칙(브리프 2026-11-17):
  * 기존 `src/mh` 파일은 **한 줄도 고치지 않는다**. 이 패키지는 읽기 전용으로 mh 를 import 한다.
  * 지표는 `ind_local.compute(sym, res, bars=..., ctx={"end_ms":..,"now_ms":..,"loader":..})` 로만 계산한다
    (봉 직접 주입 + PIT 고정). 1h 결정 격자(패널 ts = 봉 **종료** 시각)에 값을 정렬한다.
  * 창은 비중첩으로 뒤로 이어 붙인다(각 호출은 end_ms 에서 원자료를 자른다 → 미래 정보 없음).

출력: `data/hist/v3ind_feat_1h.npz` — ts(패널 종료시각), symbols, 각 피처 (T x N) float32.
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/opt/v133/v133_repo/server")
sys.path.insert(0, "/opt/v133_evo/src")

BASE = "/opt/v133_evo"
HIST = os.path.join(BASE, "data", "hist")
PANEL = os.path.join(HIST, "panel_1h.npz")
OUT = os.path.join(HIST, "v3ind_feat_1h.npz")
BAR_MS = 3_600_000
EPS = 1e-12

# ------------------------------------------------------------------ store
_BARS = {}


def sym_bars(sym):
    """1h 원자료(봉 시작 ms). 캐시."""
    if sym in _BARS:
        return _BARS[sym]
    p = os.path.join(HIST, "kline_60", f"{sym}.parquet")
    d = None
    if os.path.exists(p):
        d = pd.read_parquet(p, columns=["ts", "open", "high", "low", "close", "turnover"])
        d = d.sort_values("ts").reset_index(drop=True)
    d = _perturb_df(d)
    _BARS[sym] = d
    return d


_AUD = {}
def _perturb_df(d):
    """PIT2 미래교란: 자른 시점 이후 봉을 '섞는다'(가격 스케일·틱은 그대로 → 반올림 교란 없음)."""
    if d is None or _PERTURB is None:
        return d
    d = d.copy()
    m = d.ts.values.astype(np.int64) >= int(_PERTURB[0])
    if not m.any():
        return d
    idx = np.nonzero(m)[0]
    k = max(1, len(idx) // 2)
    tail = idx
    for col in ("open", "high", "low", "close", "turnover"):
        v = d[col].values.astype(np.float64)
        seg = v[tail]
        v[tail] = np.roll(seg, k)
        d[col] = v
    return d


_AUX = {}
_PERTURB = None       # (from_ms, factor) — PIT2 미래교란 전용


def sym_aux(sym, kind):
    key = (sym, kind)
    if key in _AUX:
        return _AUX[key]
    p = os.path.join(HIST, kind, f"{sym}.parquet")
    d = None
    if os.path.exists(p):
        d = pd.read_parquet(p, columns=["ts", "open", "high", "low", "close", "turnover"])
        d = d.sort_values("ts").reset_index(drop=True)
    d = _perturb_df(d)
    _AUX[key] = d
    return d


class Store:
    """loader(symfull, tf, end_ms) -> DataFrame(t,o,h,l,c,v,turnover), 봉 종료 <= end_ms."""

    def __init__(self, sym):
        self.sym = sym
        self.c = {}

    def _tf(self, tf):
        tf = str(tf)
        if tf in self.c:
            return self.c[tf]
        d = sym_bars(self.sym)
        if d is None:
            self.c[tf] = None
            return None
        if tf == "60":
            out = d
        elif tf == "15":
            out = sym_aux(self.sym, "kline_15")
        elif tf == "5":
            out = sym_aux(self.sym, "kline_5")
        elif tf == "240":
            out = _resample(d, 4)
        elif tf in ("D", "d"):
            out = _resample(d, 24)
        else:
            out = None          # 1m 은 저장소에 없다(ult_cloud c1 대역만 NaN)
        self.c[tf] = out
        return out

    def __call__(self, symfull, tf, end_ms=None):
        d = self._tf(tf)
        cols = ["t", "o", "h", "l", "c", "v", "turnover"]
        if d is None or not len(d):
            return pd.DataFrame(columns=cols)
        if end_ms is not None:
            # PIT: 봉은 **닫혀야** 쓸 수 있다. end_ms 는 마지막 닫힌 차트봉의 시작이므로 그 봉의
            # 종료(= end_ms + 1h)까지 닫힌 원자료 봉만 준다(g1 native()/close_ms 와 같은 규칙).
            tf_ms = {"60": BAR_MS, "240": 4 * BAR_MS, "D": 86_400_000, "d": 86_400_000,
                     "15": 900_000, "5": 300_000}.get(str(tf), BAR_MS)
            lim = int(end_ms) + BAR_MS - tf_ms
            d = d[d.ts.values.astype(np.int64) <= lim]
            if len(d) and tf_ms > BAR_MS:      # 마지막 집계봉이 아직 안 닫혔으면 버린다
                s0 = int(d.ts.values[-1])
                if s0 + tf_ms > int(end_ms) + BAR_MS:
                    d = d.iloc[:-1]
        return pd.DataFrame({"t": d.ts.values.astype(np.int64), "o": d.open.values,
                             "h": d.high.values, "l": d.low.values, "c": d.close.values,
                             "v": d.turnover.values, "turnover": d.turnover.values})


def _resample(d, hours):
    g = d.ts.values.astype(np.int64) // (hours * BAR_MS)
    o = d.groupby(g).agg(ts=("ts", "first"), open=("open", "first"), high=("high", "max"),
                         low=("low", "min"), close=("close", "last"), turnover=("turnover", "sum"))
    return o.reset_index(drop=True)


# ------------------------------------------------------------------ helpers
def chart_frame(d, end_ms):
    if d is None or not len(d):
        return None
    b = d[d.ts.values.astype(np.int64) <= int(end_ms)]
    if len(b) < 3:
        return None
    return pd.DataFrame({"t": b.ts.values.astype(np.int64), "o": b.open.values, "h": b.high.values,
                         "l": b.low.values, "c": b.close.values, "v": b.turnover.values,
                         "turnover": b.turnover.values})


def rv_scale(d, starts, window=168):
    """symbol 1h 봉의 실현변동(로그수익² 합의 sqrt) — starts(봉 시작 ms) 위치 값."""
    ts = d.ts.values.astype(np.int64)
    c = d.close.values.astype(np.float64)
    lr = np.diff(np.log(np.where(c > 0, c, np.nan)), prepend=np.nan)
    lr2 = np.nan_to_num(lr * lr)
    cs = np.concatenate([[0.0], np.cumsum(lr2)])            # cs[i] = sum lr2[:i]
    idx = np.searchsorted(ts, starts, side="left")
    idx = np.clip(idx, 0, len(ts) - 1)
    i = np.arange(len(ts))
    lo = np.maximum(i - window + 1, 0)
    var = cs[i + 1] - cs[lo]
    with np.errstate(invalid="ignore"):
        v = np.sqrt(np.where(i + 1 >= window, var, np.nan))
    return v[idx]


def series_of(payload):
    """payload series 는 q 단위 **델타 부호화**(CLIENT_SPEC 1.5) -> decode_series 로 가격 복원."""
    s = (payload or {}).get("series")
    if not s or not s.get("v"):
        return None, None
    from ind_local.g1_common import decode_series
    times, vals, _c = decode_series(s)
    starts = np.asarray(times, np.int64) * 1000
    return starts, {k: np.asarray([np.nan if x is None else x for x in arr], np.float64)
                    for k, arr in vals.items()}


def _div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return a / np.where(np.abs(b) < EPS, np.nan, b)


def _logr(a, b):
    """log(a/b) — 가격 거리를 무차원 로그거리로."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(_div(a, b))


# ------------------------------------------------------------------ feature functions
def f_bb(payload, starts, d, ctx):
    _, v = series_of(payload)
    if v is None:
        return {}
    c = _close_at(d, starts)
    rv = rv_scale(d, starts)
    rng = v["b3u"] - v["b3l"]
    return {"v3i_bb_pos": _div(c - v["b1m"], rng),
            "v3i_bb_width": _div(_logr(v["b3u"], v["b3l"]), rv),
            "v3i_bb2_pos": _div(c - v["b2m"], rng)}


def f_ucl(payload, starts, d, ctx):
    _, v = series_of(payload)
    if v is None:
        return {}
    c = _close_at(d, starts)
    rv = rv_scale(d, starts)
    mid4 = 0.5 * (v["c4_h"] + v["c4_l"])
    mid2 = 0.5 * (v["c2_h"] + v["c2_l"])
    return {"v3i_ucl_c4": _div(_logr(c, mid4), rv),
            "v3i_ucl_span": _div(_logr(v["c4_h"], v["c4_l"]), rv),
            "v3i_ucl_c2": _div(_logr(c, mid2), rv)}


def f_ltz(payload, starts, d, ctx):
    _, v = series_of(payload)
    if v is None:
        return {}
    c = _close_at(d, starts)
    rv = rv_scale(d, starts)
    mid1 = 0.5 * (v["z1_h"] + v["z1_l"])
    mid2 = 0.5 * (v["z2_h"] + v["z2_l"])
    return {"v3i_ltz_z1": _div(_logr(c, mid1), rv),
            "v3i_ltz_span": _div(_logr(v["z1_h"], v["z1_l"]), rv),
            "v3i_ltz_z2": _div(_logr(c, mid2), rv)}


def f_ma(payload, starts, d, ctx):
    _, v = series_of(payload)
    if v is None:
        return {}
    c = _close_at(d, starts)
    rv = rv_scale(d, starts)
    return {"v3i_ma_rib": _div(_logr(c, v["l1"]), rv),
            "v3i_ma_spread": _div(_logr(v["l5"], v["l1"]), rv)}


def f_ara(payload, starts, d, ctx):
    _, v = series_of(payload)
    if v is None:
        return {}
    c = _close_at(d, starts)
    rv = rv_scale(d, starts)
    up = _div(_logr(v["u1"], c), rv)
    dn = _div(_logr(c, v["d1"]), rv)
    return {"v3i_ara_up": up, "v3i_ara_dn": dn, "v3i_ara_asym": up - dn}


def f_ct(payload, starts, d, ctx):
    _, v = series_of(payload)
    if v is None or "u_prev" not in v or "d_prev" not in v:
        return {}
    c = _close_at(d, starts)
    rv = rv_scale(d, starts)
    return {"v3i_ct_pos": _div(c - v["d_prev"], v["u_prev"] - v["d_prev"]),
            "v3i_ct_up": _div(_logr(v["u_prev"], c), rv)}


def f_rsi(payload, starts, d, ctx):
    _, v = series_of(payload)
    if v is None or "down1" not in v or "up1" not in v:
        return {}
    c = _close_at(d, starts)
    rv = rv_scale(d, starts)
    return {"v3i_rsi_tl": _div(c - v["up1"], v["down1"] - v["up1"]),
            "v3i_rsi_up1": _div(_logr(c, v["up1"]), rv)}


def _close_at(d, starts):
    ts = d.ts.values.astype(np.int64)
    k = np.searchsorted(ts, starts, side="left")
    k = np.clip(k, 0, len(ts) - 1)
    ok = ts[k] == starts
    out = np.where(ok, d.close.values.astype(np.float64)[k], np.nan)
    return out


# module -> (feature fn, chart res, warmup bars)
MODS = {
    "bb_multi": (f_bb, "60", 25),
    "ult_cloud": (f_ucl, "60", 300),
    "ult_ltzone": (f_ltz, "60", 300),
    "ma_multi": (f_ma, "60", 60),
    "ath_arachne": (f_ara, "60", 100),
    # curve_trend · rsi_trendline 은 payload 의 lines 계열이 추세선이 있을 때만 존재해
    # 연속 시계열이 되지 않는다(커버리지 0.001~0.07). 후보 목록에는 남기고 추출에서는 제외한다.
}


_REGS = None


def regs():
    global _REGS
    if _REGS is None:
        import ind_local.registry_g1 as R1
        import ind_local.registry_g2 as R2
        _REGS = dict(R1.REGISTRY)
        _REGS.update(R2.REGISTRY)
    return _REGS


def call(mod_id, sym, res, end_ms, store, d):
    r = regs()
    m = r.get(mod_id)
    if m is None or res not in [str(r) for r in m.RES]:
        return None
    bars = chart_frame(d, end_ms)
    if bars is None:
        return None
    # g1 Ctx 는 now_ms(서버 히스토리 창 앵커)를 받아 PIT 를 고정하고, g2 Ctx 는 받지 않는다.
    for ctx in ({"end_ms": int(end_ms), "now_ms": int(end_ms) + BAR_MS, "loader": store},
                {"end_ms": int(end_ms), "loader": store}):
        try:
            return m.compute(sym, res, bars, ctx=ctx)
        except TypeError:
            continue
        except Exception:  # noqa: BLE001
            return None
    return None


log = logging.getLogger("v3ind.extract")
GUARD_CALLS = 200
# (sym, mod) -> {"calls", "stop", "unfilled_rows"}: 가드·실패로 NaN 으로 남은 행을 감사하기 위한 기록(H4)
STATS = {}


def chain_symbol(sym, grid, mods=None, verbose=False):
    """grid: 패널 행의 **봉 시작** ms(오름차순). -> {feature: (len(grid),) float32}

    주의(H4): 뒤에서부터 덩어리로 채우므로 한 행의 값은 그 행보다 **늦은 시점**(덩어리 끝)의 호출에서
    나온다.  지표가 과거 행을 소급 재계산(리페인트)하면 이 값은 행 시점의 값과 다르다.
    ``verify_chunked`` 가 표본 행에서 단일 호출(end_ms=그 행)과 비교한다.
    호출 수가 GUARD_CALLS 를 넘으면 남은 앞쪽 행은 NaN 으로 남는다 — 조용히 넘기지 않고 STATS·로그에 남긴다."""
    mods = mods or list(MODS)
    d = sym_bars(sym)
    out = {}
    if d is None or not len(d):
        return out
    store = Store(sym)
    T = len(grid)
    row = {int(s): i for i, s in enumerate(grid)}          # 봉 시작 -> 패널 행
    for mid in mods:
        fn, res, _warm = MODS[mid]
        got = {}
        i = T - 1
        guard = 0
        stop = "done"
        while i >= 0:
            if guard >= GUARD_CALLS:
                stop = "guard"
                break
            guard += 1
            end_ms = int(grid[i])
            p = call(mid, sym, res, end_ms, store, d)
            starts, _v = series_of(p)
            if starts is None or not len(starts):
                stop = "no_series"
                break
            try:
                feats = fn(p, starts, d, None)
            except Exception:  # noqa: BLE001  한 계열의 실패가 종목 전체를 잃지 않게
                feats = None
            if not feats:
                stop = "no_feats"
                break
            rows = np.array([row.get(int(s), -1) for s in starts], np.int64)
            ok = rows >= 0
            for k, a in feats.items():
                if k not in got:
                    got[k] = np.full(T, np.nan)
                a = np.asarray(a, np.float64)
                if len(a) != len(rows):
                    continue
                got[k][rows[ok]] = a[ok]
            i = int(rows[ok][0]) - 1 if ok.any() else -1
        unfilled = int(i + 1) if (stop != "done" and i >= 0) else 0
        STATS[(sym, mid)] = {"calls": guard, "stop": stop, "unfilled_rows": unfilled}
        if stop == "guard":
            log.warning("%s %s: 호출 %d 회 가드에 걸려 앞쪽 %d 행이 NaN 으로 남는다", sym, mid, GUARD_CALLS, unfilled)
        elif stop != "done" and unfilled:
            log.warning("%s %s: %s 로 중단 - 앞쪽 %d 행이 NaN", sym, mid, stop, unfilled)
        for k, a in got.items():
            out[k] = a.astype(np.float32)
        if verbose:
            print(f"  {sym} {mid}: " + ", ".join(f"{k} {np.isfinite(v).mean():.2f}"
                                                 for k, v in got.items()), flush=True)
    return out


def single_at_row(mid, sym, end_ms, store, d):
    """end_ms 한 번의 호출만으로 계산한, 시작이 end_ms 인 행의 피처값. -> {feature: float}"""
    fn, res, _warm = MODS[mid]
    p = call(mid, sym, res, int(end_ms), store, d)
    starts, _v = series_of(p)
    if starts is None or not len(starts):
        return {}
    try:
        feats = fn(p, starts, d, None)
    except Exception:  # noqa: BLE001
        return {}
    starts = np.asarray(starts, np.int64)
    m = starts == int(end_ms)
    out = {}
    for k, a in (feats or {}).items():
        a = np.asarray(a, np.float64)
        if len(a) == len(starts) and m.any():
            out[k] = float(a[m][-1])
    return out


def verify_chunked(sym, grid, chunked, mods=None, n_rows=8, seed=20261121, rtol=1e-5, atol=1e-9):
    """H4: 덩어리 추출값 == 행 시점 단일 호출값 인지 표본 행에서 실제로 확인한다.

    chunked: chain_symbol 의 결과.  각 모듈에서 값이 유한한 행 중 n_rows 개를 무작위로 골라 그 행의
    end_ms 로 한 번만 호출해 비교한다.  -> {mod: {checked, mismatch, max_abs_diff, ok}}
    (실데이터는 ind_local 이 필요하다 - 서버 전용.)"""
    mods = mods or list(MODS)
    d = sym_bars(sym)
    store = Store(sym)
    rng = np.random.default_rng(seed)
    res = {}
    for mid in mods:
        # 이 모듈이 만드는 피처 이름은 마지막 행 호출로 알아낸다
        names = list(single_at_row(mid, sym, int(grid[-1]), store, d)) or [k for k in chunked]
        fin = np.zeros(len(grid), bool)
        for k in names:
            if k in chunked:
                fin |= np.isfinite(chunked[k])
        cand = np.nonzero(fin)[0]
        if not len(cand):
            res[mid] = {"checked": 0, "mismatch": 0, "max_abs_diff": None, "ok": None}
            continue
        pick = rng.choice(cand, size=min(n_rows, len(cand)), replace=False)
        checked = mism = 0
        worst = 0.0
        for i in pick:
            one = single_at_row(mid, sym, int(grid[i]), store, d)
            for k, v in one.items():
                if k not in chunked:
                    continue
                c = float(chunked[k][i])
                checked += 1
                if np.isnan(c) and np.isnan(v):
                    continue
                if np.isnan(c) or np.isnan(v) or abs(c - v) > atol + rtol * abs(v):
                    mism += 1
                    worst = max(worst, abs(c - v) if np.isfinite(c - v) else float("inf"))
        res[mid] = {"checked": checked, "mismatch": mism, "max_abs_diff": worst, "ok": bool(checked and not mism)}
    return res


# ------------------------------------------------------------------ workers
_G = {}


def w_init(symbols, grid):
    _G["symbols"] = symbols
    _G["grid"] = grid


def w_one(args):
    """-> (i, features|None, error|None, stats).  stats = 이 종목의 STATS 항목(워커 프로세스의 전역은
    부모에 보이지 않으므로 결과에 실어 보낸다)."""
    sym, i = args
    try:
        f = chain_symbol(sym, _G["grid"])
    except Exception as e:  # noqa: BLE001
        return i, None, f"{type(e).__name__}: {e}"[:160], _stats_of(sym)
    return i, f, None, _stats_of(sym)


def _stats_of(sym):
    return {k: dict(v) for k, v in STATS.items() if k[0] == sym}


def merge_stats(extra):
    STATS.update(extra or {})


def verify_failures(verify):
    """verify_chunked 결과(심볼별 dict) -> 실패 목록 [(sym, mod|"error")].  불일치(ok False)와 검증 자체의
    오류 모두 실패다(검증하지 못한 것을 통과로 치지 않는다)."""
    bad = []
    for sym, r in (verify or {}).items():
        if not isinstance(r, dict):
            continue
        if "error" in r:
            bad.append((sym, "error"))
            continue
        bad += [(sym, m) for m, x in r.items() if isinstance(x, dict) and x.get("ok") is False]
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=0, help="0 = 패널 상위 유동성 전부")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit-rows", type=int, default=0, help="디버그: 마지막 N행만")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--mods", default="")
    ap.add_argument("--verify-rows", type=int, default=8,
                    help="H4: 심볼·모듈마다 덩어리 값 == 단일 호출 값을 확인할 표본 행 수(0 = 생략)")
    ap.add_argument("--verify-symbols", type=int, default=3)
    ap.add_argument("--allow-chunk-mismatch", action="store_true",
                    help="검증 불일치가 있어도 저장한다(기본: 중단, 종료코드 2, 산출물 미저장)")
    a = ap.parse_args()
    t0 = time.time()

    z = np.load(PANEL, allow_pickle=False)
    ts = z["ts"].astype(np.int64)
    symbols = [str(s) for s in z["symbols"]]
    lr = z["liq_rank"]
    order = np.argsort(-((lr < 50).mean(0)))
    if a.symbols:
        keep = order[:a.symbols]
    else:
        keep = np.nonzero((lr < 50).mean(0) > 0.25)[0]
    keep = sorted(set(int(i) for i in keep) | ({symbols.index("BTCUSDT")} if "BTCUSDT" in symbols else set()))
    grid = ts - BAR_MS                                    # 패널 봉 종료 -> 봉 시작
    if a.limit_rows:
        grid = grid[-int(a.limit_rows):]
    print(f"심볼 {len(keep)} · 격자 {len(grid)}행 · 기간 {pd.to_datetime(grid[0], unit='ms', utc=True)}~"
          f"{pd.to_datetime(grid[-1], unit='ms', utc=True)}", flush=True)

    mods = [m for m in (a.mods.split(",") if a.mods else []) if m] or list(MODS)
    feats = {}
    errs = []
    jobs = [(symbols[i], i) for i in keep]
    if a.workers <= 1:
        for sym, i in jobs:
            f, e = chain_symbol(sym, grid, mods), None   # STATS 는 같은 프로세스의 전역
            if f:
                for k, v in f.items():
                    feats.setdefault(k, np.full((len(grid), len(symbols)), np.nan, np.float32))[:, i] = v
            if e:
                errs.append((sym, e))
            print(f"  [{len(feats)}피처] {sym} {time.time()-t0:.0f}s", flush=True)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        with ctx.Pool(a.workers, initializer=w_init, initargs=(symbols, grid)) as pool:
            done = 0
            for i, f, e, stt in pool.imap_unordered(w_one, jobs, chunksize=1):
                done += 1
                merge_stats(stt)
                if e:
                    errs.append((symbols[i], e))
                if f:
                    for k, v in f.items():
                        if k not in feats:
                            feats[k] = np.full((len(grid), len(symbols)), np.nan, np.float32)
                        feats[k][:, i] = v
                if done % 5 == 0:
                    print(f"  {done}/{len(jobs)} · 피처 {len(feats)} · {time.time()-t0:.0f}s", flush=True)
    guard_hits = {f"{k[0]}|{k[1]}": v for k, v in STATS.items() if v["stop"] != "done" and v["unfilled_rows"]}
    verify = {}
    if a.verify_rows and feats:
        for i in keep[:a.verify_symbols]:
            sym = symbols[i]
            ch = {k: v[:, i] for k, v in feats.items()}
            try:
                verify[sym] = verify_chunked(sym, grid, ch, mods, n_rows=a.verify_rows)
            except Exception as e:  # noqa: BLE001
                verify[sym] = {"error": f"{type(e).__name__}: {e}"[:160]}
            bad = [m for m, r in verify[sym].items() if isinstance(r, dict) and r.get("ok") is False]
            print(f"  VERIFY {sym}: 불일치 모듈 {bad}" if bad else f"  VERIFY {sym}: 일치", flush=True)
    bad_v = verify_failures(verify)
    if bad_v and not a.allow_chunk_mismatch:
        # 덩어리 값이 행 시점 단일 호출 값과 다르면(리페인트/미래 정보 가능성) 결과를 유효한 산출물로 저장하지 않는다.
        json.dump({"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "INVALID_CHUNK_MISMATCH",
                   "failures": bad_v[:50], "verify_chunked": verify, "guard_hits": guard_hits},
                  open(os.path.join(BASE, "reports", "v3ind_extract.json"), "w"), indent=1)
        print(f"!! 덩어리 추출 != 단일 호출: {bad_v[:10]} - {a.out} 을 저장하지 않는다 "
              f"(알고 넘어가려면 --allow-chunk-mismatch)", flush=True)
        sys.exit(2)
    np.savez_compressed(a.out, ts=grid + BAR_MS, symbols=np.array(symbols), cols=np.asarray(keep, np.int32),
                        **{k: v for k, v in feats.items()})
    print(f"저장 {a.out} · 피처 {len(feats)} · 오류 {len(errs)} · {time.time()-t0:.0f}s", flush=True)
    for s, e in errs[:10]:
        print("  ERR", s, e, flush=True)
    json.dump({"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "symbols": len(keep), "rows": int(len(grid)),
               "features": {k: float(np.isfinite(v).mean()) for k, v in feats.items()},
               "errors": errs[:20], "guard_hits": guard_hits, "verify_chunked": verify,
               "status": "OK" if not bad_v else "MISMATCH_ALLOWED",
               "seconds": round(time.time() - t0, 1)},
              open(os.path.join(BASE, "reports", "v3ind_extract.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
