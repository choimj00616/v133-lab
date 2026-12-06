"""PIT 4종 — V3 터미널(ind_local · 채널/기하)을 1h 격자에서 직접 검증한다.

 PIT1 자르기    : 원자료를 중간에서 자르면 그 이전 격자점의 값이 동일해야 한다(자르는 지점 여러 개).
 PIT2 미래교란  : 중간 이후 봉 가격을 섞어도 그 이전 값이 동일해야 한다(자르는 지점 여러 개).
 PIT3 워밍업    : 첫 유한값이 데이터 시작 + 요구 워밍업 이후여야 한다(기록만, 통과 판정에는 쓰지 않는다).
 PIT4 정렬      : 각 격자점이 쓰는 원자료 봉의 종료시각 <= 격자점(결정 시각 = 봉 종료).
                  표본 격자점마다 ind_local 을 실제로 호출해 (a) 입력 프레임의 마지막 봉 시작 <= end_ms,
                  (b) 반환 계열의 마지막 봉 시작 <= end_ms 를 확인한다(H5: 이전에는 격자가 1h 배수인지만 봤다).

기본값(H5): 종목 6개 x 자르는 지점 3개(30/50/70%).  비용이 크다 — 서버 배치 전용이다.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/opt/v133_evo/src")
os.environ["MH_LANE_TAG"] = "v3ind"       # select/lane 과 같은 레인 태그 아래에서 실행
from v3ind import extract as E   # noqa: E402
from v3ind import geom as G      # noqa: E402

BASE = "/opt/v133_evo"
HIST = os.path.join(BASE, "data", "hist")
SEL_JSON = os.path.join(BASE, "reports", "v3ind_selection.json")
OUT = os.path.join(BASE, "reports", "v3ind_pit.json")
MS_FROM = 1_677_628_800_000
BAR_MS = 3_600_000
DEFAULT_SYMBOLS = "BTCUSDT,ETHUSDT,SOLUSDT,XRPUSDT,DOGEUSDT,BNBUSDT"
DEFAULT_CUTS = "0.3,0.5,0.7"
MIN_SYMS_EVALUATED = 3          # 이보다 적은 종목에서만 평가됐으면 pit_pass 는 None(판정 불가)
PIT4_ROWS = 6


def _grid():
    z = np.load(os.path.join(HIST, "panel_1h.npz"), allow_pickle=False)
    ts = z["ts"].astype(np.int64)
    return ts[ts >= MS_FROM] - BAR_MS


def ind_run(sym, grid, perturb=None):
    E._BARS.clear()
    E._AUX.clear()
    E._PERTURB = perturb
    try:
        return E.chain_symbol(sym, grid)
    finally:
        E._PERTURB = None


def cmp_rows(full, part, k, mods):
    res = {}
    for m in mods:
        a = full.get(m)
        b = part.get(m)
        if a is None or b is None:
            res[m] = False
            continue
        x, y = a[:k], b[:k]
        # 모든 행이 일치해야 한다(비율 허용 1e-6: EMA 시드 수렴 수준의 부동소수 오차만 허용)
        ok = np.isclose(x, y, equal_nan=True, rtol=1e-6, atol=1e-9)
        res[m] = bool(ok.all())
    return res


def _res_ms(res):
    """모듈 해상도 문자열 -> 그 해상도 봉 길이(ms).  '60','240'(분), 'D'."""
    r = str(res)
    if r.upper() == "D":
        return 86_400_000
    try:
        return int(r) * 60_000
    except ValueError:
        return BAR_MS


class _RecStore:
    """ind_local 에 loader 로 넘기는 저장소를 감싸 모든 호출(tf, end_ms, 반환 프레임)을 기록한다."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = []

    def __call__(self, symfull, tf, end_ms=None):
        fr = self.inner(symfull, tf, end_ms)
        self.calls.append((str(tf), end_ms, fr))
        return fr


PIT4_COVERAGE = {
    "covered": ["chart frame vs raw bars", "indicator output series at its own resolution (partial 4h/1d bar caught)",
                "auxiliary frames served through the loader/store (tf-aware close time, unbounded calls)"],
    "not_covered": ["data an indicator reads outside the frame/loader (direct file reads, globals)",
                    "geometry terms (checked separately in geom.TERMS, grid-level only)"],
}


def pit4_check(sym, grid, mods=None, n_rows=PIT4_ROWS, seed=20261121, call=None, series_of=None, frame=None):
    """H5: 표본 격자점에서 실제로 쓰인 원자료의 종료시각이 결정 시각(grid+BAR_MS)을 넘지 않는지 본다.

    grid 는 봉 **시작** ms.  (a) 입력 프레임은 원자료(raw) 봉과 대조한다(범위·누락·중복), (b) 지표가 돌려준
    계열은 **그 모듈 해상도**로 본다: 시작 + 해상도 > 결정 시각이면 덜 형성된 4h/1d 봉이다(이전의 `시작 <= end_ms`
    는 이를 못 잡았다), (c) loader(store)로 받은 보조 프레임은 tf 별 종료시각과 end_ms 미지정 호출을 본다.
    결과의 ``coverage`` 가 검사한 것/못 한 것을 밝힌다(pit_pass 가 그 이상을 주장하지 않게).
    -> {"ok": bool|None, "checked", "violations", "store_calls", "coverage"}"""
    call = call or E.call
    series_of = series_of or E.series_of
    frame = frame or E.chart_frame
    mods = mods or list(E.MODS)
    d = E.sym_bars(sym)
    if d is None or not len(d):
        return {"ok": None, "checked": 0, "violations": [], "store_calls": 0, "coverage": PIT4_COVERAGE}
    store0 = E.Store(sym)
    rng = np.random.default_rng(seed)
    lo = min(len(grid) - 1, 400)                          # 워밍업 구간은 건너뛴다
    idx = np.sort(rng.choice(np.arange(lo, len(grid)), size=min(n_rows, len(grid) - lo), replace=False))
    raw_ts = d.ts.values.astype(np.int64)
    bad, checked, n_store = [], 0, 0
    for i in idx:
        end_ms = int(grid[i])
        decision = end_ms + BAR_MS
        fr = frame(d, end_ms)
        if fr is not None and len(fr):
            checked += 1
            ft = fr["t"].values.astype(np.int64)
            want = raw_ts[raw_ts <= end_ms]
            if len(ft) and (int(ft.max()) + BAR_MS > decision or not np.isin(ft, raw_ts).all()
                            or len(ft) != len(want)):
                bad.append({"row": int(i), "kind": "frame", "last_start": int(ft.max()) if len(ft) else None,
                            "n_frame": int(len(ft)), "n_raw_le_end": int(len(want))})
        for mid in mods:
            _fn, res, _w = E.MODS[mid]
            st = _RecStore(store0)
            p = call(mid, sym, res, end_ms, st, d)
            starts, _v = series_of(p)
            if starts is not None and len(starts):
                checked += 1
                rms = _res_ms(res)
                if int(np.max(starts)) + rms > decision:                 # 해상도 봉이 아직 안 닫혔다
                    bad.append({"row": int(i), "kind": "series", "mod": mid, "last_start": int(np.max(starts)),
                                "res_ms": rms})
            for tf, req_end, f2 in st.calls:
                n_store += 1
                tfm = {"60": BAR_MS, "240": 4 * BAR_MS, "D": 86_400_000, "d": 86_400_000,
                       "15": 900_000, "5": 300_000}.get(tf, BAR_MS)
                if req_end is None:
                    bad.append({"row": int(i), "kind": "store_unbounded", "mod": mid, "tf": tf})
                elif f2 is not None and len(f2) and int(f2["t"].values.max()) + tfm > decision:
                    bad.append({"row": int(i), "kind": "store", "mod": mid, "tf": tf,
                                "last_start": int(f2["t"].values.max())})
    return {"ok": (len(bad) == 0) if checked else None, "checked": checked, "violations": bad[:10],
            "store_calls": n_store, "coverage": PIT4_COVERAGE}


def pit_decide(sel_terminals, out, syms, geom_sym=None, min_syms=MIN_SYMS_EVALUATED):
    """선별 결과의 각 터미널에 대해 PIT 통과 여부(True/False/None)를 낸다.

    지표 터미널: 평가된 모든 종목(의 모든 자르는 지점)에서 pit1·pit2 가 맞고 그 종목 pit4 가 True 여야 한다.
    평가된 종목이 min_syms 미만이면 None(판정 불가, 선별은 통과시키지 않는다)."""
    ind_pass = {}
    for k in sel_terminals:
        if k.startswith("v3g_"):
            r = out["geom"].get(geom_sym or (syms[0] if syms else None), {}).get(k)
            ind_pass[k] = None if r is None else bool(r["pit1"] and r["pit2"] and r["pit4"])
            continue
        vals = []
        for sym in syms:
            d = out["ind"].get(sym, {})
            v = d.get("pit1", {}).get(k)
            w = d.get("pit2", {}).get(k)
            a4 = d.get("pit4")
            if v is None or a4 is None:
                continue
            vals.append(bool(v and w and a4))
        if not vals:
            ind_pass[k] = None
        elif False in vals:
            ind_pass[k] = False                   # 하나라도 위반이면 표본 수와 무관하게 탈락
        else:
            ind_pass[k] = True if len(vals) >= min_syms else None
    return ind_pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=DEFAULT_SYMBOLS)
    ap.add_argument("--cuts", default=DEFAULT_CUTS, help="격자 길이에 대한 자르는 지점 비율(쉼표)")
    ap.add_argument("--mods", default="")
    ap.add_argument("--pit4-rows", type=int, default=PIT4_ROWS)
    a = ap.parse_args()
    t0 = time.time()
    grid = _grid()
    cuts = [min(max(float(c), 0.1), 0.9) for c in a.cuts.split(",") if c.strip()]
    cut_idx = sorted({int(len(grid) * c) for c in cuts})
    syms = [s.strip() for s in a.symbols.split(",") if s.strip()]
    mods = [m for m in (a.mods.split(",") if a.mods else []) if m] or list(E.MODS)
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "cut_ms": [int(grid[i]) for i in cut_idx],
           "rows": int(len(grid)), "symbols": syms, "ind": {}, "geom": {}, "skipped": {}}
    done_syms = []
    for sym in syms:
        full = ind_run(sym, grid)
        if not full:
            out["skipped"][sym] = "no data / no features"
            print(f"{sym}: 데이터 없음 — 건너뜀", flush=True)
            continue
        p1 = {k: True for k in full}
        p2 = {k: True for k in full}
        by_cut = {}
        for mid_i in cut_idx:
            cut = int(grid[mid_i])
            part = ind_run(sym, grid[:mid_i])
            pert = ind_run(sym, grid, perturb=(cut, 1.5))
            c1 = cmp_rows(full, part, mid_i, list(full))
            c2 = cmp_rows(full, pert, mid_i, list(full))
            for k in full:
                p1[k] = p1[k] and c1.get(k, False)
                p2[k] = p2[k] and c2.get(k, False)
            by_cut[cut] = {"pit1": sum(c1.values()), "pit2": sum(c2.values()), "n": len(full)}
        warm = {}
        for k, v in full.items():
            fin = np.nonzero(np.isfinite(v))[0]
            warm[k] = None if not len(fin) else round(float((grid[fin[0]] - grid[0]) / 3_600_000), 1)
        pit4 = pit4_check(sym, grid, mods, n_rows=a.pit4_rows)
        pit4["ok"] = None if pit4["ok"] is None else bool(pit4["ok"] and np.all(grid % BAR_MS == 0))
        out["ind"][sym] = dict(pit1=p1, pit2=p2, by_cut=by_cut, warmup_h=warm,
                               pit4=pit4["ok"], pit4_detail=pit4)
        done_syms.append(sym)
        print(f"{sym}: PIT1 {sum(p1.values())}/{len(p1)} · PIT2 {sum(p2.values())}/{len(p2)} · "
              f"PIT4 {pit4['ok']}({pit4['checked']}) · 지점 {len(cut_idx)} · {time.time()-t0:.0f}s", flush=True)
        json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)

    # 기하: 처음 종목들(자르는 지점 여러 개)
    g2 = np.load(os.path.join(HIST, "v3ind_geom_1h.npz"), allow_pickle=False)["ts"].astype(np.int64)
    geom_syms = done_syms[:2] or syms[:1]
    for sym in geom_syms:
        res = {}
        for name, (fn, kind) in G.TERMS.items():
            v0, u0 = fn(sym, g2)
            ok1 = ok2 = True
            for c in cuts:
                gmid = int(g2[int(len(g2) * c)])
                v1, _ = fn(sym, g2, cut_ms=gmid)
                v2, _ = fn(sym, g2, perturb_ms=gmid)
                m = g2 < gmid
                ok1 &= bool(np.allclose(v0[m], v1[m], equal_nan=True, rtol=0, atol=1e-6))
                ok2 &= bool(np.allclose(v0[m], v2[m], equal_nan=True, rtol=0, atol=1e-6))
            ok4 = bool(np.all(u0[np.isfinite(v0)] <= g2[np.isfinite(v0)]))
            fin = np.nonzero(np.isfinite(v0))[0]
            res[name] = dict(pit1=ok1, pit2=ok2, pit4=ok4,
                             warmup_h=None if not len(fin) else round(float((g2[fin[0]] - g2[0]) / 3.6e6), 1))
            print(f"  {sym} {name}: PIT1={ok1} PIT2={ok2} PIT4={ok4}", flush=True)
        out["geom"][sym] = res
        json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)

    # 선별 결과 갱신
    try:
        s = json.load(open(SEL_JSON))
    except Exception:  # noqa: BLE001
        s = None
    if s:
        gsym = geom_syms[0] if geom_syms else None
        ind_pass = pit_decide(list(s.get("terminals") or {}), out, done_syms, geom_sym=gsym)
        for k, d in s["terminals"].items():
            d["pit_pass"] = ind_pass.get(k)
            d["pass_all"] = bool(d.get("pass_t") and d.get("pass_folds") and d.get("pass_rho")
                                 and (d["pit_pass"] is True))
        json.dump(s, open(SEL_JSON, "w"), indent=1, ensure_ascii=False)
        ok = [k for k, d in s["terminals"].items() if d["pass_all"]]
        print(f"선별 갱신: 통과 {len(ok)} — {ok}", flush=True)
    json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"저장 {OUT} · {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
