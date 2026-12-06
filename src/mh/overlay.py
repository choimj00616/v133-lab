"""4h 북의 **실행 타이밍 오버레이** — 5m/15m 레인의 새 역할 (2026-11-16 21:00 Opus 합의안 ②).

왜: 5m/15m 를 GP 레인으로 두면 보유 rung 이 4h~3d 로 같아서 "결정 격자만 촘촘한 4h 실험"이
되고 시행 수만 늘어난다.  반대로 4h 북의 결정은 ``bar_end + 1h``(= ``EXEC_MS``)에 체결되므로,
**그 1시간 안 어디서 체결하는 것이 나은가**는 GP 탐색이 아니라 측정 문제다.  이 모듈은 그 측정만
한다 (탐색·승격·게이트 없음, src 무변경).

측정:
  Δw 가 0 이 아닌 **모든 봉**에 대해, 현재 체결가 xpx[t](= bar_end+1h 종가) 대신
  (exec - j*step) 시각에 **끝나는** 5m/15m 봉의 종가로 체결했다면
      Δ_j = Σ_n |Δw_n| * sign(Δw_n) * (px_exec_n / px_j,n - 1) * 1e4
  만큼 북 수익률이 달라진다(bp, 명목 1 기준).  수수료·슬립은 체결 시점과 무관하므로 불변.
  판정: 오프셋 J+1개(15m 5 · 5m 13)를 동시에 보므로 **Bonferroni(α/(J+1))** CI 로 판정한다.

  python -m mh.overlay --lane 5m --top 5 --days 300

측정 창은 최근 ``--days``(기본 300)일이고 **H2 봉인 컷**이 기본으로 걸린다.  패널 ``p.ts`` 는
봉 **종료** 시각이고 체결은 ``ts + EXEC_MS`` 이므로, ``ts <= C.H2_START_MS - EXEC_MS`` 인 봉만
쓰면 읽는 서브바 종가가 모두 봉인 이전이다(게이트 ``validate.h2_index`` 와 같은 경계).
``--no-cut`` 은 봉인 구간을 재는 측정 전용이며 의사결정에 쓰지 않는다.
"""
import argparse
import json
import os
import sys
import time

os.environ["MH_TF"] = "4h"                     # 오버레이는 항상 4h 북을 평가한다
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mh import backtest as B  # noqa: E402
from mh import db as D  # noqa: E402
from mh import mhconfig as C  # noqa: E402
from mh import panel as P  # noqa: E402

SRC = {"5m": ("kline_5", 5), "15m": ("kline_15", 15)}
H_MS = 3_600_000


def _prices(sym, kind, t0_ms, t1_ms, cache, step_ms):
    if sym in cache:
        return cache[sym]
    pth = os.path.join(C.HIST_DIR, kind, f"{sym}.parquet")
    out = None
    if os.path.exists(pth):
        try:
            d = pd.read_parquet(pth, columns=["ts", "close"])
            ts = d.ts.values.astype(np.int64)          # kline ts = 봉 **시작** 시각
            m = (ts >= t0_ms) & (ts <= t1_ms)
            if m.any():
                ts = ts[m]
                # 종료 시각은 심볼당 한 번만 만든다: 300일 창에서 호출마다 더하면 핫스팟이 된다
                out = (ts, d.close.values.astype(np.float64)[m], ts + step_ms)
        except Exception:  # noqa: BLE001
            out = None
    cache[sym] = out
    return out


def _px_before(arr, t_ms, step_ms):
    """t_ms **이하에서 끝나는** 서브바의 종가.  kline ts 는 시작 시각이므로 종료는 ts+step.

    ``arr`` 은 ``(ts, px)`` 또는 ``(ts, px, ends)`` 다 — 뒤엣것은 ``_prices`` 가 종료 시각을
    미리 만들어 둔 형태다(같은 배열을 호출마다 더하지 않는다).
    """
    if arr is None:
        return np.nan
    ends = arr[2] if len(arr) > 2 else arr[0] + step_ms
    px = arr[1]
    i = int(np.searchsorted(ends, t_ms, side="right")) - 1
    if i < 0 or i >= len(px):
        return np.nan
    return float(px[i])


def _end_index(p, end_ms=None):
    """``end_ms`` 이후의 가격을 읽지 않도록 자른 마지막 봉 다음 인덱스.

    패널 ``p.ts`` 는 봉 **종료** 시각이고 체결은 ``ts + EXEC_MS`` 이므로, ``ts <= end_ms - EXEC_MS``
    인 봉까지 쓰면 그 봉의 체결 시각과 그 앞 1시간의 서브바 종가(``_px_before``)가 모두
    ``end_ms`` 이하에서 끝난다.  게이트의 ``validate.h2_index`` 와 같은 경계다.

    ``end_ms`` 가 None 이면 ``C.H2_START_MS``(H2 봉인), 0 이면 자르지 않는다.  봉 인덱스가
    아니라 ms 순간으로 비교한다(레인마다 봉 길이가 다르다).
    """
    if end_ms is None:
        end_ms = int(getattr(C, "H2_START_MS", 0) or 0)
    if not end_ms:
        return p.T
    limit = int(end_ms) - C.EXEC_MS
    i = int(np.searchsorted(np.asarray(p.ts), limit, side="right"))
    return int(min(max(i, 0), p.T))


def _boot(vals, days, n=2000, seed=11, alpha=0.05):
    d = pd.DataFrame({"v": np.asarray(vals, float), "c": np.asarray(days)})
    if not len(d):
        return None
    g = d.groupby("c").v.mean().values
    if len(g) < 3:
        return {"n": int(len(d)), "mean": float(d.v.mean()), "ci": None, "n_days": int(len(g))}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n, len(g)))
    m = g[idx].mean(1)
    lo, hi = float(np.percentile(m, 100 * alpha / 2)), float(np.percentile(m, 100 * (1 - alpha / 2)))
    return {"n": int(len(d)), "mean": float(d.v.mean()), "ci": [lo, hi], "n_days": int(len(g)),
            "judged_nonzero": bool(lo > 0 or hi < 0), "alpha": alpha}


def _active_epoch():
    """Active holdout epoch from the shared store, read-only (None = legacy / unavailable)."""
    con = None
    try:
        con = D.connect(ro=True)
        return D.active_epoch(con, create=False)
    except Exception:  # noqa: BLE001
        return None
    finally:
        if con is not None:
            con.close()


def seal_ms(ep=None):
    """Default measurement cut (2026-11-21, epochs): the legacy epoch keeps the H2 seal (bit
    identical to the gate's ``h2_index``); under an explicit epoch the overlay must not read
    that epoch's still-sealed holdout either, so it stops at the epoch's holdout start."""
    h2 = int(getattr(C, "H2_START_MS", 0) or 0)
    if not ep or ep.get("legacy"):
        return h2
    # D2 (wave 2): under a new epoch H2 is selection data; the epoch's own holdout is the seal
    return int(ep["ho_start_ms"])


def overlay_refusal(ep, end_ms):
    """Review minor 10: reason to refuse a measurement (None = allowed).  Under a non-legacy epoch
    the overlay holds no read claim, so it may not read past that epoch's holdout start (``--no-cut``
    = end 0 included).  The legacy epoch keeps the documented measurement-only ``--no-cut``."""
    if not ep or ep.get("legacy"):
        return None
    seal = seal_ms(ep)
    if not end_ms or int(end_ms) > int(seal):
        return ("end %s would read the holdout of epoch %s (seal %s)"
                % (end_ms or "no-cut", ep.get("epoch_id"), seal))
    return None


def run(lane="5m", top=5, days=300, time_s=240, write=True, end_ms=None):
    t0 = time.time()
    kind, step_min = SRC[lane]
    step_ms = step_min * 60_000
    p = P.get(max_age_h=12)
    ep = _active_epoch()
    seal = seal_ms(ep)
    end_ms = seal if end_ms is None else int(end_ms)
    # review minor 10: under a budgeted (non-legacy) epoch the overlay may never read the epoch's
    # holdout - neither with --no-cut nor with an --end-ms past the epoch's holdout start (it holds
    # no read claim).  Fail closed.
    why = overlay_refusal(ep, end_ms)
    if why:
        print("overlay: refused - %s" % why)
        return None
    i_end = _end_index(p, end_ms)          # H2 봉인 컷: 봉인 구간의 가격은 읽지 않는다
    lo = max(300, i_end - int(days * C.BARS_PER_DAY) - 2)
    if lo >= i_end:
        print("overlay: window empty after the seal cut (lo=%d end=%d)" % (lo, i_end))
        return None
    con = D.connect(ro=True)
    elites = [e for e in D.elites(con, lane="4h") if _is_gp(e)][:top]
    con.close()
    if not elites:
        print("overlay: no 4h GP elites to overlay")
        return None
    J = int(60 // step_min)
    step_ms = step_min * 60_000
    win_lo_ms = int(p.ts[lo]) - 2 * 86_400_000
    win_hi_ms = int(p.ts[i_end - 1]) + C.EXEC_MS - step_ms
    cache = {}
    acc = {j: [] for j in range(0, J + 1)}          # j=0: 현행(체결 시점), j>=1: j*step 앞
    turn_acc = {j: [] for j in range(0, J + 1)}
    days_acc = {j: [] for j in range(0, J + 1)}
    rows_n, j0_mismatch, j0_rel_max, truncated, cut_dropped_rows = 0, 0, 0.0, False, 0
    for e in elites:
        g = json.loads(e["genome"])
        try:
            _s, w = B.run(g, p)
        except Exception as ex:  # noqa: BLE001
            print("overlay: elite %s failed: %s" % (e["key"], ex))
            continue
        dw_all = np.abs(np.diff(w, axis=0)).sum(1)
        R = np.nonzero(dw_all > 1e-6)[0] + 1          # Δw 가 w[t]-w[t-1] 이므로 t
        R_all = R[R >= lo]
        R = R_all[R_all < i_end]
        cut_dropped_rows += int(len(R_all) - len(R))
        for t in R:
            if t < 1 or time.time() - t0 > time_s:
                truncated = truncated or time.time() - t0 > time_s
                break
            dw = w[t] - w[t - 1]
            idx = np.nonzero(np.abs(dw) > 1e-6)[0]
            if not len(idx):
                continue
            exec_ms = int(p.ts[t]) + C.EXEC_MS
            day = int(p.ts[t] // 86_400_000)
            imp = {j: 0.0 for j in acc}
            turn = 0.0
            for n in idx:
                sym = p.symbols[n]
                arr = _prices(sym, kind, win_lo_ms, win_hi_ms, cache, step_ms)
                if arr is None:
                    continue
                px0 = _px_before(arr, exec_ms, step_ms)
                if not np.isfinite(px0) or px0 <= 0:
                    continue
                ref = float(p.xpx[t, n])
                if np.isfinite(ref) and ref > 0:
                    rel = abs(px0 / ref - 1.0)
                    j0_mismatch += int(rel > 1e-3)          # 봉 종가 단위 차이(1e-3 상대)만 오차로 센다
                    j0_rel_max = max(j0_rel_max, rel)
                turn += abs(float(dw[n]))
                for j in acc:
                    pxj = _px_before(arr, exec_ms - j * step_ms, step_ms) if j else px0
                    if not np.isfinite(pxj) or pxj <= 0:
                        continue
                    imp[j] += abs(float(dw[n])) * float(np.sign(dw[n])) * (px0 / pxj - 1.0) * 1e4
            if turn <= 0:
                continue
            rows_n += 1
            for j in acc:
                acc[j].append(imp[j])
                turn_acc[j].append(turn)
                days_acc[j].append(day)
        if time.time() - t0 > time_s:
            truncated = True
            break
    if not acc[0]:
        print("overlay: no weight change rows in the window")
        return None
    alpha = 0.05 / (J + 1)                        # Bonferroni over the offsets
    per_turn = {}
    for j in acc:
        v = np.asarray(acc[j], float) / np.maximum(np.asarray(turn_acc[j], float), 1e-9)
        per_turn[j] = _boot(v, days_acc[j], alpha=alpha)
        per_turn[j]["sum_improve_bps"] = float(np.sum(acc[j]) / max(len(elites), 1))
        per_turn[j]["turn_sum"] = float(np.sum(turn_acc[j]))
    n_days_0 = (per_turn[0] or {}).get("n_days", 0)
    verdict = "no timing edge -> keep executing at bar_end + EXEC_MS (hour close)"
    if truncated:
        verdict = ("TRUNCATED (%ds): 측정이 상한에서 잘렸다 — 일수 %d, 행 %d. 판정 보류, "
                   "--time 을 늘려 다시 측정하라" % (time_s, n_days_0, rows_n))
    best = None
    for j in sorted(per_turn):
        d = per_turn[j]
        if j and d.get("ci") and d["judged_nonzero"] and d["mean"] > 0.5:
            if best is None or d["mean"] > per_turn[best]["mean"]:
                best = j
    if best and not truncated:
        verdict = ("timing edge: executing %d x %dm earlier improves the book by %+.2f bp per "
                   "turnover unit (Bonferroni CI %+0.2f..%+0.2f)" % (
                       best, step_min, per_turn[best]["mean"],
                       per_turn[best]["ci"][0], per_turn[best]["ci"][1]))
    h2_ms = int(seal or 0)                       # the active epoch's seal (legacy: H2)
    rep = {"ts": int(time.time()), "lane": lane, "source": kind, "elites": [e["key"] for e in elites],
           "window_rows": [int(lo), int(i_end)], "days": int(days),
           "end_ms": int(end_ms), "cut_applied": bool(end_ms),
           "cut_dropped_rows": int(cut_dropped_rows),
           "reads_sealed_region": bool(h2_ms and (not end_ms or end_ms > h2_ms)),
           "weight_change_rows": rows_n,
           "per_offset": {str(j): per_turn[j] for j in per_turn}, "verdict": verdict,
           "j0_xpx_mismatch": int(j0_mismatch), "j0_xpx_rel_max": float(j0_rel_max),
           "truncated": bool(truncated),
           "elapsed_s": round(time.time() - t0, 1)}
    print(json.dumps({k: rep[k] for k in ("lane", "weight_change_rows", "j0_xpx_mismatch",
                                          "j0_xpx_rel_max", "truncated", "elapsed_s",
                                          "verdict")}, ensure_ascii=False))
    for j in sorted(per_turn):
        d = per_turn[j]
        ci = d.get("ci")
        print("  j=%-2d n=%4d mean=%+.3f bp/turn ci=%s days=%d" % (
            j, d["n"], d["mean"], ("[%+.2f,%+.2f]" % (ci[0], ci[1])) if ci else "-", d["n_days"]))
    if write:
        os.makedirs(C.REPORT_DIR, exist_ok=True)
        out = _out_path(lane)
        json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)
        md = out.replace(".json", ".md")
        L = ["# 실행 타이밍 오버레이 — %s (%s)" % (lane, kind), "",
             "4h GP 엘리트 %d개의 가중 변화 %d건. 현재 체결(bar_end + 1h 종가) 대비 **%d분 앞선** 체결의 "
             "북 수익률 차이(bp / 턴오버 1). 판정 CI 는 Bonferroni(α/%d)." % (len(elites), rows_n, step_min, J + 1),
             "측정 창: 최근 %d일 (봉 %d~%d, %d행을 컷에서 제외).  **H2 봉인 컷**: %s 이후 가격은 "
             "읽지 않음%s."
             % (days, lo, i_end, cut_dropped_rows,
                (time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(end_ms / 1000))
                 if end_ms else "(컷 없음)"),
                "" if (end_ms and (not h2_ms or end_ms <= h2_ms)) else " — 측정 전용, 의사결정 금지"),
             "", "| 앞선 시간 | n | 평균 (bp/turnover) | CI | 일수 |", "|---|---|---|---|---|"]
        for j in sorted(per_turn):
            d = per_turn[j]
            ci = d.get("ci")
            L.append("| -%d분 | %d | %+.3f | %s | %d |" % (
                j * step_min, d["n"], d["mean"],
                ("[%+.2f,%+.2f]" % (ci[0], ci[1])) if ci else "-", d["n_days"]))
        L += ["", "**판정**: " + verdict, "",
              "j=0 이 4h 북의 실제 체결가(xpx)와 1e-3 이상 다른 종목 수: %d (최대 상대오차 %.1e).  이 측정은 실행 시점만 바꾼다"
              "(수수료·슬립 불변, 알파 주장 아님).  유의한 양(+) 값이 없으면 5m/15m 는 GP 레인으로 "
              "되돌리지 않고 현행 1시간 지연 체결을 유지한다." % (j0_mismatch, j0_rel_max)]
        open(md, "w").write("\n".join(L) + "\n")
        print("->", out, md)
    return rep


def _out_path(lane):
    """Overlay report path.  A ``TERMS_V2`` process writes ``overlay_<lane>_v2_latest``
    so it never overwrites the V1 overlay (N1, 2026-11-19); V1 keeps the old name."""
    tag = "_v2" if getattr(C, "TERMS_VERSION", "V1") == "V2" else ""
    return os.path.join(C.REPORT_DIR, f"overlay_{lane}{tag}_latest.json")


def _is_gp(e):
    try:
        return json.loads(e["genome"]).get("kind") == "gp"
    except Exception:  # noqa: BLE001
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", default="5m", choices=sorted(SRC))
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--days", type=int, default=300)
    ap.add_argument("--end-ms", type=int, default=None,
                    help="봉인 컷 시각(ms UTC). 기본: C.H2_START_MS (2026-11-16 00:00Z)")
    ap.add_argument("--no-cut", action="store_true",
                    help="봉인 컷 해제 — 봉인 구간 측정 전용(의사결정 금지)")
    ap.add_argument("--time", type=int, default=240)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    run(lane=a.lane, top=a.top, days=a.days, time_s=a.time, write=not a.no_write,
        end_ms=0 if a.no_cut else a.end_ms)


if __name__ == "__main__":
    main()
