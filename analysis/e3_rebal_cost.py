"""E3 — 리밸런스 주기를 72h→24h→12h→4h 로 줄일 때 회전(total variation)·비용·gross 의 스케일링.

사전 정의(2026-11-17 21:00 Opus 합의):
  4h 엘리트 5개 × rebal{18,6,3,1}(72/24/12/4h) × smooth{0.85 고정, 시간등가}
  → TV(h) = TV72 · (72/h)^β,  Δgross(h) = gross(h) − gross(18봉) 의 블록 부트스트랩 CI.
  판정: β≤0.3 이고 Δgross CI 하한>0 인 엘리트가 3/5 이상 → A(5m 전용 rebal) 조건부 재검토,
        β≥0.7 이거나 Δgross CI 가 0 을 포함 → A 기각 유지.

읽기 전용: 패널은 캐시에서 읽고(`PN.load`, 저장 없음) DB 는 mode=ro. 서비스·원장 무접촉.
"""
import json
import math
import os
import sqlite3
import sys
import time

import numpy as np

sys.path.insert(0, "/opt/v133_evo/src")
from mh import backtest as B          # noqa: E402
from mh import mhconfig as C          # noqa: E402
from mh import panel as PN            # noqa: E402

BASE = "/opt/v133_evo"
OUT_JSON = os.path.join(BASE, "reports", "e3_rebal_cost.json")
OUT_MD = os.path.join(BASE, "reports", "e3_rebal_cost.md")
MS_20231101 = 1_698_796_800_000       # 2023-11-01 00:00 UTC
REBALS = (18, 6, 3, 1)                # 4h 봉: 72h / 24h / 12h / 4h
SMOOTH = ("fixed", "timeeq")


def load_elites(n=5):
    con = sqlite3.connect(f"file:{BASE}/db/mh.sqlite?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT key, sr, gen, island, genome FROM genomes "
            "WHERE lane='4h' AND status='elite' ORDER BY sr DESC LIMIT ?", (n,)).fetchall()
    finally:
        con.close()
    return [dict(key=k, sr=s, gen=g, island=i, genome=json.loads(js)) for k, s, g, i, js in rows]


def smooth_for(mode, reb):
    """0.85 는 '18봉당' 0.85 다. 시간등가는 같은 감쇠 시간상수로 환산: λ_h = 0.85^(18/h)."""
    return 0.85 if mode == "fixed" else float(0.85 ** (18.0 / reb))


def daily_sum(x, lo, hi, per_day):
    y = np.asarray(x[lo:hi], float)
    k = (len(y) // per_day) * per_day
    if k < per_day * 10:
        return y
    return y[len(y) - k:].reshape(-1, per_day).sum(1)


def block_ci(d, block=5, reps=2000, seed=7):
    """일별 차분 d 의 블록 부트스트랩 평균(연율)과 95% CI."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 20:
        return float("nan"), float("nan"), float("nan")
    n = len(d)
    nb = max(1, n // block)
    starts_all = np.arange(max(1, n - block + 1))
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    for r in range(reps):
        st = rng.choice(starts_all, size=nb, replace=True)
        idx = (st[:, None] + np.arange(block)[None, :]) % n
        means[r] = d[idx].mean()
    return float(d.mean() * 365.0), float(np.percentile(means, 2.5) * 365.0), float(np.percentile(means, 97.5) * 365.0)


def stats(s, lo, hi):
    ann = C.BARS_PER_YEAR
    net = np.asarray(s["net"][lo:hi], float)
    gro = np.asarray(s["gross"][lo:hi], float)
    cost = np.asarray(s["cost"][lo:hi], float)
    turn = np.asarray(s["turn"][lo:hi], float)
    expo = np.asarray(s["expo"][lo:hi], float)
    ok = np.isfinite(net) & np.isfinite(gro)
    if ok.sum() < 30:
        return None
    n = net[ok]
    sd = n.std(ddof=1)
    return dict(bars=int(ok.sum()),
                net_ann=float(n.mean() * ann),
                gross_ann=float(gro[ok].mean() * ann),
                cost_ann=float(cost[ok].mean() * ann),
                sr=float(n.mean() / sd * math.sqrt(ann)) if sd > 1e-12 else 0.0,
                tv_ann=float(np.nanmean(turn[ok]) * ann),
                expo_ann=float(np.nanmean(expo[ok])))


def fit_beta(hours, tv):
    """ln TV = ln TV72 + β·ln(72/h)  →  ln TV 를 ln h 에 회귀, β = -기울기."""
    h = np.asarray(hours, float)
    y = np.asarray(tv, float)
    ok = np.isfinite(y) & (y > 0)
    if ok.sum() < 3:
        return float("nan"), float("nan")
    x = np.log(h[ok])
    yl = np.log(y[ok])
    b, a = np.polyfit(x, yl, 1)
    pred = a + b * x
    ss = 1.0 - ((yl - pred) ** 2).sum() / max(((yl - yl.mean()) ** 2).sum(), 1e-12)
    return float(-b), float(ss)


def main():
    t0 = time.time()
    p = PN.load()
    if p is None:
        raise SystemExit("panel cache missing (PN.load returned None)")
    lo = int(np.searchsorted(p.ts, MS_20231101))
    hi = int(np.searchsorted(p.ts, C.HOLDOUT_START_MS))
    # 잠금 홀드아웃([hi, ...))은 읽지 않는다(H15): 이 스크립트는 선택 구간만 쓴다.
    print(f"panel T={p.T} N={p.N} ts {np.datetime64(int(p.ts[0] * 1000), 'ms')}.."
          f"{np.datetime64(int(p.ts[-1] * 1000), 'ms')}", flush=True)
    print(f"선택구간 rows [{lo},{hi}) = {hi - lo}바 (홀드아웃 미열람)", flush=True)

    els = load_elites(5)
    out = dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"), panel=dict(T=p.T, N=p.N),
               window=dict(sel=[lo, hi], holdout="locked-not-read", perm_day=C.BARS_PER_DAY),
               elites=[], rule=dict(beta_le=0.3, need=3))

    for e in els:
        row = dict(key=e["key"], sr_db=e["sr"], gen=e["gen"], island=e["island"],
                   book=e["genome"]["book"], runs={})
        for mode in SMOOTH:
            vs, nets, grosses, turns, curvs = [], [], [], [], {}
            for reb in REBALS:
                g = json.loads(json.dumps(e["genome"]))
                g["book"]["rebal"] = int(reb)
                g["book"]["smooth"] = smooth_for(mode, reb)
                s, w = B.run(g, p, ml_start=0)
                st = stats(s, lo, hi)
                gd = daily_sum(s["gross"], lo, hi, C.BARS_PER_DAY)
                curvs[reb] = gd
                st.update(reb=reb, hours=reb * C.BAR_HOURS, smooth=g["book"]["smooth"])
                row["runs"][f"{mode}_{reb}"] = st
                vs.append(st["tv_ann"])
                nets.append(st["net_ann"])
                grosses.append(st["gross_ann"])
                turns.append(st["tv_ann"])
                print(f"  {e['key'][:8]} {mode:6s} reb={reb:2d} TV/yr={st['tv_ann']:6.1f} "
                      f"gross={st['gross_ann']:+7.3f} net={st['net_ann']:+7.3f} sr={st['sr']:+.2f}", flush=True)
            beta, r2 = fit_beta([r * C.BAR_HOURS for r in REBALS], vs)
            dgs = {}
            for reb in REBALS[1:]:
                d = curvs[reb] - curvs[REBALS[0]]
                m, c0, c1 = block_ci(d)
                dgs[f"gross_{reb}_minus_18"] = dict(mean_ann=m, lo=c0, hi=c1,
                                                    ci_pos=bool(np.isfinite(c0) and c0 > 0))
            row.setdefault("beta", {})[mode] = dict(beta=beta, r2=r2,
                                                    tv_ann=vs, net_ann=nets, gross_ann=grosses)
            row.setdefault("dgross", {})[mode] = dgs
        b = row["beta"]["timeeq"]["beta"]
        dg = row["dgross"]["timeeq"]
        pos = bool(dg["gross_1_minus_18"]["ci_pos"])
        row["verdict"] = dict(beta_timeeq=b, dgross_1_ci_pos=bool(pos),
                              condition=bool(np.isfinite(b) and b <= 0.3 and pos))
        out["elites"].append(row)
        print(f"  → β(timeeq)={b:.2f}  Δgross(4h-72h) CI>0={pos}", flush=True)

    cond = sum(1 for r in out["elites"] if r["verdict"]["condition"])
    betas = [r["beta"]["timeeq"]["beta"] for r in out["elites"] if np.isfinite(r["beta"]["timeeq"]["beta"])]
    any_ci_zero = any(not v["ci_pos"] for r in out["elites"]
                      for k, v in r["dgross"]["timeeq"].items() if k == "gross_1_minus_18")
    out["summary"] = dict(
        n=len(out["elites"]), condition_met=cond, need=3,
        beta_timeeq=betas, beta_median=float(np.median(betas)) if betas else None,
        verdict=("A 조건부 재검토" if cond >= 3 and betas and max(betas) <= 0.3 else "A 기각 유지"),
        seconds=round(time.time() - t0, 1))
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    # ---- markdown
    L = ["# E3 — 리밸런스 주기 vs 회전·비용 (4h 엘리트 5개)", "",
         f"생성 {out['generated']} · 패널 T={p.T} N={p.N} · 선택구간 {hi - lo}바 · "
         f"β 기준선 rebal=18봉(72h), smooth 시간등가 λ_h=0.85^(18/h)", "",
         "| 엘리트 | β(timeeq) | R² | TV(72h) | TV(24h) | TV(12h) | TV(4h) | net(72h) | net(4h) | Δgross(4h−72h) CI | 판정 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["elites"]:
        bt = r["beta"]["timeeq"]
        runs = r["runs"]
        dg = r["dgross"]["timeeq"]["gross_1_minus_18"]
        L.append(f"| `{r['key'][:8]}` | {bt['beta']:.2f} | {bt['r2']:.3f} | "
                 f"{runs['timeeq_18']['tv_ann']:.1f} | {runs['timeeq_6']['tv_ann']:.1f} | "
                 f"{runs['timeeq_3']['tv_ann']:.1f} | {runs['timeeq_1']['tv_ann']:.1f} | "
                 f"{runs['timeeq_18']['net_ann']:+.3f} | {runs['timeeq_1']['net_ann']:+.3f} | "
                 f"{dg['mean_ann']:+.3f} [{dg['lo']:+.3f},{dg['hi']:+.3f}] | "
                 f"{'조건충족' if r['verdict']['condition'] else '-'} |")
    s = out["summary"]
    L += ["", f"**요약**: β(timeeq) 중앙값 {s['beta_median']:.2f} · 조건충족 {s['condition_met']}/5 "
          f"(필요 {s['need']}) → **{s['verdict']}**", "",
          "판정 규칙(사전 고정): β≤0.3 이고 Δgross(4h−72h) CI 하한>0 인 엘리트가 3/5 이상이면 A 조건부 재검토, "
          "β≥0.7 이거나 CI 가 0 을 포함하면 A 기각 유지."]
    with open(OUT_MD, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[-4:]), flush=True)
    print(f"saved {OUT_JSON} / {OUT_MD} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
