"""페어 17전략 maker 오프라인 재현 판정 — 2026-12-15 단 1회 판정기.

사전등록: ``reports/prereg_pair_arb_20261121.md`` (이 파일의 sha256 이 그 문서에 적혀 있다).
바꾸면 그 sha256 이 깨진다 — 그것이 곧 재등록 사유다.

판정식 (고정)
    모집단   arena ``trades`` 중 ``strategy IN NAMES``, ``ts_open >= T0`` 이고 ``T0 <= ts_close < T1`` 인
             **페어 거래 1건 = 1행**(``symbol='A|B'``, ``gross_bps`` 는 두 레그 합).  다리별 행이 아니다.
    지표     거래별 ``gross_bps`` (원장 정의 그대로, 비용 차감 전).
    검정     UTC 일(``ts_close // 86_400_000``) 블록 부트스트랩 10,000회.  재표집한 날들의 거래를 합쳐
             **거래 가중 평균**을 통계량으로 쓰고, 그 부트스트랩 분포의 표준편차 ``SE`` 에
             ``t(df = 일수-1, 0.975)`` 를 곱한 구간(``mean ± t·SE``)을 95% CI 로 쓴다.
             (퍼센타일 CI 는 블록이 14~24개일 때 좁게 나와 판정이 PASS 쪽으로 기운다 — Opus 1차 지적.)
    판정     95% CI 하한 > 4.0 bps → PASS (maker 오프라인 재현, maker 실행 전환 검토).
             그 외 → FAIL → 17전략 전부 ``retired``.
    표본     거래가 있는 UTC 일 14개 이상 **그리고** 거래 5,000건 이상. 하나라도 못 채우면
             INSUFFICIENT — 미달로 간주해 은퇴한다(판정 연장·재관측 없음).

시각 규칙: ``--asof`` 를 주지 않으면 **지금**과 T1 중 이른 쪽까지만 본다.  최종 판정은 지금이
T1 + 10분 이후일 때만 내고, 최종 파일이 이미 있으면 덮어쓰지 않는다.

읽기 전용. ``--asof`` 는 배관 점검용이며 T1 이전 값이면 판정이 아니라 '중간 관측'으로만 적는다.

  python analysis/prereg_pair_gate_20261121.py --asof 2026-11-22T10:00:00+09:00 --no-write
  python analysis/prereg_pair_gate_20261121.py            # 12-15 판정(그 전에 돌리면 중간 관측)
"""
import argparse
import json
import math
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import numpy as np

BASE = os.environ.get("V133_BASE", "/opt/v133_evo")
DB = "file:%s/db/arena.sqlite?mode=ro" % BASE
REPORTS = os.path.join(BASE, "reports")
KST = timezone(timedelta(hours=9))

# ---- 고정 상수 (사전등록과 같은 값) -----------------------------------------
NAMES = (
    "cx_pair_arb_l1_x_pair_arb_l1_g17_11",
    "cx_pair_arb_l1_x_pair_arb_l1_g17_8",
    "cx_pair_arb_l1_x_pair_arb_l1_g18_14",
    "cx_pair_arb_l1_x_pair_arb_l1_g18_2",
    "cx_pair_arb_l1_x_pair_arb_l1_g18_5",
    "cx_pair_arb_l1_x_pair_arb_l1_g18_6",
    "pair_arb_l1_burst_burst_g16_19",
    "pair_arb_l1_burst_burst_g16_6",
    "pair_arb_l1_burst_g15_24",
    "pair_arb_l1_burst_g17_18",
    "pair_arb_l1_burst_g17_19",
    "pair_arb_l1_burst_g17_29",
    "pair_arb_l1_g14_3",
    "pair_arb_l1_g14_7",
    "pair_arb_l1_g15",
    "pair_arb_l1_g18_37",
    "pair_arb_l1_g20_8",
)
T0 = int(datetime(2026, 11, 21, 9, 0, tzinfo=KST).timestamp() * 1000)     # 11-21 09:00 KST
T1 = int(datetime(2026, 12, 15, 9, 0, tzinfo=KST).timestamp() * 1000)     # 12-15 09:00 KST
FINAL_GRACE_MS = 10 * 60 * 1000        # T1 + 10분 뒤에야 최종 판정
MIN_DAYS = 14
MIN_TRADES = 5000
THRESH_BPS = 4.0
BOOT = 10000
SEED = 20261121
ALPHA = 0.05


# --------------------------------------------------------------- t 분포 (scipy 없이)
def _betacf(a, b, x):
    """Regularized incomplete beta continued fraction (Numerical Recipes)."""
    maxit, eps, fpmin = 200, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_sf(t, df):
    """P(T > t) for t >= 0."""
    return 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))


def t_ppf(p, df):
    """t 분위수 (0.5 < p < 1) — 이분법."""
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_sf(mid, df) > 1.0 - p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def load(asof_ms):
    con = sqlite3.connect(DB, uri=True)
    q = ("SELECT strategy, symbol, side, ts_open, ts_close, gross_bps, net_bps, exit_reason "
         "FROM trades WHERE strategy IN (%s) AND ts_close >= ? AND ts_close < ? "
         "ORDER BY ts_close" % ",".join("?" * len(NAMES)))
    rows = con.execute(q, list(NAMES) + [T0, asof_ms]).fetchall()
    keep = [r for r in rows if int(r[3]) >= T0]
    con.close()
    return keep, len(rows) - len(keep)


def summarise(rows):
    g = np.array([float(r[5]) for r in rows], dtype=float)
    net = np.array([float(r[6]) for r in rows], dtype=float)
    day = np.array([int(r[4]) // 86_400_000 for r in rows], dtype=np.int64)
    out = {
        "trades": int(len(g)),
        "days": int(len(set(day.tolist()))),
        "gross_mean_bps": float(g.mean()) if len(g) else None,
        "gross_median_bps": float(np.median(g)) if len(g) else None,
        "net_mean_bps": float(net.mean()) if len(net) else None,
        "exit_reasons": {},
        "by_strategy": {},
    }
    for r in rows:
        k = r[7] or "?"
        out["exit_reasons"][k] = out["exit_reasons"].get(k, 0) + 1
        d = out["by_strategy"].setdefault(r[0], {"trades": 0, "gross_sum": 0.0})
        d["trades"] += 1
        d["gross_sum"] += float(r[5])
    for d in out["by_strategy"].values():
        d["gross_mean_bps"] = round(d.pop("gross_sum") / d["trades"], 3)
    return out, g, day


def block_bootstrap(g, day, reps=BOOT, seed=SEED, alpha=ALPHA):
    """UTC 일 블록 부트스트랩: 날을 복원추출하고 뽑힌 날들의 거래를 합쳐 거래 가중 평균."""
    uniq = np.unique(day)
    idx_by_day = {d: np.nonzero(day == d)[0] for d in uniq}
    rng = np.random.default_rng(seed)
    stats = np.empty(reps, dtype=float)
    for i in range(reps):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        sel = np.concatenate([idx_by_day[uniq[j]] for j in pick])
        stats[i] = g[sel].mean()
    mean = float(g.mean())
    se = float(stats.std(ddof=1))
    df = max(1, len(uniq) - 1)
    tq = t_ppf(1 - alpha / 2.0, df)
    return {"reps": reps, "seed": seed, "blocks": int(len(uniq)), "df": int(df),
            "mean": mean, "se": se, "t_crit": float(tq), "ci_level": 1 - alpha,
            "ci": [mean - tq * se, mean + tq * se],
            "pct_ci": [float(np.percentile(stats, 100 * alpha / 2)),
                       float(np.percentile(stats, 100 * (1 - alpha / 2)))]}


def verdict_of(s, ci):
    if s["trades"] < MIN_TRADES or s["days"] < MIN_DAYS:
        return "INSUFFICIENT", ("trades %d (>=%d) days %d (>=%d) — 미달로 간주, 17전략 은퇴"
                                % (s["trades"], MIN_TRADES, s["days"], MIN_DAYS))
    if ci["ci"][0] > THRESH_BPS:
        return "PASS", ("CI 하한 %+.3f > %.1f bps — maker 오프라인 재현" % (ci["ci"][0], THRESH_BPS))
    return "FAIL", ("CI 하한 %+.3f <= %.1f bps — 17전략 전부 은퇴" % (ci["ci"][0], THRESH_BPS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=None, help="ISO 시각(기본: 지금, T1 을 넘지 않는다)")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()

    now_ms = int(time.time() * 1000)
    if a.asof:
        asof_ms = min(int(datetime.fromisoformat(a.asof).timestamp() * 1000), T1)
    else:
        asof_ms = min(now_ms, T1)
    final = now_ms >= T1 + FINAL_GRACE_MS and asof_ms == T1   # 부분 창으로 '최종'을 쓰지 않는다
    final_path = os.path.join(REPORTS, "pair_gate_20261215.json")
    if final and os.path.exists(final_path) and not a.no_write:
        print("ABORT: final verdict already exists at %s — not overwriting" % final_path)
        return

    rows, dropped_open = load(asof_ms)
    if not rows and not final:
        print("no trades in [T0, %s)" % datetime.fromtimestamp(asof_ms / 1000, KST).isoformat())
        return
    if rows:
        s, g, day = summarise(rows)
        ci = block_bootstrap(g, day)
    else:                                  # 최종 시점에 거래 0건 → 사전등록대로 INSUFFICIENT 기록
        s = {"trades": 0, "days": 0, "gross_mean_bps": None, "gross_median_bps": None,
             "net_mean_bps": None, "exit_reasons": {}, "by_strategy": {}}
        ci = {"reps": BOOT, "seed": SEED, "blocks": 0, "df": 1, "mean": None, "se": None,
              "t_crit": None, "ci_level": 1 - ALPHA, "ci": [None, None], "pct_ci": [None, None]}
    verdict, why = verdict_of(s, ci)
    label = verdict if final else "중간 관측 (판정 아님)"

    rep = {"kind": "prereg_pair_gate", "generated_at": datetime.now(KST).isoformat(),
           "asof": datetime.fromtimestamp(asof_ms / 1000, KST).isoformat(),
           "t0": datetime.fromtimestamp(T0 / 1000, KST).isoformat(),
           "t1": datetime.fromtimestamp(T1 / 1000, KST).isoformat(),
           "final": final, "label": label,
           "verdict": verdict if final else "NOT_FINAL", "verdict_why": why,
           "rules": {"names": list(NAMES), "min_days": MIN_DAYS, "min_trades": MIN_TRADES,
                     "thresh_bps": THRESH_BPS, "boot": BOOT, "seed": SEED, "alpha": ALPHA,
                     "ci": "mean ± t(df=days-1, 0.975) * SE_boot",
                     "population": "pair TRADE rows (symbol='A|B'), ts_open>=T0, T0<=ts_close<T1"},
           "dropped_open_before_t0": int(dropped_open),
           "sample": s, "ci": ci}
    print(json.dumps({k: rep[k] for k in ("asof", "final", "label", "verdict_why",
                                          "dropped_open_before_t0")}, ensure_ascii=False))
    if rows:
        print("trades %d days %d gross %+.3f net %+.3f CI(t) [%+.3f,%+.3f] pct [%+.3f,%+.3f]"
              % (s["trades"], s["days"], s["gross_mean_bps"], s["net_mean_bps"],
                 ci["ci"][0], ci["ci"][1], ci["pct_ci"][0], ci["pct_ci"][1]))
    if a.no_write:
        return
    os.makedirs(REPORTS, exist_ok=True)
    tag = "20261215" if final else "asof_" + datetime.fromtimestamp(
        asof_ms / 1000, KST).strftime("%Y%m%dT%H%M")
    p = os.path.join(REPORTS, "pair_gate_%s.json" % tag)
    json.dump(rep, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("->", p)


if __name__ == "__main__":
    main()
