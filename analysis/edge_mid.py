"""edge_mid — the fixed per-family measurement of the live short-horizon arena.

    2026-11-15 21:00 Opus round: alpha_cm = net + round-trip fee is NOT skill, it is the cost
    identity (alpha_cm ~ -(entry spread + 1 bps), corr 0.949).  The honest fixed indicator is

        edge_mid (bps) = net_bps + FEE_BPS_ROUND_TRIP + entry_spread_bps + SLIP_BPS_FIXED

    i.e. the trade's mid-to-mid edge before fees, spread and slippage.  Compare it with the
    round-trip cost (fee + spread + slip) to judge a family.

Reads the ledger read-only (SQLite URI mode=ro) and the entry spread recorded in
``trades.features``.  Cluster-robust CI: 10-minute time buckets (all symbols pooled; H15), so a family that opens
40 clips in one move does not get 40 independent samples.

  python analysis/edge_mid.py --hours 24
"""
import argparse
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np  # noqa: E402
import config as CFG  # noqa: E402

BASE = CFG.BASE
DB = "file:%s/db/arena.sqlite?mode=ro" % BASE
FEE = float(CFG.FEE_BPS_ROUND_TRIP)
SLIP = float(CFG.SLIP_BPS_FIXED)


def load(hours):
    con = sqlite3.connect(DB, uri=True)
    since = int((time.time() - hours * 3600) * 1000)
    rows = con.execute("""
        SELECT t.strategy, t.symbol, t.side, t.ts_close, t.net_bps, t.gross_bps, t.fee_bps,
               t.slip_bps, t.hold_sec, t.exit_reason, t.features, s.family
        FROM trades t LEFT JOIN strategies s ON s.name = t.strategy
        WHERE t.ts_close IS NOT NULL AND t.ts_close >= ?
    """, (since,)).fetchall()
    con.close()
    out = []
    for r in rows:
        fam = r[11] or "-"
        sp = 0.0
        if r[10]:
            try:
                sp = float(json.loads(r[10]).get("spread_bps") or 0.0)
            except Exception:  # noqa: BLE001
                sp = 0.0
        out.append({"strategy": r[0], "symbol": r[1], "side": r[2], "ts": r[3], "net": r[4] or 0.0,
                    "gross": r[5] or 0.0, "fee": r[6] or FEE, "slip": r[7] or SLIP, "hold": r[8] or 0.0,
                    "exit": r[9], "spread": sp, "family": fam})
    return out


PAIR_FEE_MIN = 20.0          # 22 = 2 x 11: 페어 행 판별


def _row_cost(t):
    """(fee, slip) **실제 차감액** 기준.

    이전 버전은 기본 인자 11/1 을 써서 페어 행(22/2)의 edge_mid 를 12 bps 낮게 냈다(2026-11-16 수정).
    그런데 원장은 단일 레그에도 slip_bps=2 를 기록하지만 실제 차감은 진입 1 bps 뿐이다
    (arena._open 은 진입에만 슬립, 청산은 bid/ask).  그래서
      * 페어 : 기록값 그대로 (22 / 2 — net = gross - 24 확인)
      * 단일 : slip = min(기록, 1)
    을 쓴다.  기록과 차감이 다른 것은 원장 쪽 결함이며 src 수정은 별도 승인 사항이다.
    """
    fee = float(t["fee"])
    slip = float(t["slip"])
    if fee < PAIR_FEE_MIN:
        slip = min(slip, SLIP)
    return fee, slip


def edge_mid(t, fee=None, slip=None):
    f, s = _row_cost(t)
    f = f if fee is None else float(fee)
    s = s if slip is None else float(slip)
    return t["net"] + f + t["spread"] + s


def cluster_stats(vals, keys):
    """pooled mean with a cluster-robust 95 % CI.

    SE = sqrt(sum_g (sum_{i in g} (x_i - mean))^2) / n  (clusters = keys, small-sample factor G/(G-1)).
    H15: the previous SE was std(cluster means)/sqrt(G), which is inconsistent with the pooled mean when
    clusters differ in size, and the clusters were (symbol, 10-min), which ignores the common time factor
    across symbols (many symbols open on the same market move) -> CI too narrow.  report() now clusters
    on the 10-min time bucket alone (all symbols in one cluster) and keeps the old (symbol, bucket)
    clustering only as ``ci_sym_bucket`` for comparison."""
    v = np.asarray(vals, float)
    if len(v) < 10:
        return {"n": int(len(v)), "mean": float(np.mean(v)) if len(v) else 0.0, "ci": None,
                "n_clusters": 0, "t": None}
    g = {}
    for i, k in enumerate(keys):
        g.setdefault(k, []).append(i)
    mean = float(np.mean(v))
    G = len(g)
    if G > 1:
        d = v - mean
        sc = np.array([d[ix].sum() for ix in g.values()])
        se = float(np.sqrt(G / (G - 1.0) * float((sc * sc).sum())) / len(v))
    else:
        se = float("inf")
    return {"n": int(len(v)), "mean": mean, "ci": [mean - 1.96 * se, mean + 1.96 * se],
            "n_clusters": int(G), "t": mean / se if (se > 0 and np.isfinite(se)) else None}


def bucket(ts):
    return int(ts // 600_000)


def report(rows, hours):
    fam = {}
    for t in rows:
        fam.setdefault(t["family"], []).append(t)
    out = {}
    for f, lst in sorted(fam.items(), key=lambda x: -len(x[1])):
        keys = [bucket(t["ts"]) for t in lst]                      # time only: common factor across symbols
        keys_sb = [(t["symbol"], bucket(t["ts"])) for t in lst]    # legacy, comparison only
        em = cluster_stats([edge_mid(t) for t in lst], keys)
        em["ci_sym_bucket"] = cluster_stats([edge_mid(t) for t in lst], keys_sb)["ci"]
        net = cluster_stats([t["net"] for t in lst], keys)
        sp = float(np.median([t["spread"] for t in lst]))
        fees = [_row_cost(t) for t in lst]
        fee_med = float(np.median([f for f, _ in fees]))
        slip_med = float(np.median([sp for _, sp in fees]))
        cost = fee_med + sp + slip_med
        out[f] = {"n": len(lst), "n_strategies": len({t["strategy"] for t in lst}),
                  "edge_mid": em, "net": net, "spread_med": round(sp, 2),
                  "fee_med": round(fee_med, 2), "slip_med": round(slip_med, 2),
                  "cost_rt": round(cost, 2),
                  "edge_over_cost": round(em["mean"] / cost, 3) if cost else None,
                  "hold_med_s": round(float(np.median([t["hold"] for t in lst])), 1),
                  "long_share": round(float(np.mean([t["side"] > 0 for t in lst])), 3),
                  "sl_tp_time": {k: sum(1 for t in lst if t["exit"] == k) for k in ("sl", "tp", "time", "trail")}}
    keys = [bucket(t["ts"]) for t in rows]
    tot = {"n": len(rows), "n_strategies": len({t["strategy"] for t in rows}),
           "edge_mid": cluster_stats([edge_mid(t) for t in rows], keys),
           "net": cluster_stats([t["net"] for t in rows], keys)}
    return {"hours": hours, "since": datetime.fromtimestamp(time.time() - hours * 3600,
                                                            timezone.utc).isoformat(),
           "fee_bps_default": FEE, "slip_bps_default": SLIP,
           "cost_basis": "per-row fee_bps + charged slip (pair rows 22/2, single-leg 11/1)",
           "pool": tot, "families": out}


def write_md(rep, path):
    p = rep["pool"]
    ci0 = p["edge_mid"]["ci"] or [0.0, 0.0]
    lines = [f"# edge_mid — 라이브 아레나 (최근 {rep['hours']}시간, {rep['since']}Z 기준)", "",
             f"정의: `edge_mid = net_bps + **그 행의** fee_bps + 진입스프레드 + **그 행의** slip_bps` (bps, 중간가→중간가 엣지)",
             f"비용 기준: 단일 레그 11/1, 페어 22/2 — **행별 실제 차감액**.  (이전 버전은 기본 11/1 로 페어를 12 bps 과소평가했다 — 2026-11-16 수정)",
             f"전체: {p['n']:,}건 · 전략 {p['n_strategies']}개 · edge_mid **{p['edge_mid']['mean']:+.2f}** "
             f"[{ci0[0]:+.2f},{ci0[1]:+.2f}] · 클러스터 {p['edge_mid']['n_clusters']:,}"
             f" · net {p['net']['mean']:+.2f}", "",
             "| 패밀리 | 건수 | 전략 | edge_mid | 95% CI | 스프레드 | 왕복비용 | edge/비용 | net | 보유중간(s) | 롱% |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f, d in rep["families"].items():
        ci = d["edge_mid"]["ci"]
        cis = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "n<10"
        eoc = f"{d['edge_over_cost']:.2f}" if d["edge_over_cost"] is not None else "-"
        lines.append(f"| {f} | {d['n']:,} | {d['n_strategies']} | {d['edge_mid']['mean']:+.2f} | "
                     f"{cis} | {d['spread_med']:.2f} | {d['cost_rt']:.2f} | "
                     f"{eoc} | {d['net']['mean']:+.2f} | {d['hold_med_s']:.0f} | "
                     f"{100*d['long_share']:.0f}% |")
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--out", default=os.path.join(BASE, "reports", "edge_mid_latest.json"))
    a = ap.parse_args()
    rows = load(a.hours)
    rep = report(rows, a.hours)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1, default=float)
    md = os.path.join(BASE, "reports", "edge_mid_latest.md")
    write_md(rep, md)
    print("pool:", json.dumps(rep["pool"], default=float))
    for f, d in rep["families"].items():
        print(f"{f:16s} n={d['n']:6d} edge_mid={d['edge_mid']['mean']:+7.2f} "
              f"ci={[round(x, 2) for x in (d['edge_mid']['ci'] or [])]} cost={d['cost_rt']:.2f} "
              f"net={d['net']['mean']:+7.2f}")
    print("->", a.out, md)


if __name__ == "__main__":
    main()
