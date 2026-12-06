#!/usr/bin/env python3
"""Tick-resolution beta attribution (READ-ONLY).

Uses the 2-second mid series (data/ticks) instead of 5-min klines so that even
46-second holds get a fair benchmark.

    bench_bps = side * (mid_at_close / mid_at_open - 1) * 1e4
    alpha_bps = gross_bps - bench_bps

alpha_bps is what is left after the market move of the same symbol over the same
hold; it is the first honest "edge or beta?" number for the pool.

2026-11-15: /opt/v133_evo/analysis 에 정식 편입 (Opus 합의 ③).
  * 원장은 SQLite URI mode=ro 로만 열고, 틱 parquet 는 읽기만 한다.
  * 결과를 reports/beta_tick_latest.json / .txt 로 남겨 바로 조회할 수 있다.
  * 아레나·진화 코드 경로를 건드리지 않으므로 실패해도 진화에 영향이 없다.

usage: beta_tick.py [--days N] [--out DIR] [--quiet] [--min-trades N]
"""
import argparse
import glob
import json
import os
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pandas as pd

BASE = os.environ.get("V133_EVO", "/opt/v133_evo")
DB = "file:%s/db/arena.sqlite?mode=ro" % BASE


def load_trades():
    con = sqlite3.connect(DB, uri=True)
    tr = pd.read_sql_query("""
      SELECT t.id, t.ts_open, t.ts_close, t.symbol, t.side, t.strategy, t.net_bps, t.gross_bps,
             t.hold_sec, t.exit_reason, s.family
      FROM trades t LEFT JOIN strategies s ON s.name = t.strategy
      WHERE t.ts_close IS NOT NULL
    """, con)
    con.close()
    return tr


def load_mids(symbols, days):
    root = os.path.join(BASE, "data", "ticks")
    day_dirs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    if days and days > 0:
        day_dirs = day_dirs[-days:]
    files = []
    for d in day_dirs:
        files.extend(sorted(glob.glob(os.path.join(root, d, "*.parquet"))))
    frames = []
    for f in files:
        d = pd.read_parquet(f, columns=["symbol", "ts", "mid"])
        d = d[d.symbol.isin(symbols)]
        if len(d):
            frames.append(d[["symbol", "ts", "mid"]])
    if not frames:
        return pd.DataFrame(columns=["symbol", "ts", "mid"])
    mid = pd.concat(frames, ignore_index=True)
    return mid.dropna().sort_values(["symbol", "ts"])


def boot(vals, clus, n=500, seed=11):
    """클러스터(종목×10분) 단위 부트스트랩 95 % 구간."""
    d = pd.DataFrame({"v": vals, "c": clus}).dropna()
    if d.empty:
        return (float("nan"),) * 3
    arr = d.groupby("c").v.mean().values
    if len(arr) < 5:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n, len(arr)))
    mm = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=0,
                    help="최근 N일 틱만 사용 (0 = 틱이 있는 모든 날짜)")
    ap.add_argument("--out", default=os.path.join(BASE, "reports"))
    ap.add_argument("--min-trades", type=int, default=200)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    out = []

    def say(s=""):
        out.append(s)
        if not args.quiet:
            print(s, flush=True)

    tr = load_trades()
    if tr.empty:
        say("no closed trades in the ledger")
        return 0
    say("trades %d / symbols %d" % (len(tr), tr.symbol.nunique()))
    mid = load_mids(set(tr.symbol.unique()), args.days)
    say("tick rows %d" % len(mid))
    if mid.empty:
        say("no tick parquet; cannot attribute beta")
        return 1

    tr["bench_bps"] = np.nan
    for sym, idx in tr.groupby("symbol").groups.items():
        m = mid[mid.symbol == sym]
        if len(m) < 10:
            continue
        ts = m.ts.values.astype("int64")
        px = m.mid.values.astype("float64")
        g = tr.loc[idx]
        io = np.searchsorted(ts, g.ts_open.values.astype("int64"), side="right") - 1
        ic = np.searchsorted(ts, g.ts_close.values.astype("int64"), side="right") - 1
        ok = (io >= 0) & (ic >= 0)
        vals = np.full(len(g), np.nan)
        if ok.any():
            vals[ok] = (px[ic[ok]] / px[io[ok]] - 1.0) * 1e4
        tr.loc[g.index, "bench_bps"] = vals * g.side.values

    tr["alpha_bps"] = tr.gross_bps - tr.bench_bps
    tr["cluster"] = tr.symbol + "|" + (tr.ts_open // 600000).astype("int64").astype(str)
    n_total = len(tr)
    tr = tr.dropna(subset=["bench_bps"])
    say("attributed %d/%d trades" % (len(tr), n_total))

    rows = []
    say("")
    say("== families (min %d trades, 2s tick benchmark) ==" % args.min_trades)
    for fam, g in tr.groupby("family"):
        if len(g) < args.min_trades:
            continue
        cm, lo, hi = boot(g.alpha_bps.values, g.cluster.values)
        rows.append(dict(family=fam, n=int(len(g)),
                         net=round(float(g.net_bps.mean()), 2),
                         gross=round(float(g.gross_bps.mean()), 1),
                         bench=round(float(g.bench_bps.mean()), 1),
                         alpha_tw=round(float(g.alpha_bps.mean()), 2),
                         alpha_cm=None if cm != cm else round(cm, 2),
                         ci_lo=None if lo != lo else round(lo, 1),
                         ci_hi=None if hi != hi else round(hi, 1),
                         clusters=int(g.cluster.nunique()),
                         hold=round(float(g.hold_sec.mean()), 0)))
    if rows:
        say(pd.DataFrame([{**r, "ci": "[%s,%s]" % (r["ci_lo"], r["ci_hi"])}
                          for r in rows]).sort_values("alpha_cm", ascending=False).to_string(index=False))

    swing = {}
    say("")
    say("== v133_swing sides (tick) ==")
    for side, h in tr[tr.family == "v133_swing"].groupby("side"):
        cm, lo, hi = boot(h.alpha_bps.values, h.cluster.values)
        swing["side=%+d" % int(side)] = dict(
            n=int(len(h)), gross=round(float(h.gross_bps.mean()), 1),
            bench=round(float(h.bench_bps.mean()), 1),
            alpha_tw=round(float(h.alpha_bps.mean()), 2),
            alpha_cm=None if cm != cm else round(cm, 2),
            ci_lo=None if lo != lo else round(lo, 1),
            ci_hi=None if hi != hi else round(hi, 1))
        say("side=%+d n=%d gross=%+.1f bench=%+.1f alpha_tw=%+.2f alpha_cm=%+.2f CI[%+.1f,%+.1f]"
            % (int(side), len(h), h.gross_bps.mean(), h.bench_bps.mean(),
               h.alpha_bps.mean(), cm, lo, hi))

    say("")
    say("== whole pool ==")
    cm, lo, hi = boot(tr.alpha_bps.values, tr.cluster.values)
    pool = dict(n=int(len(tr)), gross=round(float(tr.gross_bps.mean()), 2),
                bench=round(float(tr.bench_bps.mean()), 2),
                alpha_tw=round(float(tr.alpha_bps.mean()), 2),
                alpha_cm=None if cm != cm else round(cm, 2),
                ci_lo=None if lo != lo else round(lo, 1),
                ci_hi=None if hi != hi else round(hi, 1),
                cluster_mean_net=round(float(tr.groupby("cluster").net_bps.mean().mean()), 2))
    say("n=%d gross=%+.2f bench=%+.2f alpha_tw=%+.2f alpha_cm=%+.2f CI[%+.1f,%+.1f] cluster_mean_net=%+.2f"
        % (pool["n"], pool["gross"], pool["bench"], pool["alpha_tw"], cm, lo, hi,
           pool["cluster_mean_net"]))

    snap = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window": "last %d tick day(s)" % args.days if args.days else "all tick days",
        "families": rows,
        "v133_swing": swing,
        "pool": pool,
        "note": "alpha = gross_bps - side*(mid move over the hold); read-only measurement, not a ledger change",
    }
    try:
        os.makedirs(args.out, exist_ok=True)
        tmp = os.path.join(args.out, "beta_tick_latest.json")
        with open(tmp + ".tmp", "w") as f:
            json.dump(snap, f, ensure_ascii=False, indent=1)
        os.replace(tmp + ".tmp", tmp)
        with open(os.path.join(args.out, "beta_tick_latest.txt"), "w") as f:
            f.write("\n".join(out) + "\n")
        with open(os.path.join(args.out, "beta_tick_%s.txt"
                               % datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")), "w") as f:
            f.write("\n".join(out) + "\n")
    except Exception as exc:            # 리포트 쓰기 실패가 측정 자체를 막지 않게
        say("report write failed: %r" % (exc,))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
