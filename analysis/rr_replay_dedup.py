"""dedup 사전 재생(읽기 전용): 지난 24시간 게이트 시도가 0.85 컷에서 몇 건 회피됐을지.

`elite_returns` 의 선택창 스트림만 쓴다 — 홀드아웃은 읽지 않는다(게이트가 이미 기록한
ho_sr 재사용도 하지 않는다). DB 는 mode=ro.

    venv/bin/python analysis/rr_replay_dedup.py            # 기본 24h, 컷 0.85/0.90
"""
import argparse
import os
import sqlite3
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

MIN_OVERLAP = {"4h": 1000, "1h": 200, "1d": 200, "15m": 200, "5m": 200}


def _corr(a_lo, a, b_lo, b, min_ov):
    lo = max(a_lo, b_lo)
    hi = min(a_lo + len(a), b_lo + len(b))
    if hi - lo < min_ov:
        return None
    u = np.asarray(a[lo - a_lo:hi - a_lo], float)
    v = np.asarray(b[lo - b_lo:hi - b_lo], float)
    m = np.isfinite(u) & np.isfinite(v)
    if m.sum() < min(min_ov, 30):
        return None
    u, v = u[m], v[m]
    if np.std(u) <= 0 or np.std(v) <= 0:
        return 0.0
    return abs(float(np.corrcoef(u, v)[0, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/opt/v133_evo/db/mh.sqlite")
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--lanes", default="4h,1h,1d")
    ap.add_argument("--cuts", default="0.85,0.90")
    a = ap.parse_args()
    con = sqlite3.connect("file:%s?mode=ro" % a.db, uri=True, timeout=30)
    t1 = int(time.time())
    t0 = t1 - int(a.hours * 3600)
    out = {}
    for lane in a.lanes.split(","):
        lane = lane.strip()
        rows = con.execute(
            "SELECT g.key, g.ts, MIN(z.lo), MAX(z.hi) FROM gate_log g JOIN elite_returns z ON z.key=g.key "
            "WHERE g.stage='cycle' AND g.ts>=? AND g.key IN (SELECT key FROM genomes WHERE lane=?) "
            "GROUP BY g.key, g.ts ORDER BY g.ts ASC, g.id ASC", (t0, lane)).fetchall()
        ser = {}
        keys = [r[0] for r in rows]
        if keys:
            q = "SELECT key, lo, hi, series FROM elite_returns WHERE key IN (%s)" % ",".join("?" * len(keys))
            for k, lo, hi, b in con.execute(q, keys):
                ser[k] = (int(lo), int(hi), np.frombuffer(zlib.decompress(b), np.float32))
        pre = {}
        for k, lo, hi, b in con.execute(
                "SELECT z.key, z.lo, z.hi, z.series FROM elite_returns z JOIN genomes g ON g.key=z.key "
                "WHERE g.lane=? AND g.gated_ts IS NOT NULL AND g.gated_ts<?", (lane, t0)):
            pre[k] = (int(lo), int(hi), np.frombuffer(zlib.decompress(b), np.float32))
        res = {"attempts": len(rows), "unique_keys": len({r[0] for r in rows}),
               "with_stream": sum(1 for r in rows if r[0] in ser), "pre_gated": len(pre), "cuts": {}}
        for cut in [float(x) for x in a.cuts.split(",")]:
            ref = dict(pre)
            dup = 0
            dup_by_pair = []
            for key, ts, _lo, _hi in rows:
                if key not in ser:
                    ref.setdefault(key, None)
                    continue
                klo, _khi, kx = ser[key]
                hit = None
                for k2, s2v in ref.items():
                    if k2 == key or s2v is None:
                        continue
                    c = _corr(klo, kx, s2v[0], s2v[2], MIN_OVERLAP.get(lane, 200))
                    if c is not None and c > cut:
                        hit = (k2, c)
                        break
                if hit:
                    dup += 1
                    dup_by_pair.append({"key": key, "dup_of": hit[0], "rho": round(hit[1], 4), "ts": ts})
                else:
                    ref[key] = ser[key]
            res["cuts"]["%.2f" % cut] = {"skipped_dup": dup,
                                         "would_gate": res["attempts"] - dup,
                                         "examples": dup_by_pair[:8]}
        out[lane] = res
        print("%-3s attempts=%d unique=%d with_stream=%d pre_gated=%d" %
              (lane, res["attempts"], res["unique_keys"], res["with_stream"], res["pre_gated"]))
        for c, v in res["cuts"].items():
            print("    cut %s: skipped_dup %d / would_gate %d" % (c, v["skipped_dup"], v["would_gate"]))
            for e in v["examples"][:4]:
                print("      %s ~ %s rho=%.3f" % (e["key"], e["dup_of"], e["rho"]))
    print("WINDOW", time.strftime("%Y-%m-%d %H:%M", time.localtime(t0)), "->",
          time.strftime("%Y-%m-%d %H:%M", time.localtime(t1), ), "KST")
    con.close()


if __name__ == "__main__":
    main()
