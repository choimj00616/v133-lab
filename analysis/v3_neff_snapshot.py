#!/usr/bin/env python3
"""게이트 V3 N_eff 스냅샷 — 참조 구현 `analysis/v3_spec_ref.py` 만 사용한다.

    venv/bin/python analysis/v3_neff_snapshot.py --out reports/v3_neff_snapshot_20261120.json

읽기 전용: `db/mh.sqlite` 를 `mode=ro` 로 열고, `src/mh` 를 import 하지 않는다(MH_TF 부작용 없음).
출력: 레인별 S, S_used, K, 전역 N, N_eff, mean|ρ|, SR₀·DSR 0.95 문턱(연율, T_eff=T·den=1),
       입력(엘리트 키 정렬 목록)의 sha256.

사전등록 `reports/prereg_gate_v3.md` §11-3 의 절차가 이 스크립트다. 출력 파일의 sha256 을
`reports/v3_activation_YYYYMMDD.md` 와 `gate_log.detail` 에 남기고, 그 뒤 문턱 계산은 이 파일 값만 쓴다.

2026-11-21 wave 2 (decision D3a, prereg §4 amended): 전역 N 은 **공유 저장소의 합집합 원장**
(``mh_shared.sqlite`` 의 ``trial_union``, 같은 홀드아웃을 읽는 모든 mh DB 의 시행)에서 읽는다:
``N = max(이 DB 의 SUM(trial_ledger.n_trials) + screen_ledger, SUM(trial_union.n_trials))``.
공유 저장소가 없으면 모든 레인이 fail_closed 다(지역 N 으로 조용히 내려가지 않는다).
"""
import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v3_spec_ref as S  # noqa: E402

DEFAULT_DB = "/opt/v133_evo/db/mh.sqlite"
CAP = 400


def load_lane(con, lane):
    # tie-break key ASC: 같은 순서가 두 번 재현되어야 K/N_eff 가 같다(사전등록 §3 군집 순서).
    rows = con.execute("SELECT key, fitness FROM genomes WHERE lane=? AND status='elite' "
                       "ORDER BY fitness DESC, key ASC LIMIT ?", (lane, CAP)).fetchall()
    keys = [r[0] for r in rows]
    if not keys:
        return [], {}, []
    q = ("SELECT key, lo, hi, series FROM elite_returns WHERE key IN (%s)"
         % ",".join("?" * len(keys)))
    ser = {}
    for k, lo, hi, b in con.execute(q, keys):
        ser[k] = (int(lo), int(hi), np.frombuffer(zlib.decompress(b), np.float32))
    missing = [k for k in keys if k not in ser]
    return keys, ser, missing


def shared_store_path(db):
    env = os.environ.get("MH_SHARED_DB", "")
    return env or os.path.join(os.path.dirname(os.path.abspath(db)), "mh_shared.sqlite")


def union_n(con, db):
    """(N, info) — the union N of decision D3a, or (None, reason) when the store is unusable."""
    local = con.execute("SELECT COALESCE(SUM(n_trials),0) FROM trial_ledger").fetchone()[0] or 0
    try:
        local += con.execute("SELECT COALESCE(SUM(n),0) FROM screen_ledger").fetchone()[0] or 0
    except sqlite3.Error:
        pass
    sp = shared_store_path(db)
    if not os.path.exists(sp):
        return None, {"reason": "no shared store at %s" % sp, "n_local": int(local)}
    try:
        s = sqlite3.connect("file:%s?mode=ro" % sp, uri=True, timeout=30)
        try:
            un = s.execute("SELECT COALESCE(SUM(n_trials),0) FROM trial_union").fetchone()[0] or 0
            dbs = s.execute("SELECT COUNT(*) FROM db_attach").fetchone()[0]
        finally:
            s.close()
    except sqlite3.Error as e:
        return None, {"reason": "shared store unreadable: %s" % e, "n_local": int(local)}
    return int(max(local, un)), {"n_local": int(local), "n_union": int(un), "dbs_attached": int(dbs),
                                 "shared": sp, "n_source": "max(local, trial_union)"}


def lane_snapshot(con, lane, n_global):
    keys, ser, missing = load_lane(con, lane)
    if not keys:
        return {"status": "fail_closed", "reason": "no elite series", "lane": lane}
    if missing:
        # 조용한 누락으로 N_eff 가 흔들리지 않도록 fail closed (사전등록 §3).
        return {"status": "fail_closed", "reason": "no elite_returns row for %d keys" % len(missing),
                "lane": lane, "missing_keys": missing[:20], "S_keys": len(keys)}
    lo = max(ser[k][0] for k in keys)
    hi = min(ser[k][1] for k in keys)
    clipped = []
    used = []
    bad = []
    for k in keys:
        a, b, x = ser[k]
        if b - a < hi - lo or len(x) != b - a:   # 공통창보다 짧거나 lo/hi 와 길이 불일치
            bad.append(k)
            continue
        clipped.append(np.asarray(x[lo - a:hi - a], float))
        used.append(k)
    if bad:
        return {"status": "fail_closed", "reason": "%d series not aligned to the common window" % len(bad),
                "lane": lane, "bad_keys": bad[:20], "S_keys": len(keys),
                "window": [int(lo), int(hi)]}
    ne = S.n_eff(clipped, n_global)
    out = {"lane": lane, "window": [int(lo), int(hi)], "bars": int(hi - lo),
           "S_keys": len(keys), "S_used_for_window": len(used), **ne}
    out["keys_sha256"] = hashlib.sha256("\n".join(used).encode()).hexdigest()
    if ne.get("status") == "ok":
        arrs = [np.asarray(v, float) for v in clipped]
        arrs = [a for a in arrs if np.sign(a).std() > 0]
        P = S.sign_corr_matrix(arrs)
        iu = np.triu_indices(len(arrs), 1)
        out["mean_abs_corr"] = float(np.mean(np.abs(P[iu])))
        T = S.T_SEL[lane]
        sr0_u = (1.0 / T) ** 0.5 * S.expected_max_sr(ne["n_eff"], 1.0)
        thr_u = sr0_u + S.Z95 / max(T - 1.0, 1.0) ** 0.5
        out["thresholds"] = {"n_eff": ne["n_eff"],
                             "sr0_ann": sr0_u * S.UPY[lane] ** 0.5,
                             "thr_ann": thr_u * S.UPY[lane] ** 0.5,
                             "t_eff_equal_T": True, "den": 1.0}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.environ.get("MH_DB", DEFAULT_DB))
    ap.add_argument("--out", required=True)
    ap.add_argument("--lanes", default="4h,1h,1d")
    args = ap.parse_args()
    con = sqlite3.connect("file:%s?mode=ro" % args.db, uri=True, timeout=30)
    con.execute("BEGIN")          # 단일 읽기 트랜잭션: N·genomes·elite_returns 가 같은 시점
    n_global, n_info = union_n(con, args.db)
    lanes = {}
    for lane in args.lanes.split(","):
        if n_global is None:
            lanes[lane.strip()] = {"status": "fail_closed", "lane": lane.strip(),
                                   "reason": "N must come from the shared union ledger (D3a): %s"
                                             % n_info.get("reason")}
        else:
            lanes[lane.strip()] = lane_snapshot(con, lane.strip(), int(n_global))
    con.rollback()                # 읽기 전용: 변경 없음
    con.close()
    doc = {"kind": "gate_v3_neff_snapshot",
           "created_kst": time.strftime("%Y-%m-%d %H:%M:%S"),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "db": args.db, "n_global_trials": int(n_global or 0), "n_global_info": n_info,
           "spec": "analysis/v3_spec_ref.py",
           "lanes": lanes}
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    print("WROTE", args.out)
    for lane, v in lanes.items():
        if v.get("status") == "ok":
            print("%-3s S=%d S_used=%d K=%d N=%d N_eff=%.1f mean|rho|=%.4f thr_ann=%.4f"
                  % (lane, v["S"], v["S_used"], v["K"], v["n_global_trials"], v["n_eff"],
                     v["mean_abs_corr"], v["thresholds"]["thr_ann"]))
        else:
            print("%-3s %s (%s)" % (lane, v.get("status"), v.get("reason")))


if __name__ == "__main__":
    main()
