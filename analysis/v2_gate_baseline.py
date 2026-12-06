#!/usr/bin/env python3
"""V2 게이트 **동결 기준선** — V3 코드 배포 전(V2 그대로)의 수치를 고정 입력에서 뜬다.

    venv/bin/python analysis/v2_gate_baseline.py --out reports/v2_gate_baseline_20261119.json

11-20 에 V3 를 배포한 뒤, `MH_GATE_V3` 없이 같은 스크립트를 다시 돌려 값이 **비트 동일**한지 본다
(플래그 off 회귀, 사전등록 §11-3). 순수 계산 + 패널 객체 대체물만 쓴다 — 패널·DB 를 읽지 않는다.

2026-11-21 wave 2 (D1/D3, prereg §11-3 amended): the gate block now records the N basis
(shared union, D3a) and the wave-2 null fields.  Its ``dsr`` and ``null_p`` deliberately differ
from the 2026-11-19 baseline once the shared union exists (larger N) and the epoch-attempt
multiplicity applies (``null_p`` = corrected).  Compare ``null_p_legacy`` with the old ``null_p``
and ``dsr`` with ``n_basis="local"`` (``--n-basis local``) for a like-for-like regression.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

BASE = "/opt/v133_evo"
sys.path.insert(0, os.path.join(BASE, "src"))

os.environ.setdefault("MH_TF", "1h")
os.environ.pop("MH_TERMS", None)          # V1 기준선

from mh import validate as V  # noqa: E402


def fixed_series(n, seed, sr_ann, phi=0.3):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + np.sqrt(1.0 - phi * phi) * e[i]
    x = (x - x.mean()) / x.std(ddof=1)
    return x + sr_ann / np.sqrt(365.0)


class FakePanel:
    """regions()/holdout_index() 가 쓰는 속성만 가진 대체물(달력 2,000일)."""

    def __init__(self, T=4000, n_sym=60, end_ms=1795070000000):
        self.T = T
        self.ts = (np.arange(T, dtype=np.int64) - (T - 1)) * 86400000 + end_ms
        self._u = np.ones((T, n_sym), dtype=bool)

    def universe(self, top=None):
        return self._u


def gate_block(lane="1h", n_basis="union"):
    """실제 캐시 패널 + 고정 게놈으로 V.gate() 를 한 번 돌린다(읽기 전용).

    V3 가 바꾸는 함수가 바로 gate() 이므로, 플래그 off 회귀는 이 블록의 dsr/null_p/passed 를 기준으로 본다.
    """
    from mh import db as D
    from mh import genome as G
    from mh import panel as P
    con = D.connect(ro=True)
    row = con.execute("SELECT key, genome FROM genomes WHERE lane=? AND fidelity=2 AND status IN "
                      "('elite','promoted') ORDER BY fitness DESC, key ASC LIMIT 1", (lane,)).fetchone()
    n, var = D.trial_stats(con, lane, union=("best" if n_basis == "union" else "off"))
    con.close()
    if row is None:
        return {"status": "unavailable", "reason": "no fixed genome"}
    g = json.loads(row[1])
    nodes = (G.nodes(g["expr"]) if g.get("kind") in ("gp", "carry")
             else len(g.get("ml", {}).get("feats", [])) // 2)
    p = P.load()
    r = V.gate(g, p, n, var, nodes_=nodes)
    keep = ("dsr", "null_p", "ho_sr", "ho_ret", "ho_mdd", "passed", "h2_bars", "h2", "sr",
            "sr_bar", "pos_folds", "btc_corr", "lag2_ok", "spot_share", "hedge_ok", "rule",
            "null_p_legacy", "null_p_same_window", "null_p_raw", "holdout_read")
    return {"status": "ok", "key": row[0], "lane": lane, "nodes": int(nodes), "n_basis": n_basis,
            "n_trials": int(n), "var_sr": float(var),
            "out": {k: (float(r[k]) if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)
                        else r.get(k)) for k in keep}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-basis", choices=("union", "local"), default="union")
    args = ap.parse_args()
    out = {"kind": "v2_gate_baseline", "lane": "1h", "terms": os.environ.get("MH_TERMS", "V1"),
           "dsr": {}, "regions": {}, "files": {}}
    for tag, n, seed, sr in (("sel_1637_sr3", 1637, 20261119, 3.0),
                             ("sel_1637_sr0", 1637, 20261120, 0.0),
                             ("sel_800_sr4", 800, 20261121, 4.0)):
        x = fixed_series(n, seed, sr)
        for nt, vs in ((1000, 1e-4), (50000, 1e-4), (1000, 5.84e-4)):
            out["dsr"]["%s|N=%d,var=%g" % (tag, nt, vs)] = float(V.dsr(x, nt, vs))
    p = FakePanel()
    try:
        out["gate"] = gate_block("1h", n_basis=args.n_basis)
    except Exception as exc:                      # 패널 캐시가 없으면 게이트 블록만 비운다
        out["gate"] = {"status": "error", "error": "%s: %s" % (type(exc).__name__, str(exc)[:200])}
    out["regions"]["regions"] = [int(v) for v in V.regions(p)]
    out["regions"]["holdout_index"] = int(V.holdout_index(p))
    for f in ("src/mh/validate.py", "src/mh/backtest.py", "src/mh/mhconfig.py"):
        h = hashlib.sha256()
        with open(os.path.join(BASE, f), "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        out["files"][f] = h.hexdigest()
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print("WROTE", args.out)
    for k, v in out["dsr"].items():
        print("  %-28s %.15f" % (k, v))
    print("  regions", out["regions"])
    gb = out.get("gate", {})
    print("  gate", gb.get("status"), gb.get("key"), {k: gb.get("out", {}).get(k) for k in ("dsr", "null_p", "passed")})


if __name__ == "__main__":
    main()
