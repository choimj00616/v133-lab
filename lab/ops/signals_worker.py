"""Strategy signals for the dashboard chart (crypto only; decisions, never returns).

    python -m lab.ops.signals_worker            # hourly timer (v133-lab-signals.timer)

1. Re-import the forward store from the collector's raw folder when its last 4h bar is behind the raw data
   (the research importer; a file lock is shared with ``lab.ops.forward_record``).
2. Strategy set: every entry of the frozen crypto lists (``CR_C2`` with ``lab.candidates``, ``CR_C3`` with
   ``lab.candidates2`` once frozen) and the #1 test-day candidate of each crypto search run (current and every
   earlier #1, kept in ``registry.json``: a new #1 is added automatically).
3. For each strategy whose key or store snapshot changed: every decision row (4h rows from the 2021-01-01 anchor,
   ``rb`` apart, from 2023-01-01) -> universe members, the signal's percentile rank among them and the
   ``backtest.target_weights`` long / short sets. Same functions as the track C evaluator (``entry_signal``,
   ``build_universe``, ``features_for``).

Output ``/opt/v133_lab/lab_data_crypto_fwd/signals/{registry.json, <id>.json}``. US markets are never charted
(absolute rule 2: no US performance after 2021).
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

FWD = Path("/opt/v133_lab/lab_data_crypto_fwd")
OUT = FWD / "signals"
LOCK = FWD / ".import.lock"
CDATA = Path("/opt/v133_lab/lab_data_crypto")
FROM = np.datetime64("2023-01-01T00:00")
SEARCH_RUNS = (("crypto_wide", "G3W", "코인 상위 100"), ("crypto_xwide", "G3X", "코인 상위 200"),
               ("crypto", "G3", "코인 상위 50"))
FROZEN = (("CR_C2", "lab.candidates"), ("CR_C3", "lab.candidates4"))
UNIV_OF = {"crypto": "crypto_top50", "crypto_wide": "crypto_top100", "crypto_xwide": "crypto_top200"}


@contextmanager
def import_lock():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def store_behind() -> bool:
    import pandas as pd
    raw = FWD / "raw" / "kline_60" / "BTCUSDT.parquet"
    st = next((FWD / "store" / "bars_4h").glob("*BTCUSDT*"), None)
    if st is None:
        return True
    last_raw = int(pd.read_parquet(raw, columns=["ts"]).ts.max())
    last_4h_closed = ((last_raw + 3_600_000) // 14_400_000) * 14_400_000 - 14_400_000
    ts = pd.read_parquet(st, columns=["ts"]).ts.max()
    last_store = int(pd.Timestamp(ts).value // 1_000_000)
    return last_store < last_4h_closed


def refresh_store() -> None:
    with import_lock():
        if not store_behind():
            return
        from lab.ops import forward_record as FR
        t0 = time.time()
        snap = FR.import_store()
        log.info("forward store re-imported in %.0fs: %s", time.time() - t0, snap[:12])


def _status(market: str) -> dict:
    p = CDATA / "search" / f"status_{market}.json"
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def strategy_set(led) -> list[dict]:
    import importlib
    out = []
    for lid, mod in FROZEN:
        C = importlib.import_module(mod)
        try:
            fl = C.verified_list(led, lid)
        except Exception:
            continue
        for e in fl.entries:
            out.append({"id": e["id"], "kind": "frozen", "key": e["key"], "universe": e["universe"], "module": mod,
                        "list": lid, "label": f"{e['id']} · {e['universe'].replace('crypto_top', '코인 상위 ')}",
                        "gate_t": e.get("gate_t"), "source_run": e.get("source_run")})
    reg_p = OUT / "registry.json"
    reg = json.loads(reg_p.read_text()) if reg_p.exists() else {"tops": []}
    for market, fam, label in SEARCH_RUNS:
        st = _status(market)
        key, t = st.get("best_t_test_key"), st.get("best_t_test")
        if not key:
            continue
        mine = [x for x in reg["tops"] if x["family"] == fam]
        if not mine or mine[-1]["key"] != key:
            reg["tops"].append({"id": f"top_{fam}_{len(mine) + 1}", "family": fam, "market": market, "key": key,
                                "gate_t": t, "run": st.get("run_id"), "first_seen": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    # pooled ranking over the crypto runs (same test days): the current #1..#3 by test-day t; every key that was
    # ever in the top 3 keeps its own strategy file (ids from the key hash, so a key keeps its id)
    import hashlib
    pool = []
    for market, fam, label in SEARCH_RUNS:
        st = _status(market)
        rid = st.get("run_id")
        if not rid:
            continue
        rs = {}
        try:
            rs = json.loads((CDATA / "search" / "runs" / rid / "state.json").read_text())
        except Exception:
            pass
        for row in rs.get("top_test") or []:
            k, t = row[0], row[1]
            if k and t is not None:
                pool.append((float(t), k, market, fam, rid))
    pool.sort(key=lambda x: (-x[0], x[1]))
    seen, top3 = set(), []
    for t, k, market, fam, rid in pool:
        if k in seen:
            continue
        seen.add(k)
        top3.append((t, k, market, fam, rid))
        if len(top3) == 3:
            break
    reg.setdefault("ranked", [])
    known = {x["key"]: x for x in reg["ranked"]}
    for x in reg["ranked"]:
        x["current_rank"] = None
    for i, (t, k, market, fam, rid) in enumerate(top3, 1):
        x = known.get(k)
        if x is None:
            x = {"id": "rank_" + hashlib.sha256(k.encode()).hexdigest()[:8], "key": k, "market": market, "family": fam,
                 "run": rid, "gate_t": t, "first_seen": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            reg["ranked"].append(x)
            known[k] = x
        x["current_rank"], x["gate_t"] = i, t
    OUT.mkdir(parents=True, exist_ok=True)
    reg_p.write_text(json.dumps(reg, indent=1, ensure_ascii=False))
    for x in reg["ranked"]:
        lab_rank = f"탐색 전체 {x['current_rank']}위" if x.get("current_rank") else "이전 상위 3"
        out.append({"id": x["id"], "kind": "search_rank", "key": x["key"], "universe": UNIV_OF[x["market"]],
                    "module": "lab.candidates2", "family": x["family"], "current_rank": x.get("current_rank"),
                    "label": f"{lab_rank} · {x['family']} · {dict((f, l) for _, f, l in SEARCH_RUNS)[x['family']]}",
                    "gate_t": x["gate_t"], "first_seen": x["first_seen"], "source_run": x["run"],
                    "is_current_top": bool(x.get("current_rank"))})
    current = {fam: [x for x in reg["tops"] if x["family"] == fam][-1]["id"]
               for _, fam, _ in SEARCH_RUNS if any(x["family"] == fam for x in reg["tops"])}
    for x in reg["tops"]:
        n = x["id"].rsplit("_", 1)[1]
        out.append({"id": x["id"], "kind": "search_top", "key": x["key"], "universe": UNIV_OF[x["market"]],
                    "module": "lab.candidates2", "family": x["family"], "label": f"탐색 1위 {x['family']} #{n} · "
                    f"{dict((f, l) for _, f, l in SEARCH_RUNS)[x['family']]}", "gate_t": x["gate_t"],
                    "is_current_top": current.get(x["family"]) == x["id"], "first_seen": x["first_seen"],
                    "source_run": x["run"]})
    return out


def compute(strats: list[dict], force: bool = False) -> None:
    import importlib
    from lab import panel_crypto as PC
    from lab.backtest import target_weights
    panel = PC.build_panel("4h")
    snap = str(panel.snapshot_id)
    d = panel.dates
    if d[0] != np.datetime64("2021-01-01T00:00"):
        raise RuntimeError("forward store must start at the 2021-01-01 anchor")
    cache: dict = {}
    for s in strats:
        p = OUT / f"{s['id']}.json"
        old = json.loads(p.read_text()) if p.exists() else {}
        if not force and old.get("key") == s["key"] and old.get("snapshot") == snap:
            continue
        C = importlib.import_module(s["module"])
        pe = C._parse_entry({"id": s["id"], "kind": "gp", "key": s["key"], "universe": s["universe"]})
        u = s["universe"]
        if u not in cache:
            uni = C.build_universe(u, panel, "crypto")
            hedge = C.hedge_returns(panel, "crypto")
            first = int(np.argmax(uni.any(axis=1)))
            cols = np.flatnonzero(uni[first:].any(axis=0))
            cache[u] = {"uni": uni, "hedge": hedge, "cols": cols, "feats": {}}
        c = cache[u]
        need = set(pe["leaves"]) - set(c["feats"])
        if need:                                   # all F3 features once per universe (one compute_all pass)
            from lab.search.features_crypto import FEATURE_NAMES
            c["feats"].update(C.features_for("crypto", panel, c["uni"], c["hedge"], c["cols"],
                                             set(FEATURE_NAMES) - set(c["feats"])))
        t0 = time.time()
        sig = C.entry_signal({"id": s["id"], "kind": "gp", "key": s["key"]}, pe, panel, c["uni"], c["feats"], c["cols"])
        hours = d.astype("datetime64[h]")
        last_complete = int(np.flatnonzero(hours + np.timedelta64(4, "h") <= np.datetime64(int(time.time()), "s"))[-1])
        r0 = int(np.searchsorted(d, FROM))
        rows = range((r0 + pe["rb"] - 1) // pe["rb"] * pe["rb"], last_complete + 1, pe["rb"])
        decs = []
        for r in rows:
            mem = c["uni"][r] & np.isfinite(sig[r])
            idx = np.flatnonzero(mem)
            w = target_weights(sig[r], c["uni"][r], mode=pe["mode"], q=pe["q"], weighting="equal")
            ranks = {}
            if idx.size:
                v = sig[r, idx]
                order = v.argsort(kind="stable")
                rk = np.empty(idx.size)
                # average percentile rank (ties averaged), as the search ranks
                sv = v[order]
                i = 0
                while i < sv.size:
                    j = i
                    while j + 1 < sv.size and sv[j + 1] == sv[i]:
                        j += 1
                    rk[order[i:j + 1]] = ((i + j) / 2.0 + 1) / sv.size
                    i = j + 1
                ranks = {panel.sids[k].split(":")[-1][:-4]: round(float(x), 4) for k, x in zip(idx, rk)}
            base = lambda k: panel.sids[k].split(":")[-1][:-4]
            decs.append({"t": int(d[r].astype("datetime64[ms]").astype(np.int64)),
                         "exec_t": int(d[r + 1].astype("datetime64[ms]").astype(np.int64)) if r + 1 < panel.T else None,
                         "n": int(idx.size), "k": int((w > 0).sum()),
                         "longs": [base(k) for k in np.flatnonzero(w > 0)],
                         "shorts": [base(k) for k in np.flatnonzero(w < 0)], "rank": ranks})
        doc = {**{k: v for k, v in s.items() if k != "module"}, "evaluator": s["module"], "snapshot": snap,
               "rb_rows": pe["rb"], "q": pe["q"], "mode": pe["mode"], "tf": "240",
               "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "decisions": decs}
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")))
        tmp.replace(p)
        log.info("%s: %d decisions in %.1fs", s["id"], len(decs), time.time() - t0)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-import", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.environ["LAB_CRYPTO_DATA_DIR"] = str(FWD / "store")
    os.environ["LAB_CRYPTO_EXT_DIR"] = str(FWD / "ext")
    if not a.no_import:
        refresh_store()
    from lab.search.market import crypto_ledger
    strats = strategy_set(crypto_ledger())
    with import_lock():
        compute(strats, force=a.force)
    (OUT / "strategies.json").write_text(json.dumps({"updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                     "ids": [s["id"] for s in strats]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
