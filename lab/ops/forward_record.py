"""Crypto forward recorder for the frozen track-C list ``CR_C2`` (``lab/CANDIDATES.md`` section 4, stage ``forward``).

At every decision row of the list (4h rows counted from the list anchor 2021-01-01 00:00 UTC; ``rb`` rows apart) it
records each entry's target weights computed from data up to that row only, **before the returns exist**. It never
computes a return or P&L: performance of the sealed window (2026-12-16..2027-12-15) is read once, through the
ledger, by ``python -m lab.candidates run --list CR_C2 --stage forward`` after 2027-12-15.

Steps (``python -m lab.ops.forward_record [--rehearsal]``):
1. import the collector's raw folder (``lab.collectors.bybit_forward``) into the forward store with the research
   importer (``LAB_CRYPTO_DATA_DIR`` = the forward store; 4h bars) and write its manifest;
2. verify the list hash against the ledger registration (a changed list or evaluator is refused);
3. for each entry, the latest complete decision row ``t``: signal (``lab.candidates`` functions, the same code the
   judgment uses), universe row ``t``, ``backtest.target_weights``;
4. append one line per (entry, row) to ``decisions.jsonl`` (rows on or after the sealed start) or
   ``rehearsal.jsonl`` (earlier rows), each line carrying ``prev_hash`` and its own sha256 (a hash chain), skipping
   rows already recorded; post the chain head to the comms board.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

LISTS = (("CR_C2", "lab.candidates"), ("CR_C3", "lab.candidates4"))   # (list, evaluator); unfrozen lists are skipped
# CR_C3 evaluator changed candidates2 -> candidates4 on 2026-11-29, before CR_C3 existed (CANDIDATES.md section 12)
FWD_ROOT = Path("/opt/v133_lab/lab_data_crypto_fwd")
RAW = FWD_ROOT / "raw"
STORE = FWD_ROOT / "store"
EXT = FWD_ROOT / "ext"                # open interest / premium index on the 4h grid (lab.collectors.import_crypto_ext)
LOG_DIR = FWD_ROOT / "record"
SEALED_START = np.datetime64("2026-12-16T00:00")
REHEARSAL_START = np.datetime64("2026-11-20T00:00")   # rehearsal decisions only (no returns), before the sealed start
COMMS = "/opt/v133_evo/src/comms"


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def chain_head(path: Path) -> tuple[str, set]:
    head, seen = "0" * 64, set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            body = {k: v for k, v in rec.items() if k != "hash"}
            if rec["prev_hash"] != head or hashlib.sha256(_canon(body).encode()).hexdigest() != rec["hash"]:
                raise RuntimeError(f"{path}: hash chain broken at {rec.get('entry')} {rec.get('decision_ts')}")
            head = rec["hash"]
            seen.add((rec["entry"], rec["decision_ts"]))
    return head, seen


def append(path: Path, recs: list[dict]) -> str:
    head, seen = chain_head(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in recs:
            if (r["entry"], r["decision_ts"]) in seen:
                continue
            body = dict(r, prev_hash=head)
            body["hash"] = hashlib.sha256(_canon(body).encode()).hexdigest()
            f.write(_canon(body) + "\n")
            head = body["hash"]
        f.flush()
        os.fsync(f.fileno())
    return head


def use_forward_dirs() -> None:
    os.environ["LAB_CRYPTO_DATA_DIR"] = str(STORE)
    os.environ["LAB_CRYPTO_EXT_DIR"] = str(EXT)


def import_store() -> str:
    use_forward_dirs()
    from lab.collectors import import_crypto
    from lab.collectors import import_crypto_ext
    from lab import store_crypto
    st = import_crypto.run_import(RAW, intervals=("4h",))
    if st["exit_code"] != 0:
        log.warning("import: %d symbols failed", st["n_failed"])
    snap = store_crypto.write_manifest()
    if (RAW / "oi_60").exists():
        ext = import_crypto_ext.run(RAW, EXT)
        log.info("forward ext store: %s (oi %s, premium %s)", ext["snapshot_id"][:12], ext["oi"], ext["prem"])
    return snap


def decisions(rehearsal_ok: bool) -> list[dict]:
    import importlib
    from lab import panel_crypto as PC
    from lab.search.market import crypto_ledger
    led = crypto_ledger()
    panel = PC.build_panel("4h")
    out = []
    for list_id, mod in LISTS:
        C = importlib.import_module(mod)
        try:
            fl = C.verified_list(led, list_id)
        except C.Refusal as exc:
            if "not frozen" in str(exc) or "No such file" in str(exc):
                continue
            raise
        except FileNotFoundError:
            continue
        out += _list_decisions(C, fl, list_id, panel, rehearsal_ok)
    return out


def _list_decisions(C, fl, list_id: str, panel, rehearsal_ok: bool) -> list[dict]:
    from lab.backtest import target_weights
    a_idx = C.anchor_index(np.asarray(panel.dates), fl.doc["anchor"], "crypto")
    if a_idx != 0:
        raise RuntimeError("forward store must start at the list anchor")
    now = np.datetime64(int(time.time()), "s").astype("datetime64[h]")
    cons = C.CONSTANTS["crypto"]
    out = []
    cache = {}
    for e in fl.entries:
        pe = C._parse_entry(e)
        complete = np.flatnonzero(panel.dates.astype("datetime64[h]") + np.timedelta64(4, "h") <= now)
        t = int(complete[-1]) // pe["rb"] * pe["rb"]
        if e["universe"] not in cache:
            uni = C.build_universe(e["universe"], panel, "crypto")
            hedge = C.hedge_returns(panel, "crypto")
            first = int(np.argmax(uni.any(axis=1)))
            cols = np.flatnonzero(uni[first:].any(axis=0))
            cache[e["universe"]] = {"uni": uni, "hedge": hedge, "cols": cols, "feats": {}}
        c = cache[e["universe"]]
        need = set(pe["leaves"]) - set(c["feats"])
        if need:
            c["feats"].update(C.features_for("crypto", panel, c["uni"], c["hedge"], c["cols"], need))
        sig = C.entry_signal(e, pe, panel, c["uni"], c["feats"], c["cols"])
        start = SEALED_START if not rehearsal_ok else REHEARSAL_START
        r0 = int(np.searchsorted(panel.dates, start))
        rows = [r for r in range((r0 + pe["rb"] - 1) // pe["rb"] * pe["rb"], t + 1, pe["rb"])]
        for r in rows:                                   # every decision row since the start (missed weeks too)
            w = target_weights(sig[r], c["uni"][r], mode=pe["mode"], q=pe["q"], weighting=cons["weighting"])
            ts = panel.dates[r]
            nz = np.flatnonzero(w != 0)
            late = bool(now - ts.astype("datetime64[h]") > np.timedelta64(16, "h"))
            out.append({"list": list_id, "list_hash": fl.list_hash, "entry": e["id"], "key": e["key"],
                        "decision_ts": str(ts), "decision_row": int(r),
                        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "late": late,
                        "store_snapshot": str(panel.snapshot_id), "n_universe": int(c["uni"][r].sum()),
                        "weights": {panel.sids[j]: round(float(w[j]), 10) for j in nz},
                        "sealed": bool(ts >= SEALED_START)})
    return out


def post(msg: str) -> None:
    subprocess.run(["/opt/v133_evo/venv/bin/python", "comms.py", "post", "--as", "claude", "--kind", "note", msg],
                   cwd=COMMS, capture_output=True, text=True, timeout=60)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearsal", action="store_true", help="also record decision rows before the sealed start")
    ap.add_argument("--no-import", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    use_forward_dirs()
    from lab.ops.signals_worker import import_lock     # one importer at a time (shared with the chart signals)
    with import_lock():
        snap = None if a.no_import else import_store()
    recs = decisions(a.rehearsal)
    off = [r for r in recs if r["sealed"]]
    reh = [r for r in recs if not r["sealed"]]
    heads = {}
    if off:
        heads["decisions"] = append(LOG_DIR / "decisions.jsonl", off)
    if reh:
        heads["rehearsal"] = append(LOG_DIR / "rehearsal.jsonl", reh)
    st = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "snapshot": snap, "heads": heads,
          "rows": [(r["entry"], r["decision_ts"], len(r["weights"])) for r in recs]}
    (LOG_DIR / "status.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    if heads.get("decisions"):
        post(f"서버 연구실 세션: 코인 전진 기록 결정 기록(수익 미계산). 사슬 머리 {heads['decisions'][:16]} "
             f"({', '.join(f'{e}@{d}' for e, d, _ in st['rows'])})")
    print(json.dumps(st, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
