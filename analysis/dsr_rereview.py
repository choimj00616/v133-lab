"""DSR v2 retro re-review + gate_log (defect 2).  2026-11-16 09:00 batch.

Re-gates every currently promoted genome on the CURRENT panel (locked holdout from
2026-07-18 00:00 UTC) and reports two numbers side by side:

  v1 = old rule  : N = full-fidelity evaluations only, var_sr from full-fidelity rows
  v2 = fixed rule: N = every evaluation (fidelity 1 and 2), var_sr from fidelity 2

Verdict per genome (gate_log.verdict):
  kept            passes v2
  demoted_by_N    fails v2 but would pass with the old N (the trial-count correction alone)
  demoted_by_fix  fails under the old N too (holdout / folds / DSR / btc corr)
  demoted_dup     return stream is a near-copy (> NOVELTY_MAX_CORR) of a better kept genome

  python analysis/dsr_rereview.py            # dry: report only, no writes
  python analysis/dsr_rereview.py --apply    # write gate_log + demote

2026-11-21 (WP-F, G13): the holdout is read on ``[sel_end, h2_index)`` of the active holdout
epoch — never past the seal (it used to read to the panel end, i.e. through the sealed H2
region).  A panel whose seal does not bound the holdout is not read at all.  Every holdout
read is claimed in the shared epoch read counter (a dry run reads the holdout too); a
budgeted epoch whose budget is spent is not read.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np  # noqa: E402
from mh import backtest as B  # noqa: E402
from mh import db as D  # noqa: E402
from mh import evolve as E  # noqa: E402
from mh import mhconfig as C  # noqa: E402
from mh import validate as V  # noqa: E402


def sealed_holdout(p, hi):
    """(ho_lo, ho_hi) of the active epoch, or None when the seal does not bound it (G13)."""
    ep = V.current_epoch()
    h2 = V.h2_index(p)
    ho_lo = hi if ep["legacy"] else V.holdout_index(p)
    if h2 <= ho_lo or (not ep["legacy"] and h2 >= p.T):
        return None
    return ho_lo, h2


def judge(g, p, n_trials, var_sr, read_ok=True):
    """One backtest -> v1/v2 DSR + the gate's other conditions (no re-run).

    ``read_ok`` False (no read claim) or an unbounded seal: holdout metrics are not computed and
    both passes are False (``holdout_read`` False)."""
    res, s, w, (lo, hi) = V.evaluate(g, p, nodes_=E._nodes(g))
    bounds = sealed_holdout(p, hi) if read_ok else None
    if bounds is None:
        ho = {"sr": 0.0, "ret": 0.0, "mdd": 0.0}
    else:
        ho = B.metrics(s, bounds[0], bounds[1])
    d1 = V.dsr(s["net"][lo:hi], n_trials[0], var_sr)
    d2 = V.dsr(s["net"][lo:hi], n_trials[1], var_sr)
    nullp = None if g["kind"] == "carry" else V.shift_null_p(w, p, lo, hi, res["sr_bar"])
    base = (bounds is not None and res["pos_folds"] >= C.MIN_POS_FOLDS
            and ho["sr"] > C.PROMOTE_MIN_HOLDOUT_SHARPE and ho["ret"] > 0
            and abs(res["btc_corr"]) <= C.PROMOTE_MAX_BTC_CORR
            and (nullp is None or nullp <= C.PROMOTE_NULL_P))
    return {"dsr_v1": d1, "dsr_v2": d2, "null_p": nullp, "ho_sr": ho["sr"], "ho_ret": ho["ret"],
            "ho_mdd": ho["mdd"], "pos_folds": res["pos_folds"], "btc_corr": res["btc_corr"],
            "sr": res["sr"], "fitness": res["fitness"], "kind": g["kind"],
            "v1_pass": bool(base and d1 >= C.PROMOTE_DSR), "v2_pass": bool(base and d2 >= C.PROMOTE_DSR),
            "sel_end": hi, "T": p.T, "holdout_read": bounds is not None,
            "ho_hi": None if bounds is None else int(bounds[1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--out", default=os.path.join(C.REPORT_DIR, "dsr_rereview_20261116.json"))
    a = ap.parse_args()
    t0 = time.time()
    con = D.connect()
    n1, v1 = D.trial_stats_v1(con)
    n2, v2 = D.trial_stats(con)
    print("trials v1=%s var=%s | v2=%s var=%s" % (n1, v1, n2, v2), flush=True)   # var may be None
    _ep, ep_err = E.cycle_epoch(con)          # holdout bounds of the active epoch (G13)
    if ep_err:
        print("shared epoch store unavailable (%s): the holdout is not read" % ep_err, flush=True)
    p = E.prepare()
    s0, sel_end, T = V.regions(p)
    print(f"panel T={T} N={p.N} sel=[{s0},{sel_end}) holdout=[{sel_end},{V.h2_index(p)}) (sealed after) "
          f"holdout_start={time.strftime('%Y-%m-%d %H:%M', time.gmtime(p.ts[sel_end] / 1000))}Z", flush=True)
    series = D.get_series(con)
    rows = [dict(r) for r in con.execute("SELECT * FROM genomes WHERE status='promoted' ORDER BY fitness DESC")]
    print(f"promoted: {len(rows)}", flush=True)
    out = []
    for r in rows:
        g = json.loads(r["genome"])
        read_ok = False
        # review MAJOR 4: a diagnostic never spends a read of a budgeted (non-legacy) epoch
        if not ep_err and V.current_epoch()["legacy"]:
            try:
                granted, _before = D.claim_reads(con, V.current_epoch(), 1)
                read_ok = granted == 1
            except D.SharedStoreError as e:
                print("read claim failed:", e, flush=True)
        try:
            j = judge(g, p, (n1, n2), v1 if v1 > 0 else v2, read_ok=read_ok)
        except Exception as e:  # noqa: BLE001
            print("ERR", r["key"], e, flush=True)
            continue
        if read_ok and not j["holdout_read"]:
            D.refund_reads(con, V.current_epoch(), 1)
        dup = D.dup_of(con, r["key"], series, C.NOVELTY_MAX_CORR)
        if not j["holdout_read"]:
            verdict = "not_read"                  # never a demotion: nothing was tested
        elif j["v2_pass"] and dup is None:
            verdict = "kept"
        elif j["v2_pass"] and dup is not None:
            verdict = "demoted_dup"
        elif j["v1_pass"]:
            verdict = "demoted_by_N"
        else:
            verdict = "demoted_by_fix"
        rec = {"key": r["key"], "descr": (r["descr"] or "")[:120], "gen": r["gen"],
               "status": r["status"], "verdict": verdict, "dup_of": dup, **j}
        out.append(rec)
        print(f"{r['key']} {verdict:16s} kind={j['kind']:5s} dsr v1={j['dsr_v1']:.3f} v2={j['dsr_v2']:.3f} "
              f"ho_sr={j['ho_sr']:.2f} ho_ret={j['ho_ret']:.3f} pf={j['pos_folds']} null={j['null_p']} "
              f"dup={dup}", flush=True)
    counts = {}
    for rec in out:
        counts[rec["verdict"]] = counts.get(rec["verdict"], 0) + 1
    summary = {"ts": int(time.time()), "n_trials_v1": n1, "n_trials_v2": n2, "var_sr": v1 if v1 > 0 else v2,
               "holdout_start_ms": int(V.current_epoch()["ho_start_ms"]),
               "epoch": V.current_epoch(), "h2_index": int(V.h2_index(p)), "panel_T": T, "sel_end": sel_end,
               "counts": counts, "items": out, "elapsed_s": round(time.time() - t0, 1), "applied": bool(a.apply)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print("counts:", counts, "->", a.out, flush=True)
    if a.apply:
        now = D.now()
        for rec in out:
            prev = "promoted"
            new = "promoted" if rec["verdict"] in ("kept", "not_read") else "demoted"
            ep = V.current_epoch()
            read = bool(rec.get("holdout_read"))
            D.log_gate(con, key=rec["key"], ts=now, stage="rereview_v2", verdict=rec["verdict"],
                       v1_pass=int(rec["v1_pass"]), v2_pass=int(rec["v2_pass"]),
                       n_trials_v1=n1, n_trials_v2=n2, var_sr=summary["var_sr"],
                       dsr_v1=rec["dsr_v1"], dsr_v2=rec["dsr_v2"], null_p=rec["null_p"],
                       ho_sr=rec["ho_sr"] if read else None, ho_ret=rec["ho_ret"] if read else None,
                       ho_mdd=rec["ho_mdd"] if read else None,
                       pos_folds=rec["pos_folds"], btc_corr=rec["btc_corr"], dup_of=rec["dup_of"],
                       prev_status=prev, new_status=new, holdout_start_ms=int(ep["ho_start_ms"]),
                       epoch_id=int(ep["epoch_id"]), holdout_read=int(read),
                       detail=D.dumps({"sr": rec["sr"], "fitness": rec["fitness"], "kind": rec["kind"],
                                       "ho_hi": rec.get("ho_hi")}))
            if new != prev:
                D.update(con, rec["key"], status=new, paper=0)
        con.commit()
        print("gate_log written, demoted:", sum(1 for r in out if r["verdict"] != "kept"), flush=True)
    con.close()


if __name__ == "__main__":
    main()
