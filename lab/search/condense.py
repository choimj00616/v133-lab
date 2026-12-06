"""Condense rule C1 (``lab/CANDIDATES.md`` section 1): pick a few candidates out of the track-B runs.

Selection data only: every number comes from a run's own outputs and its own selection file (rows never after the
selection end). Recomputing a candidate that a run already evaluated is not a new trial.

    python -m lab.search.condense --market us|crypto [--out PATH]
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lab import labcfg

log = logging.getLogger(__name__)

GATE_T_MIN = 3.0
TOP_N = 200
RHO = 0.5
RULES = {   # rule -> market -> (run order: earlier wins a cross-run duplicate, heads per run, earlier lists)
    "C1": {"us": ([("G3L_us_long_20261128", "gp", "us_long"), ("G3_us_20261128", "gp", "us"),
                   ("G2_20261128", "grammar", "G2"), ("G1_20261128", "grammar", "G1")], 1, []),
           "crypto": ([("G3W_crypto_wide_20261128", "gp", "crypto_wide"), ("G3_crypto_20261128", "gp", "crypto")],
                      2, [])},
    # lab/CANDIDATES.md section 9
    "C2": {"us": ([("G3UW_us_wide_dl_20261128", "gp", "us_wide")], 3, ["US_C1"]),
           "crypto": ([("G3X_crypto_xwide_20261128", "gp", "crypto_xwide"),
                       ("G3W_crypto_wide_20261128", "gp", "crypto_wide"), ("G3_crypto_20261128", "gp", "crypto"),
                       # lab/CANDIDATES.md section 12 (2026-11-29, before the CR_C3 cut): the G3E run, last in order
                       ("G3E_crypto_e2_20261129", "gp", "crypto_e2")],
                      2, ["CR_C2"])},
}
EVALUATOR_BY_LIST = {"CR_C3": "lab.candidates4"}     # section 12; other lists: lab.candidates2
RUNS = {m: v[0] for m, v in RULES["C1"].items()}
HEADS_PER_RUN = {m: v[1] for m, v in RULES["C1"].items()}
UNIVERSE_NAME = {"us": "us_pit_top300", "us_long": "us_dv_top300", "crypto": "crypto_top50",
                 "crypto_wide": "crypto_top100", "G1": "us_pit_top300", "G2": "us_pit_top300",
                 "us_wide": "us_dv_top1000", "crypto_xwide": "crypto_top200", "crypto_e2": "crypto_top100"}


def gp_context(gp_market: str):
    if gp_market == "crypto_e2":                      # G3E (lab.search.gp2): F3 + F3E features
        from lab.search import gp2
        return gp2.context()
    from lab.search import market as MK
    return MK.context(gp_market)


def run_dir(run_id: str, gp_market: str) -> Path:
    base = labcfg.crypto_data_dir() if gp_market.startswith("crypto") else labcfg.data_dir()
    return base / "search" / "runs" / run_id


def cluster(keys: list[str], nets: np.ndarray) -> list[dict]:
    """Greedy clustering in the given order (gate-t order): join the first head with |rho| >= RHO."""
    heads: list[dict] = []
    for i, k in enumerate(keys):
        x = nets[i]
        for h in heads:
            if abs(float(np.corrcoef(x, nets[h["i"]])[0, 1])) >= RHO:
                h["size"] += 1
                break
        else:
            heads.append({"i": i, "key": k, "size": 1})
    return heads


def gp_pool(rd: Path) -> tuple[pd.DataFrame, int]:
    files = sorted(glob.glob(str(rd / "gens" / "gen_*.feather")))
    gens = [f for f in files if "backfill" not in Path(f).name]
    cut = max(int(Path(f).stem.split("_")[1]) for f in gens)
    parts = []
    for f in files:
        x = pd.read_feather(f)
        if "t_test" not in x.columns:
            continue
        parts.append(x[["key", "t_test", "sr_x2_test"]])
    df = pd.concat(parts, ignore_index=True).dropna(subset=["t_test"])
    df = df.sort_values(["t_test", "key"], ascending=[False, True]).drop_duplicates("key")
    return df, cut


def gp_run(run_id: str, gp_market: str) -> dict:
    from lab.search import gp as GP
    from lab.search import market as MK
    rd = run_dir(run_id, gp_market)
    df, cut = gp_pool(rd)
    n_all = len(df)
    el = df[(df.t_test >= GATE_T_MIN) & (df.sr_x2_test > 0)]
    el = el.sort_values(["t_test", "key"], ascending=[False, True]).head(TOP_N)
    ctx = gp_context(gp_market)
    GP._MEMO.clear()
    tr = ctx.train_days
    nets = np.array([GP.simulate_key(ctx, k)[0][tr:] for k in el.key])
    days = ctx.eval_days[tr:]
    GP._MEMO.clear()
    heads = cluster(list(el.key), nets)
    rows = el.reset_index(drop=True)
    out = []
    for h in heads:
        r = rows.iloc[h["i"]]
        out.append({"run": run_id, "kind": "gp", "gp_market": gp_market, "key": r.key,
                    "universe": UNIVERSE_NAME[gp_market], "gate_t": float(r.t_test),
                    "gate_sr_x2": float(r.sr_x2_test), "gate_days": [str(days[0]), str(days[-1])],
                    "cluster_size_top200": h["size"], "_net": nets[h["i"]], "_days": days})
    return {"run": run_id, "n_candidates": n_all, "cut_gen": cut, "n_eligible_top": int(len(el)),
            "n_clusters_top200": len(heads), "heads": out, "snapshot_id": ctx.snapshot_id}


def grammar_run(run_id: str, grammar: str) -> dict:
    from lab.search import fasteval as FE
    from lab.search import grammar as GR
    from lab.search import run as R
    rd = run_dir(run_id, "us")
    state = json.loads((rd / "state.json").read_text())
    R.set_grammar(state["grammar"])
    res = pd.read_feather(rd / R.RESULTS_NAME)
    el = res[(res.t >= GATE_T_MIN) & (res.sr_x2 > 0)].copy()
    el["key"] = el.signal + "|" + el.config
    el = el.sort_values(["t", "key"], ascending=[False, True]).head(TOP_N)
    ctx = R.build_context(Path(state["selection_file"]))
    nets = []
    for _, r in el.iterrows():
        rb, q, mode = r.config.split("|")
        rb, q = int(rb[2:]), float(q[1:])
        bl = ctx["blocks"][rb]
        V = GR.signal_values(r.signal, ctx["raw"][rb], ctx["rank"][rb])
        o = FE.simulate(bl, V, (q,), (mode,))
        off = ctx["r0"] - bl.row0
        nets.append((o.gross - o.cost)[0, off:])
    nets = np.array(nets)
    days = np.asarray(ctx["eval_dates"]).astype("datetime64[D]")
    heads = cluster(list(el.key), nets)
    rows = el.reset_index(drop=True)
    out = []
    for h in heads:
        r = rows.iloc[h["i"]]
        out.append({"run": run_id, "kind": "grammar", "grammar": state["grammar"], "key": r.key,
                    "universe": UNIVERSE_NAME[grammar], "gate_t": float(r.t), "gate_sr_x2": float(r.sr_x2),
                    "gate_days": [str(days[0]), str(days[-1])], "cluster_size_top200": h["size"],
                    "selection_file": state["selection_file"], "_net": nets[h["i"]], "_days": days})
    return {"run": run_id, "n_candidates": int(len(res)), "cut_gen": None, "n_eligible_top": int(len(el)),
            "n_clusters_top200": len(heads), "heads": out, "snapshot_id": state["snapshot_id"]}


def common_rho(a: dict, b: dict) -> float:
    da, db = a["_days"], b["_days"]
    common, ia, ib = np.intersect1d(da, db, return_indices=True)
    if common.size < 60:
        return float("nan")
    return float(np.corrcoef(a["_net"][ia], b["_net"][ib])[0, 1])


def earlier_entries(list_ids: list[str]) -> list[dict]:
    """Entries of earlier lists with their daily net on their own run's gate days (same evaluator as the search)."""
    from lab.search import gp as GP
    from lab.search import market as MK
    out = []
    repo = Path(__file__).resolve().parents[2]
    ctxs: dict = {}
    for lid in list_ids:
        doc = json.loads((repo / "lab" / f"CANDIDATES_{lid}.json").read_text())
        for e in doc["entries"]:
            if e["kind"] != "gp":
                rows = _grammar_net(e)
                out.append({"key": e["key"], "list": lid, "_net": rows[0], "_days": rows[1]})
                continue
            gm = {"G3L": "us_long", "G3_us": "us", "G3W": "crypto_wide", "G3_crypto": "crypto", "G3UW": "us_wide",
                  "G3X": "crypto_xwide", "G3E": "crypto_e2"}
            m = next(v for k, v in gm.items() if e["source_run"].startswith(k + "_") or e["source_run"].startswith(k))
            if m not in ctxs:
                ctxs[m] = gp_context(m)
            ctx = ctxs[m]
            GP._MEMO.clear()
            net = GP.simulate_key(ctx, e["key"])[0][ctx.train_days:]
            out.append({"key": e["key"], "list": lid, "_net": net, "_days": ctx.eval_days[ctx.train_days:]})
        GP._MEMO.clear()
    return out


def _grammar_net(e: dict) -> tuple[np.ndarray, np.ndarray]:
    from lab.search import fasteval as FE
    from lab.search import grammar as GR
    from lab.search import run as R
    rd = run_dir(e["source_run"], "us")
    state = json.loads((rd / "state.json").read_text())
    R.set_grammar(state["grammar"])
    ctx = R.build_context(Path(state["selection_file"]))
    sig, rb, q, mode = e["key"].rsplit("|", 3)
    rb, q = int(rb[2:]), float(q[1:])
    bl = ctx["blocks"][rb]
    o = FE.simulate(bl, GR.signal_values(sig, ctx["raw"][rb], ctx["rank"][rb]), (q,), (mode,))
    return (o.gross - o.cost)[0, ctx["r0"] - bl.row0:], np.asarray(ctx["eval_dates"]).astype("datetime64[D]")


def condense(market: str, rule: str = "C1") -> dict:
    t0 = time.time()
    run_list, heads_per_run, prior = RULES[rule][market]
    runs = []
    for run_id, kind, arg in run_list:
        log.info("condense %s (%s)", run_id, kind)
        runs.append(gp_run(run_id, arg) if kind == "gp" else grammar_run(run_id, arg))
    taken, dropped = [], []
    earlier = earlier_entries(prior)
    for rr in runs:
        for h in rr["heads"][:heads_per_run]:
            prior_rho = {f"{t['list']}:{t['key'][:60]}": common_rho(h, t) for t in earlier}
            pdup = [k for k, v in prior_rho.items() if np.isfinite(v) and abs(v) >= RHO]
            h["rho_with_earlier_lists"] = prior_rho
            if pdup:
                h["duplicate_of"] = pdup
                dropped.append(h)
                continue
            rhos = {t["key"]: common_rho(h, t) for t in taken}
            dup = [k for k, v in rhos.items() if np.isfinite(v) and abs(v) >= RHO]
            h["rho_with_taken"] = rhos
            (dropped if dup else taken).append(h)
            if dup:
                h["duplicate_of"] = dup
    clean = lambda h: {k: v for k, v in h.items() if not k.startswith("_")}
    return {"rule": f"{rule} (lab/CANDIDATES.md sections 1 and 9)", "market": market, "earlier_lists": prior, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "gate_t_min": GATE_T_MIN, "top_n": TOP_N, "rho": RHO, "heads_per_run": heads_per_run,
            "runs": [{**{k: v for k, v in rr.items() if k != "heads"},
                      "heads_top5": [clean(h) for h in rr["heads"][:5]]} for rr in runs],
            "taken": [clean(h) for h in taken], "dropped_duplicates": [clean(h) for h in dropped],
            "seconds": round(time.time() - t0)}


ANCHORS = {"us": "2000-01-03", "crypto": "2021-01-01T00:00"}
K_PRIOR_LISTS = {"US_C2": {"lists": ["US_C1 (4)"], "K": 4},
                 "CR_C3": {"lists": ["CR_C1 (4)", "CR_C2 (4)"], "K": 8}}


def write_list(rep: dict, list_id: str, evaluator: str = "lab.candidates2") -> Path:
    """The list file from a condense report (keys and gate statistics copied, nothing edited by hand)."""
    m = rep["market"]
    ents = [{"id": f"{list_id}-{i:02d}", "name": f"{h['run']} head", "kind": h["kind"], "key": h["key"],
             "universe": h["universe"], "source_run": h["run"], "gate_t": round(h["gate_t"], 6),
             "gate_sr_x2": round(h["gate_sr_x2"], 6), "gate_days": h["gate_days"],
             "cluster_size_top200": h["cluster_size_top200"]} for i, h in enumerate(rep["taken"], 1)]
    if not ents:
        raise RuntimeError("no candidate taken: no list written")
    doc = {"list": list_id, "market": m, "evaluator": evaluator, "rule": rep["rule"], "anchor": ANCHORS[m],
           "anchor_note": "first row of the runs' selection files; decision and universe-refresh rows are counted from it",
           "K_prior_lists": K_PRIOR_LISTS[list_id],
           "condense": {"created": rep["created"], "runs": [{k: r[k] for k in ("run", "n_candidates", "cut_gen",
                                                                                "n_eligible_top", "n_clusters_top200",
                                                                                "snapshot_id")} for r in rep["runs"]],
                        "dropped_duplicates": len(rep["dropped_duplicates"])},
           "entries": ents}
    out = Path(__file__).resolve().parents[2] / "lab" / f"CANDIDATES_{list_id}.json"
    if out.exists():
        raise RuntimeError(f"{out} exists: lists are never overwritten")
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", required=True, choices=sorted(RUNS))
    ap.add_argument("--rule", default="C1", choices=sorted(RULES))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--write-list", help="also write lab/CANDIDATES_<LIST>.json (rule C2 lists)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rep = condense(a.market, a.rule)
    out = a.out or (labcfg.data_dir() / "search" / f"condense_{a.rule}_{a.market}.json")
    out.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(out)
    if a.write_list:
        print(write_list(rep, a.write_list, EVALUATOR_BY_LIST.get(a.write_list, "lab.candidates2")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
