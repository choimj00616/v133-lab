"""carry (funding) lane honesty check — 2026-11-16 09:00 batch, item 6.

For the carry genomes that survived the DSR-v2 re-review, answer four questions on the
current panel and the locked holdout:

 1. spot leg: is there real spot data behind the delta-neutral leg?  (histfetch stores perps
    and the premium index only, so the spot leg is *assumed* to trade at perp - premium)
 2. basis share: how much of the return is funding (the real carry) vs the basis move
    (-(w . dprem)/2), which is where a missing/false spot leg hides?
 3. cost sensitivity: net with trading cost x2 and x3
 4. excess vs plain carry: same carry book, but the ranking is simply the last funding rate
    (``fund_last``) instead of the evolved expression

  python analysis/carry_check.py            # uses the promoted carry genomes
  python analysis/carry_check.py --keys ...  # other keys

2026-11-21 (WP-F, G13): the "holdout" block is ``[sel_end, h2_index)`` of the active holdout
epoch (it used to run to the panel end, through the sealed H2 region); with an unbounded seal
or no read claim the holdout block is left out (``"holdout": null``).  Each genome's holdout
read is counted in the shared epoch read counter.
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np  # noqa: E402
from mh import backtest as B  # noqa: E402
from mh import db as D  # noqa: E402
from mh import evolve as E  # noqa: E402
from mh import genome as G  # noqa: E402
from mh import mhconfig as C  # noqa: E402
from mh import validate as V  # noqa: E402

BARS_Y = C.BARS_PER_YEAR


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 10 or np.std(x) == 0:
        return {"n": int(len(x)), "sr": 0.0, "bps": 0.0, "ann_pct": 0.0}
    sr = float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(BARS_Y))
    bps = float(np.mean(x) * 1e4)
    return {"n": int(len(x)), "sr": sr, "bps_bar": bps, "ann_pct": round(bps * BARS_Y / 100, 2)}


def net_variants(s, basis_mult=1.0, cost_mult=1.0):
    """net with the basis term scaled and cost scaled (cost is negative in s)."""
    basis = s["gross"] * basis_mult
    return basis + s["fund"] + s["cost"] * cost_mult


def spot_evidence():
    """What the dataset can say about the spot leg."""
    hist = C.HIST_DIR
    kinds = sorted({os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(hist, "*"))})
    spot_files = glob.glob(os.path.join(hist, "spot*")) + glob.glob(os.path.join(hist, "**", "spot*"),
                                                                    recursive=True)
    perp_probe = sorted(os.path.basename(p) for p in glob.glob(os.path.join(hist, "*perp*")))[:5]
    return {"hist_kinds": kinds, "spot_files_found": len(spot_files), "perp_probe": perp_probe,
            "symbol_types": list(C.CRYPTO_SYMBOL_TYPES),
            "note": "histfetch fetches Bybit linear perps + premium index only; no spot klines exist "
                    "in data/hist, so the spot leg price is an assumption (perp - premium)."}


def holdout_slice(p, sel_end, read_ok=True):
    """Slice of the active epoch's holdout that ends before the seal, or None (G13)."""
    if not read_ok:
        return None
    ep = V.current_epoch()
    h2 = V.h2_index(p)
    ho_lo = sel_end if ep["legacy"] else V.holdout_index(p)
    if h2 <= ho_lo or (not ep["legacy"] and h2 >= p.T):
        return None
    return slice(ho_lo, h2)


def probe(g, p, lo=None, hi=None, read_ok=True):
    res, s, w, (lo_, hi_) = V.evaluate(g, p, nodes_=E._nodes(g))
    lo, hi = (lo_ if lo is None else lo), (hi_ if hi is None else hi)
    ho_sl = holdout_slice(p, hi_, read_ok)
    out = {"sel": {}, "holdout": None if ho_sl is None else {}}
    blocks = [("sel", slice(lo, hi_))] + ([] if ho_sl is None else [("holdout", ho_sl)])
    for name, sl_ in blocks:
        seg = {k: s[k][sl_] for k in ("net", "gross", "fund", "cost")}
        absum = abs(float(np.sum(seg["gross"]))) + abs(float(np.sum(seg["fund"])))
        out[name] = {
            "net": stats(seg["net"]), "fund": stats(seg["fund"]),
            "basis": stats(seg["gross"]), "cost": stats(seg["cost"]),
            "fund_bps_bar": float(np.mean(seg["fund"]) * 1e4),
            "basis_bps_bar": float(np.mean(seg["gross"]) * 1e4),
            "cost_bps_bar": float(np.mean(seg["cost"]) * 1e4),
            "basis_share_pct": round(100 * abs(float(np.sum(seg["gross"]))) / max(1e-12, absum), 1),
            "net_basis0": stats(net_variants(seg, basis_mult=0.0)),
            "net_basis05": stats(net_variants(seg, basis_mult=0.5)),
            "net_cost2": stats(net_variants(seg, cost_mult=2.0)),
            "net_cost3": stats(net_variants(seg, cost_mult=3.0)),
        }
    out["res"] = {k: res[k] for k in ("fitness", "sr", "pos_folds", "ret", "expo", "turn", "btc_corr")}
    out["turn_per_bar"] = float(np.mean(s["turn"][lo_:hi_]))
    return out


def simple_carry(g, p):
    """Same carry book, ranking = last funding rate (no evolved expression)."""
    g2 = json.loads(json.dumps(g))
    g2["expr"] = ["f", "fund_last"]
    return B.carry_pnl(g2, p), g2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default=None)
    ap.add_argument("--out", default=os.path.join(C.REPORT_DIR, "carry_check_latest.json"))
    a = ap.parse_args()
    t0 = time.time()
    con = D.connect()
    if a.keys:
        keys = a.keys.split(",")
    else:
        keys = [r[0] for r in con.execute("SELECT key FROM genomes WHERE status='promoted' AND kind='carry' "
                                         "ORDER BY fitness DESC")]
    _ep, ep_err = E.cycle_epoch(con)          # holdout bounds of the active epoch (G13)
    if ep_err:
        print("shared epoch store unavailable (%s): the holdout is not read" % ep_err, flush=True)
    p = E.prepare()
    s0, sel_end, T = V.regions(p)
    print(f"panel T={T} N={p.N} sel=[{s0},{sel_end}) holdout=[{sel_end},{V.h2_index(p)}) (sealed after)",
          flush=True)
    row = {}
    for k in keys:
        r = con.execute("SELECT genome, descr, sr, ho_sr, fitness FROM genomes WHERE key=?", (k,)).fetchone()
        if r is None:
            continue
        g = json.loads(r["genome"])
        if g["kind"] != "carry":
            continue
        print(f"--- {k} {r['descr'][:80]}", flush=True)
        read_ok = False
        # review MAJOR 4: a diagnostic never spends a read of a budgeted (non-legacy) epoch
        if not ep_err and V.current_epoch()["legacy"]:
            try:
                read_ok = D.claim_reads(con, V.current_epoch(), 1)[0] == 1
            except D.SharedStoreError as e:
                print("read claim failed:", e, flush=True)
        rr = probe(g, p, read_ok=read_ok)
        if read_ok and rr["holdout"] is None:
            D.refund_reads(con, V.current_epoch(), 1)
        # plain carry baseline on the same book
        (bs, _bw), g2 = simple_carry(g, p)
        base = {}
        ho_sl = holdout_slice(p, sel_end, read_ok=rr["holdout"] is not None)
        names = ["sel"] + ([] if ho_sl is None else ["holdout"])
        for name, sl_ in [("sel", slice(s0, sel_end))] + ([] if ho_sl is None else [("holdout", ho_sl)]):
            base[name] = {"net": stats(bs["net"][sl_]), "fund_bps_bar": float(np.mean(bs["fund"][sl_]) * 1e4),
                          "basis_bps_bar": float(np.mean(bs["gross"][sl_]) * 1e4)}
        for name in names:
            ex_bps = rr[name]["net"]["bps_bar"] - base[name]["net"]["bps_bar"]
            rr[name]["simple_carry"] = base[name]
            rr[name]["excess_vs_simple_bps_bar"] = round(ex_bps, 3)
        rr["key"] = k
        rr["descr"] = r["descr"]
        rr["db"] = {"sr": r["sr"], "ho_sr": r["ho_sr"], "fitness": r["fitness"]}
        row[k] = rr
        for name in names:
            d = rr[name]
            print(f"  {name:7s} net {d['net']['bps_bar']:+.2f}bps/bar (ann {d['net']['ann_pct']:+.1f}%) "
                  f"SR {d['net']['sr']:+.2f} | fund {d['fund_bps_bar']:+.2f} basis {d['basis_bps_bar']:+.2f} "
                  f"cost {d['cost_bps_bar']:+.2f} | basis0 {d['net_basis0']['bps_bar']:+.2f} "
                  f"basis05 {d['net_basis05']['bps_bar']:+.2f} cost2 {d['net_cost2']['bps_bar']:+.2f} "
                  f"cost3 {d['net_cost3']['bps_bar']:+.2f} | excess {d['excess_vs_simple_bps_bar']:+.2f}",
                  flush=True)
    out = {"ts": int(time.time()), "panel": {"T": T, "N": p.N, "sel": [s0, sel_end],
                                            "holdout_start_ms": int(V.current_epoch()["ho_start_ms"]),
                                            "h2_index": int(V.h2_index(p)), "epoch": V.current_epoch()},
           "spot": spot_evidence(), "items": row, "elapsed_s": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print("->", a.out, flush=True)


if __name__ == "__main__":
    main()
