"""Unit tests for strategies.crossover() (2-parent genetic recombination).

Runs against the deployed sources (``/opt/v133_evo/src``) or the local copy
(``/workspace/evo_src``); no server, DB or network needed.

    python3 scripts/test_crossover.py            # local
    cd /opt/v133_evo/src && ./venv/bin/python test_crossover.py   # server
"""
import copy
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (HERE, os.path.join(HERE, "..", "evo_src"), "/opt/v133_evo/src"):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import strategies as S                                     # noqa: E402
import v133_bridge as B                                    # noqa: E402  (registers feed families)

S.load_plugins()

PASS = []
FAIL = []


def check(cond, msg):
    (PASS if cond else FAIL).append(msg)
    if not cond:
        print("  FAIL: %s" % msg)


def section(title):
    print("\n== %s" % title)


GENOMES = S.default_genomes() + S.v133_combo_genomes()
FEED = [g for g in GENOMES if g["family"] in S.FEED_FAMILIES]
MICRO = [g for g in GENOMES if g["family"] not in S.FEED_FAMILIES]
BY_FAMILY = {}
for _g in MICRO:
    BY_FAMILY.setdefault(_g["family"], []).append(_g)

ROW = {"ts": 1794636575000.0, "bid1": 100.0, "ask1": 100.01,
       "spread_bps": 1.0, "depth_usd_25": 5.0e5, "imb_l5": 0.2, "imb_l25": 0.2,
       "imb_l1": 0.3, "ret_30s": 12.0, "ret_60s": 10.0, "ret_15s": 4.0,
       "oi_d60": 0.3, "btc_ret_30s": 9.0, "vol_ratio": 1.4, "vol_ratio_60s": 1.4,
       "pos_range_60s": 0.95, "range_60s_bps": 30.0, "z_60": 2.5, "z_score": 2.5,
       "funding_bps": 2.0, "liq_long_60s": 1.0e6, "liq_short_60s": 1.0e5,
       "buy_ratio_60s": 0.62, "delta_60s": 0.4, "z": 2.5}


# --------------------------------------------------------------- compatibility
section("compatibility")
rng = random.Random(11)
a0 = BY_FAMILY["imb_momo"][0]
b0 = BY_FAMILY["revert_z"][0]
check(S.crossover(a0, b0, rng) is None, "different families (records) -> None")
tagged_a = dict(a0["params"], _family="imb_momo")
tagged_b = dict(b0["params"], _family="revert_z")
check(S.crossover(tagged_a, tagged_b, rng) is None, "different families (_family tags) -> None")
check(S.crossover(FEED[0], MICRO[0], rng) is None, "feed x microstructure -> None")
check(S.crossover({"tp": 30}, {}, rng) is None, "no family anywhere -> None")
check(S.crossover(None, FEED[0], rng) is None, "non-dict parent -> None")
check(S.crossover(FEED[0], FEED[1], rng, family="imb_momo") is None,
      "caller family contradicting both parents -> None")
check(S.crossover(FEED[0], FEED[1], rng) is not None, "feed record pair (declared family) -> child")
check(S.crossover(a0["params"], BY_FAMILY["imb_momo"][1]["params"], rng,
                  family="imb_momo") is not None, "params pair + explicit family -> child")
check(S.crossover(FEED[0], FEED[1], rng) is not None, "v133_ext x v133_ext_src allowed (same feed semantics)")


# ------------------------------------------------------- numeric (micro) crosses
section("numeric crossovers (microstructure families)")
made = 0
for fam, gl in sorted(BY_FAMILY.items()):
    for _ in range(30):
        pa, pb = rng.sample(gl, 2)
        before_a, before_b = copy.deepcopy(pa["params"]), copy.deepcopy(pb["params"])
        c = S.crossover(pa["params"], pb["params"], rng, family=fam)
        check(c is not None, "%s: child produced" % fam)
        if c is None:
            continue
        made += 1
        check(pa["params"] == before_a and pb["params"] == before_b, "%s: parents untouched" % fam)
        check(c.get("scope") in ("all", "majors", "alts"), "%s: scope valid" % fam)
        check(c.get("_family") == fam, "%s: child family tag" % fam)
        check(all(k in c for k in ("hoid", "hold", "tp", "sl", "cool")) or
              all(k in c for k in ("hold", "tp", "sl", "cool")), "%s: horizon keys kept" % fam)
        for k, (lo, hi) in S.timing_limits(fam).items():
            if k in c:
                check(lo <= c[k] <= hi, "%s: %s within %s..%s (got %r)" % (fam, k, lo, hi, c[k]))
        for k, (lo, hi) in S.PARAM_GRID.get(fam, {}).items():
            if k in c:
                wide_lo = min(lo, pa["params"].get(k, lo), pb["params"].get(k, lo))
                wide_hi = max(hi, pa["params"].get(k, hi), pb["params"].get(k, hi))
                check(wide_lo <= c[k] <= wide_hi, "%s: %s within parent range (got %r)" % (fam, k, c[k]))
        for k in ("flip", "trail"):
            check(c.get(k) in (0, 1), "%s: %s is 0/1" % (fam, k))
        check(not any(str(k).startswith("_v133") for k in c), "%s: no runtime cache keys" % fam)
        try:
            json.dumps(c)
        except TypeError as exc:
            check(False, "%s: json-serialisable (%r)" % (fam, exc))
        # the child must be a signal a family function can actually evaluate
        try:
            side = S.signal(fam, dict(c), ROW)
            check(side in (-1, 0, 1), "%s: signal() -> -1/0/1 (got %r)" % (fam, side))
        except Exception as exc:                            # noqa: BLE001
            check(False, "%s: signal() raised %r" % (fam, exc))
print("  numeric children:", made)

# horizon coherence: hold/tp/sl should come from one parent, not be an incoherent mix
section("horizon coherence")
fast = S._genome("t_fast", "imb_momo", "all", "fast", t_imb=0.15, r_min=8.0, max_spread=8.0)
slow = S._genome("t_slow", "imb_momo", "all", "slow", t_imb=0.15, r_min=8.0, max_spread=8.0)
same = 0
ratio_ok = 0
# 2026-11-21 (C3/C5): a produced child obeys the exit invariants (tp >= cost floor,
# sl <= 0.75 tp).  Both presets break sl <= 0.75 tp (fast 20/20, slow 90/70), so
# the coherent "one parent's preset" is that preset after the invariant.
ef = S.enforce_exit_invariants(dict(fast["params"]), "imb_momo")
es = S.enforce_exit_invariants(dict(slow["params"]), "imb_momo")
for _ in range(120):
    c = S.crossover(fast["params"], slow["params"], rng, family="imb_momo")
    if (c["hold"], c["tp"], c["sl"]) in ((ef["hold"], ef["tp"], ef["sl"]),
                                         (es["hold"], es["tp"], es["sl"])):
        same += 1
    ratio = c["tp"] / c["sl"]
    if any(abs(ratio - p["tp"] / p["sl"]) < 0.02 for p in (ef, es)):
        ratio_ok += 1
check(same >= 72, "child horizon equals one parent's preset in >=60%% of draws (%d/120)" % same)
check(ratio_ok >= 114, "child tp/sl ratio stays one parent's ratio (no incoherent mix) (%d/120)" % ratio_ok)
check(fast["params"]["hold"] == 120 and slow["params"]["hold"] == 900, "presets intact")

# children differ from both parents (recombination + light mutation actually does something)
section("child is a new genome")
diff = 0
for _ in range(60):
    pa, pb = rng.sample(BY_FAMILY["revert_z"], 2)
    c = S.crossover(pa["params"], pb["params"], rng, family="revert_z")
    if c != pa["params"] and c != pb["params"]:
        diff += 1
check(diff >= 55, "child differs from both parents (%d/60)" % diff)


# ---------------------------------------------------------- feed (combo) crosses
section("feed combo crossovers")
resolved_ok = 0
resolved_bad = 0
for _ in range(400):
    pa, pb = rng.sample(FEED, 2)
    c = S.crossover(pa["params"], pb["params"], rng, family=pa["family"])
    check(c is not None, "feed: child produced")
    if c is None:
        continue
    srcs = [x for x in str(c["sources"]).split(",") if x]
    check(bool(srcs), "feed: sources non-empty")
    check(len(srcs) == len(set(srcs)), "feed: no duplicate source names")
    check(len(srcs) <= 5, "feed: at most 5 sources")
    universe = set(S.config.V133_SOURCES)
    check(all(s in universe for s in srcs), "feed: every source is a V133 indicator")
    pa_src = {s for s in str(pa["params"].get("sources") or "").split(",") if s}
    pb_src = {s for s in str(pb["params"].get("sources") or "").split(",") if s}
    check(set(srcs) <= (pa_src | pb_src | universe), "feed: sources from the parents/universe")
    check(c["mode"] in ("sum", "all", "quorum"), "feed: valid mode")
    if c["mode"] == "quorum":
        check(2 <= c.get("min_agree", 0) <= len(srcs), "feed: min_agree within 2..len(sources)")
        check("min_vote" not in c, "feed: quorum drops min_vote")
    else:
        check("min_agree" not in c, "feed: non-quorum drops min_agree")
    if len(srcs) < 2:
        check(c["mode"] == "sum", "feed: single source is sum, never AND/quorum")
    check(0.0 <= c.get("min_conf", 0.0) <= 0.95, "feed: min_conf within 0..0.95")
    for k, (lo, hi) in S.timing_limits(c.get("_family"), params=c).items():
        check(lo <= c[k] <= hi, "feed: %s within %s..%s (horizon %s, got %r)"
              % (k, lo, hi, S.horizon_of(c.get("_family"), c), c[k]))
    check(c.get("_family") in S.FEED_FAMILIES, "feed: child family tag")
    try:
        json.dumps(c)
    except TypeError as exc:
        check(False, "feed: json-serialisable (%r)" % exc)
    # the produced combo must resolve to a real entry under v133_bridge.resolve
    entry = {"side": 1, "conf": 0.6, "ttl_sec": 600,
             "votes": {s: 0.6 for s in srcs}}
    try:
        side, conf = B.resolve(entry, dict(c))
        if side in (1, -1) and 0.0 <= conf <= 1.0:
            resolved_ok += 1
        else:
            resolved_bad += 1
        if c["mode"] == "all" and len(srcs) >= 2:
            partial = dict(entry)
            partial["votes"] = {s: 0.6 for s in srcs[:-1]}       # missing one source
            check(B.resolve(partial, dict(c))[0] == 0, "feed: AND mode blocks when one source is silent")
    except Exception as exc:                                # noqa: BLE001
        check(False, "feed: resolve raised %r" % exc)
check(resolved_bad == 0 and resolved_ok > 300,
      "feed: resolve accepts the recombined combos (%d ok / %d bad)" % (resolved_ok, resolved_bad))

# aggregate parent (no sources) x a single-source parent
section("feed edge cases")
agg = {"hold": 300, "tp": 45, "sl": 40, "cool": 60, "trail_give": 20, "flip": 0,
       "trail": 0, "min_conf": 0.3, "max_spread": 30.0, "scope": "all"}
one = {"sources": "delta", "mode": "sum", "min_conf": 0.1, "hold": 180, "tp": 30,
       "sl": 30, "cool": 30, "trail_give": 10, "flip": 1, "trail": 0, "scope": "alts"}
edge = [S.crossover(agg, one, rng, family="v133_ext_src") for _ in range(50)]
check(all(e and e["sources"] for e in edge), "aggregate x single-source always yields non-empty sources")
check(any(len(e["sources"].split(",")) >= 2 for e in edge), "some children gain a second indicator")
both_agg = [S.crossover(agg, dict(agg), rng, family="v133_ext_src") for _ in range(30)]
check(all(b and b["sources"] for b in both_agg), "aggregate x aggregate still yields sources")
check(all(b["sources"].count(",") < 5 for b in both_agg), "aggregate x aggregate stays <= 5 sources")

# untouched parent dicts / determinism
section("purity and determinism")
pa, pb = FEED[7], FEED[9]
ba, bb = copy.deepcopy(pa["params"]), copy.deepcopy(pb["params"])
r1, r2 = random.Random(99), random.Random(99)
c1 = S.crossover(pa["params"], pb["params"], r1, family=pa["family"])
c2 = S.crossover(pa["params"], pb["params"], r2, family=pa["family"])
check(pa["params"] == ba and pb["params"] == bb, "feed parents untouched")
check(c1 == c2, "same rng seed -> same child")
check(not any(str(k).startswith("_v133") for k in c1), "no private feed cache keys in the child")

# exhaustive: every seed genome can be crossed with a same-family partner
section("every seed family crosses cleanly")
fams = sorted(set(g["family"] for g in GENOMES))
for fam in fams:
    pool = [g for g in GENOMES if g["family"] == fam]
    if len(pool) < 2:
        check(True, "%s: single seed, nothing to cross (skipped)" % fam)
        continue
    kids = [S.crossover(pool[i % len(pool)], pool[(i + 1) % len(pool)], rng, family=fam)
            for i in range(len(pool))]
    check(all(k is not None for k in kids), "%s: %d/%d seed crosses produced a child" %
          (fam, sum(1 for k in kids if k), len(kids)))

print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
if FAIL:
    for f in FAIL[:20]:
        print(" - " + f)
sys.exit(0 if not FAIL else 1)
