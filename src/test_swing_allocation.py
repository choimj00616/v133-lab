#!/usr/bin/env python3
"""Swing / scalping budget split of the evolution cycle (2026-11-15 brief).

The brief cut the fee-heavy short-horizon class to "10-15 % 이하" of the breeding
budget and gave the swing / mid-term-hold class "75-85 %+".  These tests pin the
allocation maths so a later change cannot quietly hand the budget back:

  * swing share >= SWING_CHILD_FLOOR and scalp <= SCALP_CHILD_CAP,
  * the merged plan still spends exactly `need` children,
  * a pool without swing parents keeps breeding (does not stall),
  * a pool without scalp parents gives everything to swing,
  * crossover groups separate swing from scalp genomes of the same family,
  * make_child_jobs emits bursts/mutations for both groups.
"""
import os
import random
import sys
# These tests pin the pre-scope behaviour of every family (WP-M: the default ARENA_SCOPE is "swing_pair").
os.environ["ARENA_SCOPE"] = "all"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config      # noqa: E402
import evolve      # noqa: E402
import strategies  # noqa: E402


def _parent(name, family, hold, exp=1.0):
    p = dict(strategies.DEFAULT_TIMING)
    p.update({"hold": hold, "tp": 200, "sl": 120, "cool": 600, "scope": "all"})
    return {"name": name, "family": family, "params": p, "scope": "all",
            "fitness": exp}


def _swing_parents(n=6):
    out = []
    for i in range(n):
        fam = "v133_swing" if i % 2 else "swing_mtf"
        out.append(_parent("sw%d" % i, fam, 3600 + 1800 * i))
    for i in range(3):
        out.append(_parent("feedsw%d" % i, "v133_ext_src", 7200 + 3600 * i))
    return out


def _scalp_parents(n=8):
    fams = ("momo_1m", "oi_thrust", "whale_burst", "v133_ext_src", "range_break")
    return [_parent("sc%d" % i, fams[i % len(fams)], 180 + 60 * i) for i in range(n)]


def split_of(parents, need=100):
    fit = {p["name"]: (p["fitness"], 50, "72h") for p in parents}
    plan = evolve.plan_horizon_allocation(parents, fit, need)
    swing = sum(n for _p, n in plan["elite"] + plan["explore"]
                if strategies.horizon_of(_p["family"], _p["params"]) == "swing")
    scalp = sum(n for _p, n in plan["elite"] + plan["explore"]
                if strategies.horizon_of(_p["family"], _p["params"]) == "scalp")
    return plan, swing, scalp


def test_swing_majority():
    parents = _swing_parents() + _scalp_parents()
    plan, swing, scalp = split_of(parents, need=100)
    total = swing + scalp
    assert total == 100, (swing, scalp)
    assert scalp <= int(100 * config.SCALP_CHILD_CAP) + 1, scalp
    assert swing >= 100 * config.SWING_CHILD_FLOOR - 1, swing
    hz = plan["horizons"]
    assert hz["swing"]["children"] == swing and hz["scalp"]["children"] == scalp
    assert abs(hz["swing"]["share"] - swing / 100.0) < 1e-6
    print("split 100 -> swing %d / scalp %d (cap %.0f%%, floor %.0f%%)"
          % (swing, scalp, 100 * config.SCALP_CHILD_CAP, 100 * config.SWING_CHILD_FLOOR))


def test_budget_exhausted_exactly():
    for need in (1, 7, 13, 40, 300, 500):
        plan, swing, scalp = split_of(_swing_parents() + _scalp_parents(), need=need)
        assert swing + scalp == need, (need, swing, scalp)
    print("budget is spent exactly for need = 1, 7, 13, 40, 300, 500")


def test_no_swing_parents_keeps_breeding():
    plan, swing, scalp = split_of(_scalp_parents(), need=50)
    assert swing == 0 and scalp == 50, (swing, scalp)
    print("no swing parent -> scalp 50 (cycle does not stall)")


def test_no_scalp_parents_gives_all_to_swing():
    plan, swing, scalp = split_of(_swing_parents(), need=50)
    assert scalp == 0 and swing == 50, (swing, scalp)
    print("no scalp parent -> swing 50")


def test_crossover_groups_split_horizon():
    swing = _parent("feed_sw", "v133_ext_src", 10800)
    scalp = _parent("feed_sc", "v133_ext_src", 300)
    g_sw = evolve._cross_group(swing)
    g_sc = evolve._cross_group(scalp)
    assert g_sw != g_sc, (g_sw, g_sc)
    assert "swing" in g_sw and "scalp" in g_sc, (g_sw, g_sc)
    # 두 스윙 부모는 같은 그룹 (교배 가능)
    assert evolve._cross_group(_parent("feed_sw2", "v133_ext_src", 7200)) == g_sw
    print("crossover groups keep horizons apart: %s vs %s" % (g_sw, g_sc))


def test_jobs_respect_the_split():
    rng = random.Random(7)
    parents = _swing_parents() + _scalp_parents()
    fit = {p["name"]: (p["fitness"], 50, "72h") for p in parents}
    plan = evolve.plan_horizon_allocation(parents, fit, 40)
    jobs, kinds = evolve.make_child_jobs(plan, fit, set(), 16, rng, limit=40)
    assert jobs, "no child job produced"
    cls = {}
    for _nm, fam, params, _scope, _parent, _op in jobs:
        c = strategies.horizon_of(fam, params)
        cls[c] = cls.get(c, 0) + 1
    print("jobs %d: %s (kinds %s)" % (len(jobs), cls, kinds))
    scalp_share = cls.get("scalp", 0) / float(len(jobs))
    assert scalp_share <= config.SCALP_CHILD_CAP + 0.10, cls
    assert kinds["burst"] + kinds["mutate"] == len(jobs)


def test_horizon_of():
    assert strategies.horizon_of("v133_swing", {"hold": 300}) == "swing"
    assert strategies.horizon_of("swing_mtf", {"hold": 600}) == "swing"
    assert strategies.horizon_of("momo_1m", {"hold": 7200}) == "scalp"
    assert strategies.horizon_of("v133_ext_src", {"hold": 300}) == "scalp"
    assert strategies.horizon_of("v133_ext_src", {"hold": 7200}) == "swing"
    assert strategies.horizon_of("v133_ext_src", {"hold": 1800}) == "swing"
    assert strategies.horizon_of("v133_ext_src", {"hold": 1799}) == "scalp"
    print("horizon_of: structural families fixed, feed families follow hold")


def test_swing_mutation_stays_swing():
    """A swing-timed feed genome must not mutate back under 30 min."""
    rng = random.Random(3)
    p = dict(strategies.DEFAULT_TIMING)
    p.update({"hold": 10800, "tp": 300, "sl": 150, "cool": 900, "max_spread": 30.0})
    for _ in range(200):
        c = strategies.mutate(p, rng, family="v133_ext_src")
        assert c["hold"] >= config.SCALP_HOLD_SEC, c["hold"]
    print("200 mutations of a 3 h feed genome stay >= 1800 s")


if __name__ == "__main__":
    for fn in (test_horizon_of, test_swing_majority, test_budget_exhausted_exactly,
               test_no_swing_parents_keeps_breeding, test_no_scalp_parents_gives_all_to_swing,
               test_crossover_groups_split_horizon, test_jobs_respect_the_split,
               test_swing_mutation_stays_swing):
        fn()
    print("OK - swing allocation")
