#!/usr/bin/env python3
"""WP-M (2026-11-22) tests: ARENA_SCOPE ("all" | "swing_pair").

Synthetic data only.  Scope "all" must reproduce the previous behaviour exactly;
scope "swing_pair" restricts seeding / reseed / child budget / promotion to the swing
families + pair_arb (feed families only for hold >= 1800 s).

    python -B test_upg_m.py          (exit code 0 = pass)
"""
import contextlib
import importlib
import io
import math
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if not os.environ.get("EVO_BASE"):
    os.environ["EVO_BASE"] = tempfile.mkdtemp(prefix="evo_upg_m_")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np  # noqa: E402

import config  # noqa: E402

config.ensure_dirs()
import evolve  # noqa: E402
import ledger  # noqa: E402
import strategies  # noqa: E402
import test_upg_c as C  # noqa: E402  (synthetic-data helpers)

FAILS = []
NCHECK = [0]
IN_SCOPE = {"v133_swing", "v133_swing_mtf", "swing_atr", "swing_mtf", "swing_flow",
            "swing_break", "disc_rule", "pair_arb", "v133_ext", "v133_ext_src", "v133_hybrid"}
OUT_SCOPE = ("imb_momo", "btc_lead", "revert_z")


def check(cond, msg):
    NCHECK[0] += 1
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)
    return cond


@contextlib.contextmanager
def scope(value):
    old = config.ARENA_SCOPE
    config.ARENA_SCOPE = value
    try:
        yield
    finally:
        config.ARENA_SCOPE = old


def fresh_db(tag):
    d = tempfile.mkdtemp(prefix="upgm_%s_" % tag)
    config.DB_PATH = os.path.join(d, "arena.sqlite")
    ledger.init()


def run_main(modname, argv):
    mod = importlib.import_module(modname)
    old = sys.argv
    sys.argv = [modname + ".py"] + argv
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main()
    finally:
        sys.argv = old


def all_rows():
    return ledger.load_strategies(("active", "candidate", "retired"))


def _row(name, status, family="swing_mtf", hold=3600):
    return {"name": name, "family": family, "params": {"hold": hold, "tp": 100, "sl": 60},
            "scope": "all", "status": status}


def test_scope_helper():
    print("test_scope_helper")
    with scope("all"):
        check(config.arena_family_in_scope("imb_momo", {"hold": 60}), "all: everything in scope")
        check(not config.arena_scope_active(), "all: inactive")
    with scope("swing_pair"):
        check(config.arena_scope_active(), "swing_pair active")
        for f in config.SWING_FAMILIES + ("pair_arb",):
            check(config.arena_family_in_scope(f, {"hold": 60}), "%s in scope" % f)
        for f in config.SCALP_FAMILIES + ("cvd_absorb", "funding_fade", "funding_settle",
                                          "imb_fade", "liq_fade", "vpin_tox", "wall_pressure",
                                          "whale_burst", "gated_mode"):
            check(not config.arena_family_in_scope(f, {"hold": 7200}), "%s out of scope" % f)
        for f in config.HORIZON_AGNOSTIC_FAMILIES:
            check(not config.arena_family_in_scope(f, {"hold": 1799}), "%s hold 1799 out" % f)
            check(config.arena_family_in_scope(f, {"hold": 1800}), "%s hold 1800 in" % f)
            check(not config.arena_family_in_scope(f, {}), "%s no hold out" % f)
    check(config.SCALP_CHILD_CAP == 0.12 and config.SCALP_HOLD_SEC == 1800
          and config.SWING_CHILD_FLOOR == 0.80, "constants untouched")


def test_seed_lists():
    print("test_seed_lists")
    sizes = {}
    for fn in ("default_genomes", "corrected_genomes", "swing_genomes", "new_family_genomes"):
        pool = getattr(strategies, fn)()
        with scope("swing_pair"):
            kept = [g for g in pool if config.arena_family_in_scope(g["family"], g["params"])]
        sizes[fn] = (len(pool), len(kept))
        check(all(g["family"] in IN_SCOPE for g in kept), "%s: kept only in-scope families" % fn)
        check(all(g["family"] not in config.HORIZON_AGNOSTIC_FAMILIES
                  or g["params"].get("hold", 0) >= 1800 for g in kept),
              "%s: agnostic families kept only at hold >= 1800" % fn)
    print("  (all, in-scope) per list:", sizes)
    check(sizes["swing_genomes"][0] == sizes["swing_genomes"][1], "swing_genomes all in scope")


def test_reseed_all_vs_scoped():
    print("test_reseed")
    expected = []
    for fn in ("corrected_genomes", "default_genomes", "swing_genomes", "new_family_genomes"):
        expected.extend(getattr(strategies, fn)())
    seen, exp_names = set(), []
    for g in expected:
        if g["name"] not in seen:
            seen.add(g["name"])
            exp_names.append(g["name"])
    with scope("all"):
        got = [g["name"] for g in evolve.reseed_genomes()]
    check(got == exp_names, "all: reseed list identical to the previous union (%d)" % len(got))
    pool = [_row("c_out", "candidate", "imb_momo"), _row("c_in", "candidate", "swing_atr")]
    sel = {"c_out": {"trades": 25, "expectancy_bps": 9.0, "shrunk_bps": 5.0},
           "c_in": {"trades": 25, "expectancy_bps": 1.0, "shrunk_bps": 0.5}}
    ages = {"c_out": 30.0, "c_in": 30.0}
    rng = random.Random(3)
    with scope("swing_pair"):
        sc = evolve.reseed_genomes()
        check(0 < len(sc) < len(got), "scoped reseed is a strict subset (%d of %d)" % (len(sc), len(got)))
        check(all(config.arena_family_in_scope(g["family"], g["params"]) for g in sc),
              "scoped reseed holds only in-scope genomes")
        keep = {g["name"] for g in sc}
        check([g["name"] for g in sc] == [n for n in exp_names if n in keep], "order preserved")
        ps, src = evolve.fallback_parents([], {}, {}, set(), 7, rng, limit=50)
        check(src == "reseed" and ps and all(config.arena_family_in_scope(p["family"], p["params"])
                                             for p in ps),
              "fallback reseed picks in-scope families only")
        ps, src = evolve.fallback_parents(pool, sel, ages, set(), 7, rng)
        check(src == "candidates" and [p["name"] for p in ps] == ["c_in"],
              "scoped: out-of-scope candidate is no fallback parent: %s" % [p["name"] for p in ps])
    with scope("all"):
        ps, src = evolve.fallback_parents(pool, sel, ages, set(), 7, rng)
        check([p["name"] for p in ps] == ["c_out", "c_in"], "all: both candidates, as before")


def test_seeding_scripts():
    print("test_seeding_scripts")
    old_cap = config.MAX_LIVE_STRATEGIES
    config.MAX_LIVE_STRATEGIES = 10000
    try:
        fresh_db("sc1")
        with scope("swing_pair"):
            run_main("seed_new_strategies", ["--corrected"])
        rows = all_rows()
        check(len(rows) == 51 and {r["family"] for r in rows} <= IN_SCOPE,
              "corrected seeds in scope: %d %s" % (len(rows), sorted({r["family"] for r in rows})))
        check(all(r["status"] == "candidate" for r in rows), "corrected seeds stay candidates")
        fresh_db("sc2")
        with scope("swing_pair"):
            run_main("seed_new_strategies", [])
        rows = all_rows()
        check(len(rows) == 57 and {r["family"] for r in rows} <= IN_SCOPE,
              "default seeds in scope: %d" % len(rows))
        fresh_db("sc3")
        with scope("swing_pair"):
            run_main("seed_swing_strategies", [])
        rows = all_rows()
        check(len(rows) == len(strategies.swing_genomes())
              and {r["family"] for r in rows} <= IN_SCOPE, "swing seeds in scope: %d" % len(rows))
        # scope "all": exactly the previous lists
        fresh_db("al1")
        with scope("all"):
            run_main("seed_new_strategies", ["--corrected"])
        check({r["name"] for r in all_rows()} == {g["name"] for g in strategies.corrected_genomes()},
              "all: every corrected seed")
        fresh_db("al2")
        with scope("all"):
            run_main("seed_new_strategies", [])
        check({r["name"] for r in all_rows()} == {g["name"] for g in strategies.default_genomes()},
              "all: every default seed")
        fresh_db("al3")
        with scope("all"):
            run_main("seed_swing_strategies", [])
        check({r["name"] for r in all_rows()} == {g["name"] for g in strategies.swing_genomes()},
              "all: every swing seed")
        # existing out-of-scope rows are never touched by a scoped seeding run
        fresh_db("keep")
        ledger.upsert_strategy("old_scalp", "imb_momo", {"hold": 60, "tp": 30, "sl": 30}, "all",
                               generation=0, status="active", parent=None, note="live")
        with scope("swing_pair"):
            run_main("seed_new_strategies", ["--corrected"])
        st = {r["name"]: r["status"] for r in all_rows()}
        check(st.get("old_scalp") == "active", "live out-of-scope strategy untouched")
    finally:
        config.MAX_LIVE_STRATEGIES = old_cap


def _parents():
    out = []
    for i, fam in enumerate(["swing_atr", "swing_mtf", "pair_arb", "v133_swing", "imb_momo",
                             "btc_lead", "revert_z", "v133_ext_src", "v133_hybrid"]):
        hold = 7200 if (i < 4 or fam == "v133_ext_src") else 600
        out.append({"name": "p%d" % i, "family": fam, "scope": "all", "status": "active",
                    "params": {"hold": hold, "tp": 100, "sl": 60}})
    return out


def _old_alloc(parents, need):
    """Previous plan_horizon_allocation split, restated (cap 0.12, floor 0.80)."""
    swing, scalp = [], []
    for p in parents:
        (swing if strategies.horizon_of(p["family"], p["params"]) == "swing" else scalp).append(p)
    if not scalp:
        return need, 0
    if not swing:
        return 0, need
    n_scalp = min(int(math.floor(need * 0.12)), max(0, need - 1))
    n_swing = need - n_scalp
    if n_swing < int(math.ceil(need * 0.80)):
        n_swing = min(need, int(math.ceil(need * 0.80)))
        n_scalp = need - n_swing
    return n_swing, n_scalp


def test_allocation():
    print("test_allocation")
    parents = _parents()
    fit = {p["name"]: (float(i) - 3.0, 40, "72h") for i, p in enumerate(parents)}
    for need in (10, 40, 100, 333):
        with scope("all"):
            plan = evolve.plan_horizon_allocation(parents, fit, need)
        want = _old_alloc(parents, need)
        got = (plan["horizons"]["swing"]["children"], plan["horizons"]["scalp"]["children"])
        check(got == want, "all need=%d: swing/scalp %s == old %s" % (need, got, want))
        with scope("swing_pair"):
            ps = evolve.plan_horizon_allocation(parents, fit, need)
        fam = {p["family"] for p, n in ps["elite"] + ps["explore"] if n > 0}
        names = {p["name"] for p, n in ps["elite"] + ps["explore"]}
        check(fam <= IN_SCOPE and not (set(OUT_SCOPE) & fam),
              "scoped need=%d: out-of-scope families get no children (%s)" % (need, sorted(fam)))
        check(ps["horizons"]["scalp"]["children"] == 0
              and ps["horizons"]["swing"]["children"] == need, "scoped need=%d: scalp budget 0" % need)
        check(sum(n for _p, n in ps["elite"] + ps["explore"]) <= need, "budget not exceeded")
        check("p8" not in names, "hybrid parent with hold 600 is not a parent")
    # a pool with only in-scope swing parents: identical allocation under both scopes
    ins = [p for p in parents if p["name"] in ("p0", "p1", "p2", "p3", "p7")]
    with scope("all"):
        a = evolve.plan_horizon_allocation(ins, fit, 60)
    with scope("swing_pair"):
        b = evolve.plan_horizon_allocation(ins, fit, 60)

    def sig(pl):
        return ([(p["name"], n) for p, n in pl["elite"]], [(p["name"], n) for p, n in pl["explore"]],
                pl["budget"], pl["cx_budget"], pl["horizons"]["swing"]["children"])
    check(sig(a) == sig(b), "in-scope behaviour identical under both scopes")
    with scope("swing_pair"):
        plan = evolve.plan_horizon_allocation(parents, fit, 60)
        jobs = evolve.make_child_jobs(plan, fit, set(), 5, random.Random(1), limit=60)
        jobs = jobs[0] if isinstance(jobs, tuple) else jobs
    check(jobs and all(j[1] in IN_SCOPE for j in jobs), "child jobs only for in-scope families")


def test_no_out_of_scope_promotion():
    print("test_no_out_of_scope_promotion")
    for sc, want_out in (("all", True), ("swing_pair", False)):
        rng = np.random.default_rng(2)
        cur = [_row("out_strong", "candidate", "imb_momo", 600),
               _row("in_strong", "candidate", "swing_atr", 7200),
               _row("agn_short", "candidate", "v133_ext_src", 600),
               _row("agn_long", "candidate", "v133_ext_src", 7200)]
        rec = {r["name"]: C._strong(rng) for r in cur}
        ages = {r["name"]: 48.0 for r in cur}
        with scope(sc):
            plan = evolve.plan_pool_ops(cur, rec, ages, {}, 9)
        prom = {p["name"] for p in plan["promoted"]}
        print("  scope %-10s promoted: %s" % (sc, sorted(prom)))
        check(("out_strong" in prom) == want_out, "%s: out-of-scope promotion == %s" % (sc, want_out))
        check(("agn_short" in prom) == want_out, "%s: short agnostic promotion == %s" % (sc, want_out))
        check("in_strong" in prom and "agn_long" in prom, "%s: in-scope promoted as before" % sc)
        check(not any(op[1] == "active" and op[0] in ("out_strong", "agn_short") and not want_out
                      for op in plan["ops"]), "%s: no 'active' op for out-of-scope" % sc)
    # risk-reducing actions stay automatic for out-of-scope strategies
    rng = np.random.default_rng(5)
    nets, closes, opens = C.synth(rng, mean=-60.0, hours=72.0, rate=4.0)
    rec = {"out_loser": C.stats_for(nets, closes, opens)}
    cur = [_row("out_loser", "active", "imb_momo", 600)]
    with scope("swing_pair"):
        plan = evolve.plan_pool_ops(cur, rec, {"out_loser": 80.0}, {"out_loser": "scalp"}, 9)
    check([r["name"] for r in plan["retired"]] == ["out_loser"],
          "out-of-scope loser is still retired automatically: %s" % plan["retired"])


def test_defaults_and_env():
    print("test_defaults_and_env")
    import subprocess
    check(config.ARENA_SCOPE in ("all", "swing_pair"), "ARENA_SCOPE is one of the two values")
    for val, want in (("all", "False"), ("swing_pair", "True"), ("SWING_PAIR", "True")):
        env = dict(os.environ, ARENA_SCOPE=val)
        out = subprocess.run([sys.executable, "-B", "-c",
                              "import sys; sys.path.insert(0, %r); import config; "
                              "print(config.arena_scope_active())" % HERE],
                             env=env, capture_output=True, text=True).stdout.strip()
        check(out == want, "env %s -> active=%s" % (val, out))


def main():
    tests = [test_scope_helper, test_seed_lists, test_reseed_all_vs_scoped, test_seeding_scripts,
             test_allocation, test_no_out_of_scope_promotion, test_defaults_and_env]
    for t in tests:
        try:
            t()
        except Exception as exc:                       # noqa: BLE001
            import traceback
            traceback.print_exc()
            FAILS.append("%s raised %r" % (t.__name__, exc))
    print("test_upg_m: %d tests, %d checks, %d failure(s)" % (len(tests), NCHECK[0], len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
