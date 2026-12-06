#!/usr/bin/env python3
"""WP-C (2026-11-21 upgrade) tests: short-term evolution statistics and pool hygiene.

Synthetic data only (no server data, no network).  Covers audit IDs A2 A5 A6 D1-D14
and the seams owned by evolve.py / exittune.py / discover.py.

    python test_upg_c.py          (exit code 0 = pass)

Each test prints what it measured.  Where the old behaviour lives inside the old
``main()`` (not callable), the old rule is restated in a few lines (``_old_*``)
straight from the 987fa95 code so the contrast is explicit.
"""
import json
import math
import os
import random
import sqlite3
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if not os.environ.get("EVO_BASE"):
    os.environ["EVO_BASE"] = tempfile.mkdtemp(prefix="evo_upg_c_")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
# These tests pin the pre-scope behaviour of every family (WP-M: the default ARENA_SCOPE is "swing_pair").
os.environ["ARENA_SCOPE"] = "all"

import numpy as np  # noqa: E402

import config  # noqa: E402

config.ensure_dirs()
import evolve  # noqa: E402
import ledger  # noqa: E402
import strategies  # noqa: E402

FAILS = []
H_MS = 3600e3
T0 = 1_794_000_000_000.0


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)
    return cond


def fresh_db(tag):
    d = tempfile.mkdtemp(prefix="upgc_%s_" % tag)
    config.DB_PATH = os.path.join(d, "arena.sqlite")
    ledger.init()
    return config.DB_PATH


def set_cfg(**kw):
    old = {k: getattr(config, k, None) for k in kw}
    for k, v in kw.items():
        setattr(config, k, v)
    return old


def restore_cfg(old):
    for k, v in old.items():
        if v is None and hasattr(config, k):
            delattr(config, k)
        else:
            setattr(config, k, v)


# ------------------------------------------------------------ synthetic trades
def synth(rng, mean=0.0, hours=72.0, rate=None, shock_sd=40.0, hold_h=0.5, t0=T0,
          shock_offset_h=0.37):
    """One strategy's 72 h of trades on the boundary null (true net mean = ``mean``).

    Bimodal +-105 bps idiosyncratic outcome (like tp/sl exits), a market shock shared
    by every trade that opens in the same 1 h shock period (periods offset from the
    clustering grid, so adjacent buckets correlate), gamma-mixed Poisson counts
    (unbalanced clusters).
    """
    nb = int(hours)
    rate = rng.uniform(1.0, 5.0) if rate is None else rate
    counts = rng.poisson(rate * rng.gamma(0.7, 1 / 0.7, nb))
    n = int(counts.sum())
    if n == 0:
        return [], [], []
    opens = (np.repeat(np.arange(nb), counts) + rng.uniform(size=n)) * H_MS + t0
    sidx = ((opens - t0) / H_MS + shock_offset_h).astype(int)
    shocks = rng.normal(0.0, shock_sd, nb + 2)
    idio = np.where(rng.uniform(size=n) < 0.5, 105.0, -105.0)
    nets = mean + shocks[sidx] + idio
    closes = opens + hold_h * H_MS
    return nets.tolist(), closes.tolist(), opens.tolist()


def stats_for(nets, closes, opens):
    return evolve.metrics(nets, closes, opens)


def _old_promote(m):
    """987fa95 evolve.py:1188 — trades >= 20 and legacy shrunk (K=30, -11) > 0."""
    n = int(m.get("trades") or 0)
    return n >= config.CANDIDATE_MIN_TRADES_PROMOTE and \
        evolve._shrink_raw(n, m["expectancy_bps"], 30.0, -11.0) > 0


# ------------------------------------------------------------------ statistics
def test_t_sf():
    print("test_t_sf")
    known = [((2.0, 10), 0.036694017385370196), ((1.0, 1), 0.25),
             ((1.96, 10 ** 6), 0.024998033792634922), ((-1.5, 7), 0.911350756505015),
             ((3.2, 3), 0.024665921481348097), ((0.0, 5), 0.5), ((8.0, 40), 3.9525e-10)]
    for (t, df), p in known:
        got = evolve.t_sf(t, df)
        check(abs(got - p) <= max(1e-9, 1e-4 * p), "t_sf(%s,%s)=%r != %r" % (t, df, got, p))
    check(evolve.t_sf(5.0, 0) == 1.0, "df=0 must give p=1")
    try:
        from scipy import stats as _st
        r = random.Random(3)
        worst = 0.0
        for _ in range(300):
            t, df = r.uniform(-6, 6), r.randint(1, 400)
            worst = max(worst, abs(evolve.t_sf(t, df) - float(_st.t.sf(t, df))))
        check(worst < 1e-9, "t_sf vs scipy max err %.2e" % worst)
        print("  scipy cross-check: max |err| %.1e over 300 points" % worst)
    except ImportError:
        print("  (scipy not installed: table check only)")


def test_cluster_t_size():
    """Pure noise with shared shocks: per-trade t over-rejects, clustered t holds the level."""
    print("test_cluster_t_size")
    rng = np.random.default_rng(11)
    sims = 1200
    rej_cl = rej_iid = 0
    for _ in range(sims):
        m = stats_for(*synth(rng))
        rej_cl += m["p_cl"] < 0.05
        rej_iid += m["tstat"] > 1.6449
    a_cl, a_iid = rej_cl / sims, rej_iid / sims
    print("  one-sided 5%% test on noise: clustered %.3f, per-trade %.3f" % (a_cl, a_iid))
    check(a_iid > 0.08, "noise model should make the per-trade t over-reject (%.3f)" % a_iid)
    check(a_cl <= 0.075, "clustered t size %.3f > 0.075" % a_cl)


def test_bh_select():
    print("test_bh_select")
    p = {"a": 0.001, "b": 0.012, "c": 0.04, "d": 0.5}
    check(evolve.bh_select(p, 0.05) == {"a", "b"}, "BH m=4: %s" % evolve.bh_select(p, 0.05))
    check(evolve.bh_select(p, 0.05, m_min=20) == {"a"}, "m_min=20 must deflate the threshold")
    check(evolve.bh_select({}, 0.05, 20) == set(), "empty")


def _noise_cycle(rng, n_cand, planted=None):
    rec, ages = {}, {}
    for i in range(n_cand):
        nm = "n%03d" % i
        rec[nm] = stats_for(*synth(rng))
        ages[nm] = 48.0
    if planted is not None:
        rec["edge"] = stats_for(*synth(rng, mean=planted))
        ages["edge"] = 48.0
    evolve.apply_shrinkage([rec])
    return rec, ages


def test_noise_not_promoted():
    """Pure-noise candidates: promotion rate per cycle stays at the stated level."""
    print("test_noise_not_promoted")
    evolve.CURRENT_SHRINK = {"k": 30.0, "prior": -11.0, "method": "legacy"}
    rng = np.random.default_rng(5)
    cycles, n_cand = 150, 150
    any_new = tot_new = tot_old = 0
    for _ in range(cycles):
        rec, ages = _noise_cycle(rng, n_cand)
        prom, info = evolve.judge_promotions(sorted(rec), rec, ages)
        any_new += bool(prom)
        tot_new += len(prom)
        tot_old += sum(1 for m in rec.values() if _old_promote(m))
    fwer = any_new / float(cycles)
    per_new = tot_new / float(cycles * n_cand)
    per_old = tot_old / float(cycles * n_cand)
    print("  %d cycles x %d noise candidates: new rule promotes %.4f%% per candidate "
          "(cycles with any promotion %.3f, stated level q=%.2f); old rule %.1f%%"
          % (cycles, n_cand, 100 * per_new, fwer, evolve._c("PROMOTE_FDR_Q", 0.05),
             100 * per_old))
    check(fwer <= 0.08, "per-cycle family-wise promotion rate %.3f > 0.08" % fwer)
    check(per_old > 0.10, "old rule should promote much noise (%.3f)" % per_old)


def test_noise_rolling_looks():
    """Repeated looks: the same noise candidates re-judged every 4 h on a rolling 72 h."""
    print("test_noise_rolling_looks")
    evolve.CURRENT_SHRINK = {"k": 30.0, "prior": -11.0, "method": "legacy"}
    rng = np.random.default_rng(8)
    sims, n_cand, looks = 20, 100, 12
    ever = 0
    for _ in range(sims):
        series = [synth(rng, hours=72.0 + 4.0 * looks) for _i in range(n_cand)]
        promoted_ever = set()
        for k in range(looks):
            lo, hi = T0 + 4.0 * k * H_MS, T0 + (72.0 + 4.0 * k) * H_MS
            rec, ages = {}, {}
            for i, (nets, closes, opens) in enumerate(series):
                sel = [j for j, c in enumerate(closes) if lo <= c < hi]
                rec["c%d" % i] = stats_for([nets[j] for j in sel], [closes[j] for j in sel],
                                           [opens[j] for j in sel])
                ages["c%d" % i] = 48.0
            evolve.apply_shrinkage([rec])
            prom, _ = evolve.judge_promotions(sorted(rec), rec, ages)
            promoted_ever.update(prom)
        ever += len(promoted_ever)
    rate = ever / float(sims * n_cand)
    print("  %d looks per candidate: lifetime promotion rate of a noise candidate %.4f%%"
          % (looks, 100 * rate))
    check(rate <= 0.01, "lifetime noise promotion rate %.4f > 1%%" % rate)


def test_planted_edge_promotable():
    """Power of the corrected gate (4 h clusters + HAC, K estimated like main()) at
    realistic track-record lengths.  A 72 h record of a 30-min-hold strategy has
    ~18 four-hour clusters; longer records come from the growing promotion window."""
    print("test_planted_edge_promotable")
    rates = {}
    for hours in (72.0, 144.0):
        rng = np.random.default_rng(21 + int(hours))
        for edge in (15.0, 30.0, 60.0):
            hit = 0
            sims = 20
            for _ in range(sims):
                rec, ages = {}, {}
                for i in range(149):
                    rec["n%03d" % i] = stats_for(*synth(rng, hours=hours))
                    ages["n%03d" % i] = 48.0
                rec["edge"] = stats_for(*synth(rng, mean=edge, hours=hours))
                ages["edge"] = 48.0
                _eb_like_main(rec)
                prom, _ = evolve.judge_promotions(sorted(rec), rec, ages)
                hit += "edge" in prom
            rates[(hours, edge)] = hit / float(sims)
    print("  detection of one real edge among 149 noise candidates (sd ~112 bps, ~3 trades/h): "
          + ", ".join("%.0f h +%.0f bps %.2f" % (h, e, r) for (h, e), r in sorted(rates.items())))
    check(rates[(144.0, 60.0)] >= 0.8,
          "a +60 bps edge on a 144 h record must be promotable (%.2f)" % rates[(144.0, 60.0)])
    check(rates[(72.0, 15.0)] <= 0.1 and rates[(144.0, 15.0)] <= 0.2,
          "sanity: +15 bps should rarely clear the corrected gate")
    evolve.CURRENT_SHRINK = {"k": 30.0, "prior": -11.0, "method": "legacy"}


def test_eb_shrinkage():
    print("test_eb_shrinkage")
    rng = np.random.default_rng(4)

    def pool(mu0, tau, n_strats=300):
        out = []
        for _ in range(n_strats):
            n = int(rng.integers(50, 400))
            mu = rng.normal(mu0, tau)
            nets = rng.normal(mu, 120.0, n)
            opens = np.sort(rng.uniform(0, 72, n)) * H_MS + T0
            out.append(evolve.metrics(nets.tolist(), (opens + 600e3).tolist(), opens.tolist()))
        return out
    info = evolve.estimate_shrinkage(pool(-15.0, 5.0))
    print("  pool mu0=-15 tau=5 sd=120: K=%.0f (true ~576) prior=%.2f raw prior %.2f"
          % (info["k"], info["prior"], info["prior_raw"]))
    check(info["method"] == "eb", "method %s" % info["method"])
    check(200 <= info["k"] <= 2000, "K %.1f far from ~576" % info["k"])
    check(abs(info["prior"] - (-15.0)) < 3.0, "prior %.2f" % info["prior"])
    info2 = evolve.estimate_shrinkage(pool(5.0, 5.0))
    check(info2["prior"] <= -11.0 + 1e-9, "a positive pool must not raise the prior above -11")
    check(info2["k"] >= 30.0, "K below legacy")
    info3 = evolve.estimate_shrinkage(pool(-15.0, 5.0, n_strats=5))
    check(info3["method"] == "fallback" and info3["k"] >= 300, "small pool -> fallback K>=300")
    # the value used is never above the legacy shrinkage
    evolve.CURRENT_SHRINK = {"k": info["k"], "prior": info["prior"], "method": "eb"}
    r = random.Random(1)
    worst = -1e9
    for _ in range(2000):
        n, mu = r.randint(1, 500), r.uniform(-200, 300)
        worst = max(worst, evolve.shrunk_bps(n, mu) - evolve._shrink_raw(n, mu, 30.0, -11.0))
    check(worst <= 1e-9, "shrunk value exceeded legacy by %.3f" % worst)
    # D3 example from the audit: 21 trades at +156 bps
    print("  21 trades +156 bps: legacy %.1f -> used %.1f bps"
          % (evolve._shrink_raw(21, 156, 30, -11), evolve.shrunk_bps(21, 156)))
    evolve.CURRENT_SHRINK = {"k": 30.0, "prior": -11.0, "method": "legacy"}


def test_span_not_calendar_days():
    """D2: 25 h across midnight = 3 calendar dates, not 3 days."""
    print("test_span_not_calendar_days")
    rng = np.random.default_rng(9)
    day0 = 1_794_009_600_000.0                       # 00:00 UTC
    start = day0 + 23 * H_MS                         # 23:00 day 1 -> 00:05 day 3
    opens = np.linspace(0.0, 25.0, 300) * H_MS + start
    nets = rng.normal(60.0, 60.0, 300)
    m = evolve.metrics(nets.tolist(), (opens + 300e3).tolist(), opens.tolist())
    print("  calendar days %d, real span %.2f days" % (m["days"], m["span_days"]))
    check(m["days"] == 3, "fixture should touch 3 dates")
    old_champion = (m["days"] >= config.CHAMPION_MIN_DAYS and m["trades"] >= 40
                    and m["expectancy_bps"] > 0 and m["tstat"] >= 2)
    check(old_champion, "old rule accepts this 25 h record as 3 days")
    evolve.apply_shrinkage([{"x": m}])
    champs, _ = evolve.select_champions({"x": m}, {"x"})
    check(champs == [], "a 25 h record must not be a 3-day champion")
    opens2 = np.sort(rng.uniform(0, 80.0, 400)) * H_MS + start
    m2 = evolve.metrics(rng.normal(60.0, 60.0, 400).tolist(), (opens2 + 300e3).tolist(),
                        opens2.tolist())
    evolve.apply_shrinkage([{"y": m2}])
    champs2, _ = evolve.select_champions({"y": m2}, {"y"})
    check(champs2 == ["y"], "a strong 80 h record should be a champion: %s" % champs2)
    champs3, _ = evolve.select_champions({"y": m2}, set())
    check(champs3 == [], "retired strategies are not champions")


# ---------------------------------------------------------------- pool decisions
def _row(name, status, family="swing_mtf"):
    return {"name": name, "family": family, "params": {"hold": 3600, "tp": 100, "sl": 60},
            "scope": "all", "status": status}


def _strong(rng, n=300):
    opens = np.sort(rng.uniform(0, 70.0, n)) * H_MS + T0
    return evolve.metrics(rng.normal(80.0, 60.0, n).tolist(), (opens + 600e3).tolist(),
                          opens.tolist())


def _old_cand_pass(cand_names, rec, ages, retired_so_far):
    """987fa95 evolve.py:1159-1198 candidate loop (promotion part)."""
    promoted, retired = [], list(retired_so_far)
    for nm in cand_names:
        m = rec.get(nm, {})
        age_h = ages[nm]
        trades = m.get("trades", 0)
        protected = age_h < config.CANDIDATE_PROTECT_HOURS or trades < config.CANDIDATE_PROTECT_MIN_TRADES
        if len(retired) >= config.MAX_RETIRE_PER_CYCLE:
            continue
        if trades < 5 and age_h >= config.CANDIDATE_MAX_IDLE_HOURS:
            retired.append(nm)
        elif (not protected and m.get("expectancy_bps", 0.0) < config.RETIRE_EXPECTANCY_BPS
              and m.get("tstat", 0.0) <= config.RETIRE_MAX_TSTAT):
            retired.append(nm)
        elif protected and m.get("tstat", 0.0) <= config.RETIRE_MAX_TSTAT:
            pass
        elif m.get("trades", 0) >= 20 and evolve._shrink_raw(trades, m["expectancy_bps"], 30, -11) > 0:
            promoted.append(nm)
    return promoted


def test_protection_applies_to_promotion():
    print("test_protection_applies_to_promotion (D6)")
    rng = np.random.default_rng(2)
    rec = {"young": _strong(rng)}
    ages = {"young": 10.0}
    check(_old_cand_pass(["young"], rec, ages, []) == ["young"],
          "old loop promotes a 10 h old candidate")
    plan = evolve.plan_pool_ops([_row("young", "candidate")], rec, ages, {}, 7)
    check(not plan["promoted"], "protected candidate promoted: %s" % plan["promoted"])
    ages["young"] = 30.0
    plan = evolve.plan_pool_ops([_row("young", "candidate")], rec, ages, {}, 7)
    check([p["name"] for p in plan["promoted"]] == ["young"], "past protection it is promotable")


def test_retire_cap_does_not_starve_promotion():
    print("test_retire_cap_does_not_starve_promotion (D6)")
    old = set_cfg(MAX_RETIRE_PER_CYCLE=1)
    try:
        rng = np.random.default_rng(3)
        rec = {"good": _strong(rng)}
        cur = [_row("dead1", "candidate"), _row("dead2", "candidate"), _row("good", "candidate")]
        ages = {"dead1": 40.0, "dead2": 40.0, "good": 40.0}
        names = ["dead1", "dead2", "good"]
        check(_old_cand_pass(names, rec, ages, []) == [],
              "old loop skips promotion once the retire cap is hit")
        plan = evolve.plan_pool_ops(cur, rec, ages, {}, 7)
        check(len(plan["retired"]) == 1, "cap must still bound retirements")
        check([p["name"] for p in plan["promoted"]] == ["good"],
              "promotion starved by the retire cap: %s" % plan["promoted"])
    finally:
        restore_cfg(old)


def test_demotion_symmetric():
    print("test_demotion_symmetric (D1)")
    rng = np.random.default_rng(6)
    nets, closes, opens = synth(rng, mean=-10.0)     # a noise-promoted loser
    weak = evolve.metrics(nets, closes, opens)
    strong = _strong(rng)
    rec = {"weak": weak, "strong": strong}
    evolve.apply_shrinkage([rec])
    plan = evolve.plan_pool_ops([_row("weak", "active"), _row("strong", "active")], rec,
                                {"weak": 99.0, "strong": 99.0}, {}, 7)
    if "weak" not in [d["name"] for d in plan["demoted"]]:     # hysteresis: 2nd cycle
        plan = evolve.plan_pool_ops([_row("weak", "active"), _row("strong", "active")], rec,
                                    {"weak": 99.0, "strong": 99.0}, {}, 8, state=plan["state"])
    demoted = [d["name"] for d in plan["demoted"]]
    print("  weak t_cl %.2f -> demoted %s; strong t_cl %.2f kept"
          % (weak["t_cl"], "weak" in demoted, strong["t_cl"]))
    check("weak" in demoted, "an active without evidence must be demoted")
    check("strong" not in demoted, "a strong active must stay active")
    check(all(st == "candidate" for nm, st, _n in plan["ops"] if nm == "weak"),
          "demotion goes to candidate")


def test_clones_one_hypothesis():
    print("test_clones_one_hypothesis (D13)")
    rng = np.random.default_rng(12)
    m = _strong(rng)
    rec = {"a": m, "a_clone": dict(m), "b": _strong(rng)}
    prom, info = evolve.judge_promotions(["a", "a_clone", "b"], rec, {k: 40.0 for k in rec})
    check(info["hypotheses"] == 2 and info["clones"] == 1, "info %s" % info)
    check("a_clone" not in prom and "a" in prom, "clone promoted: %s" % prom)


def test_live_caps():
    print("test_live_caps (C4/A5)")
    tr = [{"ts_open": 0, "ts_close": 100, "symbol": s} for s in ("A", "B", "C")]
    kept, dropped = evolve.apply_live_caps(tr, max_open=2, max_per_day=250)
    check(len(kept) == 2 and dropped == 1, "max_open: %d kept" % len(kept))
    tr = [{"ts_open": i * 1000.0, "ts_close": i * 1000.0 + 10, "symbol": "A"} for i in range(300)]
    kept, dropped = evolve.apply_live_caps(tr, max_open=2, max_per_day=250)
    check(len(kept) == 250 and dropped == 50, "daily budget: %d kept" % len(kept))
    # hourly trades, budget 10 / rolling 24 h: hours 0-9, then 24-29 as old ones expire
    tr = [{"ts_open": i * 3600e3, "ts_close": i * 3600e3 + 10, "symbol": "A"} for i in range(30)]
    kept, _ = evolve.apply_live_caps(tr, 2, 10)
    check([int(t["ts_open"] // 3600e3) for t in kept] == list(range(10)) + list(range(24, 30)),
          "rolling 24 h window: %s" % [int(t["ts_open"] // 3600e3) for t in kept])


def test_backtest_child_holdout_and_mark_open():
    print("test_backtest_child_holdout_and_mark_open (A5/C12/D4)")
    seen = {}
    orig = strategies.simulate_series

    def fake_new(rows, family, params, symbol, generation=0, slip_bps=None, mark_open=False,
                 fill_delay_rows=None):
        seen["mark_open"] = mark_open
        out = []
        for k in range(10):
            t = T0 + k * H_MS + (0 if symbol == "A" else 1000.0)
            out.append({"ts_open": t, "ts_close": t + 600e3, "symbol": symbol, "side": 1,
                        "net_bps": 10.0 if k >= 6 else -50.0, "exit_reason": "tp"})
        if mark_open:
            t = T0 + 11 * H_MS
            out.append({"ts_open": t, "ts_close": t + 60e3, "symbol": symbol, "side": 1,
                        "net_bps": 5.0, "exit_reason": "window_end"})
        return out

    def fake_old(rows, family, params, symbol, generation=0):
        return fake_new(rows, family, params, symbol, generation)
    try:
        evolve._SIM_KW_CACHE.clear()
        strategies.simulate_series = fake_new
        evolve.HIST = {"A": [], "B": []}
        evolve.HOLDOUT_START = T0 + 6 * H_MS
        nm, m, err = evolve.backtest_child(("c1", "swing_mtf", {"hold": 3600}, "all"))
        check(err is None and seen.get("mark_open") is True, "mark_open not passed: %s" % seen)
        check(m["trades"] == 10 and m["window"] == "holdout",
              "holdout trades %s (expected 4+4 tp + 2 window_end)" % m["trades"])
        check(abs(m["expectancy_bps"] - 9.0) < 1e-9, "holdout mean %.2f" % m["expectancy_bps"])
        check(m["selection_window"]["trades"] == 12, "selection part %s" % m["selection_window"])
        check(m["window_end_marks"] == 2, "window_end marks %s" % m["window_end_marks"])
        # an old simulator without the kwargs still works
        evolve._SIM_KW_CACHE.clear()
        strategies.simulate_series = fake_old
        nm, m2, err = evolve.backtest_child(("c2", "swing_mtf", {"hold": 3600}, "all"))
        check(err is None and m2["trades"] == 8, "old-signature simulator: %s %s" % (err, m2 and m2["trades"]))
    finally:
        strategies.simulate_series = orig
        evolve._SIM_KW_CACHE.clear()
        evolve.HOLDOUT_START = None
        evolve.HIST = {}


def test_plan_holdout():
    print("test_plan_holdout (A5/D5)")
    end = T0 + 12 * H_MS
    s, info, pol = evolve.plan_holdout(end, 12, None)
    check(abs((end - s) / H_MS - 4.0) < 1e-6, "default holdout = last 4 h of 12 h")
    s, info, pol = evolve.plan_holdout(end, 12, {"global": {"tp_median": 1}})
    check(pol is None and "marker" in info["reason"], "policy without data_end_ms must be dropped")
    s, info, pol = evolve.plan_holdout(end, 12, {"global": {}, "data_end_ms": end - 5 * H_MS})
    check(pol is not None and s == int(end - 4 * H_MS), "non-overlapping policy kept")
    s, info, pol = evolve.plan_holdout(end, 12, {"global": {}, "data_end_ms": end - 3 * H_MS})
    check(pol is not None and s == int(end - 3 * H_MS), "holdout starts after the policy data")
    s, info, pol = evolve.plan_holdout(end, 12, {"global": {}, "data_end_ms": end - 1 * H_MS})
    check(pol is None and "overlaps" in info["reason"], "overlapping policy dropped")


def test_dedup_children():
    print("test_dedup_children (C3/D13)")
    p = {"tp": 100.0, "sl": 60.0, "hold": 3600, "_cache": 1}
    jobs = [("a", "swing_mtf", dict(p), "all", "x", "mutate"),
            ("b", "swing_mtf", dict(p, _cache=2), "all", "x", "mutate"),
            ("c", "swing_mtf", dict(p, tp=100.0000001), "all", "x", "mutate"),
            ("d", "swing_mtf", dict(p, tp=120.0), "all", "x", "mutate")]
    known = {evolve.param_signature("swing_mtf", {"tp": 120.0, "sl": 60.0, "hold": 3600}, "all")}
    out, dropped = evolve.dedup_child_jobs(jobs, known)
    check([j[0] for j in out] == ["a"] and dropped == 3, "dedup kept %s" % [j[0] for j in out])


# ------------------------------------------------------------- DB-backed tests
def _ins_strategy(con, name, status, created="2026-01-01 00:00:00"):
    con.execute("INSERT INTO strategies(name,family,params,scope,generation,status,parent,"
                "created_at,note) VALUES(?,?,?,?,?,?,?,?,?)",
                (name, "swing_mtf", json.dumps({"tp": 1}), "all", 1, status, None, created, "seed"))


def test_name_collision_never_revives():
    print("test_name_collision_never_revives (D8)")
    fresh_db("d8")
    con = ledger.connect()
    _ins_strategy(con, "x_g5", "retired")
    con.commit()
    con.close()
    # old path: ledger.upsert_strategy (used by 987fa95 evolve.py:1562) revives it
    ledger.upsert_strategy("x_g5", "swing_mtf", {"tp": 2}, status="candidate")
    st = ledger.connect().execute("SELECT status, created_at FROM strategies WHERE name='x_g5'").fetchone()
    check(st["status"] == "candidate" and st["created_at"].startswith("2026-01-01"),
          "fixture: the old upsert path revives with the old created_at")
    fresh_db("d8b")
    con = ledger.connect()
    _ins_strategy(con, "x_g5", "retired")
    con.commit()
    con.close()
    taken = evolve.all_strategy_names()
    check("x_g5" in taken, "retired names must be taken")
    check(evolve._unique_name(set(taken), "x_g5") == "x_g5_2", "rename on collision")
    res = evolve.commit_cycle([], [("x_g5", "swing_mtf", {"tp": 2}, "all", "p", "n")], 9)
    st = ledger.connect().execute("SELECT status FROM strategies WHERE name='x_g5'").fetchone()
    check(st["status"] == "retired" and res["skipped"] == ["x_g5"],
          "commit_cycle revived a retired name: %s %s" % (st["status"], res))


def test_commit_is_atomic():
    print("test_commit_is_atomic (D14)")
    fresh_db("d14")
    con = ledger.connect()
    for nm in ("a", "b"):
        _ins_strategy(con, nm, "candidate")
    con.commit()
    con.close()
    try:
        evolve.commit_cycle([("a", "retired", "x")],
                            [("kid", "swing_mtf", {"bad": object()}, "all", "p", "n")], 3)
        check(False, "a broken child should raise")
    except TypeError:
        pass
    rows = {r["name"]: r["status"] for r in ledger.connect().execute(
        "SELECT name, status FROM strategies").fetchall()}
    check(rows.get("a") == "candidate" and "kid" not in rows,
          "a failed cycle must not leave the pool shrunk: %s" % rows)
    res = evolve.commit_cycle([("a", "retired", "x"), ("b", "active", "y")],
                              [("kid", "swing_mtf", {"tp": 3}, "all", "p", "n")], 3)
    rows = {r["name"]: r["status"] for r in ledger.connect().execute(
        "SELECT name, status FROM strategies").fetchall()}
    check(rows == {"a": "retired", "b": "active", "kid": "candidate"} and
          res["inserted"] == ["kid"], "commit result %s" % rows)
    # a strategy retired by someone else during the replay is not revived by a
    # planned promotion / demotion
    ledger.set_strategy_status("b", "retired", "manual during replay")
    res = evolve.commit_cycle([("b", "candidate", "demoted"), ("kid", "active", "promoted")], [], 4)
    st = {r["name"]: r["status"] for r in ledger.connect().execute(
        "SELECT name, status FROM strategies").fetchall()}
    check(st["b"] == "retired" and st["kid"] == "active" and res["stale_ops"] == ["b"],
          "stale op revived a retired strategy: %s %s" % (st, res))
    # planning is pure: nothing is written before commit
    rng = np.random.default_rng(1)
    weak = evolve.metrics(*synth(rng, mean=-30.0))
    plan = evolve.plan_pool_ops([_row("kid", "active")], {"kid": weak}, {"kid": 40.0}, {}, 4)
    st = ledger.connect().execute("SELECT status FROM strategies WHERE name='kid'").fetchone()
    check((plan["demoted"] or plan["retired"]) and plan["ops"] and st["status"] == "active",
          "plan_pool_ops wrote to the DB")


def test_fallback_parents():
    print("test_fallback_parents (A6/D7)")
    rng = random.Random(1)
    pool = [_row("c1", "candidate"), _row("c2", "candidate", "swing_atr")]
    sel = {"c1": {"trades": 25, "expectancy_bps": 5.0, "shrunk_bps": -2.0},
           "c2": {"trades": 25, "expectancy_bps": 9.0, "shrunk_bps": 1.0}}
    ps, src = evolve.fallback_parents(pool, sel, {"c1": 30.0, "c2": 30.0}, set(), 7, rng)
    check(src == "candidates" and [p["name"] for p in ps] == ["c2", "c1"], "%s %s" % (src, ps))
    ps, src = evolve.fallback_parents(pool, sel, {"c1": 2.0, "c2": 2.0}, set(), 7, rng,
                                      seeds=[{"name": "imb_momo_a", "family": "imb_momo",
                                              "params": {"tp": 35}, "scope": "all"}])
    check(src == "reseed", "protected candidates are not parents -> reseed")
    taken = {"imb_momo_a", "imb_momo_a_rs7"}
    ps, src = evolve.fallback_parents([], {}, {}, taken, 7, rng,
                                      seeds=[{"name": "imb_momo_a", "family": "imb_momo",
                                              "params": {"tp": 35}, "scope": "all"}])
    check(src == "reseed" and ps[0]["name"] == "imb_momo_a_rs7_2",
          "reseed must use a fresh name: %s" % [p["name"] for p in ps])
    seeds = evolve.reseed_genomes()
    check(len(seeds) >= 20, "default seed genomes available (%d)" % len(seeds))
    if hasattr(strategies, "corrected_genomes"):
        corr = {g["name"] for g in strategies.corrected_genomes()}
        check(corr and corr <= {s["name"] for s in seeds},
              "reseed must be able to draw the corrected genomes")
    ps, src = evolve.fallback_parents([], {}, {}, {s["name"] for s in seeds}, 7, rng)
    check(src == "reseed" and len(ps) == 10 and not ({p["name"] for p in ps} &
                                                     {s["name"] for s in seeds}),
          "reseed from the real default genomes under fresh names")


def test_meta_filter():
    print("test_meta_filter (D9/D10/D14)")
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        print("  (lightgbm not installed: skipped)")
        return
    fresh_db("meta")
    rng = np.random.default_rng(7)
    con = ledger.connect()
    con.execute("INSERT INTO strategies(name,family,params,scope,status) VALUES(?,?,?,?,?)",
                ("s1", "swing_mtf", json.dumps({"tp": 100, "sl": 60, "hold": 3600}), "all", "active"))
    con.execute("INSERT INTO strategies(name,family,params,scope,status) VALUES(?,?,?,?,?)",
                ("s1_clone", "swing_mtf", json.dumps({"tp": 100, "sl": 60, "hold": 3600}), "all",
                 "active"))
    n = 3000
    t0 = 1_794_000_000_000
    for i in range(n):
        side = 1 if rng.uniform() < 0.5 else -1
        f1 = float(rng.normal())
        ts_open = int(t0 + i * 60_000)
        ts_close = ts_open + int(rng.uniform(5, 300) * 60_000)
        good = (side * f1 + 0.3 * rng.normal()) > 0
        net = 40.0 if good else -40.0
        f = {"f%d" % k: float(rng.normal()) for k in range(2, 14)}   # realistic width
        f.update({"f1": f1, "hour": 3.0})
        feats = json.dumps(f)
        for strat in ("s1", "s1_clone"):
            con.execute("""INSERT INTO trades(ts_open,ts_close,strategy,symbol,side,net_bps,features,day)
                           VALUES(?,?,?,?,?,?,?,?)""",
                        (ts_open, ts_close, strat, "BTCUSDT", side, net, feats, "2026-11-20"))
    con.commit()
    con.close()
    out = evolve.train_meta_filter(write=True)
    check(out["status"] == "trained", "meta status %s" % out.get("status"))
    check(out["duplicates_dropped"] == n, "clone dedup dropped %s" % out.get("duplicates_dropped"))
    auc = out.get("mean_fold_auc")
    print("  fold AUC with side/exit/family context: %s (%d folds)" % (auc, len(out["folds"])))
    check(auc is not None and auc > 0.75, "side-dependent label must be learnable (AUC %s)" % auc)
    emb = evolve._META_EMBARGO_MS
    check(all(f["purge_ms_before_block"] >= emb for f in out["folds"]), "purge < embargo")
    meta = json.load(open(evolve.MODEL_META))
    check(meta.get("schema") == 2 and "ctx_side" in meta["columns"]
          and "hour" not in meta["columns"], "meta columns %s" % meta.get("columns"))
    import hashlib
    sha = hashlib.sha256(open(evolve.MODEL_PATH, "rb").read()).hexdigest()
    check(meta.get("model_sha256") == sha, "model hash in meta must match the model file")
    check(os.path.getmtime(evolve.MODEL_PATH) > os.path.getmtime(evolve.MODEL_META),
          "model mtime must be bumped after the meta write (arena reload pairs them)")
    check(not os.path.exists(evolve.MODEL_PATH + ".tmp"), "temp model left behind")
    # old feature set (entry features only) cannot learn the side-dependent label
    from sklearn.metrics import roc_auc_score
    import lightgbm as lgb
    X = []
    y = []
    for r in ledger.connect().execute("SELECT features, net_bps FROM trades WHERE strategy='s1'"):
        f = json.loads(r["features"])
        X.append([f["f1"], f["f2"]])
        y.append(1 if r["net_bps"] > 0 else 0)
    X, y = np.array(X), np.array(y)
    b = lgb.train(dict(objective="binary", verbose=-1, num_leaves=15), lgb.Dataset(X[:2000], y[:2000]), 60)
    auc_old = roc_auc_score(y[2000:], b.predict(X[2000:]))
    print("  same data, old feature set (no side): AUC %.3f" % auc_old)
    check(auc_old < 0.6, "old features should not learn it (AUC %.3f)" % auc_old)


def test_liq_fix():
    """E2 seam as landed by WP-A: the old bug SWAPPED liq_long_60s / liq_short_60s."""
    print("test_liq_fix (E2 seam)")
    import features
    check(tuple(getattr(features, "LIQ_SIGNED_COLUMNS", ())) == (),
          "features.LIQ_SIGNED_COLUMNS should be empty (nothing is negated)")
    check("fv" in evolve.HIST_COLS and "fv" not in evolve.FEATURE_KEYS,
          "fv must be loaded with the history but is not a feature")
    rows = [{"liq_long_60s": 1.0, "liq_short_60s": 2.0},
            {"liq_long_60s": 1.0, "liq_short_60s": 2.0, "fv": 0.0},
            {"liq_long_60s": 1.0, "liq_short_60s": 2.0, "fv": 2}]
    n = evolve.fix_liq_rows(rows)
    check(n == 2, "fixed %d" % n)
    check(rows[0] == {"liq_long_60s": 2.0, "liq_short_60s": 1.0}, "old row not swapped: %s" % rows[0])
    check(rows[1]["liq_long_60s"] == 2.0 and rows[1]["liq_short_60s"] == 1.0, "fv=0 row")
    check(rows[2]["liq_long_60s"] == 1.0 and rows[2]["liq_short_60s"] == 2.0,
          "fv2 row must be untouched")
    check(all(v >= 0 for r in rows for k, v in r.items() if k.startswith("liq")),
          "USD sums must never be negated")
    # same result as WP-A's own helper
    if hasattr(features, "fix_legacy_liq"):
        a = {"liq_long_60s": 3.0, "liq_short_60s": 5.0}
        b = dict(a)
        features.fix_legacy_liq(a)
        evolve.fix_liq_rows([b])
        check(a == b, "evolve swap differs from features.fix_legacy_liq: %s vs %s" % (b, a))
    try:
        import discover
    except Exception as exc:                       # noqa: BLE001
        check(False, "discover import failed: %r" % exc)
        return
    mats = {"mid": np.ones((2, 2), np.float32),
            "fv": np.array([[np.nan, 2], [1, 2]], np.float32),
            "liq_long_60s": np.full((2, 2), 1.0, np.float32),
            "liq_short_60s": np.full((2, 2), 4.0, np.float32)}
    discover.fix_liq_mats(mats)
    check(mats["liq_long_60s"].tolist() == [[4.0, 1.0], [4.0, 1.0]], "matrix swap long")
    check(mats["liq_short_60s"].tolist() == [[1.0, 4.0], [1.0, 4.0]], "matrix swap short")
    check(evolve.fix_liq_rows([{"liq_long_60s": 1.0}], ((), ())) == 0, "no spec -> no-op")


def test_sim_version_split():
    """seam SIM_VERSION: decisions on corrected-simulator trades only, never pooled."""
    print("test_sim_version_split")
    fresh_db("sim")
    con = ledger.connect()
    now = int(time.time() * 1000)
    rng = np.random.default_rng(3)
    _ins_strategy(con, "old_star", "candidate")
    for i in range(300):                 # brilliant legacy (sim_ver 1) record only
        o = now - int((60 - i * 0.19) * H_MS)
        con.execute("INSERT INTO trades(ts_open,ts_close,strategy,symbol,side,net_bps,day,sim_ver)"
                    " VALUES(?,?,?,?,?,?,?,?)", (o, o + 600000, "old_star", "BTCUSDT", 1,
                                                 float(rng.normal(80, 60)), "d", 1))
    con.commit()
    con.close()
    cur = evolve.recent_table(72, sim="cur")
    leg = evolve.recent_table(72, sim="legacy")
    anyt = evolve.recent_table(72)
    check("old_star" not in cur and leg["old_star"]["trades"] == 300 and
          anyt["old_star"]["trades"] == 300, "sim filter")
    evolve.apply_shrinkage([cur, leg, anyt])
    ages = {"old_star": 60.0}
    plan = evolve.plan_pool_ops([_row("old_star", "candidate")], cur, ages, {}, 5, activity=anyt)
    check(not plan["promoted"], "legacy-simulator trades must not promote")
    check(not plan["retired"], "an active-trading candidate must not be culled as 'no signal' "
          "just because it has no corrected-simulator trades yet")
    plan_old = evolve.plan_pool_ops([_row("old_star", "candidate")], cur, ages, {}, 5)
    check(any(st == "retired" for _n, st, _x in plan_old["ops"]),
          "fixture: without the activity table the same candidate would be culled")
    merged = evolve.prefer_sim(cur, leg, 20)
    check(merged["old_star"].get("sim") == "legacy", "breeding falls back to the legacy record")


def test_feed_vt_mix():
    print("test_feed_vt_mix (WP-D vt seam)")
    d = tempfile.mkdtemp(prefix="upgc_vt_")
    path = os.path.join(d, "hist.jsonl")
    now = 1_794_000_000_000
    with open(path, "w", encoding="utf-8") as f:
        for k in range(5):
            f.write(json.dumps({"ts": now - k * 60000, "signals": {}}) + "\n")
        for k in range(3):
            f.write(json.dumps({"ts": now - k * 60000, "vt": 2, "signals": {}}) + "\n")
        f.write(json.dumps({"ts": now - 100 * 3600e3, "vt": 2}) + "\n")
    mix = evolve.feed_vt_mix(12, path=path, now_ms=now)
    check(mix == {"1": 5, "2": 3}, "vt mix %s" % mix)
    import discover
    old = config.STATE
    try:
        config.STATE = d
        os.replace(path, os.path.join(d, "v133_signal_history.jsonl"))
        ts = np.arange(now - 3600000, now + 1, 2000, dtype=np.int64)
        _m, info = discover.load_feed_matrix(ts, ["BTCUSDT"])
        check(info.get("vt_mix") == {"1": 5, "2": 4}, "discover vt mix %s" % info.get("vt_mix"))
    finally:
        config.STATE = old


# ------------------------------------------------------------------- exittune
def test_exittune_time_split():
    print("test_exittune_time_split (D5)")
    import exittune
    orig = strategies.simulate_series
    split = T0 + 6 * H_MS

    def fake(rows, family, params, symbol, generation=0, slip_bps=None, mark_open=False,
             fill_delay_rows=None):
        # the widest tp wins the first part and loses the later part (a fitted grid
        # winner); every other config is mediocre everywhere
        wide = float(params.get("tp", 0)) >= 70.0
        out = []
        for k in range(40):
            t = T0 + k * 0.25 * H_MS
            late = t >= split
            net = (30.0 if not late else -30.0) if wide else 6.0
            out.append({"ts_open": t, "ts_close": t + 60e3, "net_bps": net,
                        "exit_reason": "tp" if net > 0 else "time", "symbol": symbol})
        return out
    try:
        strategies.simulate_series = fake
        evolve._SIM_KW_CACHE.clear()
        exittune.HIST = {"BTCUSDT": [{"ts": T0}]}
        params = {"tp": 45.0, "sl": 40.0, "hold": 300, "scope": "all"}
        r = exittune.tune_genome(("g", "swing_mtf", params, ["BTCUSDT"],
                                  (T0, split, T0 + 10 * H_MS)))
        check(r is not None and r["passes_train"], "grid winner passes on train")
        check(r["tp"] >= 70.0, "grid picks the wide tp on train (%s)" % r["tp"])
        check(not r["passes"], "a config that fails the later part must not pass")
        r_old = exittune.tune_genome(("g", "swing_mtf", params, ["BTCUSDT"]))
        check(r_old["passes"] is False, "no split -> no validation -> not passing")
    finally:
        strategies.simulate_series = orig
        evolve._SIM_KW_CACHE.clear()
        exittune.HIST = {}
    now = T0 + 100 * H_MS
    s, sp, e = exittune.tune_window(now_ms=now, hours=6.0)
    check(abs((now - e) / H_MS - 5.0) < 1e-6 and abs((e - s) / H_MS - 6.0) < 1e-6,
          "tuning window must end 5 h ago (child holdout 4 h + 1 h)")
    hs, info, pol = evolve.plan_holdout(now + 1 * H_MS, 12, {"global": {}, "data_end_ms": e})
    check(pol is not None and hs >= e, "next evolve keeps a fresh exittune policy")


# -------------------------------------------------------------------- discover
def test_discover_ranks_on_train():
    print("test_discover_ranks_on_train (D11)")
    import discover
    rng = np.random.default_rng(17)
    T, N = 8000, 12
    sl = discover.split_slices(T, 2.0, fracs=(0.5, 0.75), embargo_sec=200)
    check(sl["tr_end"] == 4000 and sl["va_end"] == 6000 and sl["embargo_bars"] == 100,
          "slices %s" % sl)
    Z0 = rng.normal(size=(T, N)).astype(np.float32)
    Z1 = rng.normal(size=(T, N)).astype(np.float32)
    L = rng.normal(0, 20, (T, N)).astype(np.float32)
    idx = np.arange(T)[:, None]
    L += 40.0 * ((Z0 > 1.2) & (idx < 4000))
    L += 40.0 * ((Z1 > 1.2) & (idx >= 4000) & (idx < 6000))
    tr = np.zeros(T, bool)
    tr[:3900] = True
    va = np.zeros(T, bool)
    va[4000:5900] = True
    discover.G.clear()
    discover.G.update({"Z": [Z0, Z1], "A_tr": {60: L}, "A_va": {60: L}, "train_h": {60: tr},
                       "va_h": {60: va}, "hold_bars": {60: 1}, "feats": ["f_train", "f_valid"],
                       "oos_rows": va})
    r0 = discover.univariate_job((0, 60, 0.9))
    r1 = discover.univariate_job((1, 60, 0.9))
    cands = [r for r in (r0, r1) if r]
    new_top = sorted(cands, key=discover.rank_key_train)[0]["feature"]
    old_top = sorted(cands, key=lambda r: -(r["oos_t"] * min(1.0, r["oos_n"] / 30.0)))[0]["feature"]
    print("  f_train train_t %.1f valid_t %.1f | f_valid %s" % (
        r0["train_t"], r0["oos_t"],
        ("train_t %.1f valid_t %.1f" % (r1["train_t"], r1["oos_t"])) if r1 else "dropped on train"))
    check(new_top == "f_train", "new ranking must use train only (top %s)" % new_top)
    check(r1 is None or old_top == "f_valid",
          "fixture: ranking by the validation t would pick the validation-only feature")
    # test-slice FDR gate
    fins = [{"test": {"trades": 200, "tstat": 4.5}, "passed_test": True},
            {"test": {"trades": 200, "tstat": 1.8}, "passed_test": True},
            {"test": None, "passed_test": False}]
    discover.test_fdr_gate(fins)
    check(fins[0]["passed_test"] and not fins[1]["passed_test"],
          "BH on the test slice (t 4.5 kept, t 1.8 dropped)")
    # labels of a slice end before the next slice starts
    mid = np.cumprod(1 + rng.normal(0, 1e-4, (T, N)), axis=0).astype(np.float32)
    lab = discover.build_labels(mid, 0, sl, [200], 2.0)
    tr_last = int(np.flatnonzero(lab["train_h"][200])[-1])
    va_rows = np.flatnonzero(lab["va_h"][200])
    check(tr_last + 100 < sl["va_start"] - 100 + 1, "train label overlaps validation")
    check(va_rows.size and va_rows[-1] + 100 + 100 <= sl["te_start"], "valid label overlaps test")


def test_discover_rule_markers():
    print("test_discover_rule_markers (WP-B seam)")
    import discover
    data = {"symbols": ["BTCUSDT"], "norms": {"ret_60s": (np.array([0.0]), np.array([1.0]))}}
    r = {"kind": "uni", "feature": "ret_60s", "side": 1, "thr": 1.5, "horizon_sec": 1800,
         "oos_bps": 12.0, "oos_t": 2.5, "oos_n": 40, "hold": 1800, "tp": 60.0, "sl": 30.0}
    name, params = discover._rule_params(r, data, ["ret_60s"], 3)
    import features
    check(params.get("fv") == features.FEATURE_SCHEMA_VERSION and params.get("rule_ver") == 2,
          "new rules must carry fv/rule_ver: %s" % {k: params.get(k) for k in ("fv", "rule_ver")})


def test_discover_exact_range():
    print("test_discover_exact_range (D11)")
    import discover
    T, N = 400, 1
    data = {"symbols": ["X"], "oos_i": 0,
            "mats": {"mid": np.full((T, N), 100.0, np.float32),
                     "bid1": np.full((T, N), 100.0, np.float32),
                     "ask1": np.full((T, N), 100.0, np.float32),
                     "spread_bps": np.full((T, N), 1.0, np.float32)}}
    discover.G.clear()
    z = np.full((T, N), 2.0, np.float32)
    discover.G.update({"Z": [z], "feats": ["f"]})
    rule = {"feats": [("f", 1.0)], "thr": 1.0, "hold": 60, "tp": 1000.0, "sl": 1000.0,
            "cool": 0, "max_spread": 30.0}
    full = discover.exact_validate(rule, data)
    part = discover.exact_validate(rule, data, start=100, end=200)
    check(full and part and part["trades"] < full["trades"], "range must limit entries")
    check(part["trades"] == 4, "entries in [100,200) at one per 31 bars: %s" % part["trades"])


# ---------------------------------------------------------------- wave 2 tests
def test_book_v2_loader():
    """Corrected book columns are loaded when present, NaN (never copied) when absent."""
    print("test_book_v2_loader (wave 2)")
    import pandas as pd
    d = tempfile.mkdtemp(prefix="upgc_book_")
    old_ticks = config.TICKS
    try:
        config.TICKS = d
        day = os.path.join(d, "2026-11-21")
        os.makedirs(day)
        now = int(time.time() * 1000)
        bmap = evolve.book_v2_map()
        for k, has_v2 in ((0, False), (1, True)):
            n = 50
            df = pd.DataFrame({c: 0.0 for c in evolve.HIST_COLS if c not in ("ts", "symbol")},
                              index=range(n))
            df["ts"] = (now - (2 - k) * 1800 * 1000 + np.arange(n) * 2000).astype(float)
            df["symbol"] = "BTCUSDT"
            df["bid1"], df["ask1"] = 100.0, 100.02
            df["imb_l5"] = 0.7                       # old (wrong) definition
            df["fv"] = 3 if has_v2 else 2
            if has_v2:
                for old, new in bmap.items():
                    df[new] = -0.25
            else:
                df = df.drop(columns=[c for c in df.columns if c in bmap.values()])
            df.to_parquet(os.path.join(day, "part%d.parquet" % k))
        hist = evolve.load_history(2)
        rows = hist.get("BTCUSDT") or []
        old_rows = [r for r in rows if r["fv"] < 3]
        new_rows = [r for r in rows if r["fv"] >= 3]
        check(old_rows and new_rows, "fixture rows %d/%d" % (len(old_rows), len(new_rows)))
        check(all(r["imb_l5_v2"] != r["imb_l5_v2"] for r in old_rows),
              "pre-fv3 rows must carry NaN v2 columns, never a copy of the old value")
        check(all(r["imb_l5_v2"] == -0.25 and r["imb_l5"] == 0.7 for r in new_rows),
              "v2 rows keep both definitions side by side")
        info = evolve.history_book_info(hist)
        check(info["definition"] == "mixed" and info["rows_with_book_v2"] == len(new_rows),
              "payload book info %s" % info)
    finally:
        config.TICKS = old_ticks


def test_meta_book_definition():
    print("test_meta_book_definition (wave 2)")
    bmap = evolve.book_v2_map()
    v1row = {"imb_l5": 0.3, "f": 1.0}
    v2row = dict(v1row, **{c: 0.1 for c in bmap.values()})
    data = [(i, i, dict(v1row), 0, 0.0) for i in range(200)] + \
           [(i, i, dict(v2row), 1, 0.0) for i in range(200, 260)]
    out, d = evolve.select_book_definition(data, min_rows=150)
    check(d == "v1" and len(out) == 260 and all("imb_l5_v2" not in x[2] for x in out),
          "too few v2 rows -> old definition only, v2 keys dropped (%s)" % d)
    data += [(i, i, dict(v2row), 1, 0.0) for i in range(260, 400)]
    out, d = evolve.select_book_definition(data, min_rows=150)
    check(d == "v2" and len(out) == 200 and all("imb_l5" not in x[2] and "imb_l5_v2" in x[2]
                                                for x in out),
          "enough v2 rows -> v2 rows only, old book columns dropped (%s, %d)" % (d, len(out)))


def test_discover_book_v2():
    print("test_discover_book_v2 (wave 2)")
    import discover
    T, N = 10, 2
    mats = {"imb_l5": np.zeros((T, N), np.float32), "imb_l1": np.zeros((T, N), np.float32),
            "ret_60s": np.zeros((T, N), np.float32),
            "imb_l5_v2": np.full((T, N), np.nan, np.float32),
            "imb_l1_v2": np.full((T, N), np.nan, np.float32)}
    f, d = discover.book_feature_set(["imb_l1", "imb_l5", "ret_60s", "imb_l5_v2"], mats)
    check(d == "v1" and f == ["imb_l1", "imb_l5", "ret_60s"], "no v2 data -> old set (%s %s)" % (d, f))
    mats["imb_l5_v2"][-3:] = 0.2
    f, d = discover.book_feature_set(["imb_l1", "imb_l5", "ret_60s"], mats)
    check(d == "v2" and "imb_l5" not in f and "imb_l1" not in f and "imb_l5_v2" in f
          and "imb_l1_v2" in f and "ret_60s" in f, "v2 replaces the old book columns: %s" % f)
    data = {"symbols": ["BTCUSDT"],
            "norms": {"imb_l5_v2": (np.array([0.0]), np.array([1.0]))}}
    r = {"kind": "uni", "feature": "imb_l5_v2", "side": 1, "thr": 1.5, "horizon_sec": 1800,
         "oos_bps": 12.0, "oos_t": 2.5, "oos_n": 40, "hold": 1800, "tp": 60.0, "sl": 30.0}
    _nm, params = discover._rule_params(r, data, ["imb_l5_v2"], 3)
    check(params.get("book_ver") == 2 and params.get("fv", 0) >= 3,
          "a rule on a v2 book column must be stamped book_ver 2 / fv>=3: %s"
          % {k: params.get(k) for k in ("book_ver", "fv")})
    data2 = {"symbols": ["BTCUSDT"], "norms": {"ret_60s": (np.array([0.0]), np.array([1.0]))}}
    r2 = dict(r, feature="ret_60s")
    _nm, p2 = discover._rule_params(r2, data2, ["ret_60s"], 3)
    check("book_ver" not in p2, "rules without book columns are not stamped")


def test_discover_exit_slip():
    print("test_discover_exit_slip (wave 2, sim v2 exit slip)")
    import discover
    T, N = 200, 1
    data = {"symbols": ["X"], "oos_i": 0,
            "mats": {"mid": np.full((T, N), 100.0, np.float32),
                     "bid1": np.full((T, N), 100.0, np.float32),
                     "ask1": np.full((T, N), 100.0, np.float32),
                     "spread_bps": np.full((T, N), 1.0, np.float32)}}
    discover.G.clear()
    discover.G.update({"Z": [np.full((T, N), 2.0, np.float32)], "feats": ["f"]})
    rule = {"feats": [("f", 1.0)], "thr": 1.0, "hold": 60, "tp": 1000.0, "sl": 1000.0,
            "cool": 0, "max_spread": 30.0}
    ex = discover.exact_validate(rule, data, start=0, end=10)
    want = -config.SLIP_BPS_FIXED - config.FEE_BPS_ROUND_TRIP - config.SLIP_BPS_FIXED
    check(ex and abs(ex["net_bps"] - want) < 0.05,
          "flat market net %.3f != entry slip + fee + exit slip %.3f" % (ex["net_bps"], want))


def test_ledger_columns_written():
    print("test_ledger_columns_written (wave 2)")
    check(evolve.sim_ver_of({"sim": "cur"}) == int(getattr(config, "SIM_VERSION", 2)), "cur")
    check(evolve.sim_ver_of({"sim": "legacy"}) == 1, "legacy")
    check(evolve.sim_ver_of({}) is None, "unknown -> NULL")
    import inspect
    src = inspect.getsource(evolve.main)
    check("sim_ver_of(m)" in src and "span_days,t_cl" in src,
          "evolve must write strategy_scores.sim_ver and champions.span_days/t_cl")


def test_discover_d9_slip():
    """discover's exact validation charges the arena's per-fill D9 slippage."""
    print("test_discover_d9_slip (D9 follow-up)")
    import discover
    d = tempfile.mkdtemp(prefix="upgc_d9_")
    tbl_path = os.path.join(d, "fill_cost_table.json")
    with open(tbl_path, "w") as f:
        json.dump({"by_symbol": {"X": 9.0}, "default_bps": 7.0}, f)
    old_path = getattr(config, "SLIP_COST_TABLE_PATH", None)
    try:
        config.SLIP_COST_TABLE_PATH = tbl_path
        T, N = 200, 1
        data = {"symbols": ["X"], "oos_i": 0,
                "mats": {"mid": np.full((T, N), 100.0, np.float32),
                         "bid1": np.full((T, N), 99.99, np.float32),
                         "ask1": np.full((T, N), 100.01, np.float32),
                         "spread_bps": np.full((T, N), 2.0, np.float32),
                         "bid1_usd": np.full((T, N), 400.0, np.float32),
                         "ask1_usd": np.full((T, N), 500.0, np.float32)}}
        discover.G.clear()
        discover.G.update({"Z": [np.full((T, N), 2.0, np.float32)], "feats": ["f"]})
        rule = {"feats": [("f", 1.0)], "thr": 1.0, "hold": 60, "tp": 1000.0, "sl": 1000.0,
                "cool": 0, "max_spread": 30.0}
        ex = discover.exact_validate(rule, data, start=0, end=10)
        row = {"bid1": 99.99, "ask1": 100.01, "bid1_usd": 400.0, "ask1_usd": 500.0}
        s_in = strategies.replay_fill_slip_bps(row, True, table_bps=9.0)
        s_out = strategies.replay_fill_slip_bps(row, False, table_bps=9.0)
        fixed = config.SLIP_BPS_FIXED
        entry = 100.01 * (1 + fixed / 1e4)
        gross = (99.99 / entry - 1) * 1e4
        want = gross - config.FEE_BPS_ROUND_TRIP - (s_in - fixed) - s_out
        old = gross - config.FEE_BPS_ROUND_TRIP - fixed
        print("  flat market: net %.3f bps (D9 per-fill: entry %.2f + exit %.2f bps slip); "
              "fixed-only model %.3f" % (ex["net_bps"], s_in, s_out, old))
        check(s_in > fixed and s_out > fixed, "fixture must exercise the table floor / impact")
        check(abs(ex["net_bps"] - want) < 0.05, "net %.3f != D9 expectation %.3f"
              % (ex["net_bps"], want))
        check(ex["net_bps"] < old - 1.0, "D9 must be costlier than the fixed-slip model")
        # replay seam: evolve hands the same table to simulate_series when it accepts it
        evolve._SIM_KW_CACHE.clear()
        kw = evolve.series_sim_kwargs()
        import inspect
        if "slip_table" in inspect.signature(strategies.simulate_series).parameters:
            check(kw.get("slip_table", {}).get("X") == 9.0 and kw.get("slip_table", {}).get("*") == 7.0,
                  "evolve replay must pass the arena cost table: %s" % kw)
        check("bid1_usd" in evolve.HIST_OPTIONAL_COLS and "ask1_usd" in evolve.HIST_OPTIONAL_COLS,
              "replay history must load top-of-book size for the impact term")
    finally:
        config.SLIP_COST_TABLE_PATH = old_path
        evolve._SIM_KW_CACHE.clear()
        evolve._SLIP_TABLE.update(mtime=None, tbl={})


# ------------------------------------------------------- review fixes (2026-11-22)
def _eb_like_main(rec):
    """Estimate K / prior from the pool exactly like main() does, then re-shrink."""
    evolve.CURRENT_SHRINK = {"k": 30.0, "prior": -11.0, "method": "legacy"}
    sh = evolve.estimate_shrinkage(list(rec.values()))
    evolve.CURRENT_SHRINK = {"k": sh["k"], "prior": sh["prior"], "method": sh["method"]}
    evolve.apply_shrinkage([rec])
    return sh


def _regime(rng, hours, rho, sd):
    mu = np.empty(hours)
    mu[0] = rng.normal(0, sd)
    for h in range(1, hours):
        mu[h] = rho * mu[h - 1] + np.sqrt(1 - rho ** 2) * rng.normal(0, sd)
    return mu


def _regime_strat(rng, mu, hours, rate=3.0, hold_h=0.5):
    counts = rng.poisson(rate * rng.gamma(0.7, 1 / 0.7, hours))
    n = int(counts.sum())
    if n == 0:
        return [], [], []
    o_h = np.repeat(np.arange(hours), counts) + rng.uniform(size=n)
    sign = 1.0 if rng.uniform() < 0.5 else -1.0
    idio = np.where(rng.uniform(size=n) < 0.5, 105.0, -105.0)
    nets = sign * mu[o_h.astype(int)] + idio
    return nets.tolist(), (T0 + (o_h + hold_h) * H_MS).tolist(), (T0 + o_h * H_MS).tolist()


def _regime_cycle(rng, n_cand, rho, sd, common, hours=72):
    mu = _regime(rng, hours, rho, sd)
    rec, ages = {}, {}
    for i in range(n_cand):
        if not common:
            mu = _regime(rng, hours, rho, sd)
        rec["s%03d" % i] = evolve.metrics(*_regime_strat(rng, mu, hours))
        ages["s%03d" % i] = 48.0
    _eb_like_main(rec)
    prom, _ = evolve.judge_promotions(sorted(rec), rec, ages)
    return prom


def test_regime_persistence_nulls():
    """Review M1: zero-mean edge that persists for hours (AR(1) hourly regime), shared
    by all strategies or independent per strategy.  P(any promotion per cycle) <= 5 %."""
    print("test_regime_persistence_nulls (review M1)")
    cycles = 150
    for label, rho, sd, common in (("shared rho0.8 sd20", 0.8, 20.0, True),
                                   ("shared rho0.95 sd10", 0.95, 10.0, True),
                                   ("independent rho0.8 sd20", 0.8, 20.0, False),
                                   ("independent rho0.95 sd10", 0.95, 10.0, False)):
        rng = np.random.default_rng(sum(ord(ch) * (i + 1) for i, ch in enumerate(label)))
        anyp = sum(1 for _ in range(cycles) if _regime_cycle(rng, 150, rho, sd, common))
        p = anyp / float(cycles)
        print("  %-26s %d cycles x 150: P(any promotion) %.3f" % (label, cycles, p))
        check(p <= 0.05, "%s: P(any promotion) %.3f > 0.05" % (label, p))
    # the growing promotion window: the same null over a 336 h record
    rng = np.random.default_rng(4242)
    c = 150
    anyp = sum(1 for _ in range(c) if _regime_cycle(rng, 80, 0.95, 10.0, True, hours=336))
    print("  %-26s %d cycles x 80: P(any promotion) %.3f" % ("shared rho0.95 336 h", c, anyp / c))
    check(anyp / float(c) <= 0.05, "336 h window null P(any promotion) %.3f" % (anyp / float(c)))
    evolve.CURRENT_SHRINK = {"k": 30.0, "prior": -11.0, "method": "legacy"}


def test_detection_eb_like_main():
    """Review M1/M2: power with K estimated from the pool the way main() does."""
    print("test_detection_eb_like_main (review M1/M2)")
    rng = np.random.default_rng(31)
    rates = {}
    for edge in (30.0, 60.0, 90.0):        # 144 h of record (growing window)
        hit = 0
        sims = 20
        for _ in range(sims):
            rec, ages = {}, {}
            for i in range(149):
                rec["n%03d" % i] = stats_for(*synth(rng, hours=144.0))
                ages["n%03d" % i] = 48.0
            rec["edge"] = stats_for(*synth(rng, mean=edge, hours=144.0))
            ages["edge"] = 48.0
            _eb_like_main(rec)
            prom, _ = evolve.judge_promotions(sorted(rec), rec, ages)
            hit += "edge" in prom
        rates[edge] = hit / float(sims)
    print("  detection (EB K like main, 4 h clusters + HAC): %s"
          % ", ".join("+%.0f bps %.2f" % kv for kv in sorted(rates.items())))
    check(rates[90.0] >= 0.9, "a +90 bps edge on a 144 h record must be promotable (%.2f)"
          % rates[90.0])
    check(rates[60.0] >= 0.5, "a +60 bps edge on a 144 h record must be detectable (%.2f)"
          % rates[60.0])
    evolve.CURRENT_SHRINK = {"k": 30.0, "prior": -11.0, "method": "legacy"}


def test_m2_strong_active_not_demoted():
    """Review M2: 216 trades, +62.9 bps, t_cl ~9 must not be demoted by any pool K."""
    print("test_m2_strong_active_not_demoted (review M2)")
    rng = np.random.default_rng(77)
    opens = np.sort(rng.uniform(0, 70.0, 216)) * H_MS + T0
    nets = 62.9 + np.where(rng.uniform(size=216) < 0.5, 75.0, -75.0)
    nets = nets - nets.mean() + 62.9
    m = evolve.metrics(nets.tolist(), (opens + 600e3).tolist(), opens.tolist())
    print("  fixture: %d trades, %.1f bps, t_cl %.1f" % (m["trades"], m["expectancy_bps"], m["t_cl"]))
    check(m["t_cl"] > 6, "fixture t_cl %.1f" % m["t_cl"])
    for k, prior in ((5000.0, -15.0), (1000.0, -15.0), (30.0, -11.0)):
        evolve.CURRENT_SHRINK = {"k": k, "prior": prior, "method": "eb"}
        evolve.apply_shrinkage([{"x": m}])
        streak = 0
        for _cycle in range(3):
            plan = evolve.plan_pool_ops([_row("x", "active")], {"x": m}, {"x": 99.0}, {}, 5,
                                        state={"x": {"neg_streak": streak}})
            streak = plan["state"]["x"]["neg_streak"]
            check(not plan["demoted"], "strong active demoted under K=%.0f (shrunk %.2f)"
                  % (k, m["shrunk_bps"]))
    evolve.CURRENT_SHRINK = {"k": 30.0, "prior": -11.0, "method": "legacy"}
    # K is capped at 1000 even for a pool with no between-strategy variance
    pool = []
    for i in range(60):
        o = np.sort(rng.uniform(0, 70.0, 200)) * H_MS + T0
        pool.append(evolve.metrics(rng.normal(-12.0, 110.0, 200).tolist(), (o + 6e5).tolist(),
                                   o.tolist()))
    sh = evolve.estimate_shrinkage(pool)
    check(sh["k"] <= 1000.0 + 1e-9, "K %.1f above the 1000 cap" % sh["k"])
    # clones collapse: 100 copies of one record do not change tau^2 / K
    sh2 = evolve.estimate_shrinkage(pool + [dict(pool[0]) for _ in range(100)])
    check(abs(sh2["k"] - sh["k"]) < 1e-6 and sh2["strategies"] == sh["strategies"],
          "clones must collapse in the EB estimate (%s vs %s)" % (sh2["k"], sh["k"]))


def test_m2_hysteresis():
    print("test_m2_hysteresis (review M2)")
    rng = np.random.default_rng(5)
    o = np.sort(rng.uniform(0, 70.0, 120)) * H_MS + T0
    # positive own t but own (legacy) shrunk < 0: -2 bps mean, many trades
    weak = evolve.metrics((rng.normal(0, 30.0, 120) - 2.0).tolist(), (o + 6e5).tolist(), o.tolist())
    keep, s1 = evolve.active_keeps_evidence({"trades": 0}, weak, 0)
    check(keep is not False and s1 == 1, "one negative cycle keeps the strategy (%s, %s)" % (keep, s1))
    keep, s2 = evolve.active_keeps_evidence({"trades": 0}, weak, s1)
    check(keep is False and s2 == 2, "two consecutive negative cycles demote (%s, %s)" % (keep, s2))
    bad_post = evolve.metrics((rng.normal(-40.0, 30.0, 40)).tolist(),
                              (o[:40] + 6e5).tolist(), o[:40].tolist())
    keep, _ = evolve.active_keeps_evidence(bad_post, weak, 0)
    check(keep is False, "negative post-promotion clustered t demotes at once")
    # state round trip: promotion time is recorded and used for post-promotion stats
    fresh_db("state")
    con = ledger.connect()
    _ins_strategy(con, "p1", "candidate")
    con.commit()
    con.close()
    evolve.commit_cycle([("p1", "active", "promoted")], [], 7,
                        state_updates={"p1": {"neg_streak": 0, "promoted_ts": "now"}})
    st = evolve.load_strategy_state()
    check(st.get("p1", {}).get("promoted_ts"), "promotion time stored: %s" % st)
    now = int(time.time() * 1000)
    con = ledger.connect()
    for k, (ts_o, net) in enumerate(((now - 3600e3, 50.0), (now + 1000, -20.0), (now + 2000, -30.0))):
        con.execute("INSERT INTO trades(ts_open,ts_close,strategy,symbol,side,net_bps,day,sim_ver)"
                    " VALUES(?,?,?,?,?,?,?,?)", (int(ts_o), int(ts_o) + 1000, "p1", "BTCUSDT", 1,
                                                 net, "d", 2))
    con.commit()
    con.close()
    post = evolve.post_promotion_stats(st, ["p1"])
    check(post.get("p1", {}).get("trades") == 2 and abs(post["p1"]["expectancy_bps"] + 25.0) < 1e-9,
          "post-promotion trades only: %s" % post.get("p1"))


def test_m3_admission_and_windows():
    print("test_m3_admission_and_windows (review M3)")
    check(evolve.child_min_trades({"hold": 300}, 4.0) == config.CHILD_MIN_TRADES,
          "scalp child keeps CHILD_MIN_TRADES")
    check(evolve.child_min_trades({"hold": 3 * 3600}, 9.0) == 6, "3 h hold, 9 h holdout -> 6")
    check(evolve.child_min_trades({"hold": 12 * 3600}, 9.0) == 3, "floor 3")
    end = T0 + 12 * H_MS
    s, info, _ = evolve.plan_holdout(end, 12, None, swing_hold_h=3.0)
    check(abs((end - s) / H_MS - 9.0) < 1e-6, "swing holdout = min(8 x 3 h, 0.75 x 12 h) = 9 h")
    s, info, _ = evolve.plan_holdout(end, 12, None, swing_hold_h=0.25)
    check(abs((end - s) / H_MS - 4.0) < 1e-6, "short holds keep the 4 h base holdout")
    # a 12 h-hold strategy cannot reach 8 clusters in 72 h; its longer record is judged
    rng = np.random.default_rng(8)
    o72 = np.sort(rng.uniform(0, 72.0, 12)) * H_MS + T0
    m72 = evolve.metrics(rng.normal(80, 60, 12).tolist(), (o72 + 12 * H_MS).tolist(), o72.tolist())
    olong = np.sort(rng.uniform(0, 336.0, 56)) * H_MS + T0
    mlong = evolve.metrics(rng.normal(80, 60, 56).tolist(), (olong + 12 * H_MS).tolist(),
                           olong.tolist())
    stats, win = evolve.promotion_window_stats({"L": m72}, {"L": 400.0}, long_stats={"L": mlong})
    check(stats["L"] is mlong and win["long_window"] == 1,
          "long-hold candidate judged on its longer record")
    check(mlong["clusters"] >= 8 and m72["clusters"] < 8,
          "fixture: 8-cluster requirement unchanged (%d vs %d)" % (mlong["clusters"], m72["clusters"]))
    stats, win = evolve.promotion_window_stats({"S": mlong}, {"S": 400.0}, long_stats={"S": m72})
    check(stats["S"] is mlong, "an eligible 72 h record is used as is (no second path)")


def test_m3_long_hold_null():
    """Review M3: long-hold noise judged on the long window stays <= 5 % per cycle."""
    print("test_m3_long_hold_null (review M3)")
    rng = np.random.default_rng(13)
    cycles, anyp = 120, 0
    for _ in range(cycles):
        hours = 336
        mu = _regime(rng, hours, 0.95, 10.0)
        rec, ages = {}, {}
        for i in range(100):
            nets, closes, opens = _regime_strat(rng, mu, hours, rate=0.15, hold_h=12.0)
            rec["L%03d" % i] = evolve.metrics(nets, closes, opens)
            ages["L%03d" % i] = 400.0
        _eb_like_main(rec)
        prom, _ = evolve.judge_promotions(sorted(rec), rec, ages)
        anyp += bool(prom)
    p = anyp / float(cycles)
    print("  %d cycles x 100 long-hold (12 h) noise strategies over 336 h: P(any promotion) %.3f"
          % (cycles, p))
    check(p <= 0.05, "long-hold null P(any promotion) %.3f > 0.05" % p)
    evolve.CURRENT_SHRINK = {"k": 30.0, "prior": -11.0, "method": "legacy"}


def test_fdr_min_tests_wired():
    """Review minor 7 (mutation m2): m >= PROMOTE_FDR_MIN_TESTS inside judge_promotions."""
    print("test_fdr_min_tests_wired (review minor 7)")
    m = {"trades": 100, "expectancy_bps": 20.0, "shrunk_bps": 5.0, "sd_bps": 50.0,
         "span_h": 60.0, "clusters": 15, "t_cl": 2.6, "t_hac": 2.6, "p_cl": 0.01, "p_hac": 0.01,
         "first_ts": 1, "last_ts": 2}
    prom, info = evolve.judge_promotions(["a"], {"a": m}, {"a": 48.0})
    check(prom == [] and info["m"] >= 20,
          "a single p=0.01 candidate must not pass BH with m >= 20 (%s, m=%s)" % (prom, info["m"]))
    m2 = dict(m, p_cl=1e-5, p_hac=1e-5, t_cl=5.0, t_hac=5.0)
    prom, _ = evolve.judge_promotions(["a"], {"a": m2}, {"a": 48.0})
    check(prom == ["a"], "p=1e-5 passes")
    m3 = dict(m2, p_hac=0.2, t_hac=0.9)
    prom, _ = evolve.judge_promotions(["a"], {"a": m3}, {"a": 48.0})
    check(prom == [], "HAC check is binding (review M1)")


def test_selection_tables_end_at_holdout():
    """Review minor 7 (mutation m7): parent records end at the holdout start."""
    print("test_selection_tables_end_at_holdout (review minor 7)")
    fresh_db("seltab")
    now = int(time.time() * 1000)
    hs = now - 4 * 3600 * 1000
    con = ledger.connect()
    _ins_strategy(con, "pre", "active")
    _ins_strategy(con, "post", "active")
    for k in range(25):
        for nm, o in (("pre", hs - (k + 2) * 600000), ("post", hs + (k + 1) * 60000)):
            con.execute("INSERT INTO trades(ts_open,ts_close,strategy,symbol,side,net_bps,day,sim_ver)"
                        " VALUES(?,?,?,?,?,?,?,?)", (o, o + 30000, nm, "BTCUSDT", 1, 50.0, "d", 2))
    con.commit()
    con.close()
    sel_stats, sel_all, sel_reg = evolve.selection_tables(hs)
    check("post" not in sel_stats and "post" not in sel_all and "post" not in sel_reg,
          "holdout-period trades leaked into parent selection")
    check(sel_stats.get("pre", {}).get("trades") == 25, "pre-holdout record kept")


def test_main_wiring():
    """In-process main(): parents from pre-op statuses, fallback below MIN_ACTIVE,
    selection ends at the holdout, side-door parents need evidence (review minors 1/2/7/8)."""
    print("test_main_wiring (review minors 1/2/7/8)")
    import sys as _sys
    fresh_db("main")
    now = int(time.time() * 1000)
    old = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() - 5 * 86400))
    con = ledger.connect()
    seeds = strategies.default_genomes()
    fams = {}
    for g in seeds:
        if g["family"] not in fams:
            fams[g["family"]] = g
    gs = list(fams.values())[:4]
    rng = np.random.default_rng(3)

    def add(nm, g, status):
        con.execute("INSERT INTO strategies(name,family,params,scope,generation,status,created_at)"
                    " VALUES(?,?,?,?,?,?,?)", (nm, g["family"], json.dumps(g["params"]),
                                             g.get("scope", "all"), 1, status, old))

    def trades(nm, n, mean, lo_h, hi_h):
        for k in range(n):
            o = now - int((hi_h - (hi_h - lo_h) * (k + 0.5) / n) * 3600 * 1000)
            con.execute("INSERT INTO trades(ts_open,ts_close,strategy,symbol,side,net_bps,day,sim_ver)"
                        " VALUES(?,?,?,?,?,?,?,?)", (o, o + 60000, nm, "BTCUSDT", 1,
                                                     mean + float(rng.choice([60.0, -60.0])), "d", 2))
    # A: a candidate promoted THIS cycle (its 72 h record includes the holdout) must NOT
    # be an active parent this cycle; B: a pre-cycle active with a pre-holdout record.
    add("cand_holdout_star", gs[0], "candidate")
    trades("cand_holdout_star", 240, 120.0, 0.1, 60.0)    # strong, also inside the holdout
    add("act_pre", gs[1], "active")
    trades("act_pre", 60, 10.0, 6.0, 70.0)
    # axis-family candidate with only 4 pre-holdout trades: no side-door parent
    axis = next((g for g in strategies.new_family_genomes()
                 if g["family"] in strategies.NEW_AXIS_FAMILIES and g["family"] != "pair_arb"), None)
    if axis:
        add("axis_thin", axis, "candidate")
        trades("axis_thin", 4, 5.0, 6.0, 30.0)
    con.commit()
    con.close()
    argv = _sys.argv
    setup = evolve.setup_logging

    def run(min_active):
        old_min = config.MIN_ACTIVE_STRATEGIES
        old_reg = config.REGIME_MIN_TRADES
        try:
            config.MIN_ACTIVE_STRATEGIES = min_active
            # regime-bucket side door off: it legitimately ranks candidates on their
            # pre-holdout record and would blur what this test checks
            config.REGIME_MIN_TRADES = 10 ** 9
            _sys.argv = ["evolve.py", "--hours", "12", "--children", "12", "--workers", "1"]
            evolve.setup_logging = lambda: None
            return evolve.main()
        finally:
            config.MIN_ACTIVE_STRATEGIES = old_min
            config.REGIME_MIN_TRADES = old_reg
            _sys.argv = argv
            evolve.setup_logging = setup
    # run 1: MIN_ACTIVE 1 -> no fallback, parents are pre-cycle actives only
    p = run(1)
    mut = p.get("mutation") or {}
    winners = mut.get("winners") or []
    print("  winners %s | parent_source %s | promoted %s | holdout start %s"
          % (winners[:6], p.get("parent_source"), [x["name"] for x in p.get("promoted") or []],
             (p.get("holdout") or {}).get("start_ms")))
    check("cand_holdout_star" in [x["name"] for x in p.get("promoted") or []],
          "fixture: the holdout star is promoted on its 72 h record")
    check("cand_holdout_star" not in winners,
          "a strategy promoted on holdout data must not be a parent this cycle")
    check("act_pre" in winners, "a pre-cycle active with a pre-holdout record is a parent")
    check("axis_thin" not in winners, "a 4-trade side-door parent must not breed")
    check(p.get("selection_end_ms") == (p.get("holdout") or {}).get("start_ms"),
          "parent selection must end at the holdout start (%s vs %s)"
          % (p.get("selection_end_ms"), (p.get("holdout") or {}).get("start_ms")))
    # run 2: default MIN_ACTIVE (40) with 2 actives -> fallback parents join
    p2 = run(40)
    print("  run 2 (MIN_ACTIVE 40): parent_source %s, winners %d"
          % (p2.get("parent_source"), len((p2.get("mutation") or {}).get("winners") or [])))
    check(p2.get("parent_source") in ("candidates", "reseed"),
          "actives < MIN_ACTIVE_STRATEGIES must trigger the fallback-parent path (%s)"
          % p2.get("parent_source"))


def test_discover_fill_delay_and_cluster_p():
    print("test_discover_fill_delay_and_cluster_p (review minor 5)")
    import discover
    T = 30
    bid = np.full(T, 100.0)
    ask = np.full(T, 100.0)
    epx = np.full(T, 100.0)
    epx[0], epx[1] = 90.0, 100.0            # a fill at the signal row would gain 1,100 bps
    out0 = discover.simulate_rule(np.array([0]), np.array([1]), epx, bid, ask, 500.0, 500.0, 5,
                                  np.ones(T), with_idx=True)
    out1 = discover.simulate_rule(np.array([0]), np.array([1]), epx, bid, ask, 500.0, 500.0, 5,
                                  np.ones(T), with_idx=True, fill_delay=1)
    check(out0[0][0] > 400 and abs(out1[0][0] + config.FEE_BPS_ROUND_TRIP) < 1e-6
          and out1[0][2] == 1, "fill delay: entry one row after the signal (%s / %s)" % (out0, out1))
    T, N = 400, 1
    data = {"symbols": ["X"], "oos_i": 0, "ts": (T0 + np.arange(T) * 2000.0),
            "mats": {"mid": np.full((T, N), 100.0, np.float32),
                     "bid1": np.full((T, N), 100.0, np.float32),
                     "ask1": np.full((T, N), 100.0, np.float32),
                     "spread_bps": np.full((T, N), 1.0, np.float32)}}
    discover.G.clear()
    discover.G.update({"Z": [np.full((T, N), 2.0, np.float32)], "feats": ["f"]})
    rule = {"feats": [("f", 1.0)], "thr": 1.0, "hold": 60, "tp": 1000.0, "sl": 1000.0,
            "cool": 0, "max_spread": 30.0}
    ex = discover.exact_validate(rule, data, start=0, end=300)
    check(ex and "p_prom" in ex and "t_cl" in ex, "exact replay reports clustered p: %s" % ex)
    fins = [{"test": {"trades": 200, "tstat": 6.0, "p_prom": 0.3}, "passed_test": True}]
    discover.test_fdr_gate(fins)
    check(not fins[0]["passed_test"], "test-slice BH must use the clustered p, not the iid t")


def test_discover_typed_null_columns():
    """Arena review M3: history files with fv int16 in some and missing in others."""
    print("test_discover_typed_null_columns (arena review M3)")
    import pyarrow as pa
    import pyarrow.parquet as pq
    import discover
    d = tempfile.mkdtemp(prefix="upgc_typed_")
    old = config.TICKS
    try:
        config.TICKS = d
        day = os.path.join(d, "2026-11-22")
        os.makedirs(day)
        now = int(time.time() * 1000)
        n = 30
        base = {"symbol": pa.array(["BTCUSDT"] * n), "ts": pa.array([now - 3600000 + i * 2000 for i in range(n)], pa.int64()),
                "mid": pa.array([100.0] * n), "bid1": pa.array([99.99] * n), "ask1": pa.array([100.01] * n),
                "spread_bps": pa.array([2.0] * n)}
        t1 = pa.table(dict(base, fv=pa.array([2] * n, pa.int16()), imb_l5=pa.array([1] * n, pa.int32())))
        t2 = pa.table(dict(base, ts=pa.array([now - 1800000 + i * 2000 for i in range(n)], pa.int64())))
        pq.write_table(t1, os.path.join(day, "a.parquet"))
        pq.write_table(t2, os.path.join(day, "b.parquet"))
        data = discover.load_ticks(2.0)
        check(data is not None and data["mats"]["mid"].shape[0] == 2 * n,
              "mixed-type files must load (%s)" % str(None if data is None else data["mats"]["mid"].shape))
    except Exception as exc:                           # noqa: BLE001
        check(False, "load_ticks crashed on mixed files: %r" % exc)
    finally:
        config.TICKS = old


def test_meta_legacy_liq_and_exittune_purge():
    print("test_meta_legacy_liq_and_exittune_purge (review minors 4/6)")
    rows = [{"features": json.dumps({"liq_long_60s": 1.0, "liq_short_60s": 5.0, "x": 1.0}),
             "ts_open": 1, "ts_close": 2, "net_bps": 1.0, "symbol": "A", "side": 1, "strategy": "s"},
            {"features": json.dumps({"liq_long_60s": 1.0, "liq_short_60s": 5.0, "x": 1.0, "fv": 2}),
             "ts_open": 3, "ts_close": 4, "net_bps": 1.0, "symbol": "A", "side": 1, "strategy": "s"}]
    data, _ = evolve._meta_rows(rows, {"s": ("swing_mtf", {})}, {"swing_mtf": 0})
    check(data[0][2]["liq_long_60s"] == 5.0 and data[1][2]["liq_long_60s"] == 1.0,
          "legacy meta rows must be swapped back, fv2 rows kept")
    check("fv" not in data[1][2], "fv is not a meta feature")
    import exittune
    orig = strategies.simulate_series
    split = T0 + 5 * H_MS

    def fake(rows, family, params, symbol, generation=0, slip_bps=None, mark_open=False,
             fill_delay_rows=None, slip_table=None):
        return [{"ts_open": split - 60e3, "ts_close": split + 600e3, "net_bps": 500.0,
                 "exit_reason": "tp"},
                {"ts_open": split - 7200e3, "ts_close": split - 3600e3, "net_bps": -5.0,
                 "exit_reason": "time"}]
    try:
        strategies.simulate_series = fake
        evolve._SIM_KW_CACHE.clear()
        m = exittune.score_config({"BTCUSDT": [{}]}, "swing_mtf", {"scope": "all"},
                                  t_to=split, close_before=split)
        check(m and m["trades"] == 1 and m["net_bps"] == -5.0,
              "a train trade exiting after the split must be purged: %s" % m)
    finally:
        strategies.simulate_series = orig
        evolve._SIM_KW_CACHE.clear()


def main():
    tests = [test_t_sf, test_bh_select, test_cluster_t_size, test_noise_not_promoted,
             test_noise_rolling_looks, test_planted_edge_promotable, test_eb_shrinkage,
             test_span_not_calendar_days, test_protection_applies_to_promotion,
             test_retire_cap_does_not_starve_promotion, test_demotion_symmetric,
             test_clones_one_hypothesis, test_live_caps,
             test_backtest_child_holdout_and_mark_open, test_plan_holdout,
             test_dedup_children, test_name_collision_never_revives, test_commit_is_atomic,
             test_fallback_parents, test_meta_filter, test_liq_fix, test_sim_version_split, test_feed_vt_mix,
             test_exittune_time_split,
             test_discover_ranks_on_train, test_discover_rule_markers, test_discover_exact_range,
             test_book_v2_loader, test_meta_book_definition, test_discover_book_v2,
             test_discover_exit_slip, test_ledger_columns_written, test_discover_d9_slip,
             test_regime_persistence_nulls, test_detection_eb_like_main,
             test_m2_strong_active_not_demoted, test_m2_hysteresis, test_m3_admission_and_windows,
             test_m3_long_hold_null, test_fdr_min_tests_wired, test_selection_tables_end_at_holdout,
             test_main_wiring, test_discover_fill_delay_and_cluster_p,
             test_discover_typed_null_columns, test_meta_legacy_liq_and_exittune_purge]
    t0 = time.time()
    for t in tests:
        try:
            t()
        except Exception as exc:                       # noqa: BLE001
            import traceback
            traceback.print_exc()
            FAILS.append("%s raised %r" % (t.__name__, exc))
    print("test_upg_c: %d tests, %d failure(s), %.0f s" % (len(tests), len(FAILS), time.time() - t0))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
