"""Tests for the mid-horizon lane (synthetic data, no network).

  cd /opt/v133_evo/src && /opt/v133_evo/venv/bin/python -m pytest -q mh/test_mh.py
  (or: python mh/test_mh.py)
"""
import copy
import json
import os
import random
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP = tempfile.mkdtemp(prefix="mh_test_")
os.environ["MH_DB"] = os.path.join(TMP, "mh.sqlite")
os.environ["MH_PANEL"] = os.path.join(TMP, "panel.npz")
# keep the smoke cycle from overwriting the live state/mh_status.json
os.environ["MH_STATE_DIR"] = os.path.join(TMP, "state")
os.makedirs(os.environ["MH_STATE_DIR"], exist_ok=True)

from mh import backtest as B  # noqa: E402
from mh import genome as G  # noqa: E402
from mh import mhconfig as C  # noqa: E402
from mh import panel as PN  # noqa: E402
from mh import validate as V  # noqa: E402

BAR = C.BAR_HOURS * 3_600_000


def synth(T=3600, N=40, edge=0.0, seed=1, spot=True):
    """Random-walk panel; with edge>0 next-bar returns load on 42-bar momentum.

    ``spot``: True = every name has a long-standing Bybit spot pair, None = no spot
    metadata at all (carry must then stay flat), or an int64 array of ``spot_first_ms``.
    """
    rng = np.random.default_rng(seed)
    mkt = rng.normal(0, 0.01, T)
    r = 0.6 * mkt[:, None] + rng.normal(0, 0.015, (T, N))
    lp = np.zeros((T, N))
    lp[0] = rng.normal(0, 1, N)
    for t in range(1, T):
        if edge and t > 43:
            mom = lp[t - 1] - lp[t - 43]
            mom = (mom - mom.mean()) / (mom.std() + 1e-9)
            r[t] += edge * mom
        lp[t] = lp[t - 1] + r[t]
    close = np.exp(lp).astype(np.float32)
    xret = np.full((T, N), np.nan, np.float32)
    xret[1:] = close[1:] / close[:-1] - 1
    a = {"close": close, "high": close * 1.01, "low": close * 0.99,
         "turnover": np.full((T, N), 1e7, np.float32), "rv": np.full((T, N), 1e-4, np.float32),
         "xpx": close, "xret": xret, "fund": np.zeros((T, N), np.float32),
         "fund_last": np.full((T, N), 1e-4, np.float32), "oi": np.full((T, N), 1e6, np.float32),
         "prem": np.zeros((T, N), np.float32)}
    ts = (np.arange(T, dtype=np.int64) + 1) * BAR + 1_600_000_000_000 // BAR * BAR
    rank = np.tile(np.arange(N, dtype=np.int32), (T, 1))
    age = np.tile(np.arange(T, dtype=np.int32)[:, None] + 1000, (1, N))
    syms = ["BTCUSDT"] + [f"S{i}USDT" for i in range(1, N)]
    if spot is True:
        sf = np.full(N, int(ts[0]) - 30 * 86_400_000, np.int64)
    elif spot is None:
        sf = np.zeros(N, np.int64)
    else:
        sf = np.asarray(spot, np.int64)
    return PN.Panel(ts, syms, a, rank, age, spot_first_ms=sf)


def mom_genome(sign=1, rebal=6):
    e = ["f", "ret_42"] if sign > 0 else ["neg", ["f", "ret_42"]]
    return {"kind": "gp", "expr": e, "book": {"rebal": rebal, "q": 0.3, "wmode": "rank", "neutral": "dollar",
                                            "invvol": False, "smooth": 0.0, "univ": 150, "vt": False,
                                            "gate": None, "gate_q": 0.75, "phase": 0}}


def test_planted_edge_found_and_inverse_loses():
    p = synth(edge=0.004)
    r, *_ = V.evaluate(mom_genome(+1), p)
    p2 = synth(edge=0.004)
    rn, *_ = V.evaluate(mom_genome(-1), p2)
    assert r["sr"] > 1.0 and r["pos_folds"] >= 5, r
    assert rn["sr"] < 0, rn


def test_no_edge_no_sharpe():
    p = synth(edge=0.0, seed=3)
    r, *_ = V.evaluate(mom_genome(+1), p)
    assert abs(r["sr"]) < 1.0, r


def test_no_lookahead_weights():
    """Changing data after bar k must not change any weight decided at <= k."""
    p = synth(seed=5)
    g = mom_genome(+1, rebal=1)
    g["book"]["invvol"] = True
    g["book"]["neutral"] = "beta"
    _, w = B.run(g, p)
    q = synth(seed=5)
    k = 2500
    for name in ("close", "high", "low", "xpx", "turnover", "rv", "oi"):
        q.a[name][k + 1:] *= 1.37
    _, w2 = B.run(g, q)
    assert np.allclose(w[:k + 1], w2[:k + 1], atol=1e-6)


def test_pnl_attribution_funding_and_cost():
    p = synth(T=50, N=12, seed=2)
    w = np.zeros((50, 12), np.float32)
    w[10:, 1] = 0.5
    w[10:, 2] = -0.5
    p.a["fund"][:] = 0.0
    p.a["fund"][20, 1] = 0.001        # long pays positive funding
    p.a["fund"][20, 2] = 0.001        # short receives it
    s = B.pnl(w, p)
    assert abs(s["fund"][20]) < 1e-12                       # +/- cancel
    p.a["fund"][20, 2] = 0.0
    p._cache.clear()                  # cleaned-array cache is keyed per panel
    s = B.pnl(w, p)
    assert np.isclose(s["fund"][20], -0.0005)
    assert np.isclose(s["cost"][11], -B.PERP * 1.0)         # entering 0.5 + 0.5 at bar 10
    # 2026-11-21 audit F5: holding constant weights is a rebalance back to target; the
    # restoring trade |w (r - R)| / (1 + R) is costed (it used to be free: cost[12] == 0)
    R11 = 0.5 * p.xret[11, 1] - 0.5 * p.xret[11, 2]
    drift11 = (abs(0.5 * (p.xret[11, 1] - R11)) + abs(-0.5 * (p.xret[11, 2] - R11))) / (1 + R11)
    assert np.isclose(s["cost"][12], -B.PERP * drift11, rtol=1e-4, atol=1e-12), (s["cost"][12], drift11)
    assert s["cost"][12] < 0
    assert np.isclose(s["gross"][11], 0.5 * p.xret[11, 1] - 0.5 * p.xret[11, 2], atol=1e-7)
    assert B.PERP >= 6.5e-4


def test_dsr_noise_vs_edge():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, 4000)
    assert V.dsr(noise, 5000, 0.02 ** 2) < 0.5
    edge = rng.normal(0.003, 0.01, 4000)
    assert V.dsr(edge, 5000, 0.02 ** 2) > 0.95


def test_shift_null():
    p = synth(edge=0.004, seed=8)
    g = mom_genome(+1)
    r, s, w, (lo, hi) = V.evaluate(g, p)
    assert V.shift_null_p(w, p, lo, hi, r["sr_bar"], n=60) <= 0.05
    p0 = synth(edge=0.0, seed=9)
    r0, s0, w0, (lo, hi) = V.evaluate(g, p0)
    assert V.shift_null_p(w0, p0, lo, hi, r0["sr_bar"], n=60) > 0.05


def test_genome_ops_valid():
    rng = random.Random(1)
    p = synth(T=900, N=20)
    pool = [G.rand_genome(rng, isl) for isl in C.ISLANDS for _ in range(10)]
    pool = [g for g in pool if g["kind"] != "ml"]
    for i in range(120):
        a, b = rng.sample(pool, 2)
        isl = rng.choice(C.ISLANDS)
        c = G.crossover(a, b, rng, isl) if i % 2 else G.mutate(a, rng, isl)
        c.pop("op", None)
        if c["kind"] == "gp":
            assert G.nodes(c["expr"]) <= C.MAX_NODES and G.depth(c["expr"]) <= C.MAX_DEPTH + 1
            sig = G.evaluate(c["expr"], p)
            assert sig.shape == (p.T, p.N)
        B.run(c, p)
        json.dumps(c)
        assert len(G.surrogate_vector(c)) == len(G.surrogate_vector(pool[0]))
        pool.append(c)


def test_canonical_key_commutative():
    a = {"kind": "gp", "expr": ["add", ["f", "ret_6"], ["f", "vol_42"]], "book": mom_genome()["book"]}
    b = copy.deepcopy(a)
    b["expr"] = ["add", ["f", "vol_42"], ["f", "ret_6"]]
    assert G.key(a) == G.key(b)
    c = copy.deepcopy(a)
    c["expr"] = ["sub", ["f", "vol_42"], ["f", "ret_6"]]
    assert G.key(a) != G.key(c)


def test_carry_and_ml_run():
    p = synth(T=2400, N=20, seed=4)
    p.a["fund"][:] = 2e-4
    p.a["fund"][:, :5] = 6e-4
    p.a["fund_last"][:] = p.a["fund"]
    for _, g in G.seeds():
        if g["kind"] == "carry":
            s, w = B.run(g, p)
            assert s["fund"][-500:].sum() > 0       # holds the high-funding names, collects funding
            assert (w >= 0).all()
        if g["kind"] == "ml":
            g = copy.deepcopy(g)
            g["ml"]["train"] = 1080
            g["ml"]["trees"] = 30
            s, w = B.run(g, p)
            assert np.isfinite(s["net"]).all()


def test_novelty_overlap_corr():
    """Defect 1 helpers: compare on the common absolute-bar window, not on equal length."""
    from mh import evolve as E
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, 4000).astype(np.float32)
    y = rng.normal(0, 0.01, 4000).astype(np.float32)
    assert abs(E._overlap_corr(0, x, 10, x[10:], 1000) - 1.0) < 1e-6   # same stream, shifted lo
    assert E._overlap_corr(0, x, 0, y, 1000) < 0.2                     # unrelated streams
    assert E._overlap_corr(0, x[:500], 0, x[:500], 1000) is None       # overlap < 1000 bars


def test_novelty_rejects_length_mismatch_duplicate():
    """Stored 9,823 bars vs a new 9,825-bar run of the same stream must be caught as a duplicate."""
    from mh import evolve as E
    rng = np.random.default_rng(1)
    n_st, n_new, lo = 9823, 9825, 2322
    base = rng.normal(0, 0.01, n_new).astype(np.float32)
    stored = base[:n_st].copy()
    series = {"old": (lo, lo + n_st, stored)}
    rows = [{"key": "old", "status": "promoted", "fitness": 0.5},
            {"key": "new", "status": "evaluated", "fitness": 0.9}]
    res2 = {"old": ({"fitness": 0.5}, series["old"]),
            "new": ({"fitness": 0.9}, (lo, lo + n_new, base.copy()))}
    ck, st = E._novel_select(rows, res2, series)
    assert ck == {"old"} and st["skip"] == 0, (ck, st)                  # near-duplicate rejected
    other = rng.normal(0, 0.01, n_new).astype(np.float32)
    res2["new"] = ({"fitness": 0.9}, (lo, lo + n_new, other))
    ck, st = E._novel_select(rows, res2, series)
    assert ck == {"old", "new"} and st["skip"] == 0, (ck, st)          # distinct stream kept


def test_novelty_promoted_kept_first():
    """A promoted elite must win its slot over a better-scoring but duplicate new candidate."""
    from mh import evolve as E
    rng = np.random.default_rng(2)
    lo, n = 2322, 3000
    a = rng.normal(0, 0.01, n).astype(np.float32)
    rows = [{"key": "P", "status": "promoted", "fitness": 0.5},   # caller orders promoted first
            {"key": "B", "status": "evaluated", "fitness": 0.9},
            {"key": "C", "status": "evaluated", "fitness": 0.4}]
    res2 = {"P": ({"fitness": 0.5}, (lo, lo + n, a)),
            "B": ({"fitness": 0.9}, (lo, lo + n, a.copy())),
            "C": ({"fitness": 0.4}, (lo, lo + n, rng.normal(0, 0.01, n).astype(np.float32)))}
    ck, st = E._novel_select(rows, res2, {})
    assert "P" in ck and "B" not in ck and "C" in ck, (ck, st)


def test_spot_mask_is_point_in_time():
    """has_spot must switch on only after the spot pair existed for SPOT_HEDGE_LAG_DAYS."""
    T, N = 200, 5
    ts = (np.arange(T, dtype=np.int64) + 1) * BAR + 1_600_000_000_000 // BAR * BAR
    lag = C.SPOT_HEDGE_LAG_DAYS * 86_400_000
    sf = np.zeros(N, np.int64)
    sf[0] = ts[0] - 30 * 86_400_000          # long listed
    sf[1] = ts[60] - lag                     # hedgeable from bar 60 exactly
    p = PN.Panel(ts, ["BTCUSDT"] + [f"S{i}USDT" for i in range(1, N)],
                 {"close": np.ones((T, N), np.float32)}, np.zeros((T, N), np.int32),
                 np.zeros((T, N), np.int32), spot_first_ms=sf)
    assert p.has_spot.shape == (T, N)
    assert p.has_spot[:, 0].all() and not p.has_spot[0, 1] and p.has_spot[60, 1] and not p.has_spot[59, 1]
    assert not p.has_spot[:, 2:].any()       # no spot metadata -> never hedgeable
    q = p.slice(50, 100)
    assert np.array_equal(q.has_spot, p.has_spot[50:100]) and np.array_equal(q.spot_first_ms, sf)


def test_panel_cache_without_spot_is_stale():
    """A pre-spot npz must not be reused as "no name has spot"."""
    p = synth(T=300, N=6)
    path = os.path.join(TMP, "old_panel.npz")
    np.savez(path, ts=p.ts, symbols=np.array(p.symbols), liq_rank=p.liq_rank, age_bars=p.age_bars,
             **{f"a_{k}": v for k, v in p.a.items() if k != "has_spot"})
    assert PN.load(path) is None
    PN.save(p, path)
    q = PN.load(path)
    assert q is not None and np.array_equal(q.has_spot, p.has_spot)
    assert np.array_equal(q.spot_first_ms, p.spot_first_ms)


def test_carry_skips_names_without_spot():
    """Funding on a perp with no spot market must not be collectable any more."""
    N = 20
    sf = np.zeros(N, np.int64)
    p0 = synth(T=600, N=N, seed=4)
    for i in range(N):
        sf[i] = int(p0.ts[0]) - 30 * 86_400_000
    sf[1:6] = 0                               # the highest-funding names have no spot pair
    p = synth(T=600, N=N, seed=4, spot=sf)
    p.a["fund"][:] = 2e-4
    p.a["fund"][:, 1:6] = 6e-4
    p.a["fund_last"][:] = p.a["fund"]
    g = {"kind": "carry", "expr": ["f", "fund_42"],
         "carry": {"k": 5, "min_apr": 0.05, "hold": 18, "univ": 150, "rebal": 6, "phase": 0}}
    _s, w = B.run(g, p)
    assert not w[:, 1:6].any(), "held a name with no spot hedge leg"
    assert w[:, 6:].any()                     # still trades hedgeable names
    # with the old accounting (no mask) the book would have been all over 1..5
    q = synth(T=600, N=N, seed=4)
    q.a["fund"][:] = 2e-4
    q.a["fund"][:, 1:6] = 6e-4
    q.a["fund_last"][:] = q.a["fund"]
    _s2, w2 = B.run(g, q)
    assert w2[:, 1:6].any()


def test_spot_share_invariant():
    """The gate invariant must be 0 when any weight sits on a name without a spot pair."""
    sf = np.zeros(6, np.int64)
    sf[0] = 1_600_000_000_000 // BAR * BAR + BAR - 40 * 86_400_000
    p = synth(T=100, N=6, spot=sf)
    w = np.zeros((100, 6))
    w[:, 0] = 1.0
    assert V.spot_share(w, p, 0, 100) == 1.0
    w[:, 2] = 0.5
    assert V.spot_share(w, p, 0, 100) < 0.999


def test_carry_gate_uses_placebo_and_hedge_invariant():
    """Carry promotion needs the spot invariant AND a random-membership placebo p-value."""
    p = synth(T=2400, N=30, seed=17)
    p.a["fund"][:] = 4e-4
    p.a["fund_last"][:] = p.a["fund"]
    g = {"kind": "carry", "expr": ["f", "fund_last"],
         "carry": {"k": 5, "min_apr": 0.0, "hold": 18, "univ": 150, "rebal": 6, "phase": 0}}
    r = V.gate(g, p, n_trials=500, var_sr=0.002 ** 2)
    assert r["hedge_ok"] is True and r["spot_share"] > 0.999
    assert r["rule"] == "carry_spot_hedgeable_v1"
    assert r["null_p"] is not None and 0.0 < r["null_p"] <= 1.0
    # no spot metadata at all -> the book is locked flat, never a fake hedge
    p2 = synth(T=600, N=12, seed=17, spot=None)
    p2.a["fund"][:] = 4e-4
    _s, w = B.run({"kind": "carry", "expr": ["f", "fund_last"],
                   "carry": {"k": 5, "min_apr": 0.0, "hold": 18, "univ": 150, "rebal": 6, "phase": 0}}, p2)
    assert not w.any()


def test_placebo_replays_real_book_at_r1():
    """R=1 with the real signal must reproduce carry_pnl's net series (timing check)."""
    p = synth(T=900, N=20, seed=21)
    rng = np.random.default_rng(5)
    p.a["fund"][:] = np.abs(rng.normal(3e-4, 2e-4, (p.T, p.N))).astype(np.float32)
    p.a["fund"][:, :5] = np.abs(rng.normal(9e-4, 3e-4, (p.T, 5))).astype(np.float32)
    p.a["fund_last"][:] = p.a["fund"]
    g = {"kind": "carry", "expr": ["f", "fund_42"],
         "carry": {"k": 4, "min_apr": 0.0, "hold": 6, "univ": 150, "rebal": 6, "phase": 0}}
    s, _w = B.run(g, p)
    sig = G.evaluate(g["expr"], p)
    pl = B.carry_placebo_srbar(g, p, 100, 800, R=1, sig_override=sig)
    x = s["net"][100:800]
    assert np.isclose(pl[0], x.mean() / x.std(ddof=1), atol=1e-6), (pl[0], x.mean() / x.std(ddof=1))


def test_carry_raises_when_panel_has_no_spot_mask():
    p = synth(T=300, N=10)
    del p.a["has_spot"]
    g = {"kind": "carry", "expr": ["f", "fund_last"],
         "carry": {"k": 3, "min_apr": 0.0, "hold": 6, "univ": 150, "rebal": 6, "phase": 0}}
    try:
        B.run(g, p)
    except RuntimeError:
        return
    raise AssertionError("carry ran on a panel without has_spot")


def test_gate_holdout_excludes_sealed_h2():
    p = synth(T=2400, N=30, seed=23)
    p.a["fund"][:] = 4e-4
    p.a["fund_last"][:] = p.a["fund"]
    old = C.H2_START_MS
    try:
        C.H2_START_MS = int(p.ts[-100])
        g = {"kind": "gp", "expr": ["f", "fund_last"], "book": mom_genome()["book"]}
        r = V.gate(g, p, n_trials=100, var_sr=0.002 ** 2)
        assert r["h2_bars"] == 100, r["h2_bars"]
        C.H2_START_MS = 0
        r0 = V.gate(g, p, n_trials=100, var_sr=0.002 ** 2)
        assert r0["h2_bars"] == 0
    finally:
        C.H2_START_MS = old


def test_evolution_cycle_smoke():
    from mh import db as D
    from mh import evolve as E
    p = synth(T=4200, N=40, edge=0.003, seed=11)
    PN.save(p, os.environ["MH_PANEL"])
    st = E.run_cycle(budget=40, time_budget=240, workers=2, seed=1)
    assert st["eval1"] > 10 and st["eval2"] > 5
    assert st["novelty"]["cmp"] > 0 and st["novelty"]["skip"] == 0
    assert st["novelty"]["frozen"] is False
    st2 = E.run_cycle(budget=40, time_budget=240, workers=2, seed=2)
    assert st2["gen"] == st["gen"] + 1
    assert st2["novelty"]["skip"] == 0
    con = D.connect()
    n_el = con.execute("SELECT COUNT(*) FROM genomes WHERE status IN ('elite','promoted')").fetchone()[0]
    assert n_el > 0
    from mh import report
    md = report.write.__module__  # module import ok
    assert md


def test_real_rows_rejects_ffill_duplicates():
    """real_rows(저장 배열 근사): 원천 봉 없음(turnover 0) · 체결가 복제(xret 전부 0)는 실봉이 아니다.

    2026-11-18 감시 결함의 회귀.  옛 trim 센티널은 BTC ``xpx`` 유한값만 보아 ffill 이 만든 말단
    행을 통과시켰다.
    """
    T, N = 4, 3
    turn = np.full((T, N), 1e7, np.float64)
    xr = np.full((T, N), 0.001, np.float64)
    xr[0] = np.nan                                   # 첫 행은 xret 정의상 NaN
    assert not PN.real_rows(turn, xr)[0]
    assert PN.real_rows(turn, xr)[1:].all()
    t2 = turn.copy()
    t2[-1] = 0.0                                     # ① 원천 봉이 하나도 없다
    assert not PN.real_rows(t2, xr)[-1]
    x2 = xr.copy()
    x2[-1] = 0.0                                     # ② 체결가 복제 → 전 종목 정확히 0
    assert not PN.real_rows(turn, x2)[-1]
    x3 = xr.copy()
    x3[-1, 0] = 0.0                                  # 일부만 0 이면 실제 봉이다
    assert PN.real_rows(turn, x3)[-1]
    assert PN.real_rows(np.zeros((0, N)), np.zeros((0, N))).shape == (0,)


def test_trim_last_falls_back_to_xpx_sentinel():
    """실봉 판정이 전부 실패하면 종전 센티널로 폴백한다(아무것도 안 자르는 퇴행 금지)."""
    T, N = 6, 2
    xpx = np.full((T, N), 10.0, np.float64)
    xpx[-1, 0] = np.nan                              # BTC 체결가 미공개
    turn = np.zeros((T, N), np.float64)              # 전 행 turnover 0 → 실봉 판정 전부 실패
    arrays = {"xpx": xpx, "turnover": turn}
    last, fb = PN.trim_last(arrays, None, 0)
    assert fb and last == T - 1, (last, fb)          # 종전처럼 BTC xpx 기준으로 절단
    # 정상 행이 하나라도 있으면 실봉 판정을 쓴다(폴백 아님)
    turn2 = turn.copy()
    turn2[:-1] = 1e6
    last2, fb2 = PN.trim_last({"xpx": xpx, "turnover": turn2}, None, 0)
    assert not fb2 and last2 == T - 1
    # exec_src 가 False 인 꼬리 행은 잘린다 (0 조건: 본체 봉은 있다)
    exec_ok = np.ones(T, bool)
    exec_ok[-1] = False
    last3, fb3 = PN.trim_last({"xpx": xpx, "turnover": turn2}, exec_ok, 0)
    assert not fb3 and last3 == T - 1
    exec_ok[-2:] = False
    last4, _ = PN.trim_last({"xpx": xpx, "turnover": turn2}, exec_ok, 0)
    assert last4 == T - 2, last4


def test_panel_trim_drops_ffilled_exec_price():
    """원천 체결 봉이 없는 꼬리 행은 실제로 절단된다 — turnover>0 만으로는 못 잡는 형태(4h·1d)."""
    import pandas as pd
    hour = 3_600_000
    K = 396                                            # 원천 1h 봉 개수(마지막 4시간은 결측)
    start = 1_600_000_000_000 // hour * hour
    rows_ts = start + np.arange(K, dtype=np.int64) * hour
    rng = np.random.default_rng(11)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 3e-3, K)))
    d = tempfile.mkdtemp(prefix="hist_synth_")
    os.makedirs(os.path.join(d, "kline_60"))
    pd.DataFrame({"ts": rows_ts, "open": close, "high": close * 1.001, "low": close * 0.999,
                  "close": close, "turnover": np.full(K, 1e6)}).to_parquet(
        os.path.join(d, "kline_60", "BTCUSDT.parquet"), index=False)
    pd.DataFrame({"symbol": ["BTCUSDT"], "launch_ms": [int(start) - 400 * 86_400_000],
                  "symbol_type": [""]}).to_parquet(os.path.join(d, "instruments.parquet"), index=False)
    end_ms = start + 403 * hour                        # 벽시계 격자는 원천보다 4~7행 더 간다
    # 주의: SPOT_META 는 import 시점에 경로가 정해지므로 이 테스트에서는 실데이터를 읽는다
    # (has_spot 마스크에만 쓰이고 절단 판정에는 영향이 없다).
    old = C.HIST_DIR
    C.HIST_DIR = d
    try:
        p = PN.build(start_ms=start, end_ms=end_ms, symbols=["BTCUSDT"], min_bars=2, univ=None)
    finally:
        C.HIST_DIR = old
    untrimmed = start + ((end_ms - hour - start) // C.BAR_MS) * C.BAR_MS
    assert int(p.ts[-1]) < untrimmed, (int(p.ts[-1]), untrimmed)   # 옛 동작이면 untrimmed 까지 남았다
    assert int(p.ts[-1]) <= int(rows_ts[-1]), (int(p.ts[-1]), int(rows_ts[-1]))
    assert float(np.nansum(np.abs(p.a["turnover"][-1]))) > 0       # 본체 봉은 있었다


def test_panel_build_trims_fake_tail_on_real_data():
    """실데이터 build() 불변식: 마지막 행은 반드시 실봉이다(가짜 꼬리 절단)."""
    if not os.path.exists(os.path.join(C.HIST_DIR, "kline_60", "BTCUSDT.parquet")):
        return                                          # 데이터가 없는 환경에서는 건너뛴다
    p = PN.build(symbols=["BTCUSDT"], min_bars=60, univ=None)
    assert p.T > 0
    assert PN.real_rows(p.a["turnover"], p.a["xret"])[-1], "가짜 말단 봉이 남았다"


def test_paper_skips_fake_tail_bar():
    """가짜 말단 봉은 원장에 쓰지 않고 보류하며, paper_pos 도 덮지 않는다(이중 가드)."""
    from mh import db as D
    from mh import paper as PP
    p = synth(T=400, N=8, edge=0.003, seed=31)
    p.a["turnover"][-1] = 0.0                       # 꼬리 행을 ffill 복제(가짜)로 만든다
    p.a["xret"][-1] = 0.0
    p.a["turnover"][-12] = 0.0                      # 중간 행도 가짜(이건 기록되어야 한다)
    p.a["xret"][-12] = 0.0
    con = D.connect()
    g = mom_genome(+1)
    D.insert(con, {"key": "paperfake01", "island": "free", "kind": g["kind"], "gen": 1,
                   "created_ts": D.now(), "fidelity": 2, "fitness": 0.1, "sr_bar": 0.01,
                   "status": "evaluated", "lane": C.LANE, "genome": json.dumps(g),
                   "paper": 1, "paper_since": int(p.ts[-20])})
    con.execute("INSERT OR REPLACE INTO paper_pos VALUES (?,?,?)",
                ("paperfake01", int(p.ts[-30]), json.dumps({"BTCUSDT": 0.5})))
    con.commit()
    old = PN.build
    try:
        PN.build = lambda **kw: p
        st = PP.run(skip_refresh=True)
        ts = [int(r[0]) for r in con.execute(
            "SELECT ts FROM paper WHERE key='paperfake01' ORDER BY ts")]
        assert ts, "가짜 봉 앞의 실제 봉은 기록되어야 한다"
        assert max(ts) < int(p.ts[-1]), (ts[-3:], p.ts[-1])
        assert int(p.ts[-12]) in ts, "중간 행(가드 창 밖)은 기록되어야 한다"
        assert st["fake_skipped"] >= 1 and st["fake_tail_bars"] >= 1, st
        pos = con.execute("SELECT ts FROM paper_pos WHERE key='paperfake01'").fetchone()[0]
        assert int(pos) == int(p.ts[-30]), "가짜 꼬리에서 포지션을 덮었다"
        # 같은 패널의 꼬리가 진짜 봉이면 그 행까지 기록되고 포지션도 갱신된다
        q = synth(T=400, N=8, edge=0.003, seed=31)
        q.a["turnover"][-12] = 0.0
        q.a["xret"][-12] = 0.0
        PN.build = lambda **kw: q
        st2 = PP.run(skip_refresh=True)
        ts2 = [int(r[0]) for r in con.execute(
            "SELECT ts FROM paper WHERE key='paperfake01' ORDER BY ts")]
        assert int(q.ts[-1]) in ts2 and st2["fake_skipped"] == 0, st2
        pos2 = con.execute("SELECT ts FROM paper_pos WHERE key='paperfake01'").fetchone()[0]
        assert int(pos2) == int(q.ts[-1]), (int(pos2), int(q.ts[-1]))
    finally:
        PN.build = old


if __name__ == "__main__":
    import inspect
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                import traceback
                traceback.print_exc()
                print("FAIL", name, e)
    print("failures:", fails)
    sys.exit(1 if fails else 0)
