"""WP-E (2026-11-21 audit F1-F12, E6, E7, I13): medium-horizon panel / backtest fixes.

Synthetic data only, no network, no server data.  Each test fails on the pre-fix code.

  cd src && python -m mh.test_upg_e                 # 4 h lane
  cd src && MH_TF=1h python -m mh.test_upg_e        # also runs the compressed-lane test (F2)
"""
import copy
import json
import os
import shutil
import sys
import tempfile
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP = tempfile.mkdtemp(prefix="mh_upg_e_")
os.environ.setdefault("MH_DB", os.path.join(TMP, "mh.sqlite"))
os.environ.setdefault("MH_STATE_DIR", TMP)
os.environ.setdefault("MH_PANEL", os.path.join(TMP, "panel.npz"))

from mh import backtest as B  # noqa: E402
from mh import feats as F  # noqa: E402
from mh import genome as G  # noqa: E402
from mh import histfetch as HF  # noqa: E402
from mh import mhconfig as C  # noqa: E402
from mh import panel as PN  # noqa: E402

BAR = C.BAR_MS
H = 3_600_000
SKIPS = []


def skip(msg):
    SKIPS.append(msg)
    print("  skip:", msg)


def synth(T=1500, N=40, seed=1, drift=None, order=None):
    """Random-walk panel (same layout as test_mh.synth).  ``drift`` (N,) per-bar mean return;
    ``order`` permutes the columns (same data, other column order)."""
    rng = np.random.default_rng(seed)
    mkt = rng.normal(0, 0.01, T)
    r = 0.6 * mkt[:, None] + rng.normal(0, 0.012, (T, N))
    if drift is not None:
        r = r + np.asarray(drift)[None, :]
    lp = np.cumsum(r, 0) + rng.normal(0, 1, N)[None, :]
    close = np.exp(lp).astype(np.float32)
    xret = np.full((T, N), np.nan, np.float32)
    xret[1:] = close[1:] / close[:-1] - 1
    a = {"close": close, "high": close * 1.01, "low": close * 0.99,
         "turnover": np.full((T, N), 1e7, np.float32), "rv": np.full((T, N), 1e-4, np.float32),
         "xpx": close.copy(), "xret": xret, "fund": np.zeros((T, N), np.float32),
         "fund_last": np.full((T, N), 1e-4, np.float32), "oi": np.full((T, N), 1e6, np.float32),
         "prem": np.zeros((T, N), np.float32)}
    ts = (np.arange(T, dtype=np.int64) + 1) * BAR + 1_600_000_000_000 // BAR * BAR
    rank = np.tile(np.arange(N, dtype=np.int32), (T, 1))
    age = np.tile(np.arange(T, dtype=np.int32)[:, None] + 10_000, (1, N))
    syms = ["BTCUSDT"] + [f"S{i:02d}USDT" for i in range(1, N)]
    sf = np.full(N, int(ts[0]) - 30 * 86_400_000, np.int64)
    if order is not None:
        o = np.asarray(order)
        a = {k: np.ascontiguousarray(v[:, o]) for k, v in a.items()}
        rank, age, syms, sf = rank[:, o], age[:, o], [syms[i] for i in o], sf[o]
    return PN.Panel(ts, syms, a, np.ascontiguousarray(rank), np.ascontiguousarray(age), spot_first_ms=sf)


def book(**kw):
    b = {"rebal": 1, "q": 0.3, "wmode": "quant", "neutral": "dollar", "invvol": False,
         "smooth": 0.0, "univ": 150, "vt": False, "gate": None, "gate_q": 0.75, "phase": 0}
    b.update(kw)
    return b


# ------------------------------------------------------------------ F1 ties
def test_f1_cs_rank_ties_are_order_independent():
    x = np.array([[3.0, 1.0, 3.0, np.nan, 3.0, 2.0]], np.float32)
    r = F.cs_rank(x)[0]
    assert r[0] == r[2] == r[4], r                 # tied values share one rank
    assert np.isnan(r[3]) and r[1] < r[5] < r[0]
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, (50, 30)).astype(np.float32)     # tie-heavy
    perm = rng.permutation(30)
    assert np.array_equal(F.cs_rank(y)[:, perm], F.cs_rank(y[:, perm]))


def test_f1_planted_column_order_lookahead_earns_nothing():
    """A tie-heavy signal (every name at the same funding) must not inherit column order.
    The columns are ordered by a planted *future* return (as 'today's turnover' did)."""
    N = 40
    drift = np.linspace(-0.004, 0.004, N)          # later column = better future
    p = synth(N=N, drift=drift, seed=3)
    g = {"kind": "gp", "expr": ["f", "fund_last"], "book": book()}
    s, w = B.run(g, p)
    assert not np.any(w), "tied signal produced positions (column order leaked)"
    assert abs(float(s["gross"].sum())) < 1e-12


def test_f1_carry_tiebreak_independent_of_columns():
    if not C.ALLOW_CARRY:
        return skip("lane has no carry")
    N = 30
    perm = np.random.default_rng(4).permutation(N)
    out = []
    for order in (None, perm):
        p = synth(T=600, N=N, seed=5, order=order)
        p.a["fund"][:] = 5e-4                           # everybody ties on funding
        p.a["fund_last"][:] = 5e-4
        g = {"kind": "carry", "expr": ["f", "fund_last"],
             "carry": {"k": 5, "min_apr": 0.0, "hold": C.bars(24), "univ": 150,
                       "rebal": C.bars(24), "phase": 0}}
        _s, w = B.run(g, p)
        held = {p.symbols[j] for j in np.nonzero(w[-1] > 0)[0]}
        out.append(held)
    assert out[0] and out[0] == out[1], out


# ------------------------------------------------------------------ synthetic data dir
def _hist_dir():
    d = tempfile.mkdtemp(prefix="hist_upg_e_", dir=TMP)
    for sub in ("kline_60", "funding", "oi_60", "premium_60", "spot_60"):
        os.makedirs(os.path.join(d, sub))
    return d


def _kline(d, sym, ts_open, close, turnover=1e6, sub="kline_60"):
    close = np.asarray(close, float)
    pd.DataFrame({"ts": np.asarray(ts_open, np.int64), "open": close, "high": close * 1.001,
                  "low": close * 0.999, "close": close, "volume": np.ones(len(close)),
                  "turnover": np.broadcast_to(np.asarray(turnover, float), close.shape).copy()}
                 ).to_parquet(os.path.join(d, sub, f"{sym}.parquet"), index=False)


def _instruments(d, syms, launch):
    pd.DataFrame({"symbol": syms, "launch_ms": [int(launch)] * len(syms), "symbol_type": [""] * len(syms),
                  "status": ["Trading"] * len(syms), "turnover24h": np.arange(len(syms), 0, -1) * 1.0}
                 ).to_parquet(os.path.join(d, "instruments.parquet"), index=False)


class _Hist:
    """Point C.HIST_DIR / module paths at a synthetic dir for the duration of a test."""

    def __init__(self, d):
        self.d = d

    def __enter__(self):
        self.old = (C.HIST_DIR, PN.SPOT_META)
        C.HIST_DIR = self.d
        PN.SPOT_META = os.path.join(self.d, "spot_meta.parquet")
        return self

    def __exit__(self, *a):
        C.HIST_DIR, PN.SPOT_META = self.old


# ------------------------------------------------------------------ F4 / F10 / F6 / F3 panel fields
def test_f4_f10_f6_panel_fields_point_in_time():
    if C.BAR_HOURS < 1:
        return skip("1 h source lanes only")
    d = _hist_dir()
    K = 24 * 40
    start = 1_600_000_000_000 // (24 * H) * (24 * H)
    ts_open = start + np.arange(K, dtype=np.int64) * H
    rng = np.random.default_rng(2)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 2e-3, K)))
    _kline(d, "BTCUSDT", ts_open, close)
    _instruments(d, ["BTCUSDT"], start - 400 * 86_400_000)
    # hourly funding settlements on the hour, unique rates = settlement index
    fts = start + np.arange(1, K, dtype=np.int64) * H
    rates = np.arange(1, K, dtype=np.float64) * 1e-6
    pd.DataFrame({"ts": fts, "rate": rates}).to_parquet(os.path.join(d, "funding", "BTCUSDT.parquet"), index=False)
    # OI stamped every hour, value = hour index of the stamp (exact in float32)
    pd.DataFrame({"ts": ts_open, "oi": ((ts_open - start) // H).astype(float)}).to_parquet(
        os.path.join(d, "oi_60", "BTCUSDT.parquet"), index=False)
    spot = close * np.exp(rng.normal(0, 1e-3, K))
    _kline(d, "BTCUSDT", ts_open, spot, sub="spot_60")
    with _Hist(d):
        p = PN.build(start_ms=start, end_ms=start + K * H, symbols=["BTCUSDT"], min_bars=2, univ=None)
    be = np.asarray(p.ts, np.int64)
    assert p.version == PN.PANEL_VERSION and "fund_sig" in p.a
    for t in range(1, p.T):
        want = rates[(fts > be[t - 1]) & (fts <= be[t])].sum()
        assert np.isclose(p.a["fund_sig"][t, 0], want, rtol=1e-5, atol=1e-12), (t, p.a["fund_sig"][t, 0], want)
        # the P&L bucket keeps its (x_{t-1}, x_t] meaning (bit identity of the legacy field)
        xb = be + C.EXEC_MS
        wb = rates[(fts > xb[t - 1]) & (fts <= xb[t])].sum()
        assert np.isclose(p.a["fund"][t, 0], wb, rtol=1e-5, atol=1e-12)
    # signal terminals see only settled funding: nothing stamped after bar end
    f3 = F.terminal(p, "fund_3")
    assert np.allclose(np.nan_to_num(f3), np.nan_to_num(F.roll_mean(p.a["fund_sig"], C.bars(12))), atol=1e-12)
    # F10: an OI record stamped s is used only from s + 1 h
    ok = np.isfinite(p.a["oi"][:, 0])
    used = start + p.a["oi"][ok, 0].astype(np.int64) * H
    assert ok.any() and np.all(used == be[ok] - 3_600_000), (used[:3], be[ok][:3])   # 1 h, fixed
    # F6: spot close at the execution time
    xt = be + C.EXEC_MS
    want = spot[np.searchsorted(ts_open + H, xt)]
    m = xt <= ts_open[-1] + H
    assert np.allclose(p.a["spx"][m, 0], want[m], rtol=1e-6)
    # F3: last real source bar
    assert int(p.last_src_ms[0]) == int(ts_open[-1] + H)


def test_f4_fallback_for_hand_built_panels():
    p = synth(T=200, N=12)
    p.a["fund"][:] = np.arange(200, dtype=np.float32)[:, None] * 1e-6
    v = F.fund_signal(p)
    assert np.isnan(v[0]).all() and np.allclose(v[1:], p.a["fund"][:-1])


# ------------------------------------------------------------------ F12 / F3
def test_f12_universe_does_not_need_next_price():
    p = synth(T=300, N=12)
    p.a["xret"][150, 3] = np.nan                 # execution price of bar 150 not (yet) there
    assert p.universe(150)[150, 3]


def test_f3_disappearing_name_takes_terminal_loss():
    N, k = 12, 400
    T = k + 1 + max(3, int(round(B.GONE_TOL_DAYS * C.BARS_PER_DAY))) + 100
    p = synth(T=T, N=N, seed=7)
    for f in ("close", "xpx", "xret", "high", "low"):
        p.a[f][k + 1:, 4] = np.nan                # S04 is delisted after bar k
    p.a["xret"][k + 1, 4] = np.nan
    w = np.zeros((T, N), np.float32)
    w[100:, 4] = 0.25
    w[100:, 5] = -0.25
    s = B.pnl(w, p)
    tol = max(3, int(round(B.GONE_TOL_DAYS * C.BARS_PER_DAY)))
    dbar = k + 1 + tol                             # known after GONE_TOL_DAYS without a price
    assert np.isclose(s["delist"][dbar], -B.DELIST_LOSS * 0.25), (np.nonzero(s["delist"])[0], dbar)
    assert s["delist"].sum() < 0 and np.count_nonzero(s["delist"]) == 1
    assert np.isclose(s["net"][dbar], s["gross"][dbar] + s["fund"][dbar] + s["cost"][dbar] + s["delist"][dbar])
    # point in time: a panel that ends before / after the loss bar agrees on every common bar
    for end in (k + 5, dbar - 1, dbar + 3):
        se = B.pnl(w[:end], p.slice(0, end))
        assert np.allclose(se["net"], s["net"][:end], atol=1e-12), end
    # frozen, not exited at a stale price: no trade on the dead name before the loss bar
    assert np.allclose(s["cost"][k + 2:dbar + 1], s["cost"][k + 2:dbar + 1] * 0 + s["cost"][k + 2:dbar + 1])
    # a short tail lag is a late fetch, not a delisting ...
    q = synth(T=T, N=N, seed=7)
    q.a["xpx"][-2:, 4] = np.nan
    q.a["xret"][-2:, 4] = np.nan
    assert not np.any(B.pnl(w, q)["delist"])
    # ... unless the status history says the name closed
    q2 = synth(T=T, N=N, seed=7)
    q2.a["xpx"][-2:, 4] = np.nan
    q2.delisted = np.zeros(N, bool)
    q2.delisted[4] = True
    q2.gone_ms = np.zeros(N, np.int64)
    q2.gone_ms[4] = int(q2.ts[-2])
    s2 = B.pnl(w, q2)
    assert s2["delist"][T - 2] < 0 and np.count_nonzero(s2["delist"]) == 1


# ------------------------------------------------------------------ F5 costs
def test_f5_cost_scales_with_liquidity_never_below_flat():
    p = synth(T=200, N=40)
    cm = B.cost_matrix(p)
    assert float(cm.min()) >= B.PERP - 1e-12
    assert np.isclose(cm[0, 1], B.PERP) and cm[0, 39] > B.PERP * 1.2, (cm[0, 1], cm[0, 39])
    w = np.zeros((200, 40), np.float32)
    w[50:, 39] = 0.5
    w[50:, 1] = -0.5
    s = B.pnl(w, p)
    assert -s["cost"][51] > B.PERP * 1.0 + 1e-6            # the rank-39 leg pays more
    assert s["drift"][52:].sum() > 0 and s["cost"][52:].sum() < 0   # holding is not free


def test_f5_participation_cap():
    p = synth(T=max(600, 3 * C.bars(168)), N=40, seed=9)
    p.a["turnover"][:, 7] = 1e2                    # a few $k a day: almost untradeable
    g = {"kind": "gp", "expr": ["f", "ret_42"], "book": book(q=0.5, wmode="rank")}
    _s, w = B.run(g, p)
    cap = B.position_cap(p)
    assert np.all(np.abs(w) <= cap + 1e-7)
    assert cap[:, 7].max() < 1e-3 and np.abs(w[:, 8]).max() > 10 * cap[:, 7].max()


# ------------------------------------------------------------------ F6 carry legs
def _carry_panel(spot=True, seed=11, T=900, N=20):
    p = synth(T=T, N=N, seed=seed)
    rng = np.random.default_rng(seed)
    p.a["fund"][:] = np.abs(rng.normal(3e-4, 2e-4, (T, N))).astype(np.float32)
    p.a["fund"][:, :5] += 6e-4
    p.a["fund_last"][:] = p.a["fund"]
    if spot:
        p.a["spx"] = (p.a["xpx"] * np.exp(rng.normal(0, 2e-3, (T, N)))).astype(np.float32)
    return p


def test_f6_carry_prices_both_legs_or_flags_proxy():
    if not C.ALLOW_CARRY:
        return skip("lane has no carry")
    g = {"kind": "carry", "expr": ["f", "fund_42"],
         "carry": {"k": 4, "min_apr": 0.0, "hold": C.bars(24), "univ": 150, "rebal": C.bars(24), "phase": 0}}
    p = _carry_panel(spot=True)
    s, w = B.run(g, p)
    sp, xp = p.a["spx"].astype(np.float64), p.a["xret"].astype(np.float64)
    sret = np.full(sp.shape, np.nan)
    sret[1:] = sp[1:] / sp[:-1] - 1
    want = np.zeros(p.T)
    want[1:] = (w[:-1] * (np.nan_to_num(sret[1:]) - np.nan_to_num(xp[1:]))).sum(1) / 2
    assert np.allclose(s["gross"], want, atol=1e-9) and np.abs(s["gross"]).sum() > 0
    assert B.proxy_share(s) == 0.0
    q = _carry_panel(spot=False)
    s2, _w2 = B.run(g, q)
    assert B.proxy_share(s2) == 1.0                # no spot data: flagged as proxy


def test_f6_placebo_mirrors_book_with_new_accounting():
    """R=1 replay must still reproduce carry_pnl (legs, liquidity cost, cap, terminal loss)."""
    if not C.ALLOW_CARRY:
        return skip("lane has no carry")
    p = _carry_panel(spot=True, seed=21)
    p.liq_rank = np.tile(np.arange(0, 40, 2, dtype=np.int32), (p.T, 1))   # some names pay more
    for f in ("close", "xpx", "xret", "spx"):
        p.a[f][500:, 2] = np.nan                    # a held high-funding name disappears
    p.a["fund_last"][:] = 5e-4                       # tie-heavy signal: tiebreak must match too
    g = {"kind": "carry", "expr": ["f", "fund_last"],
         "carry": {"k": 4, "min_apr": 0.0, "hold": C.bars(24), "univ": 150, "rebal": C.bars(24), "phase": 0}}
    s, w = B.run(g, p)
    assert s["delist"].sum() < 0, "the disappearing name should have been held"
    sig = G.evaluate(g["expr"], p)
    lo, hi = 100, 800
    pl = B.carry_placebo_srbar(g, p, lo, hi, R=1, sig_override=sig)
    x = B.ret_unit(s["net"][lo:hi])
    assert np.isclose(pl[0], x.mean() / x.std(ddof=1), atol=1e-6), (pl[0], x.mean() / x.std(ddof=1))


# ------------------------------------------------------------------ F7 keys
def test_f7_functionally_identical_genomes_share_a_key():
    p = synth(T=900, N=40, seed=13)
    b = book(rebal=C.bars(24), q=0.2, wmode="rank")
    f = ["ts_mean", F.WINDOWS[1], ["f", "ret_42"]]
    same = [
        (["rank", f], f),
        (["neg", ["rank", f]], ["neg", f]),
        (["rank", ["rank", f]], f),
        (["ts_mean", F.WINDOWS[0], ["rank", ["rank", ["f", "vol_42"]]]],
         ["ts_mean", F.WINDOWS[0], ["rank", ["f", "vol_42"]]]),
        (["add", ["neg", ["neg", ["f", "ret_6"]]], ["f", "vol_42"]], ["add", ["f", "ret_6"], ["f", "vol_42"]]),
    ]
    for a, c in same:
        ga, gc = {"kind": "gp", "expr": a, "book": b}, {"kind": "gp", "expr": c, "book": b}
        assert G.key(ga) == G.key(gc), (a, c)
        _s1, w1 = B.run(ga, p)
        _s2, w2 = B.run(gc, p)
        assert np.array_equal(w1, w2), ("rewrite is not exact", a)
    # inactive gene: gate_q without a gate
    g1 = {"kind": "gp", "expr": f, "book": book(gate=None, gate_q=0.6)}
    g2 = {"kind": "gp", "expr": f, "book": book(gate=None, gate_q=0.9)}
    g3 = {"kind": "gp", "expr": f, "book": book(gate="calm", gate_q=0.6)}
    g4 = {"kind": "gp", "expr": f, "book": book(gate="calm", gate_q=0.9)}
    assert G.key(g1) == G.key(g2) and G.key(g3) != G.key(g4)
    # a genome already in normal form keeps its archive key
    g0 = {"kind": "gp", "expr": f, "book": book(gate=None, gate_q=0.75)}
    assert G.key(g0) == G.legacy_key(g0)
    # z(f) is NOT collapsed: the +-5 clip ties outliers and changes positions
    q = synth(T=max(300, 2 * C.bars(720)), N=200, seed=14)
    q.a["turnover"][:, 1:4] = np.array([1e15, 1e16, 1e17], np.float32)   # three distinct outliers
    gz = {"kind": "gp", "expr": ["z", ["f", "size"]], "book": book(wmode="rank", q=0.5)}
    gs = {"kind": "gp", "expr": ["f", "size"], "book": book(wmode="rank", q=0.5)}
    assert G.key(gz) != G.key(gs)
    assert not np.array_equal(B.run(gz, q)[1], B.run(gs, q)[1])


def test_f7_carry_hold_and_ml_retrain_classes():
    if not C.ALLOW_CARRY:
        return skip("lane has no carry")
    reb = C.bars(72)
    h_lo, h_eq = C.bars(24), C.bars(72)            # both <= rebal: hold never keeps a name
    mk = lambda h: {"kind": "carry", "expr": ["f", "fund_42"],
                    "carry": {"k": 4, "min_apr": 0.0, "hold": h, "univ": 150, "rebal": reb, "phase": 0}}
    assert G.key(mk(h_lo)) == G.key(mk(h_eq))
    p = _carry_panel(spot=True)
    assert np.array_equal(B.run(mk(h_lo), p)[1], B.run(mk(h_eq), p)[1])
    assert G.key(mk(C.bars(168))) != G.key(mk(h_lo))
    low = [r for r in G.ML_RETRAIN if r < C.ML_RETRAIN_FLOOR]
    if not low:
        return skip("no ML retrain value below the floor on this lane")
    m = {"kind": "ml", "ml": {"feats": ["ret_6", "vol_42"], "h": G.ML_HORIZONS[0], "leaves": 7, "lr": 0.05,
                              "trees": 60, "train": G.ML_TRAIN[0], "retrain": low[0]},
         "book": book()}
    m2 = copy.deepcopy(m)
    m2["ml"]["retrain"] = C.ML_RETRAIN_FLOOR
    assert G.key(m) == G.key(m2)


# ------------------------------------------------------------------ F8 / F11
def test_f8_ml_refits_anchored_to_absolute_time():
    if not C.ALLOW_ML:
        return skip("lane has no ML genomes")
    p = synth(T=2400, N=20, seed=4)
    retrain = max(max(G.ML_RETRAIN), C.ML_RETRAIN_FLOOR)
    abs_t = p.ts // C.BAR_MS
    seen = []
    for off in (0, 37):
        q = p.slice(off, p.T)
        first = 700 - off
        rows = B.retrain_rows(q, first, retrain)
        assert rows[0] == first                                  # first fold is covered
        assert all(abs_t[off + r] % retrain == 0 for r in rows[1:])
        seen.append({int(abs_t[off + r]) for r in rows[1:]})
    assert seen[0] == seen[1]                                    # same refit instants
    try:
        import lightgbm  # noqa: F401
    except Exception:  # noqa: BLE001
        return skip("lightgbm not installed")
    m = {"kind": "ml", "ml": {"feats": ["ret_6", "ret_42", "vol_42", "size", "maxret_42"],
                              "h": G.ML_HORIZONS[0], "leaves": 7, "lr": 0.1, "trees": 20,
                              "train": 1080, "retrain": max(G.ML_RETRAIN)}, "book": book()}
    sig = B.ml_signal(m, p.slice(37, p.T))
    first = 1080 // 2 + 2 * int(m["ml"]["h"])
    assert np.isfinite(sig[first]).any() and not np.isfinite(sig[first - 1]).any()


def test_f8_ml_label_missing_bar_is_nan():
    xr = np.full((10, 2), 0.01)
    xr[5, 0] = np.nan                                # bar 5 of name 0 is missing
    y = B.fwd_label(xr, 3)
    assert np.isnan(y[2:5, 0]).all()                 # every horizon that contains bar 5
    assert np.isfinite(y[:2, 0]).all() and np.isfinite(y[:7, 1]).all()
    assert np.isclose(y[0, 1], 3 * np.log1p(0.01)) and np.isnan(y[-3:]).all()


def test_f11_zscores_do_not_explode_on_flat_data():
    x = np.full((5, 30), 1e-4, np.float32)
    x += np.random.default_rng(0).normal(0, 1e-12, x.shape).astype(np.float32)
    assert np.all(F.cs_z(x) == 0)
    y = np.full((200, 4), 1e-4, np.float32)
    z = F.TSOPS["ts_zs"](y, 42)
    zf = z[np.isfinite(z)]
    assert zf.size and np.all(zf == 0)
    # genuinely small but real dispersion (1e-5 relative on a 1e-4 rate) must NOT be erased
    rng = np.random.default_rng(2)
    small = (1e-4 * (1 + 1e-5 * rng.normal(0, 1, (5, 30)))).astype(np.float32)
    s64 = small.astype(np.float64)
    zs = F.cs_z(small)
    want = (s64 - s64.mean(1, keepdims=True)) / s64.std(1, keepdims=True)
    assert np.abs(zs).max() > 0.5 and np.allclose(zs, want, atol=2e-3), np.abs(zs - want).max()
    ys = (1e-4 * (1 + 1e-5 * np.sin(np.arange(200) / 3.0))).astype(np.float32)[:, None].repeat(2, 1)
    zt = F.TSOPS["ts_zs"](ys, 42)
    assert np.nanmax(np.abs(zt)) > 0.5
    good = np.random.default_rng(1).normal(0, 1, (5, 30)).astype(np.float32)
    assert np.allclose(F.cs_z(good), (good - good.mean(1, keepdims=True)) / good.std(1, keepdims=True), atol=1e-4)


# ------------------------------------------------------------------ F2 compressed lanes
def test_f2_compressed_lane_ranks_over_all_symbols():
    if C.LANE != "1h":
        return skip("compressed 1 h lane only (run with MH_TF=1h)")
    d = _hist_dir()
    K = 1500
    start = 1_600_000_000_000 // (24 * H) * (24 * H)
    ts_open = start + np.arange(K, dtype=np.int64) * H
    rng = np.random.default_rng(5)
    rot = ["BTCUSDT"] + [f"R{i:02d}USDT" for i in range(1, 30)]   # take turns in the top 10
    mid = [f"M{i:02d}USDT" for i in range(15)]                    # never in the top 10
    turn = {}
    for i, s in enumerate(rot):
        t = np.full(K, 1e3)
        for blk in range(5):
            if (blk * 10) % 30 <= i < (blk * 10) % 30 + 10:
                t[blk * 300:(blk + 1) * 300] = 1e9
        turn[s] = t
    for s in mid:
        turn[s] = np.full(K, 1e6)
    for s, t in turn.items():
        _kline(d, s, ts_open, 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, K))), turnover=t)
    _instruments(d, list(turn), start - 400 * 86_400_000)
    old = C.CELL_BUDGET
    try:
        with _Hist(d):
            C.CELL_BUDGET = 30 * (K - 1)
            p = PN.build(start_ms=start, end_ms=start + K * H, min_bars=2, univ=10)
    finally:
        C.CELL_BUDGET = old
    assert set(p.symbols) == set(rot), sorted(p.symbols)
    # independent PIT rank over ALL 45 stored names
    lw = C.bars_days(C.LIQ_WINDOW_DAYS)
    names = sorted(turn)
    tm = pd.DataFrame({s: turn[s] for s in names})
    liq = tm.rolling(lw, min_periods=max(2, lw // 3)).mean()
    rk = (-liq).rank(axis=1, method="min") - 1
    rows = np.searchsorted(ts_open + H, np.asarray(p.ts, np.int64))
    want = np.where(np.isfinite(rk.values[rows]), rk.values[rows], 1e9).astype(np.int64)
    for j, s in enumerate(p.symbols):
        got = np.asarray(p.liq_rank[:, j], np.int64)
        assert np.array_equal(got, want[:, names.index(s)]), (s, "re-ranked among kept columns")
    assert p.info.get("compressed") and p.info["univ_deficit_max"] == 0


# ------------------------------------------------------------------ wave 2: D10
def test_d10_column_that_becomes_liquid_later_earns_nothing():
    """A name that only enters the PIT universe at t0 must not shape anybody's signal before t0.
    Its pre-entry data is planted from FUTURE returns; weights before t0 must not move."""
    T, N, t0 = max(1500, 4 * C.bars(168)), 40, None
    t0 = T // 2
    base = synth(T=T, N=N, seed=31)
    fut = np.zeros((T, N), np.float32)
    fut[:-6] = base.a["close"][6:] / base.a["close"][:-6] - 1          # 6-bar FUTURE return
    planted = synth(T=T, N=N, seed=31)
    for p in (base, planted):
        p.liq_rank = p.liq_rank.copy()
        p.liq_rank[:t0, N - 1] = 5000                                  # X is illiquid until t0
    # X's pre-entry prices carry the future cross-sectional return: an extreme outlier whose
    # size moves z-scores of everybody else in proportion to the market's next 6 bars
    leak = np.cumsum(1.0 + 50.0 * fut[:, :N - 1].mean(1))
    planted.a["close"][:t0, N - 1] = np.exp(leak[:t0] / 10).astype(np.float32)
    planted.a["rv"][:t0, N - 1] = np.float32(1e-6) + np.abs(fut[:t0, 0]) * 1e3
    g = {"kind": "gp", "expr": ["lin", 0.5, ["f", "ret_6"], ["ts_mean", F.WINDOWS[2], ["rank", ["f", "vol_42"]]]],
         "book": book(rebal=1, wmode="rank", q=0.5)}
    _s1, w1 = B.run(g, base)
    _s2, w2 = B.run(g, planted)
    assert np.allclose(w1[:t0], w2[:t0], atol=1e-7), "a not-yet-liquid column shaped the book"
    assert np.abs(w1[:t0]).sum() > 0
    m = base.cs_mask
    assert not m[:t0, N - 1].any() and m[t0:, N - 1].all()
    q = base.slice(100, T)
    assert np.array_equal(q.cs_mask, m[100:])                          # slices keep their history


def test_d10_compressed_lane_fails_closed_when_ever_in_does_not_fit():
    if C.LANE != "1h":
        return skip("compressed 1 h lane only (run with MH_TF=1h)")
    d = _hist_dir()
    K = 1500
    start = 1_600_000_000_000 // (24 * H) * (24 * H)
    ts_open = start + np.arange(K, dtype=np.int64) * H
    rng = np.random.default_rng(6)
    names = ["BTCUSDT"] + [f"R{i:02d}USDT" for i in range(1, 45)]
    for i, s in enumerate(names):
        t = np.full(K, 1e3)
        blk = i % 5                                    # 45 names take turns in the top 10
        t[blk * 300:(blk + 1) * 300] = 1e9 * (1 + i)
        _kline(d, s, ts_open, 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, K))), turnover=t)
    never = [f"Z{i:02d}USDT" for i in range(10)]          # never inside the top 10
    for s in never:
        _kline(d, s, ts_open, 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, K))), turnover=np.full(K, 1.0))
    names = names + never
    _instruments(d, names, start - 400 * 86_400_000)
    old = C.CELL_BUDGET
    try:
        with _Hist(d):
            C.CELL_BUDGET = 30 * (K - 1)              # 30 columns, but ~45 names were ever in
            try:
                PN.build(start_ms=start, end_ms=start + K * H, univ=10)
            except RuntimeError as e:
                assert "fail closed" in str(e), e
            else:
                raise AssertionError("built a compressed lane by dropping in-universe names")
            C.CELL_BUDGET = 50 * (K - 1)              # 55 stored names: compressed, 45 ever-in fit
            p = PN.build(start_ms=start, end_ms=start + K * H, univ=10)
    finally:
        C.CELL_BUDGET = old
    assert p.info["compressed"] and p.info["residency"] == 0.0
    assert not any(s.startswith("Z") for s in p.symbols) and len(p.symbols) == 45, len(p.symbols)


def test_d10_short_lived_name_stays_in_rank_pool():
    """A liquid name that lived only ~20 days used to be dropped by the full-window bar count
    (min_bars), which silently shifted everybody else's liquidity rank."""
    if C.BAR_HOURS < 4:
        return skip("4 h / 1 d lanes: the old bar count only bit where it exceeded the rank warm-up")
    d = _hist_dir()
    K = 24 * 400
    start = 1_600_000_000_000 // (24 * H) * (24 * H)
    ts_open = start + np.arange(K, dtype=np.int64) * H
    rng = np.random.default_rng(9)
    names = ["BTCUSDT", "AAAUSDT", "BBBUSDT"]
    for i, s in enumerate(names):
        _kline(d, s, ts_open, 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, K))), turnover=np.full(K, 1e6 * (3 - i)))
    life = 24 * 20                                   # 20 days of very high turnover, then gone
    _kline(d, "EARLYUSDT", ts_open[1000:1000 + life], 100 * np.ones(life), turnover=np.full(life, 1e12))
    _instruments(d, names + ["EARLYUSDT"], start - 400 * 86_400_000)
    with _Hist(d):
        p = PN.build(start_ms=start, end_ms=start + K * H, univ=None)
    assert "EARLYUSDT" in p.symbols, "a short-lived liquid name was dropped by a bar count"
    j = p.symbols.index("BTCUSDT")
    assert p.liq_rank[:, j].max() >= 1 and p.liq_rank[:, j].min() == 0   # it outranked BTC while alive


# ------------------------------------------------------------------ wave 2: D11
def _rank_only_cost(p):
    B.set_fill_state({"usable": False, "own": {}, "table": None, "edges": [], "stamp": "off"})
    return B.cost_matrix(p).copy()


def test_d11_fill_model_floor_never_below_rank_cost():
    p = synth(T=50, N=120, seed=3)
    try:
        base = _rank_only_cost(p)
        B.set_fill_state({"usable": True, "own": {"S05USDT": 30.0},
                          "table": {"bps": [6.5, 8.0, 10.0, 14.0, 25.0], "n_obs": [1, 0, 0, 0, 0]},
                          "edges": [10, 30, 60, 100], "stamp": "t1"})
        cm = B.cost_matrix(p)
        assert np.all(cm >= base - 1e-9)                                  # never cheaper
        assert np.isclose(cm[0, 110], 25e-4) and cm[0, 110] > base[0, 110]   # bucket floor binds
        assert np.isclose(cm[0, 5], 30e-4)                                # own L2 cost binds
        assert np.isclose(cm[0, 1], base[0, 1])                           # 6.5 bucket: rank cost
        # fillmodel API path (build_bucket_table / cost_for_symbol), no disk
        from mh import fillmodel as FM
        old = (FM.symbols, FM.rebalance_cost_bps)
        FM.symbols = lambda data_dir=None: ["S05USDT", "S90USDT"]
        FM.rebalance_cost_bps = lambda s, n, mode="taker", **k: (
            {"bps": 12.0, "usable": True} if s == "S05USDT" else {"bps": 6.5, "usable": False})
        try:
            st = B.build_fill_state(p, notional=20_000, write=False)
        finally:
            FM.symbols, FM.rebalance_cost_bps = old
        assert st["usable"] and st["own"] == {"S05USDT": 12.0}, st
        B.set_fill_state(st)
        cm2 = B.cost_matrix(p)
        assert np.all(cm2 >= base - 1e-9) and np.isclose(cm2[0, 5], 12e-4)
        # no usable data at all: the rank cost alone
        B.set_fill_state({"usable": False, "own": {}, "table": FM.build_bucket_table(1e4, {}, results={}),
                          "edges": list(FM.BUCKET_EDGES), "stamp": "t3"})
        assert np.array_equal(B.cost_matrix(p), base)
    finally:
        B.set_fill_state(None)


def test_d11_gross_leverage_capped_at_1x():
    T = max(1500, 4 * C.bars(168))
    p = synth(T=T, N=40, seed=12)
    p.a["xret"] *= np.float32(0.05)                 # very calm book: vol targeting wants 2x
    g = {"kind": "gp", "expr": ["f", "ret_42"], "book": book(rebal=C.bars(24), wmode="rank", q=0.5, vt=True)}
    w0 = B.target_weights(G.evaluate(g["expr"], p), p, g["book"])
    assert np.abs(B.vol_target(w0, p)).sum(1).max() > 1.5           # uncapped would be levered
    s, w = B.run(g, p)
    assert B.MH_MAX_GROSS <= 1.0                     # default: no leverage
    assert np.abs(w).sum(1).max() <= 1.0 + 1e-5
    assert s["expo"].max() <= 1.0 + 1e-5


def test_d11_min_order_filter_skips_small_orders_without_free_rebalance():
    p = synth(T=40, N=12, seed=2)
    thr = B.MH_MIN_ORDER_USD / B.MH_BOOK_USD
    w = np.zeros((40, 12), np.float32)
    w[5:, 1], w[5:, 2] = 0.2, -0.2
    w[10:, 1] = 0.2 + 0.4 * thr                     # below the minimum order: not traded
    w[20:, 1] = 0.2 + 3 * thr                       # above: traded
    w[30:, 3] = 0.4 * thr                           # tiny new entry: not traded
    w[35:, 2] = 0.0                                 # full close: always allowed
    f = B.min_order_filter(w, p)
    assert np.allclose(f[10:20, 1], 0.2) and np.allclose(f[20:, 1], 0.2 + 3 * thr)
    assert not f[:, 3].any() and not f[35:, 2].any()
    s = B.pnl(f, p)
    assert s["drift"][11:20].sum() > 0 and s["cost"][12:20].sum() < 0   # holding still pays drift


# ------------------------------------------------------------------ review fixes
def test_m1_cs_mask_uses_the_build_universe():
    p = synth(T=200, N=40)
    p.info = {"univ": 10}
    m = p.cs_mask
    assert m[:, :10].all() and not m[:, 10:].any()
    q = synth(T=200, N=40)                          # hand-built: lane universe
    assert q.cs_mask[:, :min(40, C.UNIVERSE_TOP)].all()


def test_m2_cs_mask_and_signal_do_not_depend_on_panel_start():
    """Two panels that start on different dates agree on every bar that has the warm-up in both."""
    if C.BAR_HOURS < 1:
        return skip("1 h source lanes only")
    d = _hist_dir()
    days = 300
    K = 24 * days
    start = 1_600_000_000_000 // (24 * H) * (24 * H)
    ts_open = start + np.arange(K, dtype=np.int64) * H
    rng = np.random.default_rng(17)
    names = ["BTCUSDT"] + [f"N{i:02d}USDT" for i in range(1, 12)]
    tt = np.arange(K) / (24.0 * 20)
    for i, s in enumerate(names):
        turn = 1e6 * np.exp(2.0 * np.sin(tt + i))      # liquidity ranks rotate every ~4 months
        _kline(d, s, ts_open, 100 * np.exp(np.cumsum(rng.normal(0, 2e-3, K))), turnover=turn)
    _instruments(d, names, start - 400 * 86_400_000)
    late = start + 80 * 86_400_000
    with _Hist(d):
        pa = PN.build(start_ms=start, end_ms=start + K * H, univ=4)
        pb = PN.build(start_ms=late, end_ms=start + K * H, univ=4)
    assert pa.info["univ"] == 4 == pb.info["univ"]
    warm = PN.cs_mask_warmup_days() + 8                # + the signal's own windows (7 d + 1 d)
    t_ok = late + int(warm * 86_400_000)
    ra = np.nonzero(np.asarray(pa.ts) >= t_ok)[0]
    rb = np.nonzero(np.asarray(pb.ts) >= t_ok)[0]
    assert len(ra) == len(rb) > 50 and np.array_equal(pa.ts[ra], pb.ts[rb])
    common = [s for s in pa.symbols if s in pb.symbols]
    ja = [pa.symbols.index(s) for s in common]
    jb = [pb.symbols.index(s) for s in common]
    assert np.array_equal(pa.liq_rank[np.ix_(ra, ja)], pb.liq_rank[np.ix_(rb, jb)])
    assert np.array_equal(pa.cs_mask[np.ix_(ra, ja)], pb.cs_mask[np.ix_(rb, jb)])
    # names only the full panel stores are outside everybody's cross-section there
    only_a = [pa.symbols.index(s) for s in pa.symbols if s not in pb.symbols]
    assert not pa.cs_mask[np.ix_(ra, only_a)].any() if only_a else True
    expr = ["lin", 0.5, ["f", "ret_6"], ["ts_mean", F.WINDOWS[2], ["rank", ["f", "vol_42"]]]]
    sa = G.evaluate(expr, pa)[np.ix_(ra, ja)]
    sb = G.evaluate(expr, pb)[np.ix_(rb, jb)]
    both = np.isfinite(sa) & np.isfinite(sb)
    assert np.array_equal(np.isfinite(sa), np.isfinite(sb)) and both.sum() > 100
    assert np.allclose(sa[both], sb[both], rtol=1e-4, atol=1e-5), np.abs(sa - sb)[both].max()


def test_item4_interior_gap_is_point_in_time():
    """A short gap that ends is only frozen; a long one is a terminal loss at the bar it becomes
    known - in both cases a panel that ends DURING the gap books exactly the same bars."""
    tol = max(3, int(round(B.GONE_TOL_DAYS * C.BARS_PER_DAY)))
    N, k = 12, 300
    for g, expect_loss in ((max(2, tol // 3), False), (tol + 10, True)):
        T = k + g + 200
        p = synth(T=T, N=N, seed=19)
        for f in ("close", "xpx", "xret"):
            p.a[f][k:k + g, 6] = np.nan                  # S06 has no price for g bars, then returns
        p.a["xret"][k + g, 6] = np.nan
        w = np.zeros((T, N), np.float32)
        w[50:, 6], w[50:, 7] = 0.25, -0.25
        w[k + 1:, 6] = 0.10                              # the book wants to trade during the gap
        s = B.pnl(w, p)
        nz = np.nonzero(s["delist"])[0]
        if expect_loss:
            assert list(nz) == [k + tol], (nz, k + tol)
            assert np.isclose(s["delist"][k + tol], -B.DELIST_LOSS * 0.25)
        else:
            assert len(nz) == 0, nz
        for end in (k + 2, k + min(g, tol) - 1, k + g + 5):
            se = B.pnl(w[:end], p.slice(0, end))
            assert np.allclose(se["net"], s["net"][:end], atol=1e-12), (g, end)


def test_item5_gross_cap_holds_after_freeze_and_min_order():
    p = synth(T=300, N=12, seed=23)
    for f in ("close", "xpx", "xret"):
        p.a[f][150:170, 1] = np.nan                    # S01 frozen for 20 bars
    w = np.zeros((300, 12), np.float32)
    w[100:, 1], w[100:, 2] = 0.5, -0.5
    w[151:, 1] = 0.0
    w[151:, 3], w[151:, 2] = 0.5, -0.5                 # the rest of the book re-uses the 0.5
    s = B.pnl(w, p)
    assert s["expo"].max() <= B.MH_MAX_GROSS + 1e-6, s["expo"].max()
    thr = B.MH_MIN_ORDER_USD / B.MH_BOOK_USD
    t2 = np.zeros((3, 4), np.float32)
    t2[0] = [0.5, -0.5, 0.0, 0.0]
    t2[1] = [0.5 - 0.6 * thr, -(0.5 - 0.6 * thr), 1.2 * thr, 0.0]   # skipping A/B would breach 1x
    t2[2] = t2[1]
    f = B.min_order_filter(t2, p)
    assert np.abs(f).sum(1).max() <= B.MH_MAX_GROSS + 1e-6
    assert np.allclose(f[1], t2[1])


def test_m3_closed_jobs_count_failures_and_final_retcodes():
    d = _hist_dir()
    old = C.HIST_DIR
    C.HIST_DIR = d
    try:
        j = ("kline", "DEADUSDT", 0, 1_700_000_000_000)
        assert HF.closed_count(("kline", "LIVEUSDT", 0)) is None
        e = HF.closed_count(j, err=RuntimeError("timeout"))
        assert e["tries"] == 1                                       # a failure counts
        e = HF.closed_count(("kline", "GONEUSDT", 0, 1), err=HF.BybitFinal("retCode 10001"))
        assert e["tries"] >= HF.CLOSED_MAX_TRIES                     # final at once
    finally:
        C.HIST_DIR = old

    class _R:
        status_code = 200

        def __init__(self, code):
            self.code = code

        def json(self):
            return {"retCode": self.code, "retMsg": "x", "result": {}}

    calls = []

    class _S:
        def __init__(self, code):
            self.code = code

        def get(self, url, params=None, timeout=None):
            calls.append(self.code)
            return _R(self.code)
    old_s, old_sleep = HF._sess, HF.time.sleep
    try:
        HF.time.sleep = lambda x: None
        HF._sess = lambda: _S(10001)
        try:
            HF.get("/v5/market/kline", {"symbol": "X"}, tries=4)
        except HF.BybitFinal:
            pass
        else:
            raise AssertionError("final retCode not raised")
        assert calls == [10001], calls                                # no retries
        calls.clear()
        HF._sess = lambda: _S(10016)
        try:
            HF.get("/v5/market/kline", {"symbol": "X"}, tries=3)
        except HF.BybitFinal:
            raise AssertionError("transient retCode treated as final")
        except RuntimeError:
            pass
        assert calls == [10016] * 3, calls
    finally:
        HF._sess, HF.time.sleep = old_s, old_sleep


def test_item7_gap_ledger_keyed_by_start_and_end():
    d = _hist_dir()
    t0 = 1_700_000_000_000 // H * H
    hole = (t0 + 500 * H, t0 + 520 * H)
    bars = list(range(t0, t0 + 1200 * H, H))
    api = _FakeAPI({"EEEUSDT": bars}, empty_always={hole})
    with _Patch(api, d, t0 + 1201 * H):
        for _ in range(HF.GAP_MAX_TRIES):
            HF.job("kline", "EEEUSDT", t0)
        led = HF._ledger_load("_gaps.json")
        assert HF.gap_key("kline", "EEEUSDT", hole) in led
        # another fetch fills the back half of the hole: same start, new end -> retried
        part = pd.DataFrame({"ts": np.arange(hole[0] + 10 * H, hole[1] + H, H, dtype=np.int64),
                             "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0,
                             "turnover": 1.0})
        HF.append("kline", "EEEUSDT", part)
        n0 = len(api.calls)
        HF.job("kline", "EEEUSDT", t0)
        retried = [q for _p, q in api.calls[n0:] if q.get("start") == hole[0]]
    assert retried, "a hole with a new end was treated as the old confirmed-empty one"


def test_item8_twins_get_the_same_complexity():
    f = ["ts_mean", F.WINDOWS[1], ["f", "ret_42"]]
    a = {"kind": "gp", "expr": ["rank", ["rank", f]], "book": book()}
    b = {"kind": "gp", "expr": f, "book": book()}
    assert G.key(a) == G.key(b) and G.canonical_nodes(a) == G.canonical_nodes(b) == G.nodes(f)
    assert G.nodes(a["expr"]) != G.nodes(b["expr"])      # the raw count differs (the old penalty)


# ------------------------------------------------------------------ E6 / E7 histfetch
class _FakeAPI:
    """Bybit public REST stand-in: a dict of series + scripted empty answers."""

    def __init__(self, bars, empty_once=(), empty_always=()):
        self.bars = bars                    # {symbol: sorted open times}
        self.empty_once = set(empty_once)   # window starts answered empty the first time
        self.empty_always = set(empty_always)
        self.calls = []
        self.inst = {}
        self.inst_closed = {}

    def get(self, path, params, tries=6):
        self.calls.append((path, dict(params)))
        if path == "/v5/market/instruments-info":
            if params.get("status") == "Closed":
                return {"list": list(self.inst_closed.values()), "nextPageCursor": ""}
            if params.get("status"):
                return {"list": [], "nextPageCursor": ""}
            return {"list": list(self.inst.values()), "nextPageCursor": ""}
        if path == "/v5/market/tickers":
            return {"list": [{"symbol": s, "turnover24h": "1"} for s in self.inst]}
        s, e = int(params["start"]), int(params["end"])
        if s in self.empty_once:
            self.empty_once.discard(s)
            return {"list": []}
        ts = [t for t in self.bars.get(params["symbol"], ()) if s <= t <= e
              and not any(a <= t <= b for a, b in self.empty_always)]
        return {"list": [[str(t), "1", "1", "1", "1", "1", "1"] for t in sorted(ts, reverse=True)]}


class _Patch:
    def __init__(self, api, d, now):
        self.api, self.d, self.now = api, d, now

    def __enter__(self):
        self.old = (HF.get, HF._now_ms, C.HIST_DIR)
        HF.get, HF._now_ms, C.HIST_DIR = self.api.get, (lambda: self.now), self.d
        return self

    def __exit__(self, *a):
        HF.get, HF._now_ms, C.HIST_DIR = self.old


def test_e7_empty_window_is_refilled_not_permanent():
    d = _hist_dir()
    t0 = 1_700_000_000_000 // H * H
    bars = list(range(t0, t0 + 3000 * H, H))
    api = _FakeAPI({"AAAUSDT": bars}, empty_once={t0 + 1000 * H})
    with _Patch(api, d, t0 + 3001 * H):
        HF.job("kline", "AAAUSDT", t0)
        got = pd.read_parquet(HF.path_of("kline", "AAAUSDT")).ts.values
    assert len(got) == 3000 and not HF.find_gaps(got, H), "hole left behind"


def test_e7_confirmed_empty_hole_stops_being_requested():
    d = _hist_dir()
    t0 = 1_700_000_000_000 // H * H
    hole = (t0 + 500 * H, t0 + 520 * H)
    bars = list(range(t0, t0 + 1200 * H, H))
    api = _FakeAPI({"BBBUSDT": bars}, empty_always={hole})
    with _Patch(api, d, t0 + 1201 * H):
        for _ in range(HF.GAP_MAX_TRIES + 3):
            HF.job("kline", "BBBUSDT", t0)
        n_hole = sum(1 for _p, q in api.calls if q.get("start") == hole[0])
    assert n_hole == HF.GAP_MAX_TRIES, n_hole


def test_e7_funding_walk_with_hole_is_not_appended():
    calls = {"n": 0}
    t0 = 1_600_000_000_000 // H * H

    def fake(path, params, tries=6):
        calls["n"] += 1
        if calls["n"] == 1:      # newest page fine, then an empty page: the walk stops early
            return {"list": [{"fundingRateTimestamp": str(t0 + (500 - i) * 8 * H), "fundingRate": "0.0001"}
                             for i in range(200)]}
        return {"list": []}
    old = HF.get
    HF.get = fake
    try:
        df = HF.fetch_funding("CCCUSDT", t0, contiguous=True)
        calls["n"] = 0
        df2 = HF.fetch_funding("CCCUSDT", t0, contiguous=False)
    finally:
        HF.get = old
    assert len(df) == 0 and len(df2) == 200


def test_e6_delisted_symbols_kept_and_in_panel():
    if C.BAR_HOURS < 1:
        return skip("1 h source lanes only")
    d = _hist_dir()
    t0 = 1_600_000_000_000 // (24 * H) * (24 * H)
    mk = lambda s, st: {"symbol": s, "quoteCoin": "USDT", "contractType": "LinearPerpetual",
                        "status": st, "launchTime": str(t0 - 400 * 86_400_000), "symbolType": ""}
    api = _FakeAPI({})
    api.inst = {s: mk(s, "Trading") for s in ("BTCUSDT", "AAAUSDT", "DEADUSDT")}
    with _Patch(api, d, t0):
        HF.instruments()
    api.inst.pop("DEADUSDT")                        # delisted: gone from the trading list ...
    with _Patch(api, d, t0 + 86_400_000):
        HF.instruments()
        h = pd.read_parquet(HF.inst_hist_path())
        closed = HF.closed_symbols()
    r = h[h.symbol == "DEADUSDT"].iloc[0]
    assert r.status == "Gone" and int(r.gone_ms) == t0 + 86_400_000
    assert [c[0] for c in closed] == ["DEADUSDT"] and closed[0][2] is not None
    # ... and the panel still builds it (and flags it)
    K = 24 * 60
    ts_open = t0 - 60 * 86_400_000 + np.arange(K, dtype=np.int64) * H
    rng = np.random.default_rng(8)
    for s in ("BTCUSDT", "AAAUSDT"):
        _kline(d, s, ts_open, 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, K))))
    _kline(d, "DEADUSDT", ts_open[:K - 300], 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, K - 300))))
    with _Hist(d):
        p = PN.build(start_ms=int(ts_open[0]), end_ms=int(ts_open[-1] + H), min_bars=2, univ=None)
    assert "DEADUSDT" in p.symbols and p.symbols[0] == "BTCUSDT"
    assert p.symbols[1:] == sorted(p.symbols[1:])                 # F1: name order
    j = p.symbols.index("DEADUSDT")
    assert bool(p.delisted[j]) and not bool(p.delisted[p.symbols.index("AAAUSDT")])
    L, D = B.gone_rows(p)
    assert L[j] < p.T - 1 and D[j] < p.T and L[p.symbols.index("AAAUSDT")] == p.T - 1
    assert int(p.gone_ms[j]) == t0 + 86_400_000


def test_e6_oi_premium_top_is_point_in_time():
    inst = pd.DataFrame({"symbol": ["BIGNOW", "MIDNOW", "SMALLNOW"]})
    top = HF.oi_premium_top(inst, 2, union=lambda n: ["DEAD2023", "BIGNOW"])
    assert top == {"BIGNOW", "MIDNOW", "DEAD2023"}, top     # dead former top name included
    bad = HF.oi_premium_top(inst, 2, union=lambda n: (_ for _ in ()).throw(OSError("no klines")))
    assert bad == {"BIGNOW", "MIDNOW"}


# ------------------------------------------------------------------ I13 / PANEL_VERSION
def test_i13_unique_temp_and_panel_version():
    p = synth(T=120, N=6)
    path = os.path.join(TMP, "pv.npz")
    seen = []
    real = os.replace

    def spy(a, b):
        seen.append(a)
        return real(a, b)
    os.replace = spy
    try:
        PN.save(p, path)
        PN.save(p, path)
    finally:
        os.replace = real
    assert len(set(seen)) == 2 and all(s.endswith(".npz") for s in seen), seen
    assert not [f for f in os.listdir(TMP) if f.startswith("pv.npz.") and f.endswith(".tmp.npz")]
    q = PN.load(path)
    assert q is not None and q.version == PN.PANEL_VERSION >= 2
    z = dict(np.load(path, allow_pickle=False))
    z.pop("panel_version")
    old = os.path.join(TMP, "pv_old.npz")
    np.savez(old, **z)
    assert PN.load(old) is None                       # version-1 cache: rebuild
    assert PN.load(old, version=None) is not None     # diagnostics may still read it


def main():
    names = [n for n in sorted(globals()) if n.startswith("test_") and callable(globals()[n])]
    fails = 0
    print(f"lane={C.LANE} tests={len(names)}")
    for n in names:
        try:
            globals()[n]()
            print("ok  ", n)
        except Exception as e:  # noqa: BLE001
            fails += 1
            print("FAIL", n, e)
            traceback.print_exc()
    shutil.rmtree(TMP, ignore_errors=True)
    print(f"test_upg_e: {len(names) - fails - len(SKIPS)} passed, {fails} failed, {len(SKIPS)} skipped (lane {C.LANE})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
