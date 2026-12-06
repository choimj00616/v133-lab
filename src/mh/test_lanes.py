"""Lane tests for the 5-TF research lab (synthetic + read-only data checks, no network).

  cd /opt/v133_evo/src && MH_TF=4h /opt/v133_evo/venv/bin/python -m mh.test_lanes
  (also runs under MH_TF=1h|1d|15m|5m; lane-only tests skip themselves)

Deliberately pytest-free: the production venv has no pytest and the suite must run there.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP = tempfile.mkdtemp(prefix="mh_lane_test_")
os.environ.setdefault("MH_DB", os.path.join(TMP, "mh.sqlite"))
os.environ.setdefault("MH_STATE_DIR", TMP)
os.makedirs(os.environ["MH_STATE_DIR"], exist_ok=True)

from mh import backtest as B  # noqa: E402
from mh import db as D  # noqa: E402
from mh import feats as F  # noqa: E402
from mh import genome as G  # noqa: E402
from mh import mhconfig as C  # noqa: E402
from mh import panel as PN  # noqa: E402
from mh import validate as V  # noqa: E402

BAR = C.BAR_MS
SKIPS = []


def skip(msg):
    SKIPS.append(msg)
    print("  skip:", msg)


def test_lane_declared():
    assert C.LANE in C.LANES
    assert abs(C.BAR_HOURS * 3_600_000 - C.BAR_MS) < 1
    assert C.BARS_PER_DAY == int(round(24 / C.BAR_HOURS))
    assert C.BARS_PER_YEAR == int(round(365 * 24 / C.BAR_HOURS))
    assert C.MIN_LISTED_DAYS * C.BARS_PER_DAY >= 30


def test_windows_are_declared_in_hours():
    assert F.WINDOWS == tuple(C.bars(h) for h in (12, 24, 72, 168, 336, 720))
    # WP-J J5 (2026-11-22): new genomes rebalance every 24 h or 72 h (was 4, 8, 24, 72 h); the
    # pre-WP-J space is kept as REBAL_HOURS_V1 and is still declared in hours
    assert G.REBAL_HOURS == (24, 72) and G.REBAL_HOURS_V1 == (4, 8, 24, 72)
    assert G.BOOK_SPACE["rebal"] == tuple(sorted({C.bars(h) for h in G.REBAL_HOURS}))
    # every window is a positive integer and monotone in the horizon
    assert all(isinstance(w, int) and w >= 1 for w in F.WINDOWS)
    assert list(F.WINDOWS) == sorted(F.WINDOWS)


def test_4h_constants_frozen():
    """The 4 h lane must reproduce the historical integers bit for bit."""
    if C.LANE != "4h":
        return skip("frozen 4h lane only")
    assert C.BAR_HOURS == 4.0 and C.BARS_PER_YEAR == 2190 and C.BARS_PER_DAY == 6
    assert C.WARM == 420 and C.HOLD_BARS == 720
    assert C.bars(720) == 180 and C.bars(2160) == 540 and C.bars(168) == 42
    assert C.SHIFT_LO == 540 and C.SHIFT_HI == 3285 and C.SHIFT_MIN == 300
    assert C.NOVELTY_MIN_OVERLAP == 1000
    assert C.EXEC_MS == 3_600_000 and C.DAILY_SR is False
    assert G.BOOK_SPACE["rebal"] == (6, 18)                    # WP-J J5: 24 h, 72 h (was (1, 2, 6, 18))
    assert tuple(sorted({C.bars(h) for h in G.REBAL_HOURS_V1})) == (1, 2, 6, 18)   # historical integers
    assert G.BOOK_SPACE["univ"] == (30, 50, 100, 150)
    assert G.ML_HORIZONS == (1, 6, 18)
    assert G.ML_TRAIN == (1080, 2190, 4380) and G.ML_RETRAIN == (90, 180, 360)
    assert G.HOLD_SPACE == (6, 18, 42)
    assert C.GATE_LIMIT == 3 and C.GATE_KINDS == ("gp", "carry", "ml")
    assert C.ALLOW_CARRY and C.ALLOW_ML and C.SERIES_DAILY is False
    assert C.NULL_FAIL_CLOSED is False


def test_key_lane_prefix():
    book = {"rebal": 1, "q": 0.2, "wmode": "rank", "neutral": "dollar", "invvol": False,
            "smooth": 0.0, "univ": 100, "vt": False, "gate": None, "gate_q": 0.75, "phase": 0}
    g = {"kind": "gp", "expr": ["f", "ret_42"], "book": book}
    s = "gp|ret_42|" + json.dumps(book, sort_keys=True)
    if C.LANE != "4h":
        s = C.LANE + "|" + s
    assert G.key(g) == hashlib.sha1(s.encode()).hexdigest()[:16]


def test_sub_lanes_forbid_carry_and_ml():
    if C.ALLOW_CARRY:
        return skip("carry lane")
    rng = __import__("random").Random(0)
    kinds = set()
    for _ in range(200):
        kinds.add(G.rand_genome(rng, "carry")["kind"])
    assert "carry" not in kinds and "ml" not in kinds, kinds
    assert all(g["kind"] != "carry" for _i, g in G.seeds())


def test_daily_return_unit():
    if not C.DAILY_SR:
        return skip("4 h keeps bar units")
    rng = np.random.default_rng(0)
    n = C.BARS_PER_DAY * 200
    x = rng.normal(0, 1e-3, n)
    s = {"net": x, "turn": np.zeros(n), "expo": np.ones(n), "gross": x, "fund": np.zeros(n),
         "cost": np.zeros(n)}
    m = B.metrics(s, 0, n)
    assert m["n"] == n and m["n_unit"] == 200
    assert abs(m["sr"] - m["sr_bar"] * np.sqrt(365.0)) < 1e-9
    assert len(B.ret_unit(x)) == 200
    assert 0.0 <= V.dsr(B.ret_unit(x), 1000, 1e-4) <= 1.0
    # 2-D placebo block aggregates on the bar axis
    assert B.ret_unit(np.zeros((3, n))).shape == (3, 200)


def test_shift_null_fails_closed_on_short_window():
    if not C.NULL_FAIL_CLOSED:
        return skip("4 h keeps the original time-shift null")
    T = max(100, C.SHIFT_LO + C.SHIFT_MIN - 100)   # no shift leaves the required overlap
    N = 6
    p = _panel(T, N)
    w = np.zeros((T, N), np.float32)
    w[::max(1, C.BARS_PER_DAY), 0] = 1.0
    assert V.shift_null_p(w, p, 0, T, 0.5) == 1.0


def _panel(T, N):
    rng = np.random.default_rng(3)
    close = np.exp(np.cumsum(rng.normal(0, 1e-3, (T, N)), 0)).astype(np.float32)
    xret = np.full((T, N), np.nan, np.float32)
    xret[1:] = close[1:] / close[:-1] - 1
    a = {"close": close, "high": close * 1.01, "low": close * 0.99,
         "turnover": np.full((T, N), 1e7, np.float32), "rv": np.full((T, N), 1e-4, np.float32),
         "xpx": close, "xret": xret, "fund": np.zeros((T, N), np.float32),
         "fund_last": np.full((T, N), 1e-4, np.float32), "oi": np.full((T, N), 1e6, np.float32),
         "prem": np.zeros((T, N), np.float32)}
    ts = (np.arange(T, dtype=np.int64) + 1) * BAR + 1_600_000_000_000 // BAR * BAR
    rank = np.tile(np.arange(N, dtype=np.int32), (T, 1))
    age = np.tile((np.arange(T, dtype=np.int32) + 10_000)[:, None], (1, N))
    syms = ["BTCUSDT"] + [f"L{i}USDT" for i in range(1, N)]
    sf = np.full(N, int(ts[0]) - 30 * 86_400_000, np.int64)
    return PN.Panel(ts, syms, a, rank, age, spot_first_ms=sf)


def test_trial_ledger_survives_pruning():
    """N must not fall when rows are pruned: garbage collection may never lower the hurdle."""
    d = tempfile.mkdtemp(prefix="mh_ledger_")
    con = D.connect(os.path.join(d, "x.sqlite"))
    for i in range(20):
        D.insert(con, {"key": f"k{i}", "island": "free", "kind": "gp", "gen": 1,
                       "created_ts": D.now() - 30 * 86400, "fidelity": 2 if i < 5 else 1,
                       "fitness": 0.1 * i, "sr_bar": 0.01 * (i + 1), "status": "evaluated",
                       "lane": C.LANE})
    con.commit()
    n0, _v = D.trial_stats(con, lane=C.LANE)
    D.ledger_add(con, C.LANE, 2, 100, 40, [0.01, 0.02])
    n1, _v = D.trial_stats(con, lane=C.LANE)
    assert n1 >= n0 and n1 >= 100          # N counts evaluated keys, never below the archive
    D.seen(con, ["pruned_key"])
    con.commit()
    D.prune(con, f1_days=0, f2_days=0)
    n2, _v = D.trial_stats(con, lane=C.LANE)
    assert n2 == n1, f"pruning changed N: {n2} != {n1}"
    assert "pruned_key" in D.known_keys(con)
    con.close()
    shutil.rmtree(d, ignore_errors=True)


def test_trial_stats_divides_by_summed_count():
    """(a) 2026-11-17: the ledger sums are stage-1 sums, so the DSR variance must divide by
    how many values were actually summed (``sr_n``).  Two ways to get it wrong, both pinned
    here:

    * ``SUM(n2)`` (the old rule) mixed populations: with a large stage-1 mean and a small
      spread the quotient went negative, ``trial_stats`` returned None and the whole lane's
      gate failed closed for good (gen 42 1h, gate_log 229-254).
    * counting the migration seed row at all.  That row sums the ``sr_bar`` of fidelity-2 rows
      - stage-2 SRs of the top ~35 % keys - so it belongs to a different population and is
      stored with ``sr_n = 0`` (excluded from the variance, still counted in N).  On the real
      4 h lane including it would lower the variance by 12 % (4.113e-04 vs 4.661e-04).

    Rows below are the shape of the real lanes; the seed row is the shape of migrate().
    """
    d = tempfile.mkdtemp(prefix="mh_var_")
    con = D.connect(os.path.join(d, "x.sqlite"))
    rng = np.random.default_rng(7)
    # stage 1: 200 keys per cycle with a small spread around a clearly positive mean SR
    for gen in (1, 2):
        srs = (0.100 + 0.010 * rng.standard_normal(200)).tolist()
        D.ledger_add(con, C.LANE, gen, len(srs), 20, srs)      # only 20/200 reach fidelity 2
    n, var = D.trial_stats(con, lane=C.LANE)
    s, s2, n1, n2, nsum = con.execute(
        "SELECT SUM(sum_sr), SUM(sum_sr2), SUM(n1), SUM(n2), SUM(sr_n) FROM trial_ledger WHERE lane=?",
        (C.LANE,)).fetchone()
    assert nsum == n1 == 400, (nsum, n1)                       # ledger_add records len(sr)
    ref = (s2 / n1 - (s / n1) ** 2) * n1 / max(1, n1 - 1)
    assert var is not None and var > 0, f"var must survive: {var}"
    assert abs(var - ref) <= 1e-12 + 1e-6 * ref, (var, ref)
    old = s2 / n2 - (s / n2) ** 2                      # the retired SUM(n2) rule, same rows
    assert old < 0, f"n2 rule should be negative here (that was the bug): {old}"
    assert n >= n1                                     # N still counts every evaluated key

    # migration seed shape: n1 = every archived key, sums = stage-2 SRs, sr_n = 0 -> excluded
    seed_n1, seed_n = 10_000, 500
    con.execute("INSERT INTO trial_ledger (lane, gen, ts, n1, n2, n_trials, n_rows, sum_sr, "
                "sum_sr2, sr_n) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (C.LANE, 0, 0, seed_n1, seed_n, seed_n1, seed_n1, seed_n * 0.05,
                 seed_n * 0.05 ** 2, 0))
    con.commit()
    n2_, var2 = D.trial_stats(con, lane=C.LANE)
    assert var2 is not None and abs(var2 - var) <= 1e-15, (var, var2)   # seed row ignored
    nd, s, s2 = con.execute("SELECT SUM(COALESCE(sr_n,n1)), SUM(sum_sr), SUM(sum_sr2) "
                            "FROM trial_ledger WHERE lane=? AND COALESCE(sr_n,n1) > 0",
                            (C.LANE,)).fetchone()
    assert nd == n1, (nd, n1)
    ref2 = (s2 / nd - (s / nd) ** 2) * nd / max(1, nd - 1)
    assert abs(var2 - ref2) <= 1e-12 + 1e-6 * ref2, (var2, ref2)
    incl = (s2 + seed_n * 0.05 ** 2) / (nd + seed_n) - ((s + seed_n * 0.05) / (nd + seed_n)) ** 2
    assert abs(incl - ref2) > 0.15 * ref2, f"including the seed row must bite: {incl} vs {ref2}"
    con.close()
    shutil.rmtree(d, ignore_errors=True)


def test_roundrobin_wheel_matches_weights():
    """2026-11-16 21:00 재편: 15m/5m 는 GP 레인에서 빠지고 오버레이 job 이 wheel 에 들어온다."""
    from mh import roundrobin as R
    w = R.wheel()
    lanes = [n for k, n in w if k == "lane"]
    ovl = [n for k, n in w if k == "ovl"]
    total = sum(C.LANES[l]["weight"] for l in R.ORDER if C.LANES[l]["weight"] > 0) \
        + sum(d["weight"] for d in C.OVERLAYS.values() if d["weight"] > 0)
    assert len(w) == total
    for lane in R.ORDER:
        assert lanes.count(lane) == C.LANES[lane]["weight"], lane
    for name, d in C.OVERLAYS.items():
        assert ovl.count(name) == d["weight"], name
    assert ("lane", "4h") == w[0]
    assert C.LANES["5m"]["weight"] == 0 and C.LANES["15m"]["weight"] == 0


def test_native_panel_grid():
    if C.BAR_HOURS >= 1:
        return skip("native 5m/15m grid")
    p = PN.build(symbols=["BTCUSDT"], verbose=True, univ=None)
    if p.T < 10:
        return skip("no native history stored yet")
    step = np.diff(p.ts)
    assert np.all(step % BAR == 0)
    assert np.median(step) == BAR
    assert p.ts[0] % BAR == 0


def test_panel_4h_bitexact_against_cache():
    """A rebuild must reproduce the shipped 4 h panel on the common prefix (bit identical)."""
    if C.LANE != "4h":
        return skip("4h regression only")
    master = os.path.join(C.HIST_DIR, "panel_4h.npz")
    if not os.path.exists(master):
        return skip("no panel_4h.npz")
    z = np.load(master, allow_pickle=False)
    old_ts = z["ts"]
    old_syms = [str(s) for s in z["symbols"]]
    p = PN.build(univ=None)
    common = min(len(old_ts), p.T)
    assert np.array_equal(np.asarray(p.ts[:common]), old_ts[:common]), "4h bar ends moved"
    idx = {s: i for i, s in enumerate(p.symbols)}
    checked = 0
    for j, s in enumerate(old_syms):
        if s not in idx:
            continue
        for f in ("close", "xpx", "xret", "fund", "turnover", "rv"):
            a = np.nan_to_num(z[f"a_{f}"][:common, j], nan=-9e9)
            b = np.nan_to_num(p.a[f][:common, idx[s]], nan=-9e9)
            assert np.array_equal(a, b), (s, f)
        checked += 1
    assert checked > 100, checked


def test_resample_native_to_60m():
    """5m/15m -> 1h must reproduce the stored 1 h bars (audit, design §3-3)."""
    import pandas as pd
    src = f"kline_{int(round(60 * C.BAR_HOURS))}" if C.BAR_HOURS < 1 else None
    dirs = [d for d in ("kline_5", "kline_15") if os.path.isdir(os.path.join(C.HIST_DIR, d))]
    if not dirs:
        return skip("no native history")
    ok = 0
    for d in dirs:
        for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
            f5 = os.path.join(C.HIST_DIR, d, f"{s}.parquet")
            f60 = os.path.join(C.HIST_DIR, "kline_60", f"{s}.parquet")
            if not (os.path.exists(f5) and os.path.exists(f60)):
                continue
            a = pd.read_parquet(f5)
            b = pd.read_parquet(f60)
            a = a[a.ts >= b.ts.min()]
            g = a.set_index(pd.to_datetime(a.ts, unit="ms")).resample(
                "60min", label="left", closed="left").agg(
                {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            g = g.dropna(subset=["open"])
            g["ts_r"] = (g.index.astype("int64") // 10**6).values
            g = g.reset_index(drop=True)
            m = b.merge(g, left_on="ts", right_on="ts_r", suffixes=("_60", "_r"))
            if len(m) < 100:
                continue
            for c in ("open", "high", "low"):
                rel = (m[f"{c}_60"] - m[f"{c}_r"]).abs().max() / max(1e-12, m[f"{c}_60"].abs().max())
                assert rel < 1e-6, (d, s, c, rel)
            vrel = ((m["volume_60"] - m["volume_r"]).abs().sum() + 1e-12) / (m["volume_60"].abs().sum() + 1e-12)
            assert vrel < 1e-3, (d, s, "volume", vrel)
            ok += 1
    if ok == 0:
        return skip("not enough overlapping history for the resample audit")


def main():
    names = [n for n in sorted(globals()) if n.startswith("test_") and callable(globals()[n])]
    fails = 0
    print(f"lane={C.LANE} bar={C.BAR_HOURS}h bars/day={C.BARS_PER_DAY} tests={len(names)}")
    for n in names:
        try:
            globals()[n]()
            print("ok  ", n)
        except Exception as e:  # noqa: BLE001
            fails += 1
            print("FAIL", n, e)
            traceback.print_exc()
    print(f"failures: {fails}  skips: {len(SKIPS)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
