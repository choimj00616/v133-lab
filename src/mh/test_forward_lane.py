"""Forward-lane tests (WP-K) - synthetic data only, no network, no server data.

  cd src && python -B -m mh.test_forward_lane          (exit 0 = pass, one summary line)

All DB / state / report paths point at a temp dir.  The fixture panel has dispersed, time-varying
funding, turnover, ranges and an interior price gap plus a delisting, so funding / size books hold
real positions (a constant-funding fixture would give all-zero books and vacuous parity checks).
"""
import copy
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP = tempfile.mkdtemp(prefix="mh_fwd_")
os.environ["MH_DB"] = os.path.join(TMP, "mh.sqlite")
os.environ["MH_PANEL"] = os.path.join(TMP, "panel.npz")
os.environ["MH_STATE_DIR"] = os.path.join(TMP, "state")
os.makedirs(os.environ["MH_STATE_DIR"], exist_ok=True)
for _k in ("MH_FORWARD_DB", "MH_FORWARD_STATE_DIR", "MH_FORWARD_REPORT_DIR"):
    os.environ.pop(_k, None)

from mh import backtest as B  # noqa: E402
from mh import forward_lane as FL  # noqa: E402
from mh import mhconfig as C  # noqa: E402
from mh import panel as PN  # noqa: E402
from mh import paper as P  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DRAFT = os.path.join(REPO, "docs", "prereg", "FORWARD_LANE_SPEC_DRAFT.json")
DAY = 86_400_000
BAR = int(C.BAR_MS)
END_MS = 1795737600000              # 2026-11-27 00:00 UTC (synthetic clock; freeze/run get now_ms explicitly)
SKIPS = []
warnings.filterwarnings("ignore", category=RuntimeWarning)       # nanmean of empty cross-sections
B.set_fill_state({"usable": False, "own": {}, "table": None, "edges": [], "stamp": "test-off"})


# ------------------------------------------------------------------ fixtures
_PANELS = {}


def rich_panel(days=330, N=60, seed=11, end_ms=END_MS):
    """Random-walk panel with dispersed persistent funding, lognormal time-varying turnover
    (liq_rank from its trailing 30-day mean), name-specific ranges, an interior price gap
    (name 7, 5 days) and a delisting (name 9: no price for the last 10 days)."""
    key = (days, N, seed, end_ms)
    if key in _PANELS:
        return _PANELS[key]
    rng = np.random.default_rng(seed)
    T = int(days * C.BARS_PER_DAY)
    mkt = rng.normal(0, 0.008, T)
    beta = rng.uniform(0.6, 1.4, N)
    r = beta[None, :] * mkt[:, None] + rng.normal(0, 0.012, (T, N)) * rng.uniform(0.6, 1.6, N)[None, :]
    lp = np.cumsum(r, 0) + rng.normal(3, 1, N)[None, :]
    close = np.exp(lp)
    base = np.exp(rng.normal(16.0, 1.2, N))
    turn = base[None, :] * np.exp(rng.normal(0, 0.35, (T, N)))
    mu = rng.normal(0.5e-4, 1.0e-4, N)
    fund = np.zeros((T, N))
    fund[0] = mu
    for t in range(1, T):
        fund[t] = mu + 0.97 * (fund[t - 1] - mu) + rng.normal(0, 2e-5, N)
    rng_w = rng.uniform(0.004, 0.03, N)
    high = close * (1 + np.abs(rng.normal(0, 1, (T, N))) * rng_w[None, :])
    low = close * (1 - np.abs(rng.normal(0, 1, (T, N))) * rng_w[None, :] * 0.9)
    for a in (close, high, low, turn):
        a[T // 2:T // 2 + 5 * C.BARS_PER_DAY, 7] = np.nan            # interior gap, 5 days
        a[T - 10 * C.BARS_PER_DAY:, 9] = np.nan                       # delisted: no price, last 10 days
    xret = np.full((T, N), np.nan)
    xret[1:] = close[1:] / close[:-1] - 1
    fsig = np.full((T, N), np.nan)
    fsig[1:] = fund[:-1]
    import pandas as pd
    liq = pd.DataFrame(turn).rolling(C.bars_days(30), min_periods=10).mean().to_numpy()
    rank = PN._rank_min(liq).astype(np.int32)
    a = {"close": close, "high": high, "low": low, "turnover": np.nan_to_num(turn),
         "rv": np.nan_to_num(np.diff(np.log(close), axis=0, prepend=np.nan) ** 2), "xpx": close.copy(),
         "xret": xret, "fund": np.nan_to_num(fund), "fund_last": fsig, "fund_sig": fsig,
         "oi": np.full((T, N), 1e6), "prem": rng.normal(0, 2e-4, (T, N))}
    a = {k: np.asarray(v, np.float32) for k, v in a.items()}
    end = int(end_ms) // BAR * BAR
    ts = end - (T - 1 - np.arange(T, dtype=np.int64)) * BAR
    age = np.tile(np.arange(T, dtype=np.int32)[:, None] + 10_000, (1, N))
    syms = ["BTCUSDT"] + [f"S{i:02d}USDT" for i in range(1, N)]
    sf = np.full(N, int(ts[0]) - 30 * DAY, np.int64)
    p = PN.Panel(ts, syms, a, rank, age, spot_first_ms=sf)
    _PANELS[key] = p
    return p


def sliced(p, end_ms):
    """Rows whose execution price is known by ``end_ms`` (a panel 'as of' end_ms)."""
    k = int(np.searchsorted(p.ts + C.EXEC_MS, end_ms, side="right"))
    return p.slice(0, k)


def draft():
    with open(DRAFT, encoding="utf-8") as f:
        return json.load(f)


def reviewed_spec_file(spec=None, review=True):
    s = copy.deepcopy(spec or draft())
    if review:
        s["owner_review"] = {"name": "test owner", "date": "2026-11-22"}
    d = tempfile.mkdtemp(prefix="spec_", dir=TMP)
    path = os.path.join(d, "spec.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(s, f)
    return path


def fresh_lane():
    d = tempfile.mkdtemp(prefix="lane_", dir=TMP)
    os.environ["MH_FORWARD_STATE_DIR"] = os.path.join(d, "state")
    os.environ["MH_FORWARD_DB"] = os.path.join(d, "mh_forward.sqlite")
    os.environ["MH_FORWARD_REPORT_DIR"] = os.path.join(d, "reports")
    return d


def expect(exc, fn, *a, contains=None, **k):
    try:
        fn(*a, **k)
    except exc as e:  # noqa: BLE001
        if contains and contains not in str(e):
            raise AssertionError(f"{exc.__name__} raised but message lacks {contains!r}: {e}")
        return e
    raise AssertionError(f"{exc.__name__} not raised")


FREEZE_MS = END_MS - 60 * DAY + 5 * 3_600_000          # mid-panel, 05:00 UTC


def frozen_lane(spec=None):
    """Fresh lane with the (reviewed) spec frozen at FREEZE_MS on the panel as of FREEZE_MS."""
    fresh_lane()
    p = rich_panel()
    res = FL.freeze(reviewed_spec_file(spec), apply=True, panel=sliced(p, FREEZE_MS),
                    now_ms=FREEZE_MS, wall_ms=FREEZE_MS)
    return res, p


# ------------------------------------------------------------------ spec validation
def test_spec_validation_failures():
    base = draft()
    FL.validate_spec(base)

    def bad(mut, contains):
        s = copy.deepcopy(base)
        mut(s)
        expect(FL.SpecError, FL.validate_spec, s, contains=contains)

    def four(s):
        s["hypotheses"] = [dict(copy.deepcopy(s["hypotheses"][0]), id=f"H{i}") for i in range(4)]
    bad(four, "1..3")
    bad(lambda s: s["hypotheses"][0]["components"][0].update(weight=0.3), "sum to 1")
    bad(lambda s: s["looks"][0].update(alpha_share=0.2), "alpha shares must sum to 1")
    deep = ["f", "ret_84"]
    for _ in range(12):
        deep = ["neg", deep]
    bad(lambda s: s["hypotheses"][0]["components"][1]["genome"].update(expr=deep), "13 nodes")
    bad(lambda s: s["hypotheses"][0]["components"][1]["genome"]["book"].update(rebal=2), "< 24.0 h")
    bad(lambda s: s["hypotheses"][0]["components"][1]["genome"]["book"].update(univ=200), "univ")
    bad(lambda s: s["hypotheses"][0]["components"][1]["genome"].update(expr=["f", "fund_99"]), "unknown terminal")
    bad(lambda s: s["hypotheses"][0]["components"][1]["genome"]["book"].pop("smooth"), "book keys")
    bad(lambda s: s["test"].update(size_margin=1.0), "test rule")
    bad(lambda s: s["hypotheses"][0]["components"][1]["genome"].update(kind="ml"), "kind")
    bad(lambda s: s.update(alpha=0.10), "alpha")
    bad(lambda s: s["hypotheses"][0].update(combine="max"), "equal_weight")

    def mixed(s):
        h2 = dict(copy.deepcopy(s["hypotheses"][0]), id="B2", lane="1d")
        s["hypotheses"].append(h2)
    bad(mixed, "one lane")
    # every genome must evaluate on the panel
    s = copy.deepcopy(base)
    s["hypotheses"][0]["components"][1]["genome"]["expr"] = ["f", "ret_84"]
    p = rich_panel()
    FL.validate_spec(s, panel=p)


def test_draft_components_hold_positions_and_pay_costs():
    s = draft()
    p = rich_panel()
    FL.validate_spec(s, panel=p)
    assert len(s["hypotheses"]) == 1 and s["draft"] is True and s["freeze_ms"] is None
    lo = p.T // 2
    for c in s["hypotheses"][0]["components"]:
        g = c["genome"]
        assert g["book"]["univ"] == 50 and g["book"]["q"] == 0.2 and g["book"]["rebal"] * C.BAR_HOURS == 72
        out, w = B.run(g, p)
        held = (np.abs(w[lo:]) > 1e-9).sum(1)
        assert held.mean() >= 10, (c["id"], held.mean())
        assert out["cost"][lo:].sum() < 0 and abs(out["fund"][lo:].sum()) > 0, c["id"]


# ------------------------------------------------------------------ freeze
def test_freeze_rules():
    fresh_lane()
    p = rich_panel()
    pf = sliced(p, FREEZE_MS)
    # owner review is required
    expect(FL.SpecError, FL.freeze, reviewed_spec_file(review=False), apply=True,
           panel=pf, now_ms=FREEZE_MS, wall_ms=FREEZE_MS, contains="owner_review")
    spec_path = reviewed_spec_file()
    # data inside the test window already exists -> refused
    expect(FL.SpecError, FL.freeze, spec_path, apply=True, panel=p, now_ms=FREEZE_MS, wall_ms=FREEZE_MS,
           contains="test window")
    # back-dating refused
    expect(FL.SpecError, FL.freeze, spec_path, apply=True, panel=pf, now_ms=FREEZE_MS,
           wall_ms=FREEZE_MS + 2 * 3_600_000, contains="back-dated")
    # dry run writes nothing
    res = FL.freeze(spec_path, apply=False, panel=pf, now_ms=FREEZE_MS, wall_ms=FREEZE_MS)
    jpath, hpath = FL.frozen_paths()
    assert not os.path.exists(jpath) and not os.path.exists(hpath)
    con = FL.connect()
    assert con.execute("SELECT COUNT(*) FROM spec").fetchone()[0] == 0
    # apply: store row + state copy agree, hash = sha256 of the canonical bytes
    res2 = FL.freeze(spec_path, apply=True, panel=pf, now_ms=FREEZE_MS, wall_ms=FREEZE_MS)
    assert res2["spec_hash"] == res["spec_hash"]
    with open(jpath, "rb") as f:
        body = f.read()
    assert FL.sha256_hex(body) == res2["spec_hash"]
    spec, h, gen = FL.active_spec(con)
    assert h == res2["spec_hash"] and gen == 1 and spec["draft"] is False
    assert spec["freeze_ms"] == FREEZE_MS and spec["panel_version"] == PN.PANEL_VERSION
    assert spec["markers"]["cost"]["perp_side"] == B.PERP and spec["cost_version"] == spec["markers"]["cost_version"]
    # input spec with freeze_ms already set is refused
    s = draft()
    s["freeze_ms"] = 1
    expect(FL.SpecError, FL.freeze, reviewed_spec_file(s), apply=True, panel=pf, now_ms=FREEZE_MS,
           wall_ms=FREEZE_MS, contains="freeze_ms")
    # second freeze while open -> refused (no additions, no edits)
    expect(FL.SpecError, FL.freeze, spec_path, apply=True, panel=pf, now_ms=FREEZE_MS + 3_600_000,
           wall_ms=FREEZE_MS + 3_600_000, contains="still open")
    # close (irreversible) -> a new generation is allowed and the lifetime bound accumulates
    expect(FL.SpecError, FL.close, "", apply=True, con=con)
    FL.close("test: replace", apply=True, con=con)
    assert FL.hyp_status(con, h, spec) == {"B1": "closed"}
    later = FREEZE_MS + 2 * DAY
    res3 = FL.freeze(spec_path, apply=True, panel=sliced(p, later), now_ms=later, wall_ms=later)
    assert res3["generation"] == 2 and abs(res3["lifetime_alpha_after"] - 0.10) < 1e-12
    assert FL.lifetime_alpha(con)[:2] == (0.1, 2) or abs(FL.lifetime_alpha(con)[0] - 0.1) < 1e-12
    con.close()


def test_edited_or_missing_state_fails_closed():
    res, p = frozen_lane()
    jpath, hpath = FL.frozen_paths()
    con = FL.connect()
    # edit one byte of the frozen copy -> every command fails closed
    with open(jpath, "rb") as f:
        body = f.read()
    with open(jpath, "wb") as f:
        f.write(body.replace(b'"alpha":0.05', b'"alpha":0.04'))
    expect(FL.IntegrityError, FL.active_spec, con, contains="edited")
    expect(FL.IntegrityError, FL.run, apply=True, panel=p, now_ms=END_MS, con=con)
    expect(FL.IntegrityError, FL.judge, apply=True, now_ms=END_MS, con=con)
    expect(FL.IntegrityError, FL.export_state, apply=True, con=con)          # never overwrites a differing copy
    # missing copy: fail closed until restored from the store (authority)
    os.remove(jpath)
    expect(FL.IntegrityError, FL.active_spec, con, contains="missing")
    FL.export_state(apply=True, con=con)
    assert FL.active_spec(con)[1] == res["spec_hash"]
    # the store is append-only (triggers)
    for sql in ("UPDATE spec SET alpha=0.5", "DELETE FROM spec", "UPDATE spec SET canonical='{}'"):
        expect(sqlite3.DatabaseError, con.execute, sql, contains="append-only")
    con.close()
    # a state copy without a store row is not a frozen spec and blocks a re-freeze
    os.environ["MH_FORWARD_DB"] = os.path.join(tempfile.mkdtemp(dir=TMP), "empty.sqlite")
    con2 = FL.connect()
    expect(FL.IntegrityError, FL.active_spec, con2, contains="no frozen spec")
    con2.close()


# ------------------------------------------------------------------ tracking
def test_run_records_post_freeze_days_append_only():
    res, p = frozen_lane()
    d0 = FL.first_day(FREEZE_MS)
    con = FL.connect()
    dry = FL.run(apply=False, panel=p, now_ms=END_MS + DAY, con=con)
    assert dry["new_days"] > 0 and con.execute("SELECT COUNT(*) FROM daily").fetchone()[0] == 0
    out = FL.run(apply=True, panel=p, now_ms=END_MS + DAY, con=con)
    assert out["new_days"] == dry["new_days"] and out["restated"] == 0, out
    rows = [dict(r) for r in con.execute("SELECT * FROM daily WHERE comp_id=? ORDER BY day", (FL.BUNDLE,))]
    days = [r["day"] for r in rows]
    assert days[0] == d0 and days == list(range(d0, d0 + len(days))), (days[:3], d0)
    # every counted bar's return interval starts after the freeze
    first_ts = d0 * DAY
    t = int(np.searchsorted(p.ts, first_ts))
    assert int(p.ts[t - 1]) + C.EXEC_MS >= FREEZE_MS and int(p.ts[t - 1]) >= FREEZE_MS
    # last day: the panel ends 00:00 END_MS, so the final UTC day before END is complete
    assert days[-1] == END_MS // DAY - 1, (FL.day_str(days[-1]), FL.day_str(END_MS // DAY))
    # bundle = weighted sum of components, stored per day with btc return and markers
    spec = FL.active_spec(con)[0]
    comps = spec["hypotheses"][0]["components"]
    for r in rows[:5]:
        tot = sum(c["weight"] * con.execute("SELECT net FROM daily WHERE comp_id=? AND day=?",
                                            (c["id"], r["day"])).fetchone()[0] for c in comps)
        assert abs(tot - r["net"]) < 1e-12
        assert r["panel_version"] == PN.PANEL_VERSION and r["cost_version"] == spec["cost_version"]
        assert r["btc_ret"] is not None and r["kind"] == "ok" and r["n_bars"] == C.BARS_PER_DAY
    # second run on the same data: nothing new, nothing restated, nothing rewritten
    again = FL.run(apply=True, panel=p, now_ms=END_MS + DAY, con=con)
    assert again["new_rows"] == 0 and again["restated"] == 0, again
    # a later panel adds only the new days
    con.close()


def test_restated_day_keeps_original():
    res, p = frozen_lane()
    con = FL.connect()
    FL.run(apply=True, panel=p, now_ms=END_MS + DAY, con=con)
    d0 = FL.first_day(FREEZE_MS)
    day = d0 + 10
    orig = {r["comp_id"]: r["net"] for r in con.execute("SELECT comp_id, net FROM daily WHERE day=?", (day,))}
    # the exchange 'revises' two bars of that day for every name (data change after recording)
    a = {k: v.copy() for k, v in p.a.items()}
    rows_ = np.nonzero(FL.bar_day(p.ts) == day)[0][:2]
    a["xret"][np.ix_(rows_, np.arange(0, p.N, 2))] += np.float32(0.01)   # name-specific (a uniform shift nets out)
    q = PN.Panel(p.ts, p.symbols, a, p.liq_rank, p.age_bars, spot_first_ms=p.spot_first_ms)
    out = FL.run(apply=True, panel=q, now_ms=END_MS + DAY, con=con)
    assert out["restated"] > 0 and "signal" in out["restated_parts"], out
    rr = con.execute("SELECT DISTINCT day FROM restated").fetchall()
    assert {r[0] for r in rr} == {day}, rr
    now = {r["comp_id"]: r["net"] for r in con.execute("SELECT comp_id, net FROM daily WHERE day=?", (day,))}
    assert now == orig                              # original kept, never rewritten
    st = FL.status(con, now_ms=END_MS + DAY)
    n_rs = st["hypotheses"]["B1"]["restated_rows"]
    assert n_rs > 0
    again = FL.run(apply=True, panel=q, now_ms=END_MS + DAY, con=con)       # same revised data again
    assert again["restated"] == 0, again                                   # written once, not every run
    assert FL.status(con, now_ms=END_MS + DAY)["hypotheses"]["B1"]["restated_rows"] == n_rs
    con.close()


def test_marker_mismatch_fails_closed():
    res, p = frozen_lane()
    con = FL.connect()
    keep = B.LIQ_COST_SLOPE_BPS
    try:
        B.LIQ_COST_SLOPE_BPS = keep + 1.0
        e = expect(FL.MarkerMismatch, FL.run, apply=True, panel=p, now_ms=END_MS, con=con, contains="cost")
        assert "evidence clock" in str(e) and "restart" in str(e)
    finally:
        B.LIQ_COST_SLOPE_BPS = keep
    keepv = PN.PANEL_VERSION
    try:
        PN.PANEL_VERSION = keepv + 1
        expect(FL.MarkerMismatch, FL.run, apply=True, panel=p, now_ms=END_MS, con=con, contains="panel_version")
    finally:
        PN.PANEL_VERSION = keepv
    keepp = B.PERP
    try:                                            # a cheaper cost is refused even before markers
        B.PERP = 5.0 / 1e4
        expect(FL.MarkerMismatch, FL.run, apply=True, panel=p, now_ms=END_MS, con=con)
        expect(FL.MarkerMismatch, FL.check_cost_floor)
    finally:
        B.PERP = keepp
    assert con.execute("SELECT COUNT(*) FROM daily").fetchone()[0] == 0
    assert FL.run(apply=True, panel=p, now_ms=END_MS, con=con)["new_days"] > 0     # restored -> runs
    con.close()


def test_cost_parity_with_backtest_and_paper():
    """The lane's component net over a window == backtest.run net over the same bars minus the
    paper entry cost of the standing book; == paper.plan_genome rows.  And the lane's cost is
    never below the flat 6.5 bps on the traded notional (guards against a cheaper path)."""
    p = rich_panel()
    freeze = FREEZE_MS
    d0 = FL.first_day(freeze)
    for c in draft()["hypotheses"][0]["components"]:
        g = c["genome"]
        days, btc, info = FL.component_days(g, p, freeze, END_MS + DAY)
        full = {d: e for d, e in days.items() if FL.day_complete(e)}
        lane = sum(e["net"] for e in full.values())
        lane_cost = sum(e["cost"] for e in full.values())
        lane_fund = sum(e["fund"] for e in full.values())
        s, w = B.run(g, p)
        dd = FL.bar_day(p.ts)
        sel = np.nonzero((dd >= d0) & np.isin(dd, list(full)))[0]
        t0 = int(sel[0])
        assert int(p.ts[t0 - 1]) >= freeze
        entry = P.entry_cost(g, w[t0 - 1], B.cost_matrix(p)[t0 - 1])
        assert entry > 0 and (np.abs(w[t0 - 1]) > 1e-9).sum() >= 10
        ref = float(s["net"][sel].sum()) - entry
        assert abs(lane - ref) < 1e-9, (c["id"], lane, ref)
        assert abs(lane_fund - float(s["fund"][sel].sum())) < 1e-9 and abs(lane_fund) > 0
        flat = -B.PERP * float(s["turn"][sel].sum()) - entry
        assert lane_cost <= flat + 1e-12, (c["id"], lane_cost, flat)
        assert lane_cost < 0
        pm = {"panel_version": PN.PANEL_VERSION, "panel_n": p.N, "panel_t": p.T, "refresh_ts": None,
              "refresh_fail": 0, "refresh_jobs": 0}
        real = PN.real_rows(p.a["turnover"], p.a["xret"])
        pl = P.plan_genome(g, s, w, p.ts, real, None, 0, d0 * DAY - 1, END_MS + DAY, p.symbols, pm, "k",
                           cm=B.cost_matrix(p))
        ref2 = sum(r[5] for r in pl["paper"] if int(FL.bar_day(r[1])) in full)
        assert abs(lane - ref2) < 1e-9
    # the delisting loss reaches the lane (name 9 stops trading inside the window)
    g = {"kind": "gp", "expr": ["neg", ["f", "fund_42"]],
         "book": dict(draft()["hypotheses"][0]["components"][0]["genome"]["book"], univ=150)}
    days, _b, _i = FL.component_days(g, p, freeze, END_MS + DAY)
    s, w = B.run(g, p)
    assert abs(sum(e["other"] for e in days.values()) - float(s["delist"][np.isin(FL.bar_day(p.ts), list(days))].sum())) < 1e-9


def test_day_kind_gap_rules():
    e_ok = {"n_bars": C.BARS_PER_DAY, "real_bars": C.BARS_PER_DAY}
    e_part = {"n_bars": C.BARS_PER_DAY, "real_bars": C.BARS_PER_DAY - 1}
    e_short = {"n_bars": C.BARS_PER_DAY - 1, "real_bars": C.BARS_PER_DAY - 1}
    d = 20000
    assert FL.day_kind(e_ok, d, (d + 1) * DAY) == "ok"
    assert FL.day_kind(e_short, d, (d + 30) * DAY) is None          # incomplete: wait
    assert FL.day_kind(e_part, d, (d + 2) * DAY) is None            # non-real, recent: wait
    assert FL.day_kind(e_part, d, (d + 1 + FL.GAP_GIVEUP_DAYS) * DAY + 1) == "gap"


# ------------------------------------------------------------------ judge
def _insert_days(con, h, rng, n, sr, btc_corr=0.0, skip=(), tracked=True):
    """Bundle rows for days d0..d0+n-1 with a planted daily SR (annual ``sr``); ``tracked`` also
    records a successful run whose data reaches 5 days past the last inserted day."""
    d0 = con.execute("SELECT d0 FROM spec WHERE spec_hash=?", (h,)).fetchone()[0]
    sd = 0.01
    x = rng.normal(sr / math.sqrt(365.0) * sd, sd, n)
    b = btc_corr * (x - x.mean()) / x.std() + math.sqrt(max(0.0, 1 - btc_corr ** 2)) * rng.normal(0, 1, n)
    rows = []
    for i in range(n):
        if i in skip:
            continue
        rows.append((h, "B1", FL.BUNDLE, d0 + i, float(x[i]), float(x[i]), 0.0, 0.0, 0.0, 0.0,
                     C.BARS_PER_DAY, C.BARS_PER_DAY, "ok", float(b[i]) * 0.02, 0, 0, PN.PANEL_VERSION, "x", 0))
    con.executemany("INSERT INTO daily VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    if tracked:
        con.execute("INSERT INTO runs VALUES (?,?,?,?,?)",
                    (0, h, "run", 1, json.dumps({"data_ts": (d0 + n + 5) * DAY})))
    con.commit()
    return d0


def test_look_evaluated_once_and_pass_triggers_nothing():
    res, p = frozen_lane()
    h = res["spec_hash"]
    con = FL.connect()
    d0 = _insert_days(con, h, np.random.default_rng(5), 365, sr=8.0)
    before = FL.judge(apply=True, now_ms=(d0 + 365 + 2) * DAY, con=con)          # inside the grace days
    assert before["looks"][0]["verdict"] is None and con.execute("SELECT COUNT(*) FROM verdict").fetchone()[0] == 0
    dry = FL.judge(apply=False, now_ms=(d0 + 368) * DAY, con=con)               # due, dry run: not evaluated
    assert dry["looks"][0]["verdict"] is None and "dry run" in dry["looks"][0]["note"]
    assert con.execute("SELECT COUNT(*) FROM verdict").fetchone()[0] == 0
    out = FL.judge(apply=True, now_ms=(d0 + 368) * DAY, con=con)
    v = out["looks"][0]
    assert v["verdict"] == "pass" and v["stats"]["n"] == 365 and v["stats"]["coverage"] == 1.0, v
    assert "triggers nothing" in v["stats"]["meaning"]
    assert out["status"] == {"B1": "passed"} and len(out["looks"]) == 1       # no later look after a pass
    # a second evaluation returns the stored verdict, even if the evaluator would now say otherwise
    flip = FL.judge(apply=True, now_ms=(d0 + 900) * DAY, con=con,
                    evaluator=lambda *a, **k: {"verdict": "fail"})
    assert flip["looks"][0]["verdict"] == "pass" and flip["looks"][0]["stored"] is True
    assert con.execute("SELECT COUNT(*) FROM verdict").fetchone()[0] == 1
    expect(sqlite3.DatabaseError, con.execute, "UPDATE verdict SET verdict='fail'", contains="append-only")
    rep = os.path.join(FL.report_dir(), "forward_judge_latest.md")
    assert os.path.exists(rep) and not os.path.abspath(rep).startswith(os.path.join(REPO, "reports"))
    # nothing outside the forward store was touched: no mh.sqlite, no genomes table anywhere
    assert not os.path.exists(os.environ["MH_DB"])
    # the passed spec is fully closed -> a new freeze is allowed
    st = FL.status(con, now_ms=(d0 + 368) * DAY)
    assert st["hypotheses"]["B1"]["status"] == "passed" and st["hypotheses"]["B1"]["next_look"] is None
    con.close()


def test_coverage_and_btc_checks_and_final_close():
    # coverage: 340 of 365 days recorded -> fail_coverage (recorded as not passed, never deferred)
    res, p = frozen_lane()
    con = FL.connect()
    d0 = _insert_days(con, res["spec_hash"], np.random.default_rng(6), 365, sr=8.0, skip=set(range(100, 125)))
    out = FL.judge(apply=True, now_ms=(d0 + 368) * DAY, con=con)
    assert out["looks"][0]["verdict"] == "fail_coverage", out["looks"][0]
    con.close()
    # BTC correlation above 0.30 -> fail even with a large t; final look closes the hypothesis
    res, p = frozen_lane()
    con = FL.connect()
    d0 = _insert_days(con, res["spec_hash"], np.random.default_rng(7), 730, sr=8.0, btc_corr=0.6)
    out = FL.judge(apply=True, now_ms=(d0 + 734) * DAY, con=con)
    vs = [lk["verdict"] for lk in out["looks"]]
    assert vs == ["fail", "fail"], out["looks"]
    assert out["looks"][0]["stats"]["checks"] == {"coverage": True, "t": True, "cum_ret": True, "btc_corr": False}
    assert out["status"] == {"B1": "closed"}
    con.close()


def test_status_running_t_is_labelled():
    res, p = frozen_lane()
    con = FL.connect()
    FL.run(apply=True, panel=p, now_ms=END_MS + DAY, con=con)
    st = FL.status(con, now_ms=END_MS + DAY)
    hb = st["hypotheses"]["B1"]
    assert st["spec_hash"] == res["spec_hash"] and st["days_elapsed"] > 0
    assert "running_t_NOT_A_VERDICT" in hb and hb["next_look"]["look"] == 0
    assert hb["next_look"]["due_utc"] == FL.day_str(FL.first_day(FREEZE_MS) + 365 + 3)
    assert os.path.exists(os.path.join(FL.state_dir(), "forward_status.json"))
    con.close()


def test_judge_waits_when_tracking_is_behind():
    res, p = frozen_lane()
    con = FL.connect()
    d0 = _insert_days(con, res["spec_hash"], np.random.default_rng(8), 300, sr=8.0, tracked=False)
    out = FL.judge(apply=True, now_ms=(d0 + 400) * DAY, con=con)          # due, but no run saw the data
    assert out["looks"][0]["verdict"] is None and "tracking behind" in out["looks"][0]["note"], out["looks"]
    assert con.execute("SELECT COUNT(*) FROM verdict").fetchone()[0] == 0
    con.close()


def test_cli_paths_load_panel_and_refresh_gate():
    """run(panel=None) / freeze(panel=None) through load_panel: PN.build is replaced by the fixture,
    the 4h paper status file decides fresh / stale / missing."""
    fresh_lane()
    p = rich_panel(end_ms=(int(time.time() * 1000) // DAY - 2) * DAY)   # ends before the real clock
    status_file = os.path.join(C.STATE_DIR, "mh_paper_status_4h.json")
    keep_build, keep_fill = PN.build, P.install_fill_state
    try:
        PN.build = lambda *a, **k: p
        P.install_fill_state = lambda panel, bt=None: ({"usable": False}, None)
        res = FL.freeze(reviewed_spec_file(), apply=True)          # real wall clock, panel ends before now
        assert res["generation"] == 1 and res["freeze_ms"] >= int(p.ts[-1]) + C.EXEC_MS
        if os.path.exists(status_file):
            os.remove(status_file)
        expect(RuntimeError, FL.run, apply=True, contains="no fresh")
        with open(status_file, "w") as f:
            json.dump({"refresh_ts": int(time.time()) - 13 * 3600, "refresh_failures": 0, "refresh_jobs": 100}, f)
        expect(RuntimeError, FL.run, apply=True, contains="no fresh")
        with open(status_file, "w") as f:
            json.dump({"refresh_ts": int(time.time()) - 600, "refresh_failures": 30, "refresh_jobs": 100}, f)
        expect(RuntimeError, FL.run, apply=True, contains="refresh gate")
        with open(status_file, "w") as f:
            json.dump({"refresh_ts": int(time.time()) - 600, "refresh_failures": 0, "refresh_jobs": 100}, f)
        out = FL.run(apply=True)
        assert out["new_rows"] == 0 and out["restated"] == 0     # panel ends before the freeze: no evidence yet
        rc = FL.main(["status"])
        assert rc == 0
    finally:
        PN.build, P.install_fill_state = keep_build, keep_fill
        if os.path.exists(status_file):
            os.remove(status_file)


# ------------------------------------------------------------------ statistics
def _ar1(rng, P_, n, rho, sd=0.01):
    e = rng.standard_normal((P_, n))
    x = np.empty_like(e)
    x[:, 0] = e[:, 0] / math.sqrt(1 - rho * rho)
    for t in range(1, n):
        x[:, t] = rho * x[:, t - 1] + e[:, t]
    return x * math.sqrt(1 - rho * rho) * sd


def _rate(gen, paths=20000, chunk=5000, seed=0):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(paths // chunk):
        X = gen(rng, chunk)
        btc = rng.standard_normal(X.shape)
        hits += int(FL.procedure_paths(X, btc)["any"].sum())
    return hits, paths


def test_null_false_pass_rate_iid_and_ar1():
    """No-edge paths through the whole two-look procedure: one-sided 95 % Clopper-Pearson upper
    bound of the false-pass rate <= 5 % (repo convention CALIBRATION_MAX_FP_UB)."""
    from mh import validate as V
    for name, gen in (("iid", lambda r, k: r.normal(0, 0.01, (k, 730))),
                      ("ar1_0.3", lambda r, k: _ar1(r, k, 730, 0.3))):
        x, n = _rate(gen, seed={"iid": 101, "ar1_0.3": 202}[name])
        ub = V.cp_upper(x, n)
        print(f"    null {name}: false-pass {x}/{n} = {x / n:.4f}, CP95 upper {ub:.4f}")
        assert ub <= 0.05, (name, x, n, ub)


def test_planted_edge_power_matches_table():
    """Planted iid edge: Monte-Carlo power of the whole procedure vs power_of() (normal
    approximation with the real critical values).  The MC sits ~1-2 pp below the approximation
    (estimated variance, min rule): allowance 3 SE + 0.03, and never far above."""
    rng = np.random.default_rng(42)
    for sr in (1.5, 2.0, 2.5):
        P_ = 4000
        X = rng.normal(sr / math.sqrt(365.0) * 0.01, 0.01, (P_, 730))
        mc = float(FL.procedure_paths(X, rng.standard_normal(X.shape))["any"].mean())
        pred = FL.power_of(sr)[1]
        se = math.sqrt(pred * (1 - pred) / P_)
        print(f"    SR {sr}: MC power {mc:.3f} vs table {pred:.3f} (SE {se:.3f})")
        assert pred - 3 * se - 0.03 <= mc <= pred + 3 * se + 0.005, (sr, mc, pred)


def test_power_table_reproduces_nominal_numbers():
    rows = {(r["K"], r["rule"]): r for r in FL.power_table(Ks=(1,))}
    nom = rows[(1, "nominal")]
    assert abs(nom["crit"][0] - 2.5758) < 1e-3 and abs(nom["crit"][1] - 1.6954) < 1e-3, nom
    assert abs(nom["sr80_look"][0] - 3.418) < 0.01 and abs(nom["sr80_look"][1] - 1.794) < 0.01, nom
    fro = rows[(1, "frozen")]
    assert fro["crit"][0] > nom["crit"][0] and fro["crit"][1] > nom["crit"][1]        # only stricter
    assert FL.hac_lag(365) >= 5 and FL.hac_lag(30) == 5
    st = FL.tstats(np.random.default_rng(1).normal(0, 1, (3, 400)))
    assert np.all(st["t"] <= st["t_iid"] + 1e-12) and np.all(st["t"] <= st["t_nw"] + 1e-12)


# ------------------------------------------------------------------ isolation
def test_no_path_from_the_search_db():
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "forward_lane.py"), encoding="utf-8").read()
    for bad in ("FROM genomes", "INTO genomes", "UPDATE genomes", "from mh import db", "import mh.db",
                "D.connect", "from mh import evolve", "from mh import validate", "elite_returns"):
        assert bad not in src, bad
    assert os.path.abspath(FL.db_path()) != os.path.abspath(C.DB_PATH)
    for word in ("/v5/order", "api_key", "apiKey", "secret"):
        assert word not in src, word
    env = dict(os.environ)
    r = subprocess.run([sys.executable, "-B", "-c",
                        "import sys; import mh.forward_lane; print(int('mh.db' in sys.modules), int('mh.paper' in sys.modules))"],
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), capture_output=True,
                       text=True, env=env, timeout=120)
    assert r.returncode == 0 and r.stdout.split() == ["0", "0"], (r.stdout, r.stderr[-400:])


def test_wiring_correlation_synthetic_only():
    """Wiring check of the draft's components (NOT a measurement: synthetic panel)."""
    p = rich_panel()
    comps = draft()["hypotheses"][0]["components"]
    ser = {}
    for c in comps:
        days, _b, _i = FL.component_days(c["genome"], p, END_MS - 150 * DAY, END_MS + DAY)
        ser[c["id"]] = {d: e["net"] for d, e in days.items() if FL.day_complete(e)}
    common = sorted(set.intersection(*[set(v) for v in ser.values()]))
    M = np.array([[ser[c["id"]][d] for d in common] for c in comps])
    cm = np.corrcoef(M)
    assert M.shape[1] >= 100 and np.all(np.isfinite(cm))
    names = [c["id"] for c in comps]
    print("    synthetic wiring check, pairwise corr of daily net (%d days):" % M.shape[1])
    for i, a in enumerate(names):
        print("      %-24s %s" % (a, " ".join("%+.2f" % cm[i, j] for j in range(len(names)))))


def test_text_files_are_lf():
    here = os.path.dirname(os.path.abspath(__file__))
    files = [os.path.join(here, "forward_lane.py"), os.path.join(here, "test_forward_lane.py")]
    for u in ("v133-evo-mh-forward.service", "v133-evo-mh-forward.timer"):
        f = os.path.join(REPO, "systemd", u)
        if os.path.exists(f):
            files.append(f)
    for f in files:
        with open(f, "rb") as fh:
            assert b"\r" not in fh.read(), f


def main():
    import inspect
    if C.LANE != "4h":
        print("test_forward_lane: skipped on lane %s (the draft spec is a 4h spec)" % C.LANE)
        return 0
    fails, n = 0, 0
    t0 = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            n += 1
            try:
                fn()
                print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                import traceback
                traceback.print_exc()
                print("FAIL", name, e)
    print("test_forward_lane: %d tests, %d failures, %d skips (%.0fs)%s" % (
        n, fails, len(SKIPS), time.time() - t0, (" (%s)" % "; ".join(SKIPS)) if SKIPS else ""))
    shutil.rmtree(TMP, ignore_errors=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
