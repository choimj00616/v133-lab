"""Tests for lab.signals: look-ahead (panel, mkt_ret and calendar), planted leaks, known answers per family, NaN
rules, sign, registry contents and fingerprint. Synthetic panels only (no network, no lab_data)."""
from __future__ import annotations

import dataclasses
import logging
import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from lab import signals as S
from lab import universe as U
from lab.backtest import assert_no_lookahead, garbage_like
from lab.panel import ARRAY_FIELDS, Panel, panel_from_frames, slice_panel

HEDGE = U.HEDGE_SID
logging.getLogger("lab.universe").setLevel(logging.ERROR)   # truncated panels legitimately trigger hedge warnings


# ----------------------------------------------------------------------------------------------------------------
# synthetic panels
# ----------------------------------------------------------------------------------------------------------------

def make_panel(ret, *, close=None, volume=None, mcap=None, dates=None, sids=None):
    ret = np.asarray(ret, dtype=float)
    T, N = ret.shape
    if close is None:
        close = 50.0 * np.exp(np.cumsum(np.nan_to_num(ret), axis=0))
    close = np.asarray(close, dtype=float)
    volume = np.full((T, N), 1e5) if volume is None else np.asarray(volume, dtype=float)
    mcap = np.full((T, N), 1e9) if mcap is None else np.asarray(mcap, dtype=float)
    if dates is None:
        dates = pd.bdate_range("2005-01-03", periods=T).to_numpy().astype("datetime64[D]")
    sids = sids or [f"US:{j + 1:010d}:C{j}" for j in range(N)]
    tradable = np.isfinite(close) & np.isfinite(volume) & (volume > 0)
    return Panel(dates=np.asarray(dates, dtype="datetime64[D]"), sids=list(sids), close=close, open=close.copy(),
                 high=close.copy(), low=close.copy(), volume=volume, ret=ret, mcap=mcap, tradable=tradable,
                 snapshot_id="test")


def random_panel(T=1800, N=30, seed=7):
    """Business-day panel (~7 years, so H19 is defined) with a hedge column, NaN gaps, a late listing, a delisting,
    a 4-for-1 split (price /4, volume x4, share basis x4), a 10% share issuance and two classes of one company."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2009-01-02", periods=T).to_numpy().astype("datetime64[D]")
    raw = rng.normal(0.0004, 0.02, (T, N))
    px = 30.0 * np.exp(np.cumsum(raw, axis=0))
    split_col, split_row = 3, 900
    px[split_row:, split_col] /= 4.0
    have = rng.random((T, N)) > 0.02                      # random missing bars
    have[:400, 7] = False                                 # late listing
    have[1201:, 5] = False                                # delisting after row 1200
    close = np.where(have, px, np.nan)
    ret = np.full((T, N), np.nan)
    for j in range(N):
        rows = np.flatnonzero(have[:, j])
        r = close[rows[1:], j] / close[rows[:-1], j] - 1.0
        if j == split_col:
            k = np.flatnonzero((rows[1:] >= split_row) & (rows[:-1] < split_row))
            r[k] = close[rows[1:][k], j] * 4.0 / close[rows[:-1][k], j] - 1.0
        ret[rows[1:], j] = r
    ret[1201, 5] = -0.30                                  # delisting return, close NaN
    vol = np.where(have, rng.lognormal(12, 0.5, (T, N)), np.nan)
    vol[split_row:, split_col] *= 4.0
    basis = np.tile(rng.uniform(1e7, 1e9, N), (T, 1))
    basis[split_row:, split_col] *= 4.0
    basis[1000:, 4] *= 1.1
    mcap = np.full((T, N), np.nan)
    mcap[1:] = close[:-1] * basis[:-1]
    # hedge: starts at row 30, a no-bar row inside
    h_close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, T)))
    h_close[:30] = np.nan
    h_close[500] = np.nan
    h_ret = np.full(T, np.nan)
    hr = np.flatnonzero(np.isfinite(h_close))
    h_ret[hr[1:]] = h_close[hr[1:]] / h_close[hr[:-1]] - 1.0
    close = np.column_stack([close, h_close])
    ret = np.column_stack([ret, h_ret])
    vol = np.column_stack([vol, np.where(np.isfinite(h_close), 1e7, np.nan)])
    mcap = np.column_stack([mcap, np.full(T, np.nan)])
    sids = [f"US:{j + 1:010d}:C{j}" for j in range(N)] + [HEDGE]
    sids[1] = "US:0000000001:C1B"                         # same CIK as column 0
    return make_panel(ret, close=close, volume=vol, mcap=mcap, dates=dates, sids=sids)


def mkt_from(p):
    return U.hedge_returns(p)


def truncate(p, t):
    return slice_panel(p, end=p.dates[t])


def check_mkt_prefix(fn, panel, mkt, n_trials=20, seed=3, ts=()):
    """Raise AssertionError if fn(panel, mkt)[:t+1] changes when mkt rows > t are garbage."""
    rng = np.random.default_rng(seed)
    with np.errstate(all="ignore"):
        base = fn(panel, mkt)
    cuts = list(ts) + [int(rng.integers(0, panel.T - 1)) for _ in range(n_trials)]
    for t in cuts:
        m2 = mkt.copy()
        m2[t + 1:] = garbage_like(m2[t + 1:], rng)
        with np.errstate(all="ignore"):
            s = fn(panel, m2)
        a, b = base[:t + 1], s[:t + 1]
        same = (np.isnan(a) & np.isnan(b)) | (a == b)
        if not same.all():
            raise AssertionError(f"mkt look-ahead at cut {t}: first diff {np.argwhere(~same)[0]}")


def check_truncation(fn, panel, n_trials=20, seed=4, ts=()):
    """Raise AssertionError if fn on the panel cut after row t differs from the full-panel prefix (catches reading
    dates or any field beyond t, which perturb_after cannot see for ``dates``)."""
    rng = np.random.default_rng(seed)
    with np.errstate(all="ignore"):
        base = fn(panel)
    cuts = list(ts) + [int(rng.integers(0, panel.T - 1)) for _ in range(n_trials)]
    for t in cuts:
        with np.errstate(all="ignore"):
            s = fn(truncate(panel, t))
        a, b = base[:t + 1], s
        same = (np.isnan(a) & np.isnan(b)) | (a == b)
        if not same.all():
            raise AssertionError(f"truncation mismatch at cut {t}: first diff {np.argwhere(~same)[0]}")


def month_boundary_rows(p):
    m = p.dates.astype("datetime64[M]")
    return list(np.flatnonzero(m[1:] != m[:-1]))      # last row of each month


PANEL = random_panel()
MKT = mkt_from(PANEL)


# ----------------------------------------------------------------------------------------------------------------
# look-ahead
# ----------------------------------------------------------------------------------------------------------------

class TestNoLookahead(unittest.TestCase):

    def test_every_spec_panel_perturbation(self):
        for sid in S.REGISTRY:
            with self.subTest(spec=sid):
                assert_no_lookahead(lambda p, sid=sid: S.compute(p, sid, mkt_from(p)), PANEL, n_trials=20,
                                    seed=11)

    def test_every_spec_mkt_perturbation(self):
        for sid in S.REGISTRY:
            with self.subTest(spec=sid):
                check_mkt_prefix(lambda p, m, sid=sid: S.compute(p, sid, m), PANEL, MKT, n_trials=20)

    def test_every_spec_truncation(self):
        mb = month_boundary_rows(PANEL)
        for sid in S.REGISTRY:
            with self.subTest(spec=sid):
                ts = mb if sid == "H19" else mb[::12]
                check_truncation(lambda p, sid=sid: S.compute(p, sid, mkt_from(p)), PANEL, n_trials=15, ts=ts)

    def test_every_spec_non_vacuous(self):
        for sid in S.REGISTRY:
            with self.subTest(spec=sid):
                v = S.compute(PANEL, sid, MKT)
                self.assertGreater(np.isfinite(v).sum(), 100, sid)
                self.assertFalse(np.isinf(v).any())

    def test_planted_panel_leak_is_caught(self):
        def leaky_rev21(p, m):              # rows t-19 .. t+1: reads ret[t+1]
            r = np.full((p.T, p.N), np.nan)
            r[:-1] = p.ret[1:]
            return S._cumret(r, 21, 0)
        reg = dict(S.REGISTRY)
        reg["H08"] = dataclasses.replace(reg["H08"], fn=leaky_rev21)
        with self.assertRaises(AssertionError):
            assert_no_lookahead(lambda p: S.compute(p, "H08", mkt_from(p), registry=reg), PANEL, n_trials=20)

    def test_planted_mkt_leak_is_caught(self):
        def leaky_beta(p, m):               # regresses on next day's market return
            m2 = np.full_like(m, np.nan)
            m2[:-1] = m[1:]
            return S._h12_low_beta_252(p, m2)
        with self.assertRaises(AssertionError):
            check_mkt_prefix(lambda p, m: leaky_beta(p, m), PANEL, MKT, n_trials=20)

    def test_planted_calendar_leak_is_caught(self):
        def leaky_h19(p, m):                # target month from dates[t+1] (the next trading day): peeks
            nxt = np.r_[p.dates[1:], p.dates[-1:] + np.timedelta64(1, "D")]
            q = dataclasses.replace(p, dates=nxt - np.timedelta64(1, "D"))
            return S._h19_seasonal_same_month(q, m)
        # the panel-field perturbation cannot see a calendar peek ...
        assert_no_lookahead(lambda p: leaky_h19(p, mkt_from(p)), PANEL, n_trials=10)
        # ... the truncation check does
        off = np.timedelta64(S.SEASON_OFFSET_DAYS, "D")
        nxt_m = (PANEL.dates[1:] - np.timedelta64(1, "D") + off).astype("datetime64[M]")    # what the leaky version uses
        plus_m = (PANEL.dates[:-1] + off).astype("datetime64[M]")                           # what the causal rule uses
        ts = list(np.flatnonzero(nxt_m != plus_m))
        self.assertTrue(ts)
        with self.assertRaises(AssertionError):
            check_truncation(lambda p: leaky_h19(p, mkt_from(p)), PANEL, n_trials=0, ts=ts)


# ----------------------------------------------------------------------------------------------------------------
# primitives and the vectorised regression
# ----------------------------------------------------------------------------------------------------------------

class TestPrimitives(unittest.TestCase):

    def test_rolling_sum_matches_direct(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=(103, 600))           # > COL_CHUNK columns -> chunked path
        for L in (1, 5, 21, 50, 103):
            rs = S._rolling_sum(a, L)
            self.assertTrue(np.isnan(rs[:L - 1]).all())
            for t in (L - 1, L, 2 * L - 1, 2 * L, 102):
                if L - 1 <= t <= 102:
                    np.testing.assert_allclose(rs[t], a[t - L + 1:t + 1].sum(axis=0), rtol=1e-12, atol=1e-12)

    def test_rolling_sum_isolates_extreme_values(self):
        a = np.zeros((60, 1))
        a[10] = np.inf
        rs = S._rolling_sum(a, 5)
        self.assertTrue(np.isinf(rs[10:15]).all())
        self.assertTrue((rs[15:] == 0).all())

    def test_vectorised_regression_matches_polyfit(self):
        rng = np.random.default_rng(5)
        T, N = 400, 6
        x = rng.normal(0, 0.01, T)
        y = 0.0002 + rng.normal(1.0, 0.5, N) * x[:, None] + rng.normal(0, 0.015, (T, N))
        y[rng.random((T, N)) < 0.03] = np.nan
        x[[300, 351]] = np.nan
        a, b, ok = S._ols_coefs(y, x)
        checked = 0
        for t in range(251, T, 13):
            for j in range(N):
                xs, ys = x[t - 251:t + 1], y[t - 251:t + 1, j]
                v = np.isfinite(xs) & np.isfinite(ys)
                if (~v).sum() > 12:
                    self.assertFalse(ok[t, j])
                    continue
                bb, aa = np.polyfit(xs[v], ys[v], 1)
                self.assertTrue(ok[t, j])
                self.assertAlmostEqual(b[t, j], bb, places=9)
                self.assertAlmostEqual(a[t, j], aa, places=11)
                checked += 1
        self.assertGreater(checked, 50)


# ----------------------------------------------------------------------------------------------------------------
# known answers
# ----------------------------------------------------------------------------------------------------------------

def rand_ret(T=320, N=3, seed=1, sd=0.02):
    return np.random.default_rng(seed).normal(0.0005, sd, (T, N))


class TestMomentumReversal(unittest.TestCase):

    def _changed(self, sid, ret, t, row, mkt=None):
        p0 = make_panel(ret)
        m = np.zeros(p0.T) if mkt is None else mkt
        base = S.compute(p0, sid, m)[t, 0]
        r2 = ret.copy()
        r2[row, 0] += 0.05
        new = S.compute(make_panel(r2), sid, m)[t, 0]
        self.assertTrue(np.isfinite(base) and np.isfinite(new))
        return base != new

    def test_h01_boundaries_and_value(self):
        ret, t = rand_ret(), 300
        self.assertFalse(self._changed("H01", ret, t, t - 20))
        self.assertTrue(self._changed("H01", ret, t, t - 21))
        self.assertTrue(self._changed("H01", ret, t, t - 251))
        self.assertFalse(self._changed("H01", ret, t, t - 252))
        v = S.compute(make_panel(ret), "H01", np.zeros(ret.shape[0]))[t, 0]
        self.assertAlmostEqual(v, np.prod(1 + ret[t - 251:t - 20, 0]) - 1, places=12)

    def test_h02_h03_values(self):
        ret, t = rand_ret(), 310
        p = make_panel(ret)
        m = np.zeros(p.T)
        self.assertAlmostEqual(S.compute(p, "H02", m)[t, 1], np.prod(1 + ret[t - 125:t - 20, 1]) - 1, places=12)
        self.assertAlmostEqual(S.compute(p, "H03", m)[t, 1], np.prod(1 + ret[t - 251:t - 125, 1]) - 1, places=12)
        self.assertTrue(np.isnan(S.compute(p, "H03", m)[250, 1]))
        self.assertTrue(np.isfinite(S.compute(p, "H03", m)[251, 1]))

    def test_h07_h08_boundaries_and_sign(self):
        ret, t = rand_ret(), 200
        self.assertTrue(self._changed("H07", ret, t, t - 4))
        self.assertFalse(self._changed("H07", ret, t, t - 5))
        self.assertTrue(self._changed("H08", ret, t, t - 20))
        self.assertFalse(self._changed("H08", ret, t, t - 21))
        self.assertTrue(self._changed("H08", ret, t, t))
        p = make_panel(ret)
        m = np.zeros(p.T)
        self.assertAlmostEqual(S.compute(p, "H07", m)[t, 2], -(np.prod(1 + ret[t - 4:t + 1, 2]) - 1), places=12)
        self.assertAlmostEqual(S.compute(p, "H08", m)[t, 2], -(np.prod(1 + ret[t - 20:t + 1, 2]) - 1), places=12)

    def test_h04_total_return_high(self):
        ret, t = rand_ret(seed=3), 300
        ret[150, 0] = np.nan
        p = make_panel(ret, close=np.full(ret.shape, 10.0))      # as-traded close flat: H04 must ignore it
        P = np.cumprod(1 + np.nan_to_num(ret[:, 0]))
        v = S.compute(p, "H04", np.zeros(p.T))[t, 0]
        self.assertAlmostEqual(v, P[t] / P[t - 252:t + 1].max(), places=10)
        self.assertLessEqual(v, 1.0)
        self.assertTrue(np.isnan(S.compute(p, "H04", np.zeros(p.T))[251, 0]))

    def test_h06_is_h01_over_vol(self):
        ret, t = rand_ret(seed=4), 300
        p = make_panel(ret)
        m = np.zeros(p.T)
        h01 = S.compute(p, "H01", m)[t, 0]
        self.assertAlmostEqual(S.compute(p, "H06", m)[t, 0], h01 / np.std(ret[t - 251:t + 1, 0], ddof=1),
                               places=9)


class TestMomentsAndExtremes(unittest.TestCase):

    def test_h10_matches_nanstd_ddof1(self):
        ret, t = rand_ret(seed=6), 300
        ret[[100, 120, 200], 1] = np.nan
        p = make_panel(ret)
        v = S.compute(p, "H10", np.zeros(p.T))[t, 1]
        self.assertAlmostEqual(-v, np.nanstd(ret[t - 251:t + 1, 1], ddof=1), places=12)

    def test_h13_max(self):
        ret, t = rand_ret(seed=7), 100
        ret[t - 20, 0] = 0.3
        ret[t - 21, 1] = 0.5            # just outside
        p = make_panel(ret)
        v = S.compute(p, "H13", np.zeros(p.T))
        self.assertEqual(v[t, 0], -0.3)
        self.assertEqual(v[t, 1], -np.nanmax(ret[t - 20:t + 1, 1]))

    def test_h20_skew_direct(self):
        ret, t = rand_ret(seed=8), 300
        ret[t - 3, 2] = 0.25
        ret[190, 2] = np.nan
        p = make_panel(ret)
        x = ret[t - 251:t + 1, 2]
        x = x[np.isfinite(x)]
        d = x - x.mean()
        g1 = np.mean(d ** 3) / np.mean(d ** 2) ** 1.5
        self.assertAlmostEqual(-S.compute(p, "H20", np.zeros(p.T))[t, 2], g1, places=9)


class TestRegressionFamily(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(9)
        T, N = 330, 3
        self.x = rng.normal(0.0003, 0.01, T)
        self.ret = 0.0001 + np.array([0.5, 1.0, 1.7]) * self.x[:, None] + rng.normal(0, 0.012, (T, N))
        self.ret[[40, 280], 0] = np.nan
        self.p = make_panel(self.ret)
        self.t = 320

    def _coef(self, j):
        t = self.t
        xs, ys = self.x[t - 251:t + 1], self.ret[t - 251:t + 1, j]
        v = np.isfinite(ys)
        b, a = np.polyfit(xs[v], ys[v], 1)
        return a, b

    def _resid(self, j, lo, hi):
        a, b = self._coef(j)
        ys, xs = self.ret[lo:hi + 1, j], self.x[lo:hi + 1]
        e = ys - a - b * xs
        return e[np.isfinite(e)]

    def test_h12_beta_vs_polyfit(self):
        for j in range(3):
            _, b = self._coef(j)
            self.assertAlmostEqual(-S.compute(self.p, "H12", self.x)[self.t, j], b, places=10)

    def test_h05_h09_h11_vs_direct_residuals(self):
        t = self.t
        for j in range(3):
            e = self._resid(j, t - 251, t - 21)
            self.assertAlmostEqual(S.compute(self.p, "H05", self.x)[t, j], e.sum() / e.std(ddof=1), places=8)
            e21 = self._resid(j, t - 20, t)
            self.assertAlmostEqual(-S.compute(self.p, "H09", self.x)[t, j], e21.sum(), places=11)
            self.assertAlmostEqual(-S.compute(self.p, "H11", self.x)[t, j], e21.std(ddof=1), places=11)

    def test_mkt_nan_rows_make_dependent_signals_nan(self):
        x = self.x.copy()
        x[:60] = np.nan                        # hedge did not exist yet
        b = S.compute(self.p, "H12", x)
        self.assertTrue(np.isnan(b[:60 + 251 - 12]).all())        # > 12 missing pairs in the window
        self.assertTrue(np.isfinite(b[60 + 251 - 12, 1]))         # exactly 12 missing
        for sid in ("H05", "H09", "H11"):
            self.assertTrue(np.isnan(S.compute(self.p, sid, x)[:60 + 251 - 12]).all())
        self.assertTrue(np.isfinite(S.compute(self.p, "H01", x)[300]).all())   # non-regression signal unaffected


class TestVolumeSizeSignals(unittest.TestCase):

    def test_h14_formula(self):
        ret, t = rand_ret(seed=10), 300
        rng = np.random.default_rng(1)
        vol = rng.lognormal(10, 1, ret.shape)
        vol[200, 0] = 0.0                     # zero volume: row invalid, not infinite
        p = make_panel(ret, volume=vol)
        dv = p.close * vol
        sl = slice(t - 251, t + 1)
        with np.errstate(divide="ignore"):
            term = np.abs(ret[sl, 0]) / dv[sl, 0]
        exp = term[np.isfinite(term)].mean()
        self.assertAlmostEqual(S.compute(p, "H14", np.zeros(p.T))[t, 0] / exp, 1.0, places=12)
        self.assertTrue(np.isfinite(S.compute(p, "H14", np.zeros(p.T))[t + 5, 0]))   # no poisoning

    def test_h16_ratio(self):
        ret, t = rand_ret(seed=11), 300
        vol = np.random.default_rng(2).lognormal(10, 1, ret.shape)
        p = make_panel(ret, volume=vol)
        dv = p.close * vol
        exp = dv[t - 20:t + 1, 1].mean() / dv[t - 251:t + 1, 1].mean()
        self.assertAlmostEqual(S.compute(p, "H16", np.zeros(p.T))[t, 1], exp, places=12)

    def test_h17_minus_log_mcap(self):
        ret = rand_ret(T=10)
        mcap = np.full(ret.shape, 2e9)
        mcap[0] = np.nan
        mcap[5, 1] = 0.0
        p = make_panel(ret, mcap=mcap)
        v = S.compute(p, "H17", np.zeros(p.T))
        self.assertEqual(v[3, 0], -np.log(2e9))
        self.assertTrue(np.isnan(v[0]).all() and np.isnan(v[5, 1]))


# ----------------------------------------------------------------------------------------------------------------
# share-count signals on panels built by the real panel builder (splits, dividends, shares observations)
# ----------------------------------------------------------------------------------------------------------------

def built_panel(n_days=600, *, split=None, dividends=(), shares_rows=((0, 0, 1000.0),), vol_mult_after_split=True):
    """One security via lab.panel.panel_from_frames. ``split`` = (day index, ratio); ``dividends`` = [(day, cash)];
    ``shares_rows`` = [(asof idx, period_end idx, shares)]. Prices 100 (25 after a 4:1), volume 10 (40 after)."""
    days = pd.bdate_range("2015-01-02", periods=n_days)
    rng = np.random.default_rng(0)
    c = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n_days)))
    v = np.full(n_days, 10.0)
    ev = []
    if split is not None:
        d, ratio = split
        c[d:] /= ratio
        if vol_mult_after_split:
            v[d:] *= ratio
        ev.append((days[d], "split", ratio))
    for d, cash in dividends:
        ev.append((days[d], "dividend", cash))
    bars = pd.DataFrame({"date": days, "open": c, "high": c, "low": c, "close": c, "volume": v,
                         "source": "t", "fetched_at": pd.Timestamp("2030-01-01")})
    events = pd.DataFrame({"date": [e[0] for e in ev], "kind": [e[1] for e in ev],
                           "value": [float(e[2]) for e in ev]}) if ev else None
    sh = pd.DataFrame({"asof": days[[a for a, _, _ in shares_rows]], "period_end": days[[q for _, q, _ in shares_rows]],
                       "shares": [s for _, _, s in shares_rows], "source": "t"})
    ident = pd.DataFrame({"sid": ["US:0000000009:X"], "name": ["x"], "first_date": days[0], "last_date": days[-1],
                          "delisted": [False], "delist_date": [None], "delist_reason": [""], "source": ["t"]})
    sid = "US:0000000009:X"
    return panel_from_frames(ident, {sid: bars}, {sid: events}, {sid: sh}, "snap")


class TestTurnoverAndIssuance(unittest.TestCase):

    def test_h15_turnover_does_not_jump_on_4_for_1_split(self):
        p = built_panel(split=(400, 4.0))
        m = np.zeros(p.T)
        h15 = -S.compute(p, "H15", m)[:, 0]
        # daily turnover is volume/shares = 10/1000 = 0.01 before and 40/4000 after the split
        fin = np.isfinite(h15)
        self.assertGreater(fin.sum(), 300)
        np.testing.assert_allclose(h15[fin], 0.01, rtol=1e-12)
        # the naive rule volume[s] / shares_pit[s] (shares_pit = mcap[s]/close[s-1]) would jump on the split day
        naive = p.volume[1:, 0] / (p.mcap[1:, 0] / p.close[:-1, 0])
        self.assertAlmostEqual(naive[399], 0.04)

    def test_h18_pure_split_is_zero(self):
        p = built_panel(split=(400, 4.0))
        v = -S.compute(p, "H18", np.zeros(p.T))[:, 0]
        fin = np.isfinite(v)
        self.assertGreater(fin.sum(), 300)
        self.assertLess(np.abs(v[fin]).max(), 1e-12)

    def test_h18_reverse_split_with_dividend_same_day_is_zero(self):
        p = built_panel(split=(350, 0.1), dividends=[(350, 1.0), (200, 0.8)])
        v = -S.compute(p, "H18", np.zeros(p.T))[:, 0]
        fin = np.isfinite(v)
        self.assertGreater(fin.sum(), 300)
        self.assertLess(np.abs(v[fin]).max(), 1e-12)

    def test_h18_dividends_with_constant_shares_are_zero(self):
        p = built_panel(dividends=[(100, 1.5), (163, 1.5), (226, 1.5), (289, 8.0), (352, 1.5), (415, 1.5)])
        v = -S.compute(p, "H18", np.zeros(p.T))[:, 0]
        fin = np.isfinite(v)
        self.assertGreater(fin.sum(), 300)
        self.assertLess(np.abs(v[fin]).max(), 1e-12)

    def test_h18_real_ten_percent_issuance(self):
        p = built_panel(split=(450, 2.0), shares_rows=((0, 0, 1000.0), (300, 299, 1100.0)))
        v = -S.compute(p, "H18", np.zeros(p.T))[:, 0]
        # new count known after day 300 -> mcap row 301 -> issuance step at q = 301; window q in t-251..t
        self.assertAlmostEqual(v[301 + 251], np.log(1.1), places=12)
        self.assertAlmostEqual(v[301 + 252], 0.0, places=12)       # step left the window
        self.assertAlmostEqual(v[301], np.log(1.1), places=12)
        self.assertAlmostEqual(v[300], 0.0, places=12)

    def test_h18_split_and_new_share_count_on_same_row(self):
        # new filing known on the split day: the share step is 2.2x, the price gap 2x -> S_est = price gap.
        # Since 2026-11-28 the panel treats a filing dated on/after a split as reporting post-split counts, so a
        # 10% increase over 1000 pre-split shares is reported as 2200 (before: 1100, then doubled by the panel).
        p = built_panel(700, split=(400, 2.0), shares_rows=((0, 0, 1000.0), (400, 399, 2200.0)))
        v = -S.compute(p, "H18", np.zeros(p.T))[:, 0]
        self.assertAlmostEqual(v[400], 0.0, places=12)
        self.assertAlmostEqual(v[401], np.log(1.1), places=10)
        self.assertAlmostEqual(v[401 + 251], np.log(1.1), places=10)
        self.assertAlmostEqual(v[401 + 252], 0.0, places=10)


class TestSeasonality(unittest.TestCase):

    def setUp(self):
        dates = pd.bdate_range("2010-01-04", "2017-12-29").to_numpy().astype("datetime64[D]")
        T = dates.size
        mid = dates.astype("datetime64[M]")
        first = np.r_[True, mid[1:] != mid[:-1]]
        self.mr = {}
        ret = np.zeros((T, 2))
        y = dates.astype("datetime64[Y]").astype(int) + 1970
        m = (mid.astype(int) % 12) + 1
        for i in np.flatnonzero(first):
            val = 0.001 * (y[i] - 2000) + 0.01 * m[i]
            self.mr[(y[i], m[i])] = val
            ret[i, 0] = val
        ret[0] = np.nan
        ret[:, 1] = ret[:, 0]
        ret[np.flatnonzero((y == 2013) & (m == 3))[:2], 1] = np.nan     # 2 missing rows in Mar 2013 -> undefined
        self.p = make_panel(ret, dates=dates)
        self.dates = dates

    def _row(self, s):
        return int(np.flatnonzero(self.dates == np.datetime64(s))[0])

    def test_mid_month_uses_current_month(self):
        t = self._row("2017-03-15")
        v = S.compute(self.p, "H19", np.zeros(self.p.T))
        exp = np.mean([self.mr[(yy, 3)] for yy in range(2012, 2017)])
        self.assertAlmostEqual(v[t, 0], exp, places=12)
        self.assertTrue(np.isnan(v[t, 1]))                               # Mar 2013 has 2 missing rows

    def test_target_month_is_month_of_date_plus_15_days(self):
        v = S.compute(self.p, "H19", np.zeros(self.p.T))
        t = self._row("2017-03-17")                                     # +15 days = April 1 -> April
        self.assertAlmostEqual(v[t, 0], np.mean([self.mr[(yy, 4)] for yy in range(2012, 2017)]), places=12)
        t = self._row("2017-03-16")                                     # +15 days = March 31 -> March
        self.assertAlmostEqual(v[t, 0], np.mean([self.mr[(yy, 3)] for yy in range(2012, 2017)]), places=12)
        t = self._row("2016-12-30")                                     # +15 days = Jan 14 2017 -> January 2012..2016
        self.assertAlmostEqual(v[t, 0], np.mean([self.mr[(yy, 1)] for yy in range(2012, 2017)]), places=12)

    def test_needs_five_complete_years(self):
        v = S.compute(self.p, "H19", np.zeros(self.p.T))
        # Jan 2010 starts at row 0 (start not covered) -> January signals need 2011..2015 -> first in Jan 2016
        self.assertTrue(np.isnan(v[self._row("2015-01-15"), 0]))
        self.assertTrue(np.isfinite(v[self._row("2016-01-15"), 0]))
        self.assertTrue(np.isfinite(v[self._row("2015-02-16"), 0]))     # +15d = Mar 3 -> Mar 2010..2014 all complete


# ----------------------------------------------------------------------------------------------------------------
# NaN rules, sign, registry
# ----------------------------------------------------------------------------------------------------------------

class TestNanRules(unittest.TestCase):

    def test_insufficient_history(self):
        p = make_panel(rand_ret())
        m = np.zeros(p.T)
        h10 = S.compute(p, "H10", m)
        self.assertTrue(np.isnan(h10[250]).all() and np.isfinite(h10[251]).all())
        h01 = S.compute(p, "H01", m)
        self.assertTrue(np.isnan(h01[250]).all() and np.isfinite(h01[251]).all())
        h18 = S.compute(p, "H18", m)
        self.assertTrue(np.isnan(h18[252]).all())

    def test_missing_fraction(self):
        ret, t = rand_ret(), 300
        ret[t - 251:t - 251 + 12, 0] = np.nan       # 12 of 252 -> allowed
        ret[t - 251:t - 251 + 13, 1] = np.nan       # 13 of 252 -> NaN
        ret[t - 2, 2] = np.nan
        p = make_panel(ret)
        m = np.zeros(p.T)
        h10 = S.compute(p, "H10", m)
        self.assertTrue(np.isfinite(h10[t, 0]))
        self.assertTrue(np.isnan(h10[t, 1]))
        self.assertTrue(np.isnan(S.compute(p, "H07", m)[t, 2]))        # 1 of 5 -> NaN
        self.assertTrue(np.isfinite(S.compute(p, "H08", m)[t, 2]))     # 1 of 21 -> allowed
        exp = np.prod(1 + np.nan_to_num(ret[t - 20:t + 1, 2])) - 1     # missing row compounds as 0
        self.assertAlmostEqual(-S.compute(p, "H08", m)[t, 2], exp, places=12)

    def test_max_missing_table(self):
        self.assertEqual([S._max_missing(L) for L in (5, 21, 105, 126, 231, 252)], [0, 1, 5, 6, 11, 12])


class TestSignAndRegistry(unittest.TestCase):

    def test_sign_application(self):
        p = PANEL
        for sid, spec in S.REGISTRY.items():
            with self.subTest(spec=sid):
                raw = spec.fn(p, MKT)
                out = S.compute(p, sid, MKT)
                fin = np.isfinite(raw)
                np.testing.assert_array_equal(out[fin], spec.sign * raw[fin])

    def test_registry_matches_hypotheses_file(self):
        text = (Path(S.__file__).parent / "HYPOTHESES_US_V0.md").read_text(encoding="utf-8")
        rows = re.findall(r"^\| (H\d\d) \| (\w+) \| .*? \| ([+−-]) \| (slow|fast) \|", text, flags=re.M)
        self.assertEqual(len(rows), 20)
        self.assertEqual(list(S.REGISTRY), [r[0] for r in rows])
        for hid, name, sign, speed in rows:
            spec = S.REGISTRY[hid]
            self.assertEqual((spec.id, spec.name, spec.sign, spec.speed),
                             (hid, name, 1 if sign == "+" else -1, speed))
        self.assertEqual(S.REBALANCE, {"slow": 21, "fast": 5})

    def test_fingerprint_stable_and_sensitive(self):
        f1 = S.registry_fingerprint()
        self.assertEqual(f1, S.registry_fingerprint())
        self.assertRegex(f1, r"^[0-9a-f]{64}$")

        def _h07_variant(panel, mkt_ret):
            return S._cumret(panel.ret, 6, 0)
        reg = dict(S.REGISTRY)
        reg["H07"] = dataclasses.replace(reg["H07"], fn=_h07_variant)
        self.assertNotEqual(S.registry_fingerprint(reg), f1)
        reg2 = dict(S.REGISTRY)
        reg2["H10"] = dataclasses.replace(reg2["H10"], sign=+1)
        self.assertNotEqual(S.registry_fingerprint(reg2), f1)
        self.assertEqual(S.registry_fingerprint(dict(S.REGISTRY)), f1)

    def test_compute_validates(self):
        with self.assertRaises(KeyError):
            S.compute(PANEL, "H99", MKT)
        with self.assertRaises(ValueError):
            S.compute(PANEL, "H01", MKT[:-1])


if __name__ == "__main__":
    unittest.main()
