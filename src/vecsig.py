"""Vectorised signal evaluation for the arena's 2 s tick (축 3, 2026-11-15).

The arena used to call every strategy's Python signal function once per symbol
per tick: 2,416 strategies x 50 symbols = 120,800 interpreted calls (661 ms of a
2 s budget), and the cost grows linearly with the pool, so a 20,000-strategy
pool was impossible.

This module evaluates the *same* signal functions with NumPy, one family at a
time, as a (strategies x symbols) matrix: every condition of the scalar function
is transcribed literally (same precedence, same ``_g`` defaults, same NaN
behaviour) and the result is an int8 matrix of sides.  The arena then only walks
the entries that actually fired plus the positions it already holds.

Contract with the scalar path (test_vecsig_parity.py proves it on real ticks):
  * ``Group.side(panel)[0][i, j]`` == ``strategies.SIGNALS[family](row_j,
    params_i)`` for every strategy i and every symbol j the group's scope covers.
  * a family without a vector implementation is simply not built into a group
    and keeps the scalar path, so nothing silently disappears.
"""
import math

import numpy as np

import strategies

SQRT30 = math.sqrt(30.0)

# Feed families that read the live V133 feed (v133_bridge) as well as the row.
FEED_VEC = ("v133_ext", "v133_ext_src", "v133_swing", "v133_swing_mtf", "v133_hybrid")


def _num(v, default=0.0):
    """float(v) with the scalar path's NaN / missing semantics.

    ``strategies._g`` turns None, non-numeric and NaN into the caller's default,
    so the vector path must do exactly the same or a NaN row would compare False
    in NumPy where the scalar path substituted a number.
    """
    if v is None:
        return default
    t = type(v)
    if t is float:
        return default if v != v else v
    if t is int:
        return float(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return default if f != f else f


# ------------------------------------------------------------------- the panel
class Panel:
    """One tick's rows as lazily built NumPy columns (cached per (column, fill))."""

    __slots__ = ("rows", "symbols", "S", "cols", "ts", "majors")

    def __init__(self, rows):
        self.rows = rows
        self.symbols = [str(r.get("symbol") or "") for r in rows]
        self.S = len(rows)
        self.cols = {}
        self.ts = np.fromiter((_num(r.get("ts")) for r in rows), np.float64, self.S)
        self.majors = np.fromiter((s in strategies.MAJORS for s in self.symbols),
                                  bool, self.S)

    def get(self, name, fill=0.0):
        key = (name, fill)
        col = self.cols.get(key)
        if col is None:
            col = np.fromiter((_num(r.get(name), fill) for r in self.rows),
                              np.float64, self.S)
            self.cols[key] = col
        return col


class View:
    """The panel restricted to one group's tradable symbol columns."""

    __slots__ = ("panel", "idx", "S", "ts", "symbols", "_c")

    def __init__(self, panel, idx):
        self.panel = panel
        self.idx = idx
        self.S = int(idx.size)
        self.ts = panel.ts[idx]
        self.symbols = [panel.symbols[i] for i in idx]
        self._c = {}

    def get(self, name, fill=0.0):
        key = (name, fill)
        col = self._c.get(key)
        if col is None:
            col = self.panel.get(name, fill)[self.idx]
            self._c[key] = col
        return col

    def present(self, name):
        """(S,) bool: the row carries a finite value for ``name`` (strategies._present)."""
        key = ("present", name)
        col = self._c.get(key)
        if col is None:
            col = np.fromiter((strategies._present(self.panel.rows[i].get(name))
                               for i in self.idx), bool, self.S)
            self._c[key] = col
        return col


_UNSET = object()


class BookView:
    """A View that serves the corrected book columns (book_ver 2 genomes, wave 3).

    Every family function reads its features through ``P.get``; for a genome
    with ``book_ver >= 2`` the six old book names are redirected to their
    ``features.BOOK_V2_COLUMNS`` names, so no family function had to change.
    """

    __slots__ = ("v", "m")

    def __init__(self, view, mapping):
        self.v = view
        self.m = mapping

    def __getattr__(self, k):
        return getattr(self.v, k)

    def get(self, name, fill=0.0):
        return self.v.get(self.m.get(name, name), fill)


# ------------------------------------------------------------------- a group
class Group:
    """All live strategies of one (family, scope) pair, with param vectors.

    ``f(key, default)`` builds the parameter vector once per reload; the hot
    path then works on (n, 1) arrays against (1, S) feature columns.
    """

    __slots__ = ("family", "scope", "names", "idx", "p", "n", "_c", "extra")

    def __init__(self, family, scope, names, idx, params_list):
        self.family = family
        self.scope = scope
        self.names = names
        self.idx = np.asarray(idx, dtype=np.int64)
        self.p = params_list
        self.n = len(names)
        self._c = {}
        self.extra = {}

    def f(self, key, default=0.0):
        a = self._c.get(key)
        if a is None:
            a = np.fromiter((_num((p or {}).get(key), default) for p in self.p),
                            np.float64, self.n)
            self._c[key] = a
        return a

    def s(self, key, default=""):
        """String parameter vector (few distinct values, so a list is fine)."""
        out = []
        for p in self.p:
            v = (p or {}).get(key)
            out.append(str(v) if v else default)
        return out

    def b(self, key):
        """Truthiness vector of a flag parameter (scalar: ``if p.get(key, 0)``)."""
        a = self._c.get(("bool", key))
        if a is None:
            a = np.fromiter((bool((p or {}).get(key, 0)) for p in self.p), bool, self.n)
            self._c[("bool", key)] = a
        return a

    def ok_mask(self, family=None):
        """Genomes whose scalar signal can run (every p[key] it reads is numeric)."""
        fam = family or self.family
        a = self._c.get(("ok", fam))
        if a is None:
            a = np.fromiter((strategies.params_ok(fam, p) for p in self.p), bool, self.n)
            self._c[("ok", fam)] = a
        return a

    def colidx(self, panel):
        if self.scope == "majors":
            return np.flatnonzero(panel.majors)
        if self.scope == "alts":
            return np.flatnonzero(~panel.majors)
        return np.arange(panel.S)

    def side(self, panel):
        """(side matrix (n, S_c) int8, column indices) or None when empty."""
        fn = FAMILY_VEC.get(self.family)
        if fn is None or self.n == 0:
            return None
        cols = self.colidx(panel)
        if cols.size == 0:
            return None
        view = View(panel, cols)
        v2 = self._book_mask()
        if v2 is None:
            out = fn(self, view)
        else:
            # book_ver 2 genomes: same family function on a view that serves the
            # corrected columns; no signal where a column they read is missing
            out = np.zeros((self.n, view.S), dtype=np.int8)
            if (~v2).any():
                out[~v2] = fn(self._sub("book_v1", ~v2), view)
            sub2 = self._sub("book_v2", v2)
            m2 = fn(sub2, BookView(view, strategies.book_v2_map()))
            out[v2] = np.where(self._book_present(sub2, view), m2, 0)
        ok = self.ok_mask()
        if not ok.all():
            out = np.where(ok[:, None], out, 0).astype(np.int8)
        return out, cols

    def _book_mask(self):
        """(n,) bool of book_ver 2 genomes, or None when the group has none to split."""
        hit = self.extra.get("book_mask", _UNSET)
        if hit is _UNSET:
            hit = None
            if self.family in strategies.FAMILY_BOOK_COLS or self.family == "v133_hybrid":
                m = np.fromiter((strategies.book_v2(p or {}) for p in self.p), bool, self.n)
                hit = m if m.any() else None
            self.extra["book_mask"] = hit
        return hit

    def _sub(self, key, mask):
        sub = self.extra.get(key)
        if sub is None:
            ii = np.flatnonzero(mask)
            sub = Group(self.family, self.scope, [self.names[i] for i in ii],
                        self.idx[ii], [self.p[i] for i in ii])
            sub.extra["book_mask"] = None          # never split again
            self.extra[key] = sub
        return sub

    def _book_present(self, sub, view):
        """(n2, S) bool: every corrected column the genome reads is on the row."""
        mp = strategies.book_v2_map()
        cache = {}
        rows = []
        for p in sub.p:
            cs = tuple(strategies.book_cols_of(sub.family, p))
            mask = cache.get(cs)
            if mask is None:
                mask = np.ones(view.S, dtype=bool)
                for c in cs:
                    mask &= view.present(mp.get(c, c))
                cache[cs] = mask
            rows.append(mask)
        return np.vstack(rows) if rows else np.zeros((0, view.S), dtype=bool)


def _pick(g, P, key, default, fill=0.0):
    """(n, S) matrix of a feature whose *name* is a parameter (e.g. atr_src).

    The per-strategy choice never changes while the group lives, so the mask per
    distinct name is built once and reused every tick.
    """
    ck = ("pick", key, default, fill)
    built = g.extra.get(ck)
    if built is None:
        names = g.s(key, default)
        built = [(u, np.array([v == u for v in names])[:, None])
                 for u in sorted(set(names))]
        g.extra[ck] = built
    out = None
    for u, mask in built:
        col = P.get(u, fill)[None, :]
        out = np.where(mask, col, out) if out is not None else np.where(mask, col, 0.0)
    return out


def _decide(long_ok, short_ok):
    """Long wins when both fire (the scalar functions test long first)."""
    return np.where(long_ok, 1, np.where(short_ok, -1, 0)).astype(np.int8)


FAMILY_VEC = {}


def vec(family):
    def deco(fn):
        FAMILY_VEC[family] = fn
        return fn
    return deco


# ------------------------------------------------------- microstructure families
@vec("imb_momo")
def _imb_momo(g, P):
    gate = (P.get("spread_bps")[None, :] > g.f("max_spread")[:, None]) | \
           (P.get("depth_usd_25")[None, :] < 2000.0)
    imb = P.get("imb_l5")[None, :]
    r30 = P.get("ret_30s")[None, :]
    t = g.f("t_imb")[:, None]
    rmin = g.f("r_min")[:, None]
    return _decide(~gate & (imb >= t) & (r30 >= rmin),
                   ~gate & (imb <= -t) & (r30 <= -rmin))


@vec("imb_fade")
def _imb_fade(g, P):
    gate = (P.get("spread_bps")[None, :] > g.f("max_spread")[:, None]) | \
           (P.get("depth_usd_25")[None, :] < 2000.0)
    imb = P.get("imb_l25")[None, :]
    r30 = P.get("ret_30s")[None, :]
    t = g.f("t_imb")[:, None]
    rprev = g.f("r_prev")[:, None]
    return _decide(~gate & (imb <= -t) & (r30 <= -rprev),
                   ~gate & (imb >= t) & (r30 >= rprev))


@vec("oi_thrust")
def _oi_thrust(g, P):
    oi = P.get("oi_d60")[None, :]
    r60 = P.get("ret_60s")[None, :]
    imb = P.get("imb_l5")[None, :]
    gate = np.abs(oi) < g.f("oi_min")[:, None]          # |oi| < min -> no trade
    pos = ~gate & (oi > 0)
    rmin = g.f("r_min")[:, None]
    t = g.f("t_imb")[:, None]
    return _decide(pos & (r60 >= rmin) & (imb >= t),
                   pos & (r60 <= -rmin) & (imb <= -t))


@vec("btc_lead")
def _btc_lead(g, P):
    b = P.get("btc_ret_30s")[None, :]
    r = P.get("ret_30s")[None, :]
    imb = P.get("imb_l5")[None, :]
    bmin = g.f("btc_min")[:, None]
    lag = g.f("lag_max")[:, None]
    t = g.f("t_imb")[:, None]
    return _decide((b >= bmin) & (r < b * lag) & (imb >= t),
                   (b <= -bmin) & (r > b * lag) & (imb <= -t))


@vec("range_break")
def _range_break(g, P):
    # scalar: _g(f, "vol_ratio") -> 0.0 when missing (C7: was 1.0 here)
    gate = (P.get("vol_ratio", 0.0)[None, :] < g.f("vol_ratio_min")[:, None]) | \
           (P.get("spread_bps")[None, :] > g.f("max_spread")[:, None])
    pos = P.get("pos_range_60s", 0.5)[None, :]
    r15 = P.get("ret_15s")[None, :]
    imb = P.get("imb_l5")[None, :]
    phi = g.f("pos_hi")[:, None]
    return _decide(~gate & (pos >= phi) & (r15 > 0) & (imb > 0),
                   ~gate & (pos <= 1.0 - phi) & (r15 < 0) & (imb < 0))


@vec("revert_z")
def _revert_z(g, P):
    gate = P.get("spread_bps")[None, :] > g.f("max_spread")[:, None]
    vol = np.maximum(P.get("vol_60s")[None, :], 0.5)
    z = P.get("ret_60s")[None, :] / (vol * SQRT30)
    imb = P.get("imb_l25")[None, :]
    zt = g.f("z_thr")[:, None]
    t = g.f("t_imb")[:, None]
    return _decide(~gate & (z <= -zt) & (imb >= t),
                   ~gate & (z >= zt) & (imb <= -t))


@vec("funding_fade")
def _funding_fade(g, P):
    fb = P.get("funding_bps")[None, :]
    r30 = P.get("ret_30s")[None, :]
    imb = P.get("imb_l5")[None, :]
    ft = g.f("fund_thr")[:, None]
    rmin = g.f("r_min")[:, None]
    t = g.f("t_imb")[:, None]
    return _decide((fb <= -ft) & (r30 >= -rmin) & (imb >= t),
                   (fb >= ft) & (r30 <= rmin) & (imb <= -t))


@vec("liq_fade")
def _liq_fade(g, P):
    ll = P.get("liq_long_60s")[None, :]
    ls = P.get("liq_short_60s")[None, :]
    r60 = P.get("ret_60s")[None, :]
    imb = P.get("imb_l25")[None, :]
    lmin = g.f("liq_min")[:, None]
    rprev = g.f("r_prev")[:, None]
    t = g.f("t_imb")[:, None]
    return _decide((ll >= lmin) & (r60 <= -rprev) & (imb >= t),
                   (ls >= lmin) & (r60 >= rprev) & (imb <= -t))


@vec("cvd_absorb")
def _cvd_absorb(g, P):
    br = P.get("buy_ratio_60s", 0.5)[None, :]
    r60 = P.get("ret_60s")[None, :]
    imb = P.get("imb_l5")[None, :]
    bth = g.f("buy_ratio")[:, None]
    rmax = g.f("r_max")[:, None]
    t = g.f("t_imb")[:, None]
    return _decide((br >= bth) & (r60 <= rmax) & (imb >= t),
                   ((1.0 - br) >= bth) & (r60 >= -rmax) & (imb <= -t))


@vec("squeeze_break")
def _squeeze_break(g, P):
    gate = (P.get("vol_ratio", 0.0)[None, :] > g.f("vol_ratio_max")[:, None]) | \
           (P.get("range_60s_bps")[None, :] > g.f("range_max")[:, None])
    pos = P.get("pos_range_60s", 0.5)[None, :]
    imb = P.get("imb_l5")[None, :]
    phi = g.f("pos_hi")[:, None]
    return _decide(~gate & (pos >= phi) & (imb > 0),
                   ~gate & (pos <= 1.0 - phi) & (imb < 0))


@vec("momo_1m")
def _momo_1m(g, P):
    gate = (P.get("spread_bps")[None, :] > g.f("max_spread")[:, None]) | \
           (P.get("vol_ratio", 0.0)[None, :] < g.f("vol_ratio_min")[:, None])
    r60 = P.get("ret_60s")[None, :]
    d = P.get("delta_60s")[None, :]
    imb = P.get("imb_l5")[None, :]
    rmin = g.f("r60_min")[:, None]
    return _decide(~gate & (r60 >= rmin) & (d > 0) & (imb > 0),
                   ~gate & (r60 <= -rmin) & (d < 0) & (imb < 0))


@vec("tight_spread")
def _tight_spread(g, P):
    gate = P.get("spread_bps")[None, :] > g.f("max_spread")[:, None]
    i = P.get("imb_l1")[None, :]
    r15 = P.get("ret_15s")[None, :]
    t = g.f("t_imb_l1")[:, None]
    rmin = g.f("r_min")[:, None]
    return _decide(~gate & (i >= t) & (r15 >= rmin),
                   ~gate & (i <= -t) & (r15 <= -rmin))


@vec("whale_burst")
def _whale_burst(g, P):
    gate = (P.get("spread_bps")[None, :] > g.f("max_spread")[:, None]) | \
           (P.get("whale_burst")[None, :] < g.f("burst_min")[:, None]) | \
           (P.get("whale_cnt_60s")[None, :] < 1)
    net = P.get("whale_net_60s")[None, :]
    gate = gate | (np.abs(net) < g.f("w_net_min")[:, None])
    r30 = P.get("ret_30s")[None, :]
    rmin = g.f("r_min")[:, None]
    return _decide(~gate & (net > 0) & (r30 >= rmin),
                   ~gate & (net < 0) & (r30 <= -rmin))


@vec("vpin_tox")
def _vpin_tox(g, P):
    v = P.get("vpin_60s")[None, :]
    base = P.get("vpin_300s")[None, :]
    d = P.get("delta_60s")[None, :]
    gate = (P.get("spread_bps")[None, :] > g.f("max_spread")[:, None]) | \
           (v < g.f("vpin_min")[:, None]) | \
           ((base > 0) & (v < base * g.f("vpin_ratio")[:, None])) | \
           (np.abs(d) < g.f("delta_min")[:, None])
    up = d > 0                                   # side = 1 if d > 0 else -1
    r30 = P.get("ret_30s")[None, :]
    r60 = P.get("ret_60s")[None, :]
    rmin = g.f("r_min")[:, None]
    fade = g.b("fade")[:, None]                  # scalar: if p.get("fade", 0)
    long_ok = (~gate & ~fade & up & (r30 >= rmin)) | \
              (~gate & fade & ~up & (r60 <= -rmin))
    short_ok = (~gate & ~fade & ~up & (r30 <= -rmin)) | \
               (~gate & fade & up & (r60 >= rmin))
    return _decide(long_ok, short_ok)


@vec("wall_pressure")
def _wall_pressure(g, P):
    gate = P.get("spread_bps")[None, :] > g.f("max_spread")[:, None]
    wall = P.get("wall_imb")[None, :]
    surge = P.get("depth_surge", 1.0)[None, :]
    d60 = P.get("wall_imb_d60")[None, :]
    r30 = P.get("ret_30s")[None, :]
    modes = g.s("mode", "both")
    absorb = np.array([m in ("absorb", "both") for m in modes])[:, None]
    pull = np.array([m in ("pull", "both") for m in modes])[:, None]
    a_ok = absorb & (np.abs(wall) >= g.f("wall_thr")[:, None]) & \
        (surge >= g.f("surge_min")[:, None])
    a_max = g.f("r_abs_max")[:, None]
    a_long = ~gate & a_ok & (wall > 0) & (r30 >= -a_max)
    a_short = ~gate & a_ok & (wall < 0) & (r30 <= a_max)
    p_ok = pull & (np.abs(d60) >= g.f("wall_flip")[:, None])
    rmin = g.f("r_min")[:, None]
    p_long = ~gate & p_ok & (d60 < 0) & (r30 >= rmin)
    p_short = ~gate & p_ok & (d60 > 0) & (r30 <= -rmin)
    # the scalar function returns from the absorb branch first, then pull: an
    # absorb short must beat a pull long (C7: the old "long wins" put +1 there)
    return _decide(a_long | (~a_short & p_long), a_short | (~a_long & p_short))


@vec("funding_settle")
def _funding_settle(g, P):
    ts = P.ts[None, :] / 1000.0
    fb = P.get("funding_bps")[None, :]
    gate = (ts <= 0) | (np.abs(fb) < g.f("fund_thr")[:, None]) | \
           (P.get("spread_bps")[None, :] > g.f("max_spread")[:, None])
    to_settle = 28800.0 - np.mod(ts, 28800.0)
    pre = g.f("pre_min", 30.0)[:, None] * 60.0
    post = g.f("post_min", 10.0)[:, None] * 60.0
    crowd = np.where(fb > 0, -1.0, 1.0)          # positive funding = longs pay
    side = np.where(to_settle <= pre, crowd,
                    np.where(to_settle >= 28800.0 - post, -crowd, 0.0))
    r30 = P.get("ret_30s")[None, :]
    rmin = g.f("r_min")[:, None]
    side = np.where((side > 0) & (r30 < -rmin), 0.0, side)
    side = np.where((side < 0) & (r30 > rmin), 0.0, side)
    return np.where(gate, 0.0, side).astype(np.int8)


@vec("swing_atr")
def _swing_atr(g, P):
    atr = _pick(g, P, "atr_src", "atr_300s")
    gate = (P.get("spread_bps")[None, :] > g.f("max_spread")[:, None]) | (atr <= 0)
    amin = g.f("atr_min", 0.0)[:, None]
    gate = gate | ((amin > 0) & (atr < amin))
    gate = gate | (P.get("vol_ratio", 1.0)[None, :] > g.f("vol_max", 3.0)[:, None])
    gate = gate | (P.get("oi_d300")[None, :] < g.f("oi_min", -9.9)[:, None])
    a1h = _atr1h(g, P)
    v2 = g.extra.get("atr_ver2")                      # set by _atr1h, (n, 1) bool
    gate = gate | (v2 & (a1h <= 0))                   # atr_ver 2: no hourly ATR -> no signal
    a1h = np.where(v2 | (a1h != 0), a1h, atr)         # old genomes: `or atr` when falsy
    trend = np.zeros_like(a1h)
    np.divide(P.get("ret_3600s")[None, :], a1h, out=trend, where=a1h > 0)
    tmin = g.f("trend_min", 0.25)[:, None]
    dip = np.maximum(0.0, g.f("dip_min", 0.0))[:, None]
    r300 = P.get("ret_300s")[None, :]
    d = P.get("delta_60s")[None, :]
    return _decide(~gate & (trend >= tmin) & (r300 <= dip) & (d > -0.35),
                   ~gate & (trend <= -tmin) & (r300 >= -dip) & (d < 0.35))


def _atr1h(g, P):
    """(n, S) "1 h ATR" per genome: atr_1h_bps for atr_ver >= 2, else atr_3600s."""
    ver2 = g.extra.get("atr_ver2")
    if ver2 is None:
        ver2 = np.fromiter((strategies.atr_1h_key(p or {}) == "atr_1h_bps" for p in g.p),
                           bool, g.n)[:, None]
        g.extra["atr_ver2"] = ver2
    old = P.get("atr_3600s")[None, :]
    if not ver2.any():
        return np.broadcast_to(old, (g.n, old.shape[1]))
    return np.where(ver2, P.get("atr_1h_bps")[None, :], old)


def _swing_ctx(g, P):
    """(atr_1h, n1, n4, ok) — the shared gates of the swing families."""
    atr = _atr1h(g, P)
    amin = g.f("atr_min", 3.0)[:, None]
    ok = (P.get("spread_bps")[None, :] <= g.f("max_spread", 25.0)[:, None]) & \
         (atr > 0) & (atr >= amin) & \
         (P.get("vol_ratio", 1.0)[None, :] <= g.f("vol_max", 3.0)[:, None])
    a = np.where(ok, atr, 1.0)                        # keep the divisions finite
    n1 = np.where(ok, P.get("ret_3600s")[None, :] / a, 0.0)
    n4 = np.where(ok, P.get("ret_14400s")[None, :] / a, 0.0)
    return atr, n1, n4, ok


@vec("swing_mtf")
def _swing_mtf(g, P):
    atr, n1, n4, ok = _swing_ctx(g, P)
    a = np.where(ok, atr, 0.0)
    tmin = g.f("trend_min", 0.5)[:, None]
    tol = g.f("n4_tol", 0.5)[:, None] * a
    pb = g.f("pb_bps", 8.0)[:, None]
    fl = P.get("flow_900s")[None, :]
    fmin = g.f("flow_min", -0.25)[:, None]
    r300 = P.get("ret_300s")[None, :]
    r900 = P.get("ret_900s")[None, :]
    r4 = P.get("ret_14400s")[None, :]
    return _decide(ok & (n1 >= tmin) & (r4 >= -tol) & (r300 <= -pb)
                   & (r900 >= -0.5 * a) & (fl >= fmin),
                   ok & (n1 <= -tmin) & (r4 <= tol) & (r300 >= pb)
                   & (r900 <= 0.5 * a) & (fl <= -fmin))


@vec("swing_flow")
def _swing_flow(g, P):
    atr, n1, n4, ok = _swing_ctx(g, P)
    tmin = g.f("trend_min", 0.4)[:, None]
    fl = P.get("flow_900s")[None, :]
    fl60 = P.get("flow_3600s")[None, :]
    fmin = g.f("flow_min", 0.05)[:, None]
    whale = P.get("whale_net_60s")[None, :]
    wmin = g.f("whale_min", 0.0)[:, None]
    wall = g.f("wall_gate", 0.0)[:, None]
    lmin = g.f("liq_min", 0.0)[:, None]
    wimb = P.get("wall_imb")[None, :]
    long_ok = (ok & (n1 >= tmin) & (fl >= fmin) & (fl60 >= -0.15) & (whale >= wmin)
               & ((wall <= 0) | (wimb > -wall))
               & ((lmin <= 0) | (P.get("liq_short_60s")[None, :] >= lmin * 0.5)))
    short_ok = (ok & (n1 <= -tmin) & (fl <= -fmin) & (fl60 <= 0.15) & (whale <= -wmin)
                & ((wall <= 0) | (wimb < wall))
                & ((lmin <= 0) | (P.get("liq_long_60s")[None, :] >= lmin * 0.5)))
    return _decide(long_ok, short_ok)


@vec("swing_break")
def _swing_break(g, P):
    atr, n1, n4, ok = _swing_ctx(g, P)
    pos1 = P.get("pos_range_3600s", 0.5)[None, :]
    pos4 = P.get("pos_14400s", 0.5)[None, :]
    phi = g.f("pos_hi", 0.90)[:, None]
    p4 = g.f("pos4_min", 0.5)[:, None]
    fl = P.get("flow_900s")[None, :]
    fmin = g.f("flow_min", 0.05)[:, None]
    mext = g.f("max_ext", 2.5)[:, None]
    ok = ok & (P.get("vol_ratio", 1.0)[None, :] >= g.f("vol_min", 1.0)[:, None])
    return _decide(ok & (pos1 >= phi) & (pos4 >= p4) & (fl >= fmin) & (n1 <= mext),
                   ok & (pos1 <= 1.0 - phi) & (pos4 <= 1.0 - p4) & (fl <= -fmin)
                   & (n1 >= -mext))


# ------------------------------------------------------------ V133 feed families
def _sources_matrix(g, dir_params=False):
    """(n, n_sources) membership of each strategy's source subset + its size.

    ``want_n`` counts every name the strategy listed, including names the feed's
    axis does not hold: the scalar ``resolve`` needs all of them present for
    ``mode="all"``, so an unknown name must keep that strategy from trading.
    A hybrid's *direction* gate reads ``dir_sources`` (``_dir_params``), not the
    trigger's ``sources``, so the two matrices differ.
    """
    import v133_bridge
    srcs = v133_bridge.source_universe()
    pos = {s: i for i, s in enumerate(srcs)}
    M = np.zeros((g.n, len(srcs)), dtype=bool)
    want_n = np.zeros(g.n, dtype=np.int64)
    default_dir = ",".join(getattr(__import__("config"), "V133_DIR_SOURCES", ()))
    for i, p in enumerate(g.p):
        if dir_params:
            names = v133_bridge.sources_of(
                {"sources": (p or {}).get("dir_sources") or default_dir})
        else:
            names = v133_bridge.sources_of(p)
        want_n[i] = len(names)
        for s in names:
            j = pos.get(s)
            if j is not None:
                M[i, j] = True
    return M, want_n


def _resolve_vec(M, want_n, V, modes, min_vote, min_agree, oppose):
    """Vectorised ``v133_bridge.resolve`` for sum / all / quorum.

    Returns (side int8 (n,S), conf float (n,S)); 0 / 0.0 wherever the scalar
    resolver would return no direction.

    The per-source tests carry a per-strategy threshold (``min_vote``), so a
    strategy's count of qualifying sources is ``M[i] . (|V| >= min_vote[i])``:
    one matrix product per distinct threshold, which keeps this O(n x S) and
    never builds an (n x sources x S) cube.
    """
    n = M.shape[0]
    S = V.shape[1]
    absV = np.abs(V)
    Vs = V > 0
    side = np.zeros((n, S), dtype=np.int8)
    conf = np.zeros((n, S), dtype=np.float64)
    modes = np.asarray(modes, dtype=object)
    net = M.astype(np.float64) @ V
    sel = modes == "sum"
    if sel.any():
        ns = net[sel]
        side[sel] = np.where(ns > 0, 1, np.where(ns < 0, -1, 0)).astype(np.int8)
        conf[sel] = np.tanh(np.abs(ns) / 2.0)
    for m in ("all", "quorum"):
        sel = modes == m
        if not sel.any():
            continue
        idxs = np.flatnonzero(sel)
        k = len(idxs)
        sub = M[idxs].astype(np.float64)
        mv = min_vote[idxs]
        cnt = np.empty((k, S), dtype=np.float64)
        cpos = np.empty((k, S), dtype=np.float64)
        cneg = np.empty((k, S), dtype=np.float64)
        spos = np.empty((k, S), dtype=np.float64)
        sneg = np.empty((k, S), dtype=np.float64)
        for v in np.unique(mv):                  # usually one or two values
            rows = mv == v
            B = (absV > 0) & (absV >= v)
            Bp = B & Vs
            Bn = B & ~Vs
            cnt[rows] = sub[rows] @ B.astype(np.float64)
            cpos[rows] = sub[rows] @ Bp.astype(np.float64)
            cneg[rows] = sub[rows] @ Bn.astype(np.float64)
            spos[rows] = sub[rows] @ (Bp * absV)
            sneg[rows] = sub[rows] @ (Bn * absV)
        if m == "all":
            full = (cnt >= want_n[idxs][:, None]) & (cnt > 0)
            s = np.where(full & (cpos > 0) & (cneg == 0), 1,
                         np.where(full & (cneg > 0) & (cpos == 0), -1, 0)).astype(np.int8)
            conf[idxs] = np.where(s != 0, np.tanh((spos + sneg) / 2.0), 0.0)
            side[idxs] = s
            continue
        ma = min_agree[idxs][:, None]
        both = (cpos >= ma) & (cneg >= ma)
        s = np.where(both, np.where(spos >= sneg, 1, -1),
                     np.where(cpos >= ma, 1, np.where(cneg >= ma, -1, 0))).astype(np.int8)
        opp = oppose[idxs]
        if (opp > 0).any():
            block_pos = np.zeros((k, S), dtype=bool)
            block_neg = np.zeros((k, S), dtype=bool)
            thr = np.maximum(opp, mv)
            for v in np.unique(thr):
                rows = thr == v
                R = (absV >= v) & (absV > 0)
                block_pos[rows] = (sub[rows] @ (R & ~Vs).astype(np.float64)) > 0
                block_neg[rows] = (sub[rows] @ (R & Vs).astype(np.float64)) > 0
            blocked = ((s > 0) & block_pos) | ((s < 0) & block_neg)
            blocked &= (opp > 0)[:, None]          # scalar: test only when oppose > 0
            s = np.where(blocked, 0, s)
        agree = np.where(s > 0, spos, np.where(s < 0, sneg, 0.0))
        conf[idxs] = np.where(s != 0, np.tanh(agree / 2.0), 0.0)
        side[idxs] = s
    return side, conf


def _feed_cfg(g, dir_params=False):
    """Per-strategy resolver parameters, cached on the group (params are fixed)."""
    import v133_bridge
    key = "feedcfg_dir" if dir_params else "feedcfg"
    hit = g.extra.get(key)
    if hit is not None:
        return hit
    M, want_n = _sources_matrix(g, dir_params)
    modes = []
    for p in g.p:
        if dir_params:
            modes.append(v133_bridge.mode_of({"mode": (p or {}).get("dir_mode") or "sum"}))
        else:
            modes.append(v133_bridge.mode_of(p))
    if dir_params:
        # _dir_params() carries only sources/mode, so the resolver's other knobs
        # are its defaults, not the genome's trigger parameters.
        mv = np.zeros(g.n)
        opp = np.full(g.n, float(v133_bridge.DEFAULT_OPPOSE_VOTE))
        ma = np.maximum(2, want_n - 1).astype(np.float64)
    else:
        mv = g.f("min_vote", 0.0)
        opp = g.f("oppose_vote", float(v133_bridge.DEFAULT_OPPOSE_VOTE))
        pma = np.trunc(g.f("min_agree", 0.0))      # scalar: int(min_agree) (C7)
        ma = np.where(pma != 0.0, pma, np.maximum(2, want_n - 1).astype(np.float64))
    ma = np.maximum(1.0, np.minimum(np.maximum(want_n, 1), ma))
    out = (M, want_n, np.array(modes, dtype=object), mv, ma, opp)
    g.extra[key] = out
    return out


def _feed_other_modes(g, sel_mask, symbols, entries, ts=None, dir_params=False):
    """sequence / veto: the scalar resolver, cached per (params, symbol, cycle).

    ``ts`` (row times) ages a sequence trigger to the row (C8).  A hybrid's
    direction gate resolves its ``_dir_params`` view, as the scalar path does.
    """
    import v133_bridge
    k = int(sel_mask.sum())
    side = np.zeros((k, len(symbols)), dtype=np.int8)
    conf = np.zeros((k, len(symbols)), dtype=np.float64)
    for i, row_i in enumerate(np.flatnonzero(sel_mask)):
        p = g.p[row_i]
        if dir_params:
            p = v133_bridge._dir_params(p)
        for j, sym in enumerate(symbols):
            ent = entries.get(sym)
            if ent is None:
                continue
            now = float(ts[j]) if ts is not None else None
            s, cf = v133_bridge.resolve_cached(ent, p, sym, now)
            if s in (1, -1):
                side[i, j] = s
                conf[i, j] = cf
    return side, conf


def _feed_sides(g, P, dir_params=False):
    """(side, conf, fresh) for a feed family over the view's symbols.

    ``side``/``conf`` depend on the feed's votes only, so they are cached per
    feed cycle and symbol set (a 20,000-strategy pool re-resolved ~1,700 feed
    genomes every 2 s otherwise).  ``fresh`` is the row's own age check and is
    recomputed on every tick, so an entry whose TTL runs out mid-cycle still stops
    the family from trading.
    """
    import v133_bridge
    st = v133_bridge.vec_feed(P)
    fresh = st["fresh"]
    M, want_n, modes_arr, mv, ma, opp = _feed_cfg(g, dir_params)
    seq = modes_arr == "sequence"
    key = ("feedsides", dir_params, v133_bridge.feed_stamp(), tuple(P.symbols))
    hit = g.extra.get(key)
    if hit is not None:
        side, conf = hit
        if seq.any():                     # the trigger window ages every tick
            side = side.copy()
            conf = conf.copy()
            s, cf = _feed_other_modes(g, seq, P.symbols, st["entries"], P.ts, dir_params)
            side[seq] = s
            conf[seq] = cf
        return side, conf, fresh
    V = st["votes"]                                  # (n_src, S_view)
    has_votes = st["has_votes"]
    agg_side = st["agg_side"].astype(np.int8)[None, :].repeat(g.n, axis=0)
    agg_conf = st["agg_conf"].astype(np.float64)[None, :].repeat(g.n, axis=0)
    side = agg_side.copy()
    conf = agg_conf.copy()
    scored = want_n > 0
    basic = np.isin(modes_arr, ("sum", "all", "quorum"))
    vecm = basic & scored
    if vecm.any():
        s, cf = _resolve_vec(M[vecm], want_n[vecm], V, modes_arr[vecm],
                             mv[vecm], ma[vecm], opp[vecm])
        side[vecm] = s
        conf[vecm] = cf
    nv = ~has_votes                       # no votes map -> aggregate, as scalar does
    if nv.any():                          # (sum/all/quorum only: C7)
        side[np.ix_(basic, nv)] = agg_side[np.ix_(basic, nv)]
        conf[np.ix_(basic, nv)] = agg_conf[np.ix_(basic, nv)]
    # sequence / veto go through the scalar resolver whatever ``sources`` holds:
    # an empty source list does not make them aggregate genomes (C7)
    other = ~basic & ~seq
    if other.any():
        s, cf = _feed_other_modes(g, other, P.symbols, st["entries"], None, dir_params)
        side[other] = s
        conf[other] = cf
    g.extra[key] = (side, conf)
    if seq.any():
        side = side.copy()
        conf = conf.copy()
        s, cf = _feed_other_modes(g, seq, P.symbols, st["entries"], P.ts, dir_params)
        side[seq] = s
        conf[seq] = cf
    # keep one cycle only: a new stamp replaces the old matrices
    for k in [k for k in g.extra if k[0] == "feedsides" and k != key]:
        g.extra.pop(k, None)
    return side, conf, fresh


@vec("v133_ext")
def _v133_ext(g, P):
    side, conf, fresh = _feed_sides(g, P)
    ok = fresh[None, :] & (side != 0) & (conf >= g.f("min_conf", 0.0)[:, None])
    v2 = g.extra.get("feed_ver2")
    if v2 is None:
        v2 = np.fromiter((strategies._ver(p or {}, "feed_ver") >= 2 for p in g.p), bool, g.n)
        g.extra["feed_ver2"] = v2
    if v2.any():                     # feed_ver 2: max_spread is a live gate (C9)
        ms = g.f("max_spread", np.inf)[:, None]
        ok = ok & ~(v2[:, None] & (P.get("spread_bps")[None, :] > ms))
    return np.where(ok, side, 0).astype(np.int8)


@vec("v133_ext_src")
def _v133_ext_src(g, P):
    return _v133_ext(g, P)


@vec("v133_swing")
def _v133_swing(g, P):
    side, conf, fresh = _feed_sides(g, P)
    ok = fresh[None, :] & (side != 0) & (conf >= g.f("min_conf", 0.0)[:, None])
    ok = ok & (P.get("spread_bps")[None, :] <= g.f("max_spread", 30.0)[:, None])
    atr = _pick(g, P, "atr_src", "atr_300s")
    amin = g.f("atr_min", 0.0)[:, None]
    ok = ok & ~((amin > 0) & (atr < amin))        # C9: missing ATR blocks too
    vmax = g.f("vol_max", 0.0)[:, None]
    ok = ok & ~((vmax > 0) & (P.get("vol_ratio", 1.0)[None, :] > vmax))
    return np.where(ok, side, 0).astype(np.int8)


@vec("v133_swing_mtf")
def _v133_swing_mtf(g, P):
    side, conf, fresh = _feed_sides(g, P)
    ok = fresh[None, :] & (side != 0) & (conf >= g.f("min_conf", 0.0)[:, None])
    ok = ok & (P.get("spread_bps")[None, :] <= g.f("max_spread", 30.0)[:, None])
    atr = _atr1h(g, P)
    ok = ok & (atr > 0) & (atr >= g.f("atr_min", 0.0)[:, None])
    a = np.where(atr > 0, atr, 1.0)
    n1 = P.get("ret_3600s")[None, :] / a
    n4 = P.get("ret_14400s")[None, :] / a
    trend = g.f("trend_min", 0.0)[:, None]
    tol = g.f("n4_tol", 0.75)[:, None]
    bad = ((side > 0) & ((n1 < trend) | (n4 < -tol))) | \
          ((side < 0) & ((n1 > -trend) | (n4 > tol)))
    return np.where(ok & ~bad, side, 0).astype(np.int8)


@vec("v133_hybrid")
def _v133_hybrid(g, P):
    dside, dconf, fresh = _feed_sides(g, P, dir_params=True)
    ok = fresh[None, :] & (dside != 0) & (dconf >= g.f("dir_min_conf", 0.0)[:, None])
    entries = g.s("entry", "")
    out = np.zeros((g.n, P.S), dtype=np.int8)
    for e in sorted(set(entries)):
        if not strategies.hybrid_entry_ok(e):
            continue                    # scalar path refuses non-row triggers too
        sel = np.array([x == e for x in entries])
        if not sel.any():
            continue
        sub = Group(e, g.scope, [g.names[i] for i in np.flatnonzero(sel)],
                    np.flatnonzero(sel), [g.p[i] for i in np.flatnonzero(sel)])
        fn = FAMILY_VEC.get(e)
        if fn is not None:
            trig = fn(sub, P)
        else:                           # row family without a vector form (C7)
            sfn = strategies.SIGNALS[e]
            rows = [P.panel.rows[c] for c in P.idx]
            trig = np.array([[sfn(r, p) for r in rows] for p in sub.p],
                            dtype=np.int8).reshape(sub.n, len(rows))
        trig = np.where(sub.ok_mask()[:, None], trig, 0)
        d = dside[sel]
        out[sel] = np.where(ok[sel] & (trig == d), d, 0).astype(np.int8)
    return out


# ------------------------------------------------------------------- builder
def build_groups(strats):
    """[Group] for every vectorisable family present in ``strats``."""
    buckets = {}
    order = []
    for i, s in enumerate(strats):
        fam = s["family"]
        if fam not in FAMILY_VEC:
            continue
        key = (fam, s.get("scope") or "all")
        g = buckets.get(key)
        if g is None:
            g = buckets[key] = ([], [], [])
            order.append(key)
        g[0].append(i)
        g[1].append(s["name"])
        g[2].append(s["params"])
    out = []
    for key in order:
        idx, names, params = buckets[key]
        out.append(Group(key[0], key[1], names, idx, params))
    return out
