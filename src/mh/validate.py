"""Selection / validation logic: folds, fitness, Deflated Sharpe, time-shift null,
locked holdout and the promotion gate.

All windows are lane-derived (``mhconfig.bars``); the 4 h lane reproduces the historical
integers exactly (WARM 420, holdout 720 bars, shift 540..3285 bars / >=300 bars).  Lanes
below 4 h compute SR / DSR on daily net returns (``backtest.ret_unit``).
"""
import hashlib
import json
import math

import numpy as np

from mh import backtest as B
from mh import mhconfig as C

WARM = C.WARM                                # bars of warm-up before scoring
HOLD_BARS = C.HOLD_BARS

# ------------------------------------------------------------------ holdout epochs (A3/A4/G1/G3)
# ``None`` = the legacy epoch, whose bounds are the mhconfig constants read **at call time**
# (tests monkeypatch ``C.H2_START_MS``).  ``evolve.run_cycle`` sets the DB's active epoch before
# ``prepare()`` so forked workers inherit it.
_EPOCH = None


class EpochError(RuntimeError):
    """The active epoch cannot be applied to this panel (no selection region)."""


def set_epoch(ep):
    """Install the active holdout epoch (dict from ``db.active_epoch``) or None (legacy)."""
    global _EPOCH
    _EPOCH = None if ep is None else dict(ep)


def current_epoch():
    """Effective epoch: a legacy epoch always reports the live constants."""
    ep = _EPOCH
    if ep is None or ep.get("legacy"):
        return {"epoch_id": int(ep["epoch_id"]) if ep else int(getattr(C, "LEGACY_EPOCH_ID", 0)),
                "legacy": True, "sel_end_ms": int(getattr(C, "HOLDOUT_START_MS", 0) or 0),
                "ho_start_ms": int(getattr(C, "HOLDOUT_START_MS", 0) or 0),
                "ho_end_ms": int(getattr(C, "H2_START_MS", 0) or 0), "read_budget": None,
                "label": (ep or {}).get("label", "legacy")}
    return {"epoch_id": int(ep["epoch_id"]), "legacy": False, "sel_end_ms": int(ep["sel_end_ms"]),
            "ho_start_ms": int(ep["ho_start_ms"]), "ho_end_ms": int(ep["ho_end_ms"]),
            "read_budget": ep.get("read_budget"), "label": ep.get("label"),
            "reconstruction": bool(ep.get("reconstruction"))}


def _ms_index(p, ms):
    return int(min(max(int(np.searchsorted(np.asarray(p.ts), int(ms), side="left")), 0), p.T))


def holdout_index(p):
    """First bar at/after the locked holdout start (A6).

    A fixed wall-clock instant (``C.HOLDOUT_START_MS``) is used instead of ``T - HOLD_BARS``
    so new bars extend the holdout instead of sliding old holdout bars into the selection
    region.  Falls back to the length rule for panels that end before the locked start
    (tests, short replays).  Under an explicit (non-legacy) epoch: the first bar at/after the
    epoch's holdout start, no fallback."""
    ep = current_epoch()
    if not ep["legacy"]:
        return _ms_index(p, ep["ho_start_ms"])
    ms = getattr(C, "HOLDOUT_START_MS", 0)
    if ms:
        i = int(np.searchsorted(np.asarray(p.ts), ms, side="left"))
        if 0 < i < p.T:
            return i
    return p.T - HOLD_BARS


_LANE_START_MS = None          # v3ind split instant installed by evolve.prepare (None = look up)


def set_lane_selection_start(ms):
    global _LANE_START_MS
    _LANE_START_MS = None if ms is None else int(ms)


def _first_scorable(p):
    u = p.universe(C.UNIVERSE_TOP).sum(1)
    ok = np.nonzero(u >= 30)[0]
    return (int(ok[0]) if len(ok) else 0) + WARM


def lane_selection_plan(p, frac=None):
    """D12 follow-up: the v3ind split instant for the current epoch on panel ``p``:
    ``first + frac * (sel_end - first)`` bars, ``first`` = first scorable bar, ``sel_end`` = the
    epoch's selection end.  Returned as absolute ms (``start_ms``) for storage."""
    frac = float(getattr(C, "V3IND_SCREEN_FRAC", 0.4) if frac is None else frac)
    first = _first_scorable(p)
    ep = current_epoch()
    sel = _ms_index(p, ep["sel_end_ms"]) if ep["sel_end_ms"] else p.T - HOLD_BARS
    if not (0 <= first < sel <= p.T):
        raise EpochError("no selection region to split (first %d, sel_end %d)" % (first, sel))
    idx = first + int(frac * (sel - first))
    return {"start_ms": int(p.ts[idx]), "frac": frac, "first_ms": int(p.ts[first]),
            "sel_end_ms": int(ep["sel_end_ms"]), "start_idx": int(idx), "first_idx": int(first),
            "sel_end_idx": int(sel)}


def regions(p):
    """(score_start, sel_end, T): score_start = first bar with >= 30 names + warm-up.

    ``sel_end`` never crosses into the locked holdout and always leaves >= ``HOLD_BARS``.
    Under an explicit epoch ``sel_end`` is exactly the epoch's selection end (the length rule
    would otherwise pick ``T - HOLD_BARS`` while the new holdout is young and score old, much
    read data as "holdout"); a panel that cannot hold the selection window raises."""
    s0 = _first_scorable(p)
    if getattr(C, "LANE_TAG", ""):
        # D12 follow-up (v3ind only): GP folds start at the stored split instant, after the
        # terminal-screening window.  Not resolved -> fail closed (no silent overlap).
        st = _LANE_START_MS
        if st is None:
            st = int(getattr(C, "SELECTION_START_MS", 0) or 0)
        if not st:
            raise EpochError("lane %r: GP selection start not resolved for this epoch "
                             "(python -m mh.db lane-selection-start)" % C.LANE_TAG)
        s0 = max(s0, _ms_index(p, st))
    ep = current_epoch()
    if not ep["legacy"]:
        sel_end = _ms_index(p, ep["sel_end_ms"])
        if sel_end <= s0 + 50:
            raise EpochError("epoch %s: selection end %d <= score start %d + 50"
                             % (ep["epoch_id"], sel_end, s0))
        return s0, sel_end, p.T
    sel_end = min(p.T - HOLD_BARS, holdout_index(p))
    if sel_end <= s0 + 50:                    # degenerate panel: keep the length rule
        sel_end = p.T - HOLD_BARS
    return s0, sel_end, p.T


def folds(s0, sel_end, k=C.N_FOLDS):
    edges = np.linspace(s0, sel_end, k + 1).astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(k)]


def fitness_from(fold_m, nodes_):
    srs = np.array([m["sr"] for m in fold_m])
    expo = np.mean([m.get("expo", 0) for m in fold_m])
    f = float(np.mean(srs) - 0.5 * np.std(srs) - 0.01 * nodes_)
    if expo < 0.3:
        f -= 1.0                                     # mostly-flat books are not strategies
    return f, int((srs > 0).sum())


# ------------------------------------------------------------------ statistics
def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _nppf(p):
    # Acklam-style rational approximation via bisection on erf (adequate here)
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _ncdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def expected_max_sr(n_trials, var_sr):
    """Expected maximum per-period SR of n_trials iid zero-skill strategies."""
    if n_trials < 2 or var_sr <= 0:
        return 0.0
    g = 0.5772156649
    return math.sqrt(var_sr) * ((1 - g) * _nppf(1 - 1.0 / n_trials) + g * _nppf(1 - 1.0 / (n_trials * math.e)))


def dsr(x, n_trials, var_sr):
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) for per-period returns x.

    ``x`` must be in the lane's Sharpe unit (daily for lanes below 4 h) and ``var_sr``
    measured on the same unit; the statistic itself is unit-invariant.
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 30 or np.std(x) <= 0:
        return 0.0
    sr = np.mean(x) / np.std(x, ddof=1)
    z = (x - x.mean()) / x.std()
    sk = float(np.mean(z ** 3))
    ku = float(np.mean(z ** 4))
    sr0 = expected_max_sr(n_trials, var_sr)
    den = math.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4 * sr * sr))
    return _ncdf((sr - sr0) * math.sqrt(T - 1) / den)


def shift_null_p(w, p, lo, hi, actual_sr_bar, n=100, seed=0):
    """Time-shift null: same weights (same turnover / cross-section), lagged by
    90 d .. 1.5 y so they are unrelated to the returns they are applied to.

    One test needs at least ``SHIFT_MIN`` bars of overlap after the shift, so a short lane
    window (24-36 months at 15 m / 5 m) can run out of admissible shifts.  When fewer than
    ``SHIFT_MIN_SUCCESS`` shifts are admissible and the lane is below 4 h, the p-value
    fails closed (1.0) instead of passing on one or two shifts.
    """
    rng = np.random.default_rng(seed)
    xr = np.nan_to_num(p.xret)
    fd = np.nan_to_num(p.fund)
    dw = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, w.shape[1]), w.dtype))).sum(1)
    beat, done = 0, 0
    for _ in range(n):
        k = int(rng.integers(C.SHIFT_LO, C.SHIFT_HI))
        a = max(lo, k + 1)
        if hi - a < C.SHIFT_MIN:
            continue
        ws = w[a - 1 - k:hi - 1 - k]
        net = (ws * (xr[a:hi] - fd[a:hi])).sum(1) - B.PERP * dw[a - 1 - k:hi - 1 - k]
        net = B.ret_unit(net)
        sd = net.std(ddof=1)
        sr = net.mean() / sd if sd > 0 else 0
        beat += sr >= actual_sr_bar
        done += 1
    if done < C.SHIFT_MIN_SUCCESS and C.NULL_FAIL_CLOSED:
        return 1.0
    return (1 + beat) / (1 + done) if done else 1.0


def _sr_unit(x):
    y = B.ret_unit(x)
    sd = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
    return float(np.mean(y)) / sd if sd > 0 else 0.0


def genome_seed(g):
    """Deterministic per-genome seed (G9): sha256 of the canonical genome JSON (never ``hash()``,
    which is salted per process)."""
    h = hashlib.sha256(json.dumps(g, sort_keys=True, separators=(",", ":"), default=str).encode())
    return int(h.hexdigest()[:8], 16)


def shift_null_p2(w, p, lo, hi, n=100, seed=0):
    """Time-shift null with the **same accounting** for actual and shifted books (G9).

    Both books go through ``B.pnl`` — the accounting of ``B.run``: per-name cost matrix
    (``B.cost_matrix``: base + liquidity add-on), drift turnover, frozen/delisted names and their
    terminal loss, funding.  The shifted book is ``w`` delayed by ``k`` bars (zeros before), and
    both SRs are taken on the **same** rows ``[a, hi)`` (``a = max(lo, k+1)``), so a short
    admissible window compares like with like.  Fails closed (1.0) on **every** lane when fewer
    than ``ceil(SHIFT_MIN_SUCCESS * n / 100)`` shifts are admissible.  The caller seeds it per
    genome.  (The legacy ``shift_null_p`` keeps its flat ``B.PERP`` cost on purpose: the gate
    takes the max of both, so changing it could only lower that max.)"""
    rng = np.random.default_rng(seed)
    w = np.asarray(w, np.float32)
    act_all = np.asarray(B.pnl(w, p)["net"], float)
    beat, done = 0, 0
    for _ in range(n):
        k = int(rng.integers(C.SHIFT_LO, C.SHIFT_HI))
        a = max(lo, k + 1)
        if hi - a < C.SHIFT_MIN:
            continue
        ws = np.zeros_like(w)
        ws[k:] = w[:-k]
        sh = np.asarray(B.pnl(ws, p)["net"], float)[a:hi]
        beat += _sr_unit(sh) >= _sr_unit(act_all[a:hi])
        done += 1
    need = int(math.ceil(C.SHIFT_MIN_SUCCESS * n / 100.0))
    if done < need and getattr(C, "NULL_FAIL_CLOSED_ALL", True):
        return 1.0
    return (1 + beat) / (1 + done) if done else 1.0


def btc_corr(s, p, lo, hi):
    b = B.ret_unit(np.nan_to_num(p.xret[lo:hi, p.btc]))
    x = B.ret_unit(s["net"][lo:hi])
    if len(b) != len(x) or np.std(b) == 0 or np.std(x) == 0:
        return 0.0
    return float(np.corrcoef(x, b)[0, 1])


# ------------------------------------------------------------------ evaluation
def evaluate(g, p, fl=None, sel_end=None, nodes_=1, exec_lag=None):
    """Fitness on the selection region only (holdout untouched).

    ``fl``/``sel_end`` let a caller score a cheaper slice (multi-fidelity).
    ``exec_lag`` > 1 delays execution (robustness re-run at the gate)."""
    if fl is None:
        s0, sel_end, _ = regions(p)
        fl = folds(s0, sel_end)
    ml_start = max(0, fl[0][0] - 10) if g["kind"] == "ml" else 0
    s, w = B.run(g, p, ml_start=ml_start, exec_lag=exec_lag)
    fm = [B.metrics(s, a, b) for a, b in fl]
    fit, pos = fitness_from(fm, nodes_)
    lo, hi = fl[0][0], sel_end
    allm = B.metrics(s, lo, hi)
    # WP-J J6 (diagnostic only, audit G17): the same fitness formula on all folds but the last,
    # and the last fold's SR, so the run record can report their rank correlation over the
    # stage-2 population.  ``fitness`` itself is unchanged.
    if len(fm) >= 2:
        fit_inner = float(fitness_from(fm[:-1], nodes_)[0])
        sr_last = float(fm[-1]["sr"])
    else:
        fit_inner = sr_last = None
    res = {"fitness": fit, "pos_folds": pos, "n_folds": len(fl), "folds": [round(m["sr"], 3) for m in fm],
           "fit_inner": fit_inner, "sr_last_fold": sr_last,
           "sr": allm["sr"], "sr_bar": allm["sr_bar"], "ret": allm["ret"], "mdd": allm["mdd"],
           "turn": allm["turn"], "expo": allm["expo"], "gross": allm.get("gross", 0),
           "fund": allm.get("fund", 0), "cost": allm.get("cost", 0),
           "btc_corr": btc_corr(s, p, lo, hi)}
    return res, s, w, (lo, hi)


def h2_index(p):
    """First bar of the sealed H2 region (never read by the gate).  ``T`` when unset.

    Compared as an ms instant, not a bar index, and rounded so that the last bar the gate may
    use is one whose whole holding period (bar end + execution lag) lies before H2: otherwise
    the final bar of the holdout would book one execution step inside the sealed region.

    Under an explicit epoch the seal is the epoch's ``ho_end_ms``."""
    ep = current_epoch()
    ms = (ep["ho_end_ms"] if not ep["legacy"] else (getattr(C, "H2_START_MS", 0) or 0))
    if not ms:
        return p.T
    limit = ms - C.EXEC_MS
    i = int(np.searchsorted(np.asarray(p.ts), limit, side="right"))
    return int(min(max(i, 0), p.T))


def spot_share(w, p, lo, hi):
    """Share of exposure (sum |w|) held in names with a point-in-time spot hedge leg."""
    if hi <= lo:
        return 1.0
    a = np.abs(w[lo:hi])
    tot = float(a.sum())
    if tot <= 0:
        return 1.0
    return float((a * p.a["has_spot"][lo:hi]).sum() / tot)


def holdout_days(ep):
    """WP-J J3: holdout length (days) the V3 ``ho_t`` is computed on.  Legacy epoch 0: the
    registered ``gate_v3.HO_DAYS`` (= 121, and its bounds HOLDOUT_START_MS..H2_START_MS are exactly
    121 days); any other epoch: its ACTUAL length ``(ho_end_ms - ho_start_ms) / 86 400 000``, so a
    121-day epoch gives exactly 121.0 and a bit-identical ``ho_t``."""
    from mh import gate_v3 as G3
    if ep.get("legacy"):
        return G3.HO_DAYS
    return (int(ep["ho_end_ms"]) - int(ep["ho_start_ms"])) / 86_400_000.0


def v3_epoch_ok(ep):
    """Wave 2 (D3, "V3 stays"; prereg §9 amended): V3 may run under an epoch whose holdout lasts
    at least ``gate_v3.HO_DAYS``.  WP-J J3: ``ho_t`` is computed on the epoch's actual holdout
    length (:func:`holdout_days`), so a longer holdout is a longer, correctly scaled t; a shorter
    one is still refused.  The legacy epoch is the window V3 was registered on."""
    if ep.get("legacy"):
        return True
    from mh import gate_v3 as G3
    return (int(ep["ho_end_ms"]) - int(ep["ho_start_ms"])) >= int(G3.HO_DAYS) * 86_400_000


def attempt_multiplicity(ep, reads_before):
    """D3c: the factor by which the null / placebo p-value of one gate attempt is multiplied.

    Family = every gate attempt (holdout read) of the epoch, counted in the shared read counter
    (all lanes, all DBs).  Attempts arrive one at a time and the family size is not known in
    advance, so a fixed-m Holm/Bonferroni is not valid here.  Two valid choices, both FWER <= alpha
    by the union bound:
      * budgeted epoch (read_budget B, enforced by refusal): at most B attempts can ever exist,
        so plain **Bonferroni over B**: factor = B (B = EPOCH_READ_BUDGET = 10);
      * unbudgeted (legacy) epoch: **alpha spending** alpha_m = alpha / (m (m + 1)) for the m-th
        attempt, sum_m 1/(m(m+1)) = 1; factor = m (m + 1).
    ``reads_before`` None (a direct call without a read claim) counts as the first attempt.
    The factor is non-decreasing in m and >= 1, so the corrected p is never below the raw p."""
    m = int(reads_before or 0) + 1
    bud = ep.get("read_budget")
    if (not ep.get("legacy")) and bud is not None:
        return {"method": "bonferroni_budget", "m": m, "budget": int(bud), "factor": float(max(1, int(bud)))}
    return {"method": "alpha_spending_m(m+1)", "m": m, "budget": None, "factor": float(m * (m + 1))}


# review MAJOR 2: everything the gate decision or the search feeding it depends on
_GATE_FILES = ("validate.py", "gate_v3.py", "backtest.py", "feats.py", "genome.py", "mhconfig.py",
               "fillmodel.py", "evolve.py", "db.py", "panel.py")
_GATE_HASH = None


def gate_code_hash():
    """D3d: sha256 over the code the gate decision depends on (line endings normalised, so a
    Windows checkout and the server hash the same).  A null calibration is valid only for this
    exact code."""
    global _GATE_HASH
    if _GATE_HASH is None:
        import os
        d = os.path.dirname(os.path.abspath(__file__))
        h = hashlib.sha256()
        for f in _GATE_FILES:
            with open(os.path.join(d, f), "rb") as fh:
                h.update(f.encode() + b"\0" + fh.read().replace(b"\r\n", b"\n") + b"\0")
        _GATE_HASH = h.hexdigest()
    return _GATE_HASH


def cp_upper(x, n, conf=0.95):
    """One-sided Clopper-Pearson upper bound of a binomial rate (x false passes in n books)."""
    x, n = int(x), int(n)
    if n <= 0:
        return 1.0
    if x >= n:
        return 1.0
    if x == 0:
        return float(1.0 - (1.0 - conf) ** (1.0 / n))
    try:
        from scipy.stats import beta
        return float(beta.ppf(conf, x + 1, n - x))
    except Exception:  # noqa: BLE001 - bisection on the binomial tail
        def tail(pp):
            return sum(math.comb(n, k) * pp ** k * (1 - pp) ** (n - k) for k in range(x + 1))
        lo_, hi_ = 0.0, 1.0
        for _ in range(100):
            mid = 0.5 * (lo_ + hi_)
            if tail(mid) > 1.0 - conf:
                lo_ = mid
            else:
                hi_ = mid
        return hi_


def _not_read(reason, ep, extra=None):
    """Gate result for an attempt that did **not** read the holdout (G5/G12): ``holdout_read``
    False tells the caller not to stamp ``gated_ts``/``dsr`` and to return the read claim."""
    out = {"dsr": 0.0, "null_p": 1.0, "ho_sr": 0.0, "ho_ret": 0.0, "ho_mdd": 0.0,
           "passed": False, "spot_share": None, "hedge_ok": False, "rule": None,
           "h2_bars": 0, "sr_lag2": None, "lag2_ok": False,
           "sr": 0.0, "sr_bar": 0.0, "pos_folds": 0, "btc_corr": 0.0, "fitness": 0.0,
           "holdout_read": False, "not_read_reason": reason,
           "epoch_id": ep["epoch_id"], "epoch_legacy": bool(ep["legacy"])}
    out.update(extra or {})
    return out


def carry_lag_series(w, p, lag=1):
    """Carry book with execution delayed by ``lag`` more bars (G4: ``B.run`` ignores
    ``exec_lag`` for carry, so the held weights are lagged here and re-booked with the same
    carry accounting ``B._carry_series``)."""
    lag = max(1, int(lag))
    if lag >= len(w):
        wl = np.zeros_like(w)
    else:
        wl = np.vstack([np.zeros((lag, w.shape[1]), w.dtype), w[:-lag]])
    return B._carry_series(wl, p)


def _entry_settlement_flip(w, p):
    """Review minor 9: for every entry into a name, the first funding SETTLEMENT the position
    receives (first bar u after the entry with w[u-1] > 0 and fund[u] != 0, while the position is
    still held) is booked with the opposite sign: delta = -2 x 0.5 w fd = -w fd at that bar.  The
    first BAR after entry usually carries no funding on 1h/4h grids, which made the old flip a
    no-op."""
    w = np.asarray(w)
    T, N = w.shape
    fd = np.nan_to_num(np.asarray(p.fund, np.float64))
    adj = np.zeros(T)
    held = w > 0
    for n in np.nonzero(held.any(0))[0]:
        h = held[:, n]
        starts = np.nonzero(h & ~np.concatenate([[False], h[:-1]]))[0]
        for e in starts:
            u = e + 1
            while u < T and h[u - 1]:
                if fd[u, n] != 0.0:
                    adj[u] += float(w[u - 1, n]) * fd[u, n]
                    break
                u += 1
    return adj


def carry_stress(s, w, p, lo, hi, cost_mult=None):
    """G4 stress of a carry book on the **selection** window (holdout untouched):

    * ``cost_x``: trading cost multiplied by ``CARRY_STRESS_COST_MULT``;
    * ``fund_flip``: the first funding settlement after every new entry is booked with the
      opposite sign (the carry flips right after you enter — the classic way funding books lose);
    * ``both``: the two together.  ``ok`` = SR of ``both`` > 0."""
    m = float(C.CARRY_STRESS_COST_MULT if cost_mult is None else cost_mult)
    adj = _entry_settlement_flip(w, p)
    base = np.asarray(s["net"], float)
    cost = np.asarray(s["cost"], float)
    variants = {"cost_x": base + (m - 1.0) * cost, "fund_flip": base - adj,
                "both": base + (m - 1.0) * cost - adj}
    out = {"cost_mult": m}
    for k, x in variants.items():
        out["sr_" + k] = float(B.metrics({"net": x, "turn": s["turn"], "expo": s["expo"],
                                          "gross": s["gross"], "fund": s["fund"], "cost": cost},
                                         lo, hi)["sr"])
    out["ok"] = bool(out["sr_both"] > 0)
    return out


def null_reps(ep=None):
    """Null resolution (review round): 999 replicates on a budgeted epoch (min p 0.001, x the
    Bonferroni factor B=10 -> 0.01 <= 0.05, so a real effect can pass), 100 on the legacy epoch
    (unchanged)."""
    ep = current_epoch() if ep is None else ep
    if (not ep.get("legacy")) and ep.get("read_budget") is not None:
        return int(getattr(C, "NULL_REPS_BUDGETED", 999))
    return int(getattr(C, "NULL_REPS_LEGACY", 100))


def carry_placebo_p(g, p, lo, hi, sr_bar, R, seed=0, chunk=111):
    """Placebo p-value of a carry book from ``R`` random-membership books.  ``R`` > ``chunk`` is
    run in seeded chunks (``B.carry_placebo_srbar`` holds R x T floats; 999 x 1h-size would be
    ~350 MB).  ``R`` <= ``chunk`` is the historical single call (bit-identical on epoch 0)."""
    if R <= chunk:
        pl = B.carry_placebo_srbar(g, p, lo, hi, R=int(R))
        return (1.0 + float((pl >= sr_bar).sum())) / (1.0 + len(pl)), int(len(pl))
    beat, done, i = 0, 0, 0
    while done < R:
        r = min(chunk, R - done)
        pl = B.carry_placebo_srbar(g, p, lo, hi, R=int(r), seed=int(seed) + 7919 * (i + 1))
        beat += int((pl >= sr_bar).sum())
        done += int(len(pl))
        i += 1
    return (1.0 + beat) / (1.0 + done), done


def gate(g, p, n_trials, var_sr, nodes_=1, n_eff=None, read=None, claim=None, on_touch=None):
    """Promotion gate; the only place the locked holdout is read (never H2).

    ``var_sr`` is the lane's pooled full-fidelity SR variance.  When the lane cannot estimate
    it yet (too few full-fidelity trials), the gate fails closed instead of borrowing another
    lane's dispersion: a 4 h per-bar variance is ~6x smaller than a daily one and would
    inflate the DSR.

    ``n_eff`` switches to the pre-registered V3 selection statistic (`mh.gate_v3`,
    `reports/prereg_gate_v3.md`): the selection-step null variance becomes ``1/T_eff`` and
    the trial count becomes the snapshot's ``N_eff`` (live union N, D3a).  ``var_sr`` is then
    unused.

    2026-11-21 (WP-F).  Every change only removes passes; the old conditions are all still in
    ``ok``: G5/G12 not-read paths, holdout epochs, G9 ``max(legacy, same-window)`` null, G4 carry
    lag-2 + stress, G15 holdout BTC bound, D3b long-run DSR (V3), D3c multiplicity, V3 under any
    epoch whose holdout is >= ``HO_DAYS``.  D3d (calibration) is enforced by the caller.

    Review round — **the holdout is touched last** and the touch is explicit:
      1. every selection-only statistic is computed first (DSR / V3 DSR / long-run DSR, lag-2,
         carry stress, time-shift nulls or carry placebo with ``null_reps(ep)`` replicates);
      2. on a **budgeted** epoch a book that already fails a selection-only condition stops
         here: verdict ``gated_out_selection``, ``holdout_read`` False, no read is used (a
         read can only ever lower a pass; skipping it cannot make anything pass);
      3. then the read is taken: ``claim()`` (a callable returning ``{"granted",
         "reads_before"}``, the atomic shared-store claim made by the worker) or a pre-granted
         ``read`` dict; refused -> ``not_read`` (``read_budget_exhausted``);
      4. ``on_touch(claim)`` writes a durable marker **before** the first holdout row is used,
         so a job killed after this point is known to have read the holdout;
      5. holdout statistics (``B.metrics`` of the holdout, V3 ``ho_t``, carry ``spot_share`` over
         the holdout, holdout BTC correlation) and the decision.
    D3c multiplicity: budgeted epoch -> the full Bonferroni factor B on every read from the first
    one (valid for any adaptively chosen sequence of at most B candidates: the refusal makes a
    (B+1)-th read impossible, so FWER <= sum of B per-read levels alpha/B = alpha); legacy ->
    alpha spending ``m(m+1)`` with m from the claim.  The correction covers gate-attempt
    multiplicity only; the search multiplicity is the DSR's job and the null calibration's.
    """
    ep = current_epoch()
    read = dict(read or {})
    budgeted = (not ep["legacy"]) and ep.get("read_budget") is not None
    reps = null_reps(ep)
    if n_eff is None and (not var_sr or var_sr <= 0):
        return _not_read("var_sr_missing", ep)
    if not ep["legacy"]:
        if n_eff is not None and not v3_epoch_ok(ep):
            return _not_read("v3_holdout_shorter_than_ho_days", ep,
                             {"v3": {"gate": "v3", "fail_closed": True, "n_eff": float(n_eff),
                                     "reason": "epoch holdout shorter than gate_v3.HO_DAYS"}})
        if not read.get("granted") and claim is None:
            return _not_read("no_read_claim", ep)
    res, s, w, (lo, hi) = evaluate(g, p, nodes_=nodes_)
    T = p.T
    h2 = h2_index(p)
    ho_lo = hi if ep["legacy"] else holdout_index(p)
    if not ep["legacy"]:
        if h2 >= T:
            return _not_read("holdout_immature", ep)
        if ho_lo < hi or h2 <= ho_lo:
            return _not_read("epoch_bounds_bad", ep)
    if h2 <= hi:
        # G12: the V2 path used to set h2 = T here and read the holdout through the sealed
        # region to the panel end.  Both paths now fail closed without reading.
        return _not_read("h2_index does not bound the holdout", ep,
                         {"v3": {"gate": "v3", "fail_closed": True, "n_eff": float(n_eff),
                                 "reason": "h2_index does not bound the holdout"}}
                         if n_eff is not None else None)
    if n_eff is not None and h2 >= T:
        # V3 needs both ends to bound the holdout (prereg §6/§11): h2 > sel_end AND h2 < T.
        return _not_read("h2_index does not bound the holdout", ep,
                         {"v3": {"gate": "v3", "fail_closed": True, "n_eff": float(n_eff),
                                 "reason": "h2_index does not bound the holdout"}})
    # ------------------------------------------------ 1. selection-only statistics
    v3 = None
    xsel = B.ret_unit(s["net"][lo:hi])
    dv = lr = None
    if n_eff is None:
        d = dsr(xsel, n_trials, var_sr)
        d_sel_ok = bool(d >= C.PROMOTE_DSR)
    else:
        from mh import gate_v3 as G3
        dv = G3.dsr_v3(xsel, float(n_eff), C.LANE)
        if dv.get("status") != "ok":
            d, d_sel_ok = 0.0, False
        else:
            d = float(dv["dsr"])
            lr = G3.dsr_v3_lr(xsel, float(n_eff), C.LANE)
            # D3b: the long-run-variance DSR is binding together with the V3 DSR
            d_sel_ok = bool(d >= G3.DSR_MIN and lr.get("status") == "ok" and float(lr["dsr"]) >= G3.DSR_MIN)
    # robustness: a one-bar-longer execution delay must not flip the sign or halve the edge
    lag2_ok, sr_lag2 = True, None
    stress = None
    if g["kind"] != "carry":
        r2, _s2, _w2, _ = evaluate(g, p, fl=[(lo, hi)], sel_end=hi, nodes_=nodes_, exec_lag=2)
        sr_lag2 = r2["sr"]
        lag2_ok = bool(res["sr"] <= 0 or sr_lag2 >= 0.5 * res["sr"])
    else:
        # G4: the same robustness rule on lagged carry weights (was skipped for carry)
        sr_lag2 = float(B.metrics(carry_lag_series(w, p, 1), lo, hi)["sr"])
        lag2_ok = bool(res["sr"] <= 0 or sr_lag2 >= 0.5 * res["sr"])
        stress = carry_stress(s, w, p, lo, hi)
    rule = None
    null_legacy = null_same = None
    proxy = None
    n_null = None
    if g["kind"] == "carry":
        # carry earns a structural funding premium, not a cross-sectional bet, so the
        # time-shift null does not apply; the evolved ranking must beat R random eligible books
        nullp, n_null = carry_placebo_p(g, p, lo, hi, res["sr_bar"],
                                        reps if budgeted else int(getattr(C, "CARRY_PLACEBO_R", 100)),
                                        seed=genome_seed(g))
        rule = "carry_spot_hedgeable_v1"
        ps = getattr(B, "proxy_share", None)
        if ps is not None:
            # F6: share of held weight priced by the premium-index proxy (selection window)
            proxy = ps({k: np.asarray(v)[lo:hi] for k, v in s.items() if k in ("proxy", "expo")})
    else:
        null_legacy = shift_null_p(w, p, lo, hi, res["sr_bar"], n=reps)
        null_same = shift_null_p2(w, p, lo, hi, n=reps, seed=genome_seed(g))
        nullp = max(null_legacy, null_same)
        n_null = reps
    null_raw = nullp
    stress_ok = True if stress is None else bool(stress["ok"])
    sel_btc_ok = bool(abs(res["btc_corr"]) <= C.PROMOTE_MAX_BTC_CORR)
    pos_ok = bool(res["pos_folds"] >= C.MIN_POS_FOLDS)
    base = {"epoch_id": ep["epoch_id"], "epoch_legacy": bool(ep["legacy"]), "null_p_raw": null_raw,
            "null_reps": n_null, "null_p_legacy": null_legacy, "null_p_same_window": null_same,
            "carry_stress": stress, "proxy_share": proxy, "rule": rule, "sr_lag2": sr_lag2,
            "lag2_ok": lag2_ok, "read_budget": ep.get("read_budget"),
            "fill_floor": ({k: (getattr(B, "_FILL", {}).get("state") or {}).get(k) for k in ("usable", "stamp")}
                           if hasattr(B, "_FILL") else None),
            **{k: res[k] for k in ("sr", "sr_bar", "pos_folds", "btc_corr", "fitness")}}
    if budgeted:
        mult = attempt_multiplicity(ep, 0)               # factor B, fixed from the first read
        nullp_pre = min(1.0, float(null_raw) * mult["factor"])
        sel_fail = [name for name, okk in (("dsr", d_sel_ok), ("null_p", nullp_pre <= C.PROMOTE_NULL_P),
                                           ("lag2", lag2_ok), ("pos_folds", pos_ok),
                                           ("btc_corr", sel_btc_ok), ("carry_stress", stress_ok)) if not okk]
        if sel_fail:
            # 2. a selection-only failure never spends a holdout read
            out = dict(base, dsr=d, null_p=nullp_pre, null_mult=mult, passed=False, holdout_read=False,
                       holdout_touched=False, not_read_reason="failed_selection", selection_verdict=True,
                       selection_failed=sel_fail, ho_sr=None, ho_ret=None, ho_mdd=None,
                       spot_share=None, hedge_ok=None, h2_bars=int(T - h2),
                       null_p_basis="adjusted_epoch_budget_v2")
            if n_eff is not None:
                out["v3"] = {"gate": "v3", "fail_closed": dv.get("status") != "ok", "n_eff": float(n_eff),
                             "dsr": d, "dsr_lr": (float(lr["dsr"]) if lr and lr.get("status") == "ok" else None),
                             "selection_only": True}
            return out
    # ------------------------------------------------ 3. take the read
    if claim is not None:
        c = claim() or {}
        if not c.get("granted"):
            return dict(_not_read("read_budget_exhausted", ep), **{k: v for k, v in base.items()
                                                                   if k not in ("epoch_id", "epoch_legacy")})
        read = dict(read, **c)
    before = read.get("reads_before")
    mult = attempt_multiplicity(ep, before)
    nullp = min(1.0, float(null_raw) * mult["factor"])
    # ------------------------------------------------ 4. durable touch marker, then the holdout
    if on_touch is not None:
        on_touch(read)
    ho = B.metrics(s, ho_lo, h2)
    if n_eff is None:
        d_ok = d_sel_ok
    else:
        from mh import gate_v3 as G3
        xho = B.ret_unit(s["net"][ho_lo:h2])
        ho_days = holdout_days(ep)                       # WP-J J3: the active epoch's real length
        hv = G3.holdout_stats(xho, C.LANE, ho_days)
        if dv.get("status") != "ok" or hv.get("status") != "ok":
            # V3 cannot judge this book: fail closed (never fall back to the looser statistic)
            d, d_ok = 0.0, False
            v3 = {"gate": "v3", "fail_closed": True, "n_eff": float(n_eff),
                  "reason": dv.get("reason") or hv.get("reason")}
        else:
            upy, q = G3.lane_params(C.LANE)
            teff = float(dv["t_eff"])
            d_ok = bool(d_sel_ok and float(hv["ho_t"]) >= G3.HO_T_MIN)
            sr0_u = float(dv["sr0_u"])
            thr_u = sr0_u + G3.Z95 / math.sqrt(max(teff - 1.0, 1.0))
            v3 = {"gate": "v3", "fail_closed": False, "n_eff": float(n_eff), "dsr": d,
                  "ho_t": float(hv["ho_t"]), "ho_sr_v3": float(hv["ho_sr"]),
                  "ho_t_corr": float(hv["ho_t_corr"]), "t_eff": teff,
                  "f": float(dv["f"]), "sr0_u": sr0_u, "sr_ann": float(dv["sr_ann"]),
                  "den": float(dv["den"]), "skew": float(dv["skew"]), "kurt": float(dv["kurt"]),
                  "q": int(q), "upy": int(upy),
                  "sr0_ann": sr0_u * math.sqrt(upy), "thr_ann": thr_u * math.sqrt(upy),
                  "h2_bars": int(T - h2), "ho_days": float(ho_days)}
            te4, f4, _r4 = G3.t_eff(xsel, 4 * int(q))
            v3["shadow"] = {"dsr_v2": (float(dsr(xsel, n_trials, var_sr)) if var_sr and var_sr > 0
                                       else None),
                            "t_eff_q4x": float(te4), "f_q4x": float(f4)}
            v3["dsr_lr"] = float(lr["dsr"]) if lr.get("status") == "ok" else None
            v3["dsr_lr_q"] = lr.get("q")
            v3["dsr_lr_status"] = lr.get("status")
    if g["kind"] == "carry":
        ss = spot_share(w, p, lo, h2)
        hedge_ok = bool(ss >= C.PROMOTE_CARRY_SPOT_SHARE)
    else:
        ss = None
        hedge_ok = True
    ho_btc = btc_corr(s, p, ho_lo, h2)
    btc_ho_ok = bool(abs(ho_btc) <= getattr(C, "PROMOTE_MAX_BTC_CORR_HO", C.PROMOTE_MAX_BTC_CORR))
    # V3: dsr (V3 statistic) AND ho_t >= 1.0 replace the V2 DSR test; every other V2 condition
    # stays on (prereg §5).  On the V2 path d_ok is exactly the old ``d >= PROMOTE_DSR`` term.
    ok = (d_ok and nullp <= C.PROMOTE_NULL_P and hedge_ok and lag2_ok and pos_ok
          and ho["sr"] > C.PROMOTE_MIN_HOLDOUT_SHARPE and ho["ret"] > 0
          and sel_btc_ok and btc_ho_ok and stress_ok)
    one_shot = bool((not ep["legacy"]) and before is not None and int(before) == 0
                    and not ep.get("reconstruction"))
    out = dict(base, dsr=d, null_p=nullp, null_mult=mult,
               null_p_basis=("adjusted_epoch_budget_v2" if budgeted else "adjusted_epoch_attempts_v1"),
               ho_sr=ho["sr"], ho_ret=ho["ret"], ho_mdd=ho["mdd"], passed=bool(ok), spot_share=ss,
               hedge_ok=hedge_ok, h2_bars=int(T - h2), holdout_read=True, holdout_touched=True,
               one_shot=one_shot, reads_before=before, ho_btc_corr=ho_btc, btc_ho_ok=btc_ho_ok,
               ho_bounds_ms=[int(p.ts[ho_lo]), int(p.ts[h2 - 1])])
    if v3 is not None:
        out["v3"] = v3
    return out
