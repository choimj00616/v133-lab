"""Promotion-gate V3 (pre-registered 2026-11-19 04:38, `reports/prereg_gate_v3.md`).

V3 changes **only the selection step**: the null variance becomes ``V = 1/T_eff`` and the
trial count becomes ``N_eff`` (sign-correlation clusters).  Strictness then comes from the
locked holdout (``ho_t >= 1.0``; 121 days on the registered window) plus the sealed H2 region.

Design rules that this module implements (spec §3):
  * ``t_eff(x, q)``  NW-Bartlett effective sample size, ``f = max(1, 1 + 2 sum (1-k/(q+1)) rho_k)``
  * ``n_eff(series, N)``  complete linkage on ``1 - sign_corr``, merges at ``rho >= 0.5``,
    ``N_eff = clip(K/S_used*N, K, N)``; unequal lengths / common window < 30 bars / S_used < 3
    / any NaN or SD=0 series (dropped) are boundary rules, not tuning knobs
  * ``dsr_v3(x, N_eff, lane)``  Deflated Sharpe with ``sr0 = sqrt(1/T_eff) * E[max|H0|]``
  * ``holdout_stats(x_ho, lane, days)``  ``ho_t = ho_sr * sqrt(days/365)``; ``days`` defaults to
    ``HO_DAYS`` = 121 (the registered window, legacy epoch 0).  WP-J J3 (2026-11-22, coordinator
    decision, prereg amendment): ``validate.gate`` passes the ACTUAL holdout length of the active
    epoch, so ``ho_t`` is a correct t = SR * sqrt(years) on any epoch (a fixed 121-day factor on a
    365-day holdout would demand an annual SR >= 1.74 instead of t >= 1).  Bit-identical for
    epoch 0 and every 121-day epoch; HO_T_MIN stays 1.0; covered by the mandatory null calibration.

Safety: the flag is the environment variable ``MH_GATE_V3`` (never a constant in
``mhconfig.py`` / ``paper.py``, which are inside the TERMS_V2 hash set) and the numbers come
from a frozen snapshot file (``MH_V3_SNAPSHOT``) whose sha256 must match
``MH_V3_SNAPSHOT_SHA256``.  Anything unexpected raises :class:`GateV3Error`; the caller then
keeps the V2 gate, which is the stricter path (fail closed).

This module is imported by ``mh.validate.gate`` only when a ``n_eff`` value is passed in, so
with the flag off the V1/V2 code path is bit-identical.
"""
import hashlib
import json
import math
import os

import numpy as np

from mh import mhconfig as C

# ---- frozen lane constants (prereg §2) -----------------------------------
HO_DAYS = 121
DSR_MIN = 0.95
HO_T_MIN = 1.0
RHO_CUT = 0.5
MIN_BARS = 30
Z95 = 1.6448536269514722               # one-sided 95 % normal quantile (reporting: DSR 0.95 threshold)
LANE_UPY = {"4h": 2190, "1h": 365, "1d": 365}     # 4 h bars per year / days per year
LANE_Q = {"4h": 6, "1h": 5, "1d": 5}              # NW lags: 6 bars = 1 day, 5 days
V3_LANES = ("4h", "1h", "1d")                      # 5m/15m stay on V2 (§2)


class GateV3Error(RuntimeError):
    """Any condition under which V3 must not be used (the caller keeps V2)."""


def enabled():
    return str(os.environ.get("MH_GATE_V3", "0")).strip().lower() in ("1", "true", "yes", "on")


def lane_params(lane):
    """(UPY, q) of ``lane``; the live lane is cross-checked against ``mhconfig``.

    The check is by **lane name**, not by bar hours: ``BAR_HOURS >= 4`` is also true for the 1d
    lane, which needs ``q = 5 days`` (not 6 bars) and ``UPY = 365``.  The frozen table is the
    authority; a mismatch means the lane config moved under V3 and V3 must not run.
    """
    if lane not in LANE_UPY:
        raise GateV3Error("lane %r is not a V3 lane" % (lane,))
    upy, q = LANE_UPY[lane], LANE_Q[lane]
    if lane == C.LANE:
        hours = {"4h": 4.0, "1h": 1.0, "1d": 24.0}[lane]
        live_upy = int(round(C.BARS_PER_YEAR)) if lane == "4h" else 365
        # DAILY_SR is true only for sub-4h lanes (the 1d lane already books daily returns)
        if abs(float(C.BAR_HOURS) - hours) > 1e-9 or bool(C.DAILY_SR) != (lane == "1h") \
                or live_upy != upy:
            raise GateV3Error("mhconfig lane %r (bar %.3fh, daily_sr=%s, UPY=%d) does not match "
                              "the frozen V3 lane table (UPY=%d, q=%d)"
                              % (lane, C.BAR_HOURS, C.DAILY_SR, live_upy, upy, q))
    return upy, q


# ------------------------------------------------------------------ statistics
def ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def nppf(p):
    """Inverse normal CDF (Acklam-style refinement of a bisection root of ``erf``)."""
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ncdf(mid) < p:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    e = ncdf(x) - p
    u = e * math.sqrt(2.0 * math.pi) * math.exp(x * x / 2.0)
    return x - u / (1.0 + x * u / 2.0)


def expected_max_sr(n_trials, var_sr=1.0):
    """E[max |H0|] of ``n_trials`` iid zero-skill strategies (Bailey & Lopez de Prado)."""
    if n_trials < 2:
        return 0.0                     # N_eff = K = 1: the threshold is Z95 alone
    g = 0.5772156649015329
    return math.sqrt(var_sr) * ((1.0 - g) * nppf(1.0 - 1.0 / n_trials)
                                + g * nppf(1.0 - 1.0 / (n_trials * math.e)))


def acf(x, q):
    """Biased sample autocorrelations rho_1..rho_q (denominator sum (x-xbar)^2), finite only."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    xc = x - x.mean()
    d0 = float(xc @ xc)
    out = np.zeros(q)
    if T < q + 5 or d0 <= 0:
        return out, T
    for k in range(1, q + 1):
        out[k - 1] = float(xc[k:] @ xc[:-k]) / d0
    return out, T


def t_eff(x, q):
    """(T_eff, f, rho) with the frozen NW-Bartlett kernel and ``f = max(1, f)``."""
    rho, T = acf(x, q)
    f = 1.0
    for k in range(1, q + 1):
        f += 2.0 * (1.0 - k / (q + 1.0)) * rho[k - 1]
    f = max(1.0, float(f))
    return T / f, f, rho


def complete_linkage_K(D, cut=RHO_CUT):
    """Complete linkage on a distance matrix; count merges at height <= cut.

    The merged cluster stays in slot ``a`` and ``b`` leaves the active list, ties go to the
    first minimum in row-major order (the only tie-break rule, prereg §3).
    """
    n = D.shape[0]
    if n <= 1:
        return max(1, n)
    D = np.array(D, float, copy=True)
    np.fill_diagonal(D, np.inf)
    active = list(range(n))
    K = n
    while len(active) > 1:
        sub = D[np.ix_(active, active)]
        flat = int(np.argmin(sub))
        i, j = divmod(flat, sub.shape[1])
        if i == j or sub[i, j] > cut + 1e-12:
            break
        a, b = active[i], active[j]
        new = np.maximum(D[a], D[b])
        D[a, :] = new
        D[:, a] = new
        D[a, a] = np.inf
        D[b, :] = np.inf
        D[:, b] = np.inf
        active.pop(j)
        K -= 1
    return K


def sign_corr_matrix(series):
    """Pearson correlation of ``sign(x)`` vectors, ddof=0 (input series must be aligned)."""
    S = len(series)
    P = np.ones((S, S))
    sg = [np.sign(np.nan_to_num(np.asarray(s, float))) for s in series]
    for i in range(S):
        for j in range(i + 1, S):
            a, b = sg[i], sg[j]
            if len(a) != len(b) or len(a) < MIN_BARS:
                continue
            sa, sb = a.std(), b.std()
            if not np.isfinite(sa) or not np.isfinite(sb) or sa <= 0 or sb <= 0:
                continue
            P[i, j] = P[j, i] = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
    return P


def n_eff(series, N, rho_cut=RHO_CUT):
    """``N_eff`` of the frozen boundary rules (unequal length / short window / S_used<3 fail closed)."""
    arrs = [np.asarray(s, float) for s in series]
    if not arrs:
        return {"status": "fail_closed", "reason": "no series"}
    if len(set(len(a) for a in arrs)) != 1:
        return {"status": "fail_closed", "reason": "series not clipped to the common window",
                "lengths": sorted(set(len(a) for a in arrs))}
    n_bars = len(arrs[0])
    if n_bars < MIN_BARS:
        return {"status": "fail_closed", "reason": "common window %d bars < %d" % (n_bars, MIN_BARS)}
    keep = []
    dropped_nan = dropped_sd = 0
    for a in arrs:
        if not np.all(np.isfinite(a)):
            dropped_nan += 1
            continue
        if np.sign(a).std() <= 0:
            dropped_sd += 1
            continue
        keep.append(a)
    S_used = len(keep)
    if S_used < 3:
        return {"status": "fail_closed", "reason": "S_used=%d < 3" % S_used,
                "S": len(arrs), "S_used": S_used,
                "dropped_nan": dropped_nan, "dropped_sd": dropped_sd}
    P = sign_corr_matrix(keep)
    K = complete_linkage_K(1.0 - P, rho_cut)
    ne = float(min(max(K / S_used * N, K), N))
    return {"status": "ok", "S": len(arrs), "S_used": S_used, "K": int(K), "n_eff": ne,
            "n_global_trials": int(N), "dropped_nan": dropped_nan, "dropped_sd": dropped_sd}


def dsr_v3(x, n_eff_val, lane):
    """Deflated Sharpe on the selection window with ``V = 1/T_eff`` (spec §3-3)."""
    upy, q = lane_params(lane)
    x = np.asarray(x, float)
    if not np.all(np.isfinite(x)):
        return {"status": "fail_closed", "reason": "non-finite selection series"}
    T = len(x)
    if T < 30 or np.std(x, ddof=1) <= 0:
        return {"status": "fail_closed", "reason": "degenerate selection series"}
    teff, f, _rho = t_eff(x, q)
    sr = float(np.mean(x) / np.std(x, ddof=1))
    z = (x - x.mean()) / x.std()
    sk = float(np.mean(z ** 3))
    ku = float(np.mean(z ** 4))
    sr0 = math.sqrt(1.0 / teff) * expected_max_sr(n_eff_val, 1.0)
    den = math.sqrt(max(1e-12, 1.0 - sk * sr + (ku - 1.0) / 4.0 * sr * sr))
    d = ncdf((sr - sr0) * math.sqrt(max(teff - 1.0, 1.0)) / den)
    return {"status": "ok", "dsr": d, "sr_u": sr, "sr0_u": sr0, "t_eff": float(teff), "f": f,
            "sr_ann": sr * math.sqrt(upy), "skew": sk, "kurt": ku, "den": den}


LR_Q_MULT = 4                          # D3b: long-run lag = 4 x the frozen NW lag (4h 24 bars, days 20)


def dsr_v3_lr(x, n_eff_val, lane, q_mult=LR_Q_MULT):
    """D3b (2026-11-21 decision, prereg amendment): the V3 DSR with the long-run-variance
    correction — the same formula as :func:`dsr_v3` but ``T_eff`` from the NW-Bartlett kernel
    at ``q_mult`` x the frozen lag.  The prereg (§10-1) measured that ``q`` lags understate the
    long-run variance of a persistent book 3-4x; this statistic is binding **in AND** with
    :func:`dsr_v3`, so it can only remove passes.  :func:`dsr_v3` itself is unchanged (golden
    fixture)."""
    upy, q = lane_params(lane)
    ql = int(q) * int(q_mult)
    x = np.asarray(x, float)
    if not np.all(np.isfinite(x)):
        return {"status": "fail_closed", "reason": "non-finite selection series"}
    T = len(x)
    if T < max(30, ql + 5) or np.std(x, ddof=1) <= 0:
        return {"status": "fail_closed", "reason": "degenerate selection series for the long-run lag"}
    teff, f, _rho = t_eff(x, ql)
    sr = float(np.mean(x) / np.std(x, ddof=1))
    z = (x - x.mean()) / x.std()
    sk = float(np.mean(z ** 3))
    ku = float(np.mean(z ** 4))
    sr0 = math.sqrt(1.0 / teff) * expected_max_sr(n_eff_val, 1.0)
    den = math.sqrt(max(1e-12, 1.0 - sk * sr + (ku - 1.0) / 4.0 * sr * sr))
    d = ncdf((sr - sr0) * math.sqrt(max(teff - 1.0, 1.0)) / den)
    return {"status": "ok", "dsr": d, "t_eff": float(teff), "f": f, "q": ql, "sr0_u": sr0}


def n_eff_at(info, n_union):
    """D3a: the snapshot's cluster ratio ``K/S_used`` applied to the **current** shared-union N,
    ``clip(K/S_used * N, K, N)``; never below the snapshot's own ``n_eff`` (the union only
    grows, and a smaller value would loosen the threshold)."""
    K = int(info.get("K", 0))
    S_used = int(info.get("S_used", 0))
    snap = float(info["n_eff"])
    if S_used <= 0 or K <= 0 or not n_union:
        return snap
    N = float(n_union)
    live = float(min(max(K / S_used * N, K), N))
    return max(snap, live)


def holdout_stats(xho, lane, days=HO_DAYS):
    """``ho_sr`` (annualised) and ``ho_t = ho_sr*sqrt(days/365)``; ``ho_t_corr`` is recorded only.
    ``days`` = holdout length in days (the gate passes the active epoch's, WP-J J3)."""
    upy, q = lane_params(lane)
    x = np.asarray(xho, float)
    if not np.all(np.isfinite(x)):
        return {"status": "fail_closed", "reason": "non-finite holdout series"}
    if len(x) < 10 or np.std(x, ddof=1) <= 0:
        return {"status": "fail_closed", "reason": "degenerate holdout series"}
    sr_u = float(np.mean(x) / np.std(x, ddof=1))
    ho_sr = sr_u * math.sqrt(upy)
    ho_t = ho_sr * math.sqrt(days / 365.0)
    _te, f_ho, _r = t_eff(x, q)
    return {"status": "ok", "ho_sr": ho_sr, "ho_t": ho_t, "ho_t_corr": ho_t / math.sqrt(max(1.0, f_ho)),
            "f_ho": f_ho, "n": len(x)}


def decide(xsel, xho, lane, n_global, series, days=HO_DAYS):
    """V3 selection + holdout AND decision (the V2 residual conditions live in ``validate.gate``)."""
    ne = n_eff(series, n_global)
    out = {"n_eff": ne}
    if ne.get("status") != "ok":
        out["decide"] = "fail_closed"
        return out
    d = dsr_v3(xsel, ne["n_eff"], lane)
    h = holdout_stats(xho, lane, days)
    out["dsr_v3"] = d
    out["holdout"] = h
    if d.get("status") != "ok" or h.get("status") != "ok":
        out["decide"] = "fail_closed"
    elif d["dsr"] >= DSR_MIN and h["ho_t"] >= HO_T_MIN:
        out["decide"] = "pass"
    else:
        out["decide"] = "fail"
    return out


# ------------------------------------------------------------------ frozen snapshot
def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_snapshot(path=None, sha_expected=None, db_path=None):
    """Read and verify the frozen N_eff snapshot; any doubt raises :class:`GateV3Error`.

    The gate may only use the file (never a live recomputation, never a per-lane N): the
    snapshot was taken in one read transaction before the flag was set (prereg §11-5/7).
    """
    path = path or os.environ.get("MH_V3_SNAPSHOT", "")
    sha_expected = sha_expected or os.environ.get("MH_V3_SNAPSHOT_SHA256", "")
    if not path or not os.path.isfile(path):
        raise GateV3Error("MH_V3_SNAPSHOT missing: %r" % (path,))
    if not sha_expected:
        raise GateV3Error("MH_V3_SNAPSHOT_SHA256 missing")
    got = _sha256_file(path)
    if got != sha_expected.strip().lower():
        raise GateV3Error("snapshot sha256 %s != %s" % (got, sha_expected))
    with open(path) as f:
        doc = json.load(f)
    if doc.get("kind") != "gate_v3_neff_snapshot":
        raise GateV3Error("snapshot kind %r" % (doc.get("kind"),))
    want_db = os.path.abspath(db_path or C.DB_PATH)
    if os.path.abspath(str(doc.get("db", ""))) != want_db:
        raise GateV3Error("snapshot db %r != gate db %r" % (doc.get("db"), want_db))
    return doc, got


def lane_n_eff(doc, lane, snapshot_sha):
    """Per-lane ``n_eff`` record from a verified snapshot; fail closed when unusable."""
    if lane not in LANE_UPY:
        raise GateV3Error("lane %r is not a V3 lane" % (lane,))
    blk = (doc.get("lanes") or {}).get(lane)
    if not isinstance(blk, dict):
        raise GateV3Error("snapshot has no lane %r" % (lane,))
    if blk.get("status") != "ok" or not blk.get("n_eff"):
        raise GateV3Error("lane %r snapshot status %r (%s)"
                          % (lane, blk.get("status"), blk.get("reason")))
    K = int(blk.get("K", 0))
    N = int(blk.get("n_global_trials", doc.get("n_global_trials", 0)))
    ne = float(blk["n_eff"])
    if not (K <= ne <= N and ne > 0):            # clip invariant: K <= N_eff <= N
        raise GateV3Error("lane %r snapshot N_eff=%.3f outside [K=%d, N=%d]" % (lane, ne, K, N))
    return {"n_eff": ne, "S": int(blk.get("S", 0)),
            "S_used": int(blk.get("S_used", 0)), "K": K,
            "n_global_trials": N,
            "window": blk.get("window"), "snapshot_sha256": snapshot_sha,
            "snapshot_created_kst": doc.get("created_kst"), "spec": "gate_v3"}
