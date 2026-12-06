"""Many-ingredient learner of the rebuilt lab: pooled ridge on cross-sectional ranks (lab/MACRO.md section 6).

* ``rank_features``: every feature (T, N) -> member percentile rank minus 1/2 on each row (NaN / ineligible -> 0,
  i.e. neutral), so features are comparable and outliers cannot dominate.
* ``forward_target``: for decision row t, the cross-sectional rank (minus 1/2) of the return a position decided at
  t would earn: the sum of log returns over rows ``t+lag+1 .. t+lag+horizon``. The target of row t is known only
  at row ``t + lag + horizon``; ``fit`` uses decision rows whose target row is <= the training cut.
* ``fit``: ``beta = (A + lam * tr(A)/K * I)^-1 b`` with ``A = X'X``, ``b = X'y`` pooled over (row, asset) members.
  One fixed ``lam`` (no tuning): shrinkage is what filters weak ingredients.
* ``score``: ``X[t] @ beta`` (NaN for ineligible assets).

Nothing here reads a row after the one it is asked about; ``fit`` is the only function that looks forward, and
only inside the training rows it is given (tested).
"""
from __future__ import annotations

import numpy as np


def rank_rows(x: np.ndarray, member: np.ndarray) -> np.ndarray:
    """Percentile rank minus 1/2 among members with a finite value per row; others 0. Average ranks for ties."""
    x = np.asarray(x, dtype=float)
    T, N = x.shape
    out = np.zeros((T, N))
    for t in range(T):
        idx = np.flatnonzero(member[t] & np.isfinite(x[t]))
        n = idx.size
        if n < 2:
            continue
        v = x[t, idx]
        order = np.argsort(v, kind="stable")
        r = np.empty(n)
        r[order] = np.arange(1, n + 1)
        sv = v[order]
        i = 0
        while i < n:                                  # average ranks over ties
            j = i
            while j + 1 < n and sv[j + 1] == sv[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = (i + j + 2) / 2.0
            i = j + 1
        out[t, idx] = (r - 0.5) / n - 0.5
    return out


def rank_features(feats: dict[str, np.ndarray], names: list[str], member: np.ndarray) -> np.ndarray:
    """(T, N, K) ranked design in the order of ``names``."""
    return np.stack([rank_rows(feats[n], member) for n in names], axis=2)


def forward_target(ret: np.ndarray, member: np.ndarray, lag: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """(y, known_row): y[t] = rank - 1/2 of the log return over rows t+lag+1 .. t+lag+horizon among members of
    row t with a complete forward window; known_row[t] = t + lag + horizon (T if beyond the panel)."""
    ret = np.asarray(ret, dtype=float)
    T, N = ret.shape
    lg = np.where(np.isfinite(ret), np.log1p(np.maximum(ret, -0.999999)), np.nan)
    fwd = np.full((T, N), np.nan)
    for t in range(T):
        a, b = t + lag + 1, t + lag + horizon
        if b >= T:
            break
        w = lg[a:b + 1]
        fwd[t] = np.where(np.isfinite(w).sum(axis=0) >= int(np.ceil(0.8 * horizon)), np.nansum(w, axis=0), np.nan)
    ok = member & np.isfinite(fwd)
    y = rank_rows(fwd, ok)
    y[~ok] = np.nan
    known = np.minimum(np.arange(T) + lag + horizon, T)
    return y, known


def fit(X: np.ndarray, y: np.ndarray, rows: np.ndarray, lam: float) -> np.ndarray:
    """Pooled ridge over the decision ``rows`` (bool (T,)); samples = members with a finite target."""
    K = X.shape[2]
    A = np.zeros((K, K))
    b = np.zeros(K)
    n = 0
    for t in np.flatnonzero(rows):
        m = np.isfinite(y[t])
        if m.sum() < 2:
            continue
        x = X[t, m]
        A += x.T @ x
        b += x.T @ y[t, m]
        n += int(m.sum())
    if n == 0:
        raise ValueError("no training sample")
    pen = lam * np.trace(A) / K
    return np.linalg.solve(A + pen * np.eye(K), b)


def score(X: np.ndarray, beta: np.ndarray, member: np.ndarray) -> np.ndarray:
    s = X @ beta
    return np.where(member, s, np.nan)


def train_rows(T: int, known: np.ndarray, decision: np.ndarray, cut_row: int) -> np.ndarray:
    """Decision rows whose target is known at or before ``cut_row`` (inclusive)."""
    return decision & (known <= cut_row) & (np.arange(T) <= cut_row)
