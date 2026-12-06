"""Candidate grammar ``G1`` for track B: a deterministic, enumerable space of cross-sectional signals built from the
``F1`` features, crossed with portfolio configurations.

Signal families (``r_f`` = cross-sectional percentile rank of feature ``f`` among the universe members with a finite
value on the decision row, pandas ``rank(method='average', pct=True)``; ``s`` = sign, +1 long high / -1 long low):

* ``S|f|s``             single feature, raw value ``s * f`` (ordering identical to the rank)
* ``P|f1|s1|f2|s2|w``   rank blend ``s1 * w * r_f1 + s2 * (1-w) * r_f2``, ``f1 < f2``, ``w in {1/3, 1/2, 2/3}``
* ``X|f1|f2|s``         rank interaction ``s * (r_f1 - 1/2) * (r_f2 - 1/2)``, ``f1 < f2``
* ``C|f1|s1|f2|h``      conditional sort: ``s1 * r_f1`` among names with ``r_f2 > 1/2`` (``h = hi``) or ``<= 1/2``
                        (``lo``); other names NaN (excluded from both legs)

Any NaN input -> NaN signal. Configurations: rebalance ``{5, 21}`` x ``q {0.1, 0.2, 0.3}`` x mode ``{ls, lh}``
= 12 per signal. A *candidate* is (signal, configuration); every candidate evaluated is counted.
"""
from __future__ import annotations

import hashlib
import inspect
import itertools
import sys
from typing import Iterator

import numpy as np
import pandas as pd

from lab.search import fasteval, features

GRAMMAR_VERSION = "G1"
REBALANCES: tuple[int, ...] = (5, 21)
QS: tuple[float, ...] = (0.1, 0.2, 0.3)
MODES: tuple[str, ...] = ("ls", "lh")
WEIGHTS: tuple[str, ...] = ("1/3", "1/2", "2/3")
_W = {"1/3": 1.0 / 3.0, "1/2": 0.5, "2/3": 2.0 / 3.0}


def configs() -> list[tuple[int, float, str]]:
    """Candidate configurations in evaluation order (rebalance-major, then q, then mode)."""
    return [(rb, q, m) for rb in REBALANCES for q in QS for m in MODES]


def config_key(rb: int, q: float, mode: str) -> str:
    return f"rb{rb}|q{q:g}|{mode}"


def signals(names: tuple[str, ...] = features.FEATURE_NAMES) -> Iterator[str]:
    """Every signal id of G1, deterministic order."""
    sg = ("+", "-")
    for f in names:
        for s in sg:
            yield f"S|{f}|{s}"
    for f1, f2 in itertools.combinations(names, 2):
        for s1, s2 in itertools.product(sg, sg):
            for w in WEIGHTS:
                yield f"P|{f1}|{s1}|{f2}|{s2}|{w}"
    for f1, f2 in itertools.combinations(names, 2):
        for s in sg:
            yield f"X|{f1}|{f2}|{s}"
    for f1, f2 in itertools.permutations(names, 2):
        for s in sg:
            for h in ("hi", "lo"):
                yield f"C|{f1}|{s}|{f2}|{h}"


def grammar_hash() -> str:
    """sha256 over the sources that define a candidate's meaning (features, grammar, evaluator)."""
    h = hashlib.sha256()
    for src in (features.module_source(), inspect.getsource(sys.modules[__name__]), fasteval.module_source()):
        h.update(src.encode("utf-8"))
    return h.hexdigest()


def pct_rank(V: np.ndarray) -> np.ndarray:
    """Row-wise average percentile rank of finite values (NaN stays NaN)."""
    return pd.DataFrame(V).rank(axis=1, method="average", pct=True).to_numpy()


def signal_values(sig: str, raw: dict[str, np.ndarray], rank: dict[str, np.ndarray]) -> np.ndarray:
    """(B, M) signal values on one rebalance grid from gathered raw feature values and their ranks."""
    p = sig.split("|")
    kind = p[0]
    sgn = {"+": 1.0, "-": -1.0}
    if kind == "S":
        return sgn[p[2]] * raw[p[1]]
    if kind == "P":
        w = _W[p[5]]
        return sgn[p[2]] * w * rank[p[1]] + sgn[p[4]] * (1.0 - w) * rank[p[3]]
    if kind == "X":
        return sgn[p[3]] * (rank[p[1]] - 0.5) * (rank[p[2]] - 0.5)
    if kind == "C":
        r2 = rank[p[3]]
        with np.errstate(invalid="ignore"):
            keep = (r2 > 0.5) if p[4] == "hi" else (r2 <= 0.5)
        return np.where(keep & np.isfinite(r2), sgn[p[2]] * rank[p[1]], np.nan)
    raise ValueError(f"unknown signal kind in {sig!r}")
