"""Candidate grammar ``G2``: fundamental features ``F2`` alone and combined with the price features ``F1``.

Same signal syntax, rank definition and 12 configurations as ``G1`` (``lab.search.grammar``; its
``signal_values`` / ``pct_rank`` / ``configs`` are reused unchanged). Every G2 signal contains at least one F2
feature, so no G2 signal repeats a G1 signal. Families (``a``, ``b`` in F2; ``x`` in F1):

* ``S|a|s``                                   37 x 2
* ``P|a|s1|b|s2|w`` (a < b) and ``P|a|s1|x|s2|w`` 12 per pair
* ``X|a|b|s`` (a < b) and ``X|a|x|s``          2 per pair
* ``C|a|s|b|h`` (a != b), ``C|a|s|x|h``, ``C|x|s|a|h``   4 per ordered pair
"""
from __future__ import annotations

import hashlib
import inspect
import itertools
import sys
from typing import Iterator

from lab.search import fasteval, features, features_fund, fund, grammar
from lab.search.grammar import MODES, QS, REBALANCES, WEIGHTS, config_key, configs, pct_rank, signal_values  # noqa: F401

GRAMMAR_VERSION = "G2"


def signals(fn: tuple[str, ...] = features_fund.FEATURE_NAMES,
            px: tuple[str, ...] = features.FEATURE_NAMES) -> Iterator[str]:
    sg = ("+", "-")
    for a in fn:
        for s in sg:
            yield f"S|{a}|{s}"
    pairs = list(itertools.combinations(fn, 2)) + [(a, x) for a in fn for x in px]
    for a, b in pairs:
        for s1, s2 in itertools.product(sg, sg):
            for w in WEIGHTS:
                yield f"P|{a}|{s1}|{b}|{s2}|{w}"
    for a, b in pairs:
        for s in sg:
            yield f"X|{a}|{b}|{s}"
    ordered = list(itertools.permutations(fn, 2)) + [(a, x) for a in fn for x in px] + [(x, a) for a in fn for x in px]
    for a, b in ordered:
        for s in sg:
            for h in ("hi", "lo"):
                yield f"C|{a}|{s}|{b}|{h}"


def grammar_hash() -> str:
    h = hashlib.sha256()
    for src in (features.module_source(), features_fund.module_source(), inspect.getsource(fund),
                inspect.getsource(grammar), inspect.getsource(sys.modules[__name__]), fasteval.module_source()):
        h.update(src.encode("utf-8"))
    return h.hexdigest()
