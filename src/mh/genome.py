"""Genomes for the mid-horizon lane: GP alpha trees, carry books and LightGBM
panel models, plus random generation, mutation, crossover and hashing.

Tree node encodings (JSON-able lists):
  ["f", name]                 terminal
  [uop, x]                    unary  (UNARY)
  [tsop, d, x]                time-series op, window d in WINDOWS
  [bop, a, b]                 binary (BINARY)
  ["lin", w, a, b]            w*z(a) + (1-w)*z(b)
"""
import copy
import hashlib
import json
import random

import numpy as np

from mh import feats as F
from mh import mhconfig as C

# WP-J J5 (2026-11-22, coordinator decision): rebalance periods below 24 h are no longer drawn for
# NEW genomes (was 4h, 8h, 1d, 3d).  Grounds: reports/e3_rebal_cost.md - 72 h -> 4 h raises turnover
# ~15x and flips the in-sample net from +0.75..0.80 to -0.29..-0.46.  Archived genomes with a
# shorter rebal still load and evaluate; a mutated / crossed child is moved onto this space
# (``_conform_book``).  WP-N (coordinator decision): the seeds obey the same rule - the GP seed
# helper in ``seeds()`` passes its book through ``_conform_book`` (the ML seed and the carry seeds
# already use 24 h / 72 h), so the 3 GP seeds written with a 4 h / 8 h rebalance (ret_6 reversal,
# fund_chg, delev_6) now rebalance every 24 h (their keys change on lanes where 4 h / 8 h != 24 h).
REBAL_HOURS_V1 = (4, 8, 24, 72)                    # the pre-WP-J space, for reference / tests
REBAL_HOURS = (24, 72)
BOOK_SPACE = {
    "rebal": tuple(sorted({C.bars(h) for h in REBAL_HOURS})),      # 1d, 3d
    "q": (0.1, 0.15, 0.2, 0.3, 0.4, 0.5),
    "wmode": ("rank", "quant"),
    "neutral": ("dollar", "beta"),
    "invvol": (False, True),
    "smooth": (0.0, 0.3, 0.5, 0.7, 0.85),
    "univ": (30, 50, 100, 150),
    "vt": (False, True),
    "gate": (None, "calm", "storm"),
    "gate_q": (0.6, 0.75, 0.9),
}
CARRY_TERMS = ("fund_last", "fund_3", "fund_18", "fund_42", "fund_180", "prem", "prem_6", "prem_42")
ML_HORIZONS = tuple(sorted({C.bars(h) for h in (4, 24, 72)}))          # 4h, 1d, 3d
ML_TRAIN = tuple(sorted({C.bars(h) for h in (4320, 8760, 17520)}))     # 180d, 1y, 2y
ML_RETRAIN = tuple(sorted({C.bars(h) for h in (360, 720, 1440)}))      # 15d, 30d, 60d
HOLD_SPACE = tuple(sorted({C.bars(h) for h in (24, 72, 168)}))         # 1d, 3d, 7d
# a lane may keep the universe narrow enough for its panel; BOOK_SPACE["univ"] is capped at the
# lane universe (never above it: asking for 50 columns when the panel only kept the ever-top-40
# would silently evaluate a survivorship-skewed subset)
BOOK_SPACE["univ"] = tuple(sorted({u for u in BOOK_SPACE["univ"] if u <= C.UNIVERSE_TOP}
                                  | {C.UNIVERSE_TOP}))


# ------------------------------------------------------------------ trees
def nodes(t):
    if t[0] == "f":
        return 1
    if t[0] in F.UNARY:
        return 1 + nodes(t[1])
    if t[0] in F.TSOPS:
        return 1 + nodes(t[2])
    if t[0] == "lin":
        return 1 + nodes(t[2]) + nodes(t[3])
    return 1 + nodes(t[1]) + nodes(t[2])


def depth(t):
    if t[0] == "f":
        return 1
    if t[0] in F.UNARY:
        return 1 + depth(t[1])
    if t[0] in F.TSOPS:
        return 1 + depth(t[2])
    if t[0] == "lin":
        return 1 + max(depth(t[2]), depth(t[3]))
    return 1 + max(depth(t[1]), depth(t[2]))


def children_idx(t):
    if t[0] == "f":
        return []
    if t[0] in F.UNARY:
        return [1]
    if t[0] in F.TSOPS:
        return [2]
    if t[0] == "lin":
        return [2, 3]
    return [1, 2]


def paths(t, pre=()):
    out = [pre]
    for i in children_idx(t):
        out += paths(t[i], pre + (i,))
    return out


def get_at(t, path):
    for i in path:
        t = t[i]
    return t


def set_at(t, path, sub):
    if not path:
        return sub
    t = copy.deepcopy(t)
    cur = t
    for i in path[:-1]:
        cur = cur[i]
    cur[path[-1]] = sub
    return t


def terms_of(t, acc=None):
    acc = [] if acc is None else acc
    if t[0] == "f":
        acc.append(t[1])
    for i in children_idx(t):
        terms_of(t[i], acc)
    return acc


def ops_of(t, acc=None):
    acc = [] if acc is None else acc
    if t[0] != "f":
        acc.append(t[0])
    for i in children_idx(t):
        ops_of(t[i], acc)
    return acc


def evaluate(t, p):
    """Signal of an expression tree; cross-sectional ops see only ``p.cs_mask`` names (D10)."""
    with F.cs_scope(p):
        return _evaluate(t, p)


def _evaluate(t, p):
    op = t[0]
    if op == "f":
        return F.terminal(p, t[1])
    if op in F.UNARY:
        return F.UNARY[op](_evaluate(t[1], p))
    if op in F.TSOPS:
        return F.TSOPS[op](_evaluate(t[2], p), int(t[1]))
    if op == "lin":
        w = float(t[1])
        return (w * F.cs_z(_evaluate(t[2], p)) + (1 - w) * F.cs_z(_evaluate(t[3], p))).astype(np.float32)
    return F.BINARY[op](_evaluate(t[1], p), _evaluate(t[2], p))


def canon(t):
    """Canonical string; commutative ops sorted so a+b == b+a."""
    op = t[0]
    if op == "f":
        return t[1]
    if op in F.UNARY:
        return f"{op}({canon(t[1])})"
    if op in F.TSOPS:
        return f"{op}{t[1]}({canon(t[2])})"
    if op == "lin":
        a, b, w = canon(t[2]), canon(t[3]), round(float(t[1]), 2)
        if b < a:
            a, b, w = b, a, round(1 - w, 2)
        return f"lin{w}({a},{b})"
    a, b = canon(t[1]), canon(t[2])
    if op in ("add", "mul", "max", "min") and b < a:
        a, b = b, a
    return f"{op}({a},{b})"


# ------------------------------------------------------------------ random
def rand_tree(rng, terms, d=3):
    if d <= 1 or rng.random() < 0.25:
        return ["f", rng.choice(terms)]
    r = rng.random()
    if r < 0.25:
        return [rng.choice(list(F.UNARY)), rand_tree(rng, terms, d - 1)]
    if r < 0.55:
        return [rng.choice(list(F.TSOPS)), rng.choice(F.WINDOWS), rand_tree(rng, terms, d - 1)]
    if r < 0.75:
        return ["lin", round(rng.uniform(0.15, 0.85), 2), rand_tree(rng, terms, d - 1), rand_tree(rng, terms, d - 1)]
    return [rng.choice(list(F.BINARY)), rand_tree(rng, terms, d - 1), rand_tree(rng, terms, d - 1)]


def rand_book(rng):
    b = {k: rng.choice(v) for k, v in BOOK_SPACE.items()}
    b["phase"] = rng.randrange(b["rebal"])
    return b


def rand_genome(rng, island):
    if island == "carry" and not C.ALLOW_CARRY:
        island = "free"                     # 15 m / 5 m lanes: carry is too expensive there
    if island == "carry" and rng.random() < 0.4:
        return rand_carry(rng)
    if C.ALLOW_ML and rng.random() < C.SHARE_ML:
        return rand_ml(rng, island)
    terms = F.island_terminals(island)
    for _ in range(20):
        t = rand_tree(rng, terms, rng.choice((2, 3, 3, 4)))
        if nodes(t) <= C.MAX_NODES:
            break
    else:
        # WP-J J5: 20 draws above the (smaller) cap used to keep the last oversize tree
        t = _clip_tree(t, rng, terms)
    return {"kind": "gp", "expr": t, "book": rand_book(rng)}


def rand_carry(rng):
    t = ["f", rng.choice(CARRY_TERMS)]
    if rng.random() < 0.5:
        t = ["ts_ewm", rng.choice(tuple(C.bars(h) for h in (12, 24, 72, 168))), t]
    return {"kind": "carry", "expr": t,
            "carry": {"k": rng.choice((3, 5, 8, 12, 20)), "min_apr": rng.choice((0.05, 0.1, 0.2, 0.3)),
                      "hold": rng.choice(HOLD_SPACE), "univ": rng.choice((50, 100, 150)),
                      "rebal": rng.choice(tuple(C.bars(h) for h in (24, 72))), "phase": 0}}


def rand_ml(rng, island):
    terms = F.island_terminals(island)
    k = rng.randint(5, min(14, len(terms)))
    return {"kind": "ml", "ml": {"feats": sorted(rng.sample(terms, k)), "h": rng.choice(ML_HORIZONS),
                                 "leaves": rng.choice((7, 15, 31)), "lr": rng.choice((0.03, 0.05, 0.1)),
                                 "trees": rng.choice((60, 120, 200)), "train": rng.choice(ML_TRAIN),
                                 "retrain": rng.choice(ML_RETRAIN)},
            "book": rand_book(rng)}


# ------------------------------------------------------------------ variation
def _clip_tree(t, rng, terms):
    while nodes(t) > C.MAX_NODES or depth(t) > C.MAX_DEPTH:
        ps = [q for q in paths(t) if q]
        if not ps:
            break
        q = rng.choice(ps)
        t = set_at(t, q, ["f", rng.choice(terms)])
    return t


def _conform_book(b):
    """WP-J J5: a child's book must lie in the current ``BOOK_SPACE["rebal"]``.  A rebal inherited
    from an archived parent outside it (4 h / 8 h) moves to the nearest allowed value (ties to the
    longer one; in practice the shortest allowed, 1 d) and the phase is reduced modulo the new rebal.
    Deterministic (no draw), so the generator's random stream is unchanged."""
    if not b or "rebal" not in b:
        return b
    space = BOOK_SPACE["rebal"]
    r = int(b["rebal"])
    if r not in space:
        b = dict(b)
        b["rebal"] = int(min(space, key=lambda v: (abs(v - r), -v)))
        b["phase"] = int(b.get("phase", 0)) % b["rebal"]
    return b


def mutate_book(b, rng, n=None):
    b = dict(b)
    keys = list(BOOK_SPACE)
    for k in rng.sample(keys, n or rng.choice((1, 1, 2))):
        b[k] = rng.choice(BOOK_SPACE[k])
    b["phase"] = b.get("phase", 0) % b["rebal"]
    if rng.random() < 0.2:
        b["phase"] = rng.randrange(b["rebal"])
    return _conform_book(b)


def mutate(g, rng, island):
    g = copy.deepcopy(g)
    terms = F.island_terminals(island)
    if g["kind"] == "carry":
        c = g["carry"]
        key = rng.choice(list(c))
        space = {"k": (3, 5, 8, 12, 20), "min_apr": (0.05, 0.1, 0.2, 0.3), "hold": HOLD_SPACE,
                 "univ": (50, 100, 150), "rebal": tuple(C.bars(h) for h in (24, 72)), "phase": (0,)}
        c[key] = rng.choice(space[key])
        if rng.random() < 0.4:
            g["expr"] = rand_carry(rng)["expr"]
        g["op"] = "mut"
        return g
    if g["kind"] == "ml":
        m = g["ml"]
        r = rng.random()
        if r < 0.4:
            fs = set(m["feats"])
            if rng.random() < 0.5 and len(fs) > 4:
                fs.discard(rng.choice(sorted(fs)))
            else:
                fs.add(rng.choice(terms))
            m["feats"] = sorted(fs)
        elif r < 0.7:
            key = rng.choice(("h", "leaves", "lr", "trees", "train", "retrain"))
            m[key] = rand_ml(rng, island)["ml"][key]
        else:
            g["book"] = mutate_book(g["book"], rng)
        g["book"] = _conform_book(g["book"])
        g["op"] = "mut"
        return g
    t = g["expr"]
    r = rng.random()
    if r < 0.25:  # subtree replacement
        q = rng.choice(paths(t))
        t = set_at(t, q, rand_tree(rng, terms, rng.choice((1, 2, 3))))
    elif r < 0.45:  # terminal swap
        ps = [q for q in paths(t) if get_at(t, q)[0] == "f"]
        q = rng.choice(ps)
        t = set_at(t, q, ["f", rng.choice(terms)])
    elif r < 0.6:  # window / weight jitter
        ps = [q for q in paths(t) if get_at(t, q)[0] in F.TSOPS or get_at(t, q)[0] == "lin"]
        if ps:
            q = rng.choice(ps)
            n = copy.deepcopy(get_at(t, q))
            if n[0] == "lin":
                n[1] = round(min(0.95, max(0.05, n[1] + rng.uniform(-0.2, 0.2))), 2)
            else:
                n[1] = rng.choice(F.WINDOWS)
            t = set_at(t, q, n)
        else:
            g["book"] = mutate_book(g["book"], rng)
    elif r < 0.7:  # operator swap (same arity)
        ps = [q for q in paths(t) if get_at(t, q)[0] != "f"]
        if ps:
            q = rng.choice(ps)
            n = copy.deepcopy(get_at(t, q))
            if n[0] in F.UNARY:
                n[0] = rng.choice(list(F.UNARY))
            elif n[0] in F.TSOPS:
                n[0] = rng.choice(list(F.TSOPS))
            elif n[0] in F.BINARY:
                n[0] = rng.choice(list(F.BINARY))
            t = set_at(t, q, n)
    elif r < 0.78:  # hoist (simplify)
        ps = [q for q in paths(t) if q]
        if ps:
            t = copy.deepcopy(get_at(t, rng.choice(ps)))
    elif r < 0.86:  # wrap: combine with a new factor
        t = ["lin", round(rng.uniform(0.5, 0.9), 2), t, rand_tree(rng, terms, 2)]
    else:
        g["book"] = mutate_book(g["book"], rng)
    g["expr"] = _clip_tree(t, rng, terms)
    g["book"] = _conform_book(g["book"])
    g["op"] = "mut"
    return g


def crossover(a, b, rng, island):
    """Subtree crossover for GP; feature-set recombination for ML; book mixing."""
    terms = F.island_terminals(island)
    if a["kind"] != b["kind"] or a["kind"] == "carry":
        child = copy.deepcopy(a if rng.random() < 0.5 else b)
        return mutate(child, rng, island)
    child = copy.deepcopy(a)
    if a["kind"] == "gp":
        qa = rng.choice(paths(a["expr"]))
        qb = rng.choice(paths(b["expr"]))
        child["expr"] = _clip_tree(set_at(a["expr"], qa, copy.deepcopy(get_at(b["expr"], qb))), rng, terms)
        if rng.random() < 0.2:  # blend: both full parents as factors
            child["expr"] = _clip_tree(["lin", 0.5, copy.deepcopy(a["expr"]), copy.deepcopy(b["expr"])], rng, terms)
    else:
        fa, fb = set(a["ml"]["feats"]), set(b["ml"]["feats"])
        common = fa & fb
        rest = sorted((fa | fb) - common)
        k = max(0, min(len(rest), rng.randint(2, 8)))
        child["ml"]["feats"] = sorted(common | set(rng.sample(rest, k)))[:16] or sorted(fa)
        for key in ("h", "leaves", "lr", "trees", "train", "retrain"):
            child["ml"][key] = (a if rng.random() < 0.5 else b)["ml"][key]
    # book: uniform crossover, rebal/phase kept as a unit
    ba, bb = a["book"], b["book"]
    nb = {}
    for k in BOOK_SPACE:
        nb[k] = (ba if rng.random() < 0.5 else bb)[k]
    src = ba if nb["rebal"] == ba["rebal"] else bb
    nb["phase"] = src.get("phase", 0) % nb["rebal"]
    child["book"] = _conform_book(nb)
    child["op"] = "cx"
    return child


# ------------------------------------------------------------------ identity / surrogate features
# F7 (2026-11-21): functionally identical genomes must share a key, otherwise the archive
# re-evaluates clones and the trial count N is inflated by non-trials.  Only rewrites that are
# EXACT for the backtest are applied (checked in test_upg_e):
#   * ``rank`` at the root of a GP / carry expression: the book ranks (GP) or orders (carry)
#     the signal cross-sectionally anyway, and cs_rank keeps order and ties (average ranks).
#     ``z`` is NOT stripped: it clips at +-5, which ties outliers and changes positions.
#     ``ssqrt`` is NOT stripped: float32 sqrt can merge two distinct inputs.
#   * ``rank(rank(x)) == rank(x)`` and ``neg(neg(x)) == x`` anywhere in the tree.
#   * WP-J J5 (rule set 2, ``CANON_RULES``): sign algebra that is BITWISE exact in IEEE-754
#     arithmetic (round-to-nearest is sign-symmetric and ``x - y`` is defined as ``x + (-y)``), at
#     any node, applied to already-normalised children:
#       add(a, neg b) = add(neg b, a) -> sub(a, b)      (exactly one argument negated)
#       sub(a, neg b) -> add(a, b)                      sub(neg a, neg b) -> sub(b, a)
#       mul(neg a, neg b) -> mul(a, b)                  div(neg a, neg b) -> div(a, b)
#     (``div`` is ``_safe_div``: its |b| < 1e-9 guard is symmetric in the sign of b.)  Rules that
#     would move a ``neg`` outward (e.g. add(neg a, neg b) -> neg(add(a, b))) are NOT used: they can
#     flip the sign of an exact zero.  Commutative argument order (add/mul/max/min, and the lin
#     flip) was already part of the key through ``canon()``; the grammar has no constant nodes, so
#     there is no positive-constant scaling to remove; ``z`` at the root is still NOT stripped
#     (clip at +-5, flat rows -> 0 and float32 merges create ties that move book positions;
#     counterexample in test_upg_j).  Keys of genomes whose normal form is unchanged by rule set 2
#     stay exactly as they were; ``key_v1`` (the 2026-11-21 normal form) is kept so that dedup
#     against archived rows still finds their twins (``evolve.is_known``).
#   * inactive book genes: ``gate_q`` when ``gate`` is None (canonical 0.75), ``phase`` modulo
#     ``rebal``; carry ``hold`` only matters through ceil(hold / rebal) (keep test at rebalance
#     rows), so it maps to the smallest HOLD_SPACE value of the same class; ML ``retrain``
#     below ``ML_RETRAIN_FLOOR`` is the floor.
# The trial ledger is untouched: N still counts every evaluated key (mh/db.py).
GATE_Q_CANON = 0.75
CANON_RULES = 2                 # 1 = the 2026-11-21 normal form, 2 = + WP-J sign algebra


def _sign_algebra(op, a, b):
    """Rule set 2 on a binary node with normalised children ``a``, ``b`` (see the table above)."""
    na, nb = a[0] == "neg", b[0] == "neg"
    if op == "add" and na != nb:
        return ["sub", b, a[1]] if na else ["sub", a, b[1]]
    if op == "sub":
        if na and nb:
            return ["sub", b[1], a[1]]
        if nb:
            return ["add", a, b[1]]
    if op in ("mul", "div") and na and nb:
        return [op, a[1], b[1]]
    return [op, a, b]


def canon_tree(t, root=True, rules=None):
    """Simplified copy of an expression tree (exact rewrites only, see above).  ``rules`` =
    ``CANON_RULES`` by default; ``rules=1`` reproduces the 2026-11-21 normal form exactly."""
    rules = CANON_RULES if rules is None else int(rules)
    op = t[0]
    if op == "f":
        return list(t)
    if root and op in ("neg", "rank"):
        # root chain of neg / rank: ranks are order preserving (exact for the book), negs
        # cancel in pairs
        negs, x = 0, t
        while x[0] in ("neg", "rank"):
            negs += x[0] == "neg"
            x = x[1]
        x = canon_tree(x, root=False, rules=rules)
        return ["neg", x] if negs % 2 else x
    if op in F.UNARY:
        x = canon_tree(t[1], root=False, rules=rules)
        if op == "neg" and x[0] == "neg":
            return x[1]
        if op == "rank" and x[0] == "rank":
            return x
        return [op, x]
    if op in F.TSOPS:
        return [op, t[1], canon_tree(t[2], root=False, rules=rules)]
    if op == "lin":
        return ["lin", t[1], canon_tree(t[2], root=False, rules=rules),
                canon_tree(t[3], root=False, rules=rules)]
    a, b = canon_tree(t[1], root=False, rules=rules), canon_tree(t[2], root=False, rules=rules)
    if rules >= 2:
        return _sign_algebra(op, a, b)
    return [op, a, b]


def _canon_book(b):
    b = dict(b)
    if b.get("gate") is None and "gate_q" in b:
        b["gate_q"] = GATE_Q_CANON
    if "rebal" in b:
        b["phase"] = int(b.get("phase", 0)) % max(1, int(b["rebal"]))
    return b


def _canon_hold(hold, rebal):
    rebal = max(1, int(rebal))
    cls = -(-int(hold) // rebal)                       # ceil
    same = [h for h in HOLD_SPACE if -(-int(h) // rebal) == cls]
    return int(min(same)) if same else int(hold)


def canonical(g, rules=None):
    """Functional normal form of a genome (used for the key; evaluation uses ``g`` itself).
    ``rules=1``: the 2026-11-21 normal form (``key_v1``)."""
    g = copy.deepcopy(g)
    g.pop("op", None)
    if g["kind"] in ("gp", "carry") and "expr" in g:
        g["expr"] = canon_tree(g["expr"], rules=rules)
    if g.get("book") is not None:
        g["book"] = _canon_book(g["book"])
    if g["kind"] == "carry":
        c = g["carry"]
        c["phase"] = int(c.get("phase", 0)) % max(1, int(c["rebal"]))
        c["hold"] = _canon_hold(c["hold"], c["rebal"])
    if g["kind"] == "ml":
        g["ml"]["retrain"] = max(int(g["ml"]["retrain"]), int(C.ML_RETRAIN_FLOOR))
    return g


def canonical_nodes(g):
    """Complexity used for the fitness penalty, computed on the normal form (review item 8):
    two genomes with the same ``key()`` get the same penalty.  Same formula as
    ``evolve._nodes`` otherwise (ML: half the feature count)."""
    if g["kind"] in ("gp", "carry"):
        return nodes(canonical(g)["expr"])
    return len(g.get("ml", {}).get("feats", [])) // 2


def key(g):
    """Archive key of the genome's functional normal form (F7).  A genome that is already in
    normal form keeps exactly the key it always had (``legacy_key``)."""
    return legacy_key(canonical(g))


def key_v1(g):
    """The 2026-11-21 normal-form key (rule set 1, before WP-J): rows archived between 11-21 and
    WP-J carry it, so ``evolve.is_known`` checks it too."""
    return legacy_key(canonical(g, rules=1))


def legacy_key(g):
    """The pre-2026-11-21 key (raw genome, no normal form).  The archive was written with it,
    so dedup against old rows has to check both (request to mh/evolve.py owner)."""
    if g["kind"] == "gp":
        body = canon(g["expr"])
        extra = g["book"]
    elif g["kind"] == "carry":
        body = canon(g["expr"])
        extra = g["carry"]
    else:
        body = ",".join(g["ml"]["feats"])
        extra = {**g["ml"], **g["book"], "feats": None}
    s = g["kind"] + "|" + body + "|" + json.dumps(extra, sort_keys=True)
    if C.LANE != "4h":                 # 4 h keys stay exactly as the archive wrote them
        s = C.LANE + "|" + s
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def describe(g):
    if g["kind"] == "gp":
        return canon(g["expr"])
    if g["kind"] == "carry":
        return f"carry[{canon(g['expr'])}] " + json.dumps(g["carry"], sort_keys=True)
    m = g["ml"]
    return f"lgbm(h={m['h']},L={m['leaves']},n={m['trees']},feats={'+'.join(m['feats'])})"


_TERM_LIST = sorted(F.TERMINALS)
_OP_LIST = sorted(list(F.UNARY) + list(F.TSOPS) + list(F.BINARY) + ["lin"])


def surrogate_vector(g):
    """Fixed-length numeric description used by the LightGBM surrogate."""
    tv = np.zeros(len(_TERM_LIST), np.float32)
    ov = np.zeros(len(_OP_LIST), np.float32)
    kind = {"gp": 0, "carry": 1, "ml": 2}[g["kind"]]
    sz = dp = 0
    if g["kind"] == "gp":
        for n in terms_of(g["expr"]):
            tv[_TERM_LIST.index(n)] += 1
        for o in ops_of(g["expr"]):
            ov[_OP_LIST.index(o)] += 1
        sz, dp = nodes(g["expr"]), depth(g["expr"])
    elif g["kind"] == "ml":
        for n in g["ml"]["feats"]:
            if n in _TERM_LIST:
                tv[_TERM_LIST.index(n)] += 1
        sz = len(g["ml"]["feats"])
    else:
        for n in terms_of(g["expr"]):
            tv[_TERM_LIST.index(n)] += 1
    b = g.get("book") or {}
    c = g.get("carry") or {}
    bv = np.array([kind, sz, dp,
                   b.get("rebal", c.get("rebal", 0)), b.get("q", 0), int(b.get("wmode") == "rank"),
                   int(b.get("neutral") == "beta"), int(bool(b.get("invvol"))), b.get("smooth", 0),
                   b.get("univ", c.get("univ", 0)), int(bool(b.get("vt"))),
                   {None: 0, "calm": 1, "storm": 2}.get(b.get("gate"), 0), b.get("gate_q", 0),
                   c.get("k", 0), c.get("min_apr", 0), c.get("hold", 0)], np.float32)
    return np.concatenate([tv, ov, bv])


# ------------------------------------------------------------------ seeds (known factor families)
def seeds():
    """Economically motivated seeds; book windows are expressed in hours and converted to
    the lane's bars, and kinds the lane forbids (carry / ml on 15 m / 5 m) are dropped."""
    S = []

    def gp(expr, **book):
        b = {"rebal": C.bars(24), "q": 0.2, "wmode": "rank", "neutral": "dollar", "invvol": True,
             "smooth": 0.5, "univ": min(C.UNIVERSE_TOP, 100), "vt": False, "gate": None,
             "gate_q": 0.75, "phase": 0}
        b.update(book)
        b["rebal"] = max(1, int(b["rebal"]))
        b["phase"] = int(b.get("phase", 0)) % b["rebal"]
        # WP-N: seeds obey the children's rule - a rebalance outside BOOK_SPACE["rebal"] (the 4 h /
        # 8 h seeds below) moves to the nearest allowed value (24 h), phase modulo the new rebal.
        # Grounds: reports/e3_rebal_cost.md - sub-daily rebalancing multiplies turnover ~15x and
        # flips the in-sample net return negative.
        return {"kind": "gp", "expr": expr, "book": _conform_book(b)}

    def cb(rebal_h, **carry):
        c = {"k": 8, "min_apr": 0.1, "hold": C.bars(72), "univ": min(C.UNIVERSE_TOP, 100),
             "rebal": C.bars(rebal_h), "phase": 0}
        c.update(carry)
        return c

    S.append(("trend", gp(["f", "ret_180"])))                                      # 30d momentum
    S.append(("trend", gp(["f", "resid_84"], neutral="beta")))                     # residual momentum
    S.append(("trend", gp(["neg", ["f", "ret_6"]], rebal=C.bars(4))))                # 1d reversal (4 h -> 24 h, WP-N)
    S.append(("trend", gp(["neg", ["f", "vol_180"]])))                               # low vol
    S.append(("trend", gp(["neg", ["f", "maxret_42"]])))                             # lottery
    S.append(("carry", gp(["neg", ["f", "fund_42"]])))                               # funding carry (x-sec)
    S.append(("carry", gp(["neg", ["f", "prem_42"]])))                               # basis
    S.append(("carry", gp(["neg", ["f", "fund_chg"]], rebal=C.bars(8))))            # 8 h -> 24 h (WP-N)
    S.append(("flow", gp(["neg", ["f", "oi_chg_42"]])))                              # crowding unwind
    S.append(("flow", gp(["f", "delev_6"], rebal=C.bars(4))))                        # post-deleveraging (4 h -> 24 h, WP-N)
    S.append(("flow", gp(["neg", ["f", "turn_shock_18"]])))
    S.append(("free", gp(["lin", 0.5, ["f", "ret_180"], ["neg", ["f", "fund_42"]]])))
    S.append(("free", gp(["lin", 0.6, ["f", "resid_84"], ["neg", ["f", "vol_180"]]], neutral="beta")))
    S.append(("carry", {"kind": "carry", "expr": ["ts_ewm", C.bars(72), ["f", "fund_last"]],
                        "carry": cb(24, k=8, min_apr=0.1, hold=C.bars(72))}))
    S.append(("carry", {"kind": "carry", "expr": ["f", "fund_42"],
                        "carry": cb(72, k=12, min_apr=0.2, hold=C.bars(168),
                                    univ=min(C.UNIVERSE_TOP, 150))}))
    rng = random.Random(7)
    mlseed = {"kind": "ml", "ml": {"feats": sorted(["ret_6", "ret_42", "ret_180", "resid_42", "vol_42",
                                                     "fund_42", "oi_chg_6", "turn_shock_6", "size",
                                                     "maxret_42"]),
                                    "h": C.bars(24), "leaves": 15, "lr": 0.05, "trees": 120,
                                    "train": C.bars(8760), "retrain": C.bars(720)},
                  "book": rand_book(rng) | {"rebal": C.bars(24), "phase": 0}}
    S.append(("free", mlseed))
    if not C.ALLOW_CARRY:
        S = [(i, g) for i, g in S if g["kind"] != "carry"]
    if not C.ALLOW_ML:
        S = [(i, g) for i, g in S if g["kind"] != "ml"]
    return S
