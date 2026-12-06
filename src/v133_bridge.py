"""Optional bridge: plug V133 (or any external engine) signals into the arena.

This module is a **signal feed**, not an execution path. It reads a small JSON
file that another process writes (V133, a research notebook, a manual note) and
registers the strategy family ``v133_ext`` so its signals can be paper-traded
and evolved like any built-in microstructure family.

Feed format (``/opt/v133_evo/state/v133_signals.json`` by default)::

    {
      "ts": 1794636575000,
      "signals": {
        "BTCUSDT": {"side": 1, "ttl_sec": 420, "conf": 0.72, "source": "V133-d159026",
                    "votes": {"prism": 0.65, "echo": 0.28, "ult_cloud": -0.7}},
        "ETHUSDT": {"side": -1, "ttl_sec": 300, "conf": 0.55, "source": "V133-d159026"}
      }
    }

* ``side``: +1 long, -1 short (the net of every source's vote).
* ``ttl_sec``: how long after the feed timestamp the signal stays valid.
* ``conf``: optional 0..1 confidence; ``min_conf`` parameter gates on it.
* ``votes``: optional per-source vote map (signed, each -1..1).  A strategy with
  a ``sources`` parameter (comma separated, e.g. ``"prism,ult_cluster"``) trades
  only the votes of those sources, combined according to its ``mode``:

  ``mode="sum"`` (default, backward compatible)
      net sum of the listed sources; side = sign(net), conf = tanh(|net|/2).
  ``mode="all"`` (strict AND / simultaneous entry)
      enter only when **every** listed source is present in ``votes`` with the
      **same sign** (and |vote| >= ``min_vote`` when configured); conf =
      tanh(sum(|v|)/2).  One missing or opposed source -> no entry.
  ``mode="quorum"`` (N-of-M simultaneous agreement)
      enter when at least ``min_agree`` listed sources agree on one sign
      (default ``max(2, len(sources) - 1)``), the agreeing side outweighs the
      opposing one, and no listed source opposes with |v| >= ``oppose_vote``
      (default 0.4).  conf = tanh(sum(|v| of agree)/2).

Without ``sources`` the aggregate ``side``/``conf`` of the feed entry is used, so
a plain feed keeps working unchanged.

Because the arena reads this file, a V133 strategy can be plugged in without
touching ``arena.py``: write the feed, then register a strategy row for family
``v133_ext`` (see ``external_genome()`` below and the README).

``load_history_index()`` reads ``state/v133_signal_history.jsonl`` (the feeder
appends every published cycle) so ``strategies.simulate_series`` can replay and
score feed-based strategies over real feed history, and ``evolve.py`` can mutate
them.  Nothing here is ever written by the arena.

Safety: this file is only ever *read*. Nothing here can place an order.
"""
import json
import logging
import math
import os
import time

import config
import strategies

log = logging.getLogger("v133_bridge")

FEED_PATH = os.environ.get("V133_SIGNAL_FEED",
                           os.path.join(config.STATE, "v133_signals.json"))
HISTORY_PATH = os.environ.get("V133_SIGNAL_HISTORY",
                              os.path.join(config.STATE, "v133_signal_history.jsonl"))
RELOAD_EVERY_S = 1.0

MODES = ("sum", "all", "quorum", "sequence", "veto")
DEFAULT_MODE = "sum"
DEFAULT_OPPOSE_VOTE = 0.4   # |vote| at or above this counts as a "strong" opponent
DEFAULT_SEQ_WINDOW = 180.0  # s; a first trigger must be this fresh to count
DEFAULT_VETO_VOTE = 0.4     # |opposing vote| that vetoes a main direction
# --- vote timing version (E1/E4, v133_feeder ``vt``) ---------------------------
# vt missing / 1 (before 2026-11-21): entry ``ts`` = cycle *computation start*
#   (published 20-30 s later), vote ages from the detection time (re-stamped
#   every cycle).  Live freshness keeps the old -5 s tolerance; a history line
#   becomes replayable only ``V133_HISTORY_PUBLISH_LAG_MS`` (default 30000, D5)
#   after its ts, which removes the 20-30 s head start those lines gave replay.
# vt 2: entry ``ts`` = publish time, ages count from the close of each marker's
#   bar.  A vt 2 entry is never usable before its own ts (age >= 0, no -5 s).
VT_CURRENT = 2
FEED_SKEW_MS = float(getattr(config, "V133_FEED_SKEW_MS", 0.0))          # vt >= 2
LEGACY_SKEW_MS = 5000.0                                                    # vt 1
HISTORY_PUBLISH_LAG_MS = float(getattr(config, "V133_HISTORY_PUBLISH_LAG_MS", 30000.0))  # vt 1 (D5)


def entry_vt(entry, default=1):
    """Vote-timing version of a feed entry (1 when absent / unreadable)."""
    try:
        v = entry.get("vt") if isinstance(entry, dict) else None
        return int(v) if v is not None else int(default)
    except (TypeError, ValueError):
        return 1


def skew_ms(entry):
    """How far before its ts an entry may be read (0 for vt 2, 5 s for old entries)."""
    return FEED_SKEW_MS if entry_vt(entry) >= 2 else LEGACY_SKEW_MS

_cache = {"checked": 0.0, "signals": {}, "ts": 0}
# Replay: the feed entry the replay wants the signal functions to see.  The arena
# never pushes here, so a live signal keeps reading the published feed file.
REPLAY_ACTIVE = False
_REPLAY_ENTRY = None


def _load():
    """Re-read the feed at most once per second (cheap, stat-free between reads)."""
    now = time.time()
    if now - _cache["checked"] < RELOAD_EVERY_S:
        return _cache
    _cache["checked"] = now
    _cache["gen"] = int(_cache.get("gen") or 0) + 1
    try:
        with open(FEED_PATH) as f:
            doc = json.load(f)
        sigs = doc.get("signals") or {}
        if isinstance(sigs, dict):
            _cache["signals"] = sigs
            _cache["ts"] = int(doc.get("ts") or 0)
            _cache["gen"] = int(doc.get("ts") or 0)
    except FileNotFoundError:
        _cache["signals"] = {}
        _cache["ts"] = 0
    except Exception as exc:
        log.warning("v133 signal feed unreadable: %r", exc)
    return _cache


def _sources(p):
    """The ``sources`` parameter as a tuple of feed source names (empty = all).

    Parsed once per params dict and memoised in the dict itself: the arena calls
    the signal function tens of thousands of times per 2 s tick, so the split
    must not run in the hot loop.  ``strategies.mutate`` strips the private
    ``_``-keys from every child, so a mutated copy never inherits a stale parse.
    """
    cached = p.get("_v133srcs")
    if cached is not None:
        return cached
    raw = p.get("sources") or ""
    if isinstance(raw, (list, tuple, set)):
        items = [str(x) for x in raw]
    else:
        items = str(raw).split(",")
    out = tuple(sorted({s.strip() for s in items if s and s.strip()}))
    try:
        p["_v133srcs"] = out
    except Exception:                                    # non-dict params: stay correct
        pass
    return out


def mode_of(p):
    mode = str(p.get("mode") or DEFAULT_MODE).lower()
    return mode if mode in MODES else DEFAULT_MODE


def _num(v, default=0.0):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if f != f or f in (float("inf"), float("-inf")):
        return default
    return f


def _aggregate(entry):
    try:
        side = int(entry.get("side") or 0)
        conf = float(entry.get("conf", 1.0))
    except (TypeError, ValueError):
        return 0, 0.0
    return side, conf


def resolve(entry, p, now_ms=None):
    """-> (side, conf) for one feed entry under a strategy's parameters.

    ``mode`` selects how the ``sources`` subset combines: ``sum`` (net, the
    original behaviour), ``all`` (strict AND on every listed source), ``quorum``
    (N-of-M simultaneous agreement), ``sequence`` (a trigger source must have
    fired first, a later confirmation source must agree) or ``veto`` (main
    direction blocked when a named discipline indicator strongly opposes).

    ``now_ms`` (the row time) only matters for ``sequence``: the trigger's age is
    the published age plus the time elapsed since the entry was stamped (C8).
    None keeps the publish-time ages.
    """
    want = _sources(p)
    votes = entry.get("votes") if isinstance(entry, dict) else None
    mode = mode_of(p)
    if mode == "sequence":
        return _eval_sequence(_sequence_plan(entry or {}, p), now_ms)
    if mode == "veto":
        return _resolve_veto(entry or {}, p)
    if not want or not isinstance(votes, dict) or not votes:
        return _aggregate(entry or {})
    if mode == "sum":
        net = 0.0
        for k, v in votes.items():
            if k in want:
                net += _num(v)
        if net == 0.0:
            return 0, 0.0
        return (1 if net > 0 else -1), math.tanh(abs(net) / 2.0)

    min_vote = max(0.0, _num(p.get("min_vote"), 0.0))
    vals = {}
    for s in want:
        v = _num(votes.get(s), 0.0)
        if v == 0.0 or abs(v) < min_vote:
            continue
        vals[s] = v

    if mode == "all":
        # every listed source must be present, non-zero and on the same side
        if len(vals) < len(want) or not vals:
            return 0, 0.0
        pos = sum(1 for v in vals.values() if v > 0)
        neg = len(vals) - pos
        if pos and neg:
            return 0, 0.0
        return (1 if pos else -1), math.tanh(sum(abs(v) for v in vals.values()) / 2.0)

    # --- quorum: N-of-M agree on one sign, nothing listed strongly opposes
    n_want = len(want)
    default_min_agree = max(2, n_want - 1)
    try:
        min_agree = int(p.get("min_agree", default_min_agree) or default_min_agree)
    except (TypeError, ValueError):
        min_agree = default_min_agree
    min_agree = max(1, min(n_want, min_agree))
    pos_v = [abs(v) for v in vals.values() if v > 0]
    neg_v = [abs(v) for v in vals.values() if v < 0]
    if len(pos_v) >= min_agree and len(neg_v) >= min_agree:
        side = 1 if sum(pos_v) >= sum(neg_v) else -1        # net of the two blocs
    elif len(pos_v) >= min_agree:
        side = 1
    elif len(neg_v) >= min_agree:
        side = -1
    else:
        return 0, 0.0
    oppose = max(0.0, _num(p.get("oppose_vote"), DEFAULT_OPPOSE_VOTE))
    if oppose > 0.0:
        for v in vals.values():
            if (v > 0) != (side > 0) and abs(v) >= oppose:
                return 0, 0.0
    agree = sum(pos_v if side > 0 else neg_v)
    return side, math.tanh(agree / 2.0)


def _src_names(raw):
    if not raw:
        return ()
    items = raw if isinstance(raw, (list, tuple, set)) else str(raw).split(",")
    out = []
    for x in items:
        s = str(x).strip()
        if s and s not in out:
            out.append(s)
    return tuple(out)


def _vote_map(entry):
    votes = entry.get("votes") if isinstance(entry, dict) else None
    if not isinstance(votes, dict):
        return {}
    out = {}
    for k, v in votes.items():
        f = _num(v)
        if f != 0.0:
            out[k] = f
    return out


def _entry_ts_ms(entry):
    try:
        return float(entry.get("ts") or 0.0)
    except (TypeError, ValueError, AttributeError):
        return 0.0


def _sequence_plan(entry, p):
    """``mode="sequence"``: a trigger source fired first, a confirmation follows.

    ``seq_first`` sources are the leading triggers (e.g. ``liq``, ``bubble``,
    ``atropos``, ``ult_cluster``); ``seq_confirm`` (or ``sources``) are the later
    confirmations that set the direction.  The trigger must have fired within
    ``seq_window_sec`` before the confirmation.  With ``seq_flip=1`` the trigger
    may be opposite to the confirmation (an exhaustion flash, then the confirmed
    reversal).

    Ages come from the feed's ``ages`` map, seconds at the entry's ``ts``: for vt
    2 since the close of the marker's bar, for older entries since the
    (re-stamped) detection.  Either way the event time is ``ts - age``, so the
    arithmetic is shared; only its meaning differs.  A history line written
    before ages were published has no ages, and then no sequence trade is
    invented.

    Returns None or ``(side, agree, hits)`` where ``hits`` lists, in
    ``seq_first`` order, ``(deadline_ms, |vote|)`` of every trigger that
    qualifies at publish time; ``deadline_ms`` is the last moment the trigger is
    still inside the window (entry ts + (window - age)).  ``_eval_sequence``
    picks the first one still alive at the row time, so the window is the
    genome's ``seq_window_sec`` and not "window + TTL" (C8).
    """
    votes = _vote_map(entry)
    ages = entry.get("ages")
    if not votes or not isinstance(ages, dict) or not ages:
        return None
    first = _src_names(p.get("seq_first"))
    confirm = _src_names(p.get("seq_confirm")) or _sources(p)
    if not first or not confirm:
        return None
    net = 0.0
    present = 0
    agree = 0.0
    for s in confirm:
        v = votes.get(s)
        if v is None:
            continue
        present += 1
        net += v
    if present < min(2, len(confirm)) or net == 0.0:
        return None
    cside = 1 if net > 0 else -1
    for s in confirm:
        v = votes.get(s)
        if v is not None and (v > 0) == (cside > 0):
            agree += abs(v)
    window = _num(p.get("seq_window_sec"), DEFAULT_SEQ_WINDOW) or DEFAULT_SEQ_WINDOW
    flip = int(p.get("seq_flip", 0) or 0)
    ets = _entry_ts_ms(entry)
    hits = []
    for s in first:
        v = votes.get(s)
        if v is None:
            continue
        age = _num(ages.get(s), -1.0)
        if age < 0.0 or age > window:
            continue
        fside = 1 if v > 0 else -1
        ok = (fside != cside) if flip else (fside == cside)
        if ok:
            deadline = ets + (window - age) * 1000.0 if ets > 0 else float("inf")
            hits.append((deadline, abs(v)))
    if not hits:
        return None
    return cside, agree, hits


def _eval_sequence(plan, now_ms=None):
    """(side, conf) of a sequence plan at ``now_ms`` (None = at publish time)."""
    if plan is None:
        return 0, 0.0
    cside, agree, hits = plan
    hit_w = 0.0
    for deadline, w in hits:
        if now_ms is None or float(now_ms) <= deadline:
            hit_w = w
            break
    if hit_w <= 0.0:
        return 0, 0.0
    return cside, min(0.95, math.tanh((agree + hit_w) / 2.0))


def _resolve_sequence(entry, p, now_ms=None):
    """Backward-compatible wrapper (publish-time ages when ``now_ms`` is None)."""
    return _eval_sequence(_sequence_plan(entry, p), now_ms)


def _resolve_veto(entry, p):
    """``mode="veto"``: main sources set direction, a named discipline indicator blocks.

    ``sources`` vote the intended direction (net), then any ``veto_sources`` that
    opposes with |vote| >= ``veto_thr`` blocks the trade.  ``veto_sum`` (optional)
    instead blocks when the total opposing intensity of every other live source
    reaches that sum, which is the "opposite vote strength" variant.
    """
    votes = _vote_map(entry)
    if not votes:
        return _aggregate(entry)
    want = _sources(p)
    main = {s: votes[s] for s in want if s in votes} if want else dict(votes)
    if not main:
        return 0, 0.0
    net = sum(main.values())
    if net == 0.0:
        return 0, 0.0
    side = 1 if net > 0 else -1
    conf = math.tanh(abs(net) / 2.0)
    thr = _num(p.get("veto_thr"), DEFAULT_VETO_VOTE)
    for s in _src_names(p.get("veto_sources")):
        v = votes.get(s)
        if v is None:
            continue
        if (v > 0) != (side > 0) and abs(v) >= thr:
            return 0, 0.0
    vsum = _num(p.get("veto_sum"), 0.0)
    if vsum > 0.0:
        opp = 0.0
        for s, v in votes.items():
            if s in main:
                continue
            if (v > 0) != (side > 0):
                opp += abs(v)
        if opp >= vsum:
            return 0, 0.0
    return side, conf


def resolve_cached(entry, p, symbol=None, now_ms=None):
    """``resolve`` memoised per params dict + symbol + feed cycle (arena hot path).

    ``params`` are immutable for a strategy while the arena runs (a mutation
    builds a new dict), so the cache only has to notice a new feed cycle.  The
    cache is keyed by symbol because the arena walks symbols in outer order: a
    single-slot cache would be overwritten by the next symbol and miss every
    time (measured 4.4 us/call).  Per-symbol slots turn the 25 000 calls of a
    500-strategy tick into dictionary hits.

    ``mode="sequence"`` caches the per-cycle plan and evaluates it at ``now_ms``
    (the row time), because its trigger window keeps ageing inside one cycle.
    """
    ts = entry.get("ts")
    cache = p.get("_v133r")
    if cache is None:
        cache = {}
        try:
            p["_v133r"] = cache
        except Exception:
            pass
    seq = mode_of(p) == "sequence"
    hit = cache.get(symbol)
    if hit is not None and hit[0] == ts:
        return _eval_sequence(hit[1], now_ms) if seq else hit[1]
    out = _sequence_plan(entry, p) if seq else resolve(entry, p)
    if len(cache) > 256:
        cache.clear()
    try:
        cache[symbol] = (ts, out)
    except Exception:
        pass
    return _eval_sequence(out, now_ms) if seq else out


def _min_conf(p):
    mc = p.get("_v133mc")
    if mc is None:
        mc = _num(p.get("min_conf"), 0.0)
        try:
            p["_v133mc"] = mc
        except Exception:
            pass
    return mc


def sig_v133_external(f, p):
    """Long/short when the external feed has a fresh, confident signal."""
    cache = _load()
    entry = cache["signals"].get(f.get("symbol"))
    if not entry:
        return 0
    try:
        ttl = float(entry.get("ttl_sec") or 0.0)
    except (TypeError, ValueError):
        return 0
    if ttl <= 0:
        return 0
    feed_ts = int(entry.get("ts") or cache["ts"] or 0)
    if feed_ts <= 0:
        return 0
    age_ms = float(f.get("ts", 0.0)) - feed_ts
    if age_ms < -skew_ms(entry) or age_ms > ttl * 1000.0:
        return 0
    if not strategies._feed_spread_ok(f, p):
        return 0
    side, conf = resolve_cached(entry, p, f.get("symbol"), f.get("ts"))
    if side not in (1, -1):
        return 0
    if conf < _min_conf(p):
        return 0
    return side


# ------------------------------------------------ stale-vote re-entry guard (C9)
def vote_time_ms(entry, p):
    """When did the votes that decide this genome's side fire? (ms, or None).

    The feeder republishes a still-valid vote every cycle with a new entry
    ``ts`` and a growing ``ages[source]``, so the fire time of a vote is
    ``entry.ts - age * 1000``: for vt 2 the close of the marker's bar (stable
    across cycles), for older entries the detection time, which the old feeder
    re-stamped every cycle (the guard is weaker on that history).  The deciding votes are the genome's listened
    sources (``sources``; sequence: ``seq_first`` + confirmations; veto: the main
    sources); an aggregate genome listens to every vote.  Without ages (old
    history lines) the entry's own ``ts`` is the best identity available.

    The arena and the replay refuse a new entry whose newest deciding vote fired
    at or before the strategy's last exit on that symbol: a stop-loss followed
    by a 30-90 s cooldown must not re-enter on the same 300-420 s vote.
    """
    if not isinstance(entry, dict):
        return None
    ets = _entry_ts_ms(entry)
    if ets <= 0:
        return None
    votes = _vote_map(entry)
    ages = entry.get("ages")
    if not votes or not isinstance(ages, dict) or not ages:
        return ets
    mode = mode_of(p)
    want = set(_sources(p))
    if mode == "sequence":
        want |= set(_src_names(p.get("seq_first"))) | set(_src_names(p.get("seq_confirm")))
    names = [s for s in votes if (not want or s in want)]
    best = None
    for s in names:
        age = _num(ages.get(s), -1.0)
        if age < 0.0:
            continue
        t = ets - age * 1000.0
        if best is None or t > best:
            best = t
    return ets if best is None else best


def stale_reentry(row, p, last_exit_ts):
    """True when entering ``row`` would re-trade a vote already traded (arena hook).

    ``last_exit_ts`` is the strategy's last exit on this symbol (ms, None = never).
    ``allow_stale_reentry=1`` on a genome switches the guard off.
    """
    if not last_exit_ts or (p or {}).get("allow_stale_reentry"):
        return False
    entry = _entry_for(row)
    vt = vote_time_ms(entry, p) if entry is not None else None
    return vt is not None and vt <= float(last_exit_ts)


# ------------------------------------- context families (축 1 하이브리드, 축 5c swing)
def push_replay_entry(entry):
    """Replay hook: the entry the next signal call must treat as the live feed."""
    global REPLAY_ACTIVE, _REPLAY_ENTRY
    REPLAY_ACTIVE = True
    _REPLAY_ENTRY = entry


def _entry_for(row):
    """The feed entry a context family should read for this row (live or replay)."""
    if REPLAY_ACTIVE:
        return _REPLAY_ENTRY or None
    cache = _load()
    entry = cache["signals"].get(row.get("symbol"))
    if not entry:
        return None
    try:
        ttl = float(entry.get("ttl_sec") or 0.0)
    except (TypeError, ValueError):
        return None
    feed_ts = int(entry.get("ts") or cache["ts"] or 0)
    if ttl <= 0 or feed_ts <= 0:
        return None
    age_ms = float(row.get("ts", 0.0)) - feed_ts
    if age_ms < -skew_ms(entry) or age_ms > ttl * 1000.0:
        return None
    return entry


def _dir_params(p):
    """Cached direction-gate view of a hybrid's params (sources/mode for resolve)."""
    d = p.get("_v133dir")
    if d is None:
        d = {"sources": p.get("dir_sources") or ",".join(getattr(config, "V133_DIR_SOURCES", ())),
             "mode": p.get("dir_mode") or "sum"}
        try:
            p["_v133dir"] = d
        except Exception:
            pass
    return d


def sig_v133_hybrid(f, p):
    """축 1: V133 방향/레짐 지표가 허락할 때만 내장 미시구조 타점으로 진입.

    The direction gate is the slow structural vote set (``ult_cloud``, ``prism``,
    ``key_levels``, ``ult_ltzone``, ``ult_beam``, ``echo``) combined by
    ``dir_mode``; the trigger is one built-in microstructure family named by
    ``entry`` (revert_z, liq_fade, imb_momo, cvd_absorb, squeeze_break, ...).
    A trigger against the gate is not taken: the gate is the whole point.
    """
    entry = _entry_for(f)
    if entry is None:
        return 0
    dside, dconf = resolve_cached(entry, _dir_params(p), f.get("symbol"))
    if dside not in (1, -1):
        return 0
    if dconf < _num(p.get("dir_min_conf"), 0.0):
        return 0
    ent = str(p.get("entry") or "")
    if not strategies.hybrid_entry_ok(ent) or not strategies.params_ok(ent, p):
        return 0                 # same refusal rule as the vector path (C7)
    side = strategies.SIGNALS[ent](f, p)
    if side != dside:
        return 0
    return side


def sig_v133_swing(f, p):
    """축 5c: V133 중장기 지표 방향 + ATR 비례 동적 손익절 (hold 1~12h).

    The entry side comes from the genome's ``sources``/``mode`` over the V133
    feed (ult_cloud, prism, key_levels, ult_ltzone, bb_multi, vp, cvd...).  The
    row supplies the execution filters (spread, ATR floor, volatility regime);
    the take-profit / stop-loss are computed at entry by
    ``strategies.exit_levels`` from the ATR and the holding horizon.
    """
    entry = _entry_for(f)
    if entry is None:
        return 0
    side, conf = resolve_cached(entry, p, f.get("symbol"), f.get("ts"))
    if side not in (1, -1) or conf < _min_conf(p):
        return 0
    if strategies._g(f, "spread_bps") > _num(p.get("max_spread"), 30.0):
        return 0
    atr = strategies._g(f, str(p.get("atr_src") or "atr_300s"))
    amin = _num(p.get("atr_min"), 0.0)
    if amin > 0 and atr < amin:            # C9: a missing ATR (<= 0) no longer passes
        return 0
    vmax = _num(p.get("vol_max"), 0.0)
    if vmax > 0 and strategies._g(f, "vol_ratio", 1.0) > vmax:
        return 0
    return side


def sig_v133_swing_mtf(f, p):
    """축 5d (2026-11-15): V133 방향 + 15 분/1 시간/4 시간 추세 정렬 + ATR 손익절.

    같은 피드 표(v133_swing)에 1 시간 추세 게이트를 셔워, 피드가 롱인데 1 시간
    추세가 반대인 진입을 버린다.  v133_swing 이 +22.88 bps 인데 v133_ext_src(같은
    표, 30 분 미만 보유)가 -11.01 bps 였던 것에 근거해 30 분~12 시간 보유를
    전제로 만든 패밀리다.  문맥값(atr_3600s/ret_3600s/ret_14400s)은 mtf.py 가
    라이브와 리플레이에 동일하게 제공한다.
    """
    entry = _entry_for(f)
    if entry is None:
        return 0
    side, conf = resolve_cached(entry, p, f.get("symbol"), f.get("ts"))
    if side not in (1, -1) or conf < _min_conf(p):
        return 0
    if strategies._g(f, "spread_bps") > _num(p.get("max_spread"), 30.0):
        return 0
    atr = strategies._g(f, strategies.atr_1h_key(p))
    if atr <= 0 or atr < _num(p.get("atr_min"), 0.0):
        return 0
    n1 = strategies._g(f, "ret_3600s") / atr
    n4 = strategies._g(f, "ret_14400s") / atr
    trend = _num(p.get("trend_min"), 0.0)
    tol = _num(p.get("n4_tol"), 0.75)
    if side > 0 and (n1 < trend or n4 < -tol):
        return 0
    if side < 0 and (n1 > -trend or n4 > tol):
        return 0
    return side


# ------------------------------------------------------- vectorised feed view
def source_universe():
    """Fixed source axis for the arena's vectorised resolver (config order).

    A vote for a source outside this axis is ignored, exactly as the scalar
    resolver ignores a source name it cannot find; a strategy that *lists* such a
    name counts it in its source total, so ``mode="all"`` still refuses to trade
    (the scalar resolver needs every listed source present in the votes map).
    """
    return tuple(getattr(config, "V133_SOURCES", ()))


def sources_of(p):
    """Public accessor for ``_sources`` (the arena's vector path uses it)."""
    return _sources(p or {})


def vec_entry_map():
    """symbol -> feed entry of the current feed cycle (None when unreadable)."""
    cache = _load()
    sigs = cache.get("signals") or {}
    return sigs if isinstance(sigs, dict) else {}


def feed_stamp():
    """Identity of the feed cycle the vector path may cache its resolutions on.

    The arena resolves a strategy's feed direction with the feed's votes only;
    row age (freshness) is applied every tick.  So a group can keep its resolved
    (strategies x symbols) matrix for as long as this stamp does not change, and
    one 2 s tick no longer re-resolves 1,700 feed strategies.
    """
    cache = _load()
    sigs = cache.get("signals") or {}
    n = len(sigs) if isinstance(sigs, dict) else 0
    return (int(cache.get("gen") or 0), int(cache.get("ts") or 0), n)


def vec_feed(view):
    """One tick's feed as arrays, exactly what ``_entry_for``/``resolve`` see.

    ``view`` is the arena's ``vecsig.View`` (``.symbols``, ``.ts``).  Returns::

        votes     (n_src, S) float64, signed vote of each published source
        has_votes (S,) bool, the entry carries a non-empty votes map
        fresh     (S,) bool, the entry is usable for this row (ttl > 0 and
                  -skew <= row.ts - feed_ts <= ttl, skew = 0 for vt 2, 5 s before)
        agg_side  (S,) int, the entry's own side
        agg_conf  (S,) float, the entry's own conf
        entries   {symbol: entry} of this cycle (for the sequence/veto path)

    A symbol without a fresh entry gets fresh=False, so every vectorised feed
    family returns 0 there, which is what the scalar path does.
    """
    import numpy as np
    cache = _load()
    sigs = cache.get("signals") or {}
    if not isinstance(sigs, dict):
        sigs = {}
    srcs = source_universe()
    pos = {s: i for i, s in enumerate(srcs)}
    symbols = view.symbols
    S = len(symbols)
    V = np.zeros((len(srcs), S), dtype=np.float64)
    has_votes = np.zeros(S, dtype=bool)
    agg_side = np.zeros(S, dtype=np.int32)
    agg_conf = np.zeros(S, dtype=np.float64)
    cache_ts = int(cache.get("ts") or 0)
    entries = {}
    for j, sym in enumerate(symbols):
        entry = sigs.get(sym)
        if not isinstance(entry, dict):
            continue
        entries[sym] = entry
        votes = entry.get("votes")
        if isinstance(votes, dict) and votes:
            has_votes[j] = True
            for k, v in votes.items():
                i = pos.get(k)
                if i is None:
                    continue
                f = _num(v, 0.0)
                if f != 0.0:
                    V[i, j] = f
        s, c = _aggregate(entry)
        agg_side[j] = s
        agg_conf[j] = c
    ts = view.ts
    ages = np.empty(S, dtype=np.float64)
    ttls = np.empty(S, dtype=np.float64)
    skews = np.empty(S, dtype=np.float64)
    for j, sym in enumerate(symbols):
        e = entries.get(sym)
        ages[j] = ts[j] - _entry_ts(e, cache_ts)
        ttls[j] = _entry_ttl(e) * 1000.0
        skews[j] = skew_ms(e)
    fresh = (ttls > 0) & (ages >= -skews) & (ages <= ttls)
    return {"votes": V, "has_votes": has_votes, "fresh": fresh,
            "agg_side": agg_side, "agg_conf": agg_conf, "entries": entries}


def _entry_ts(entry, cache_ts):
    if not isinstance(entry, dict):
        return 0.0
    try:
        return float(entry.get("ts") or cache_ts or 0)
    except (TypeError, ValueError):
        return 0.0


def _entry_ttl(entry):
    if not isinstance(entry, dict):
        return 0.0
    try:
        return float(entry.get("ttl_sec") or 0.0)
    except (TypeError, ValueError):
        return 0.0


# --------------------------------------------------------------- feed history
def load_history_index(hours=12.0, path=None, now_ms=None):
    """-> (index, info) from ``v133_signal_history.jsonl`` for replay.

    ``index`` maps symbol -> list of ``(ts_ms, ttl_ms, entry)`` sorted by ts,
    where ``entry`` is exactly what the feed published in that cycle, so a
    replayed strategy sees the same votes the live arena saw at that moment.

    E4 (2026-11-21): ``ts_ms`` is the moment the entry became *readable*:
      * vt 2 lines: the entry ts itself (the feeder stamps it at publish time),
      * an explicit ``pub_ts`` (entry or line) when present,
      * old lines (no ``vt``): ts + ``HISTORY_PUBLISH_LAG_MS`` (default 30 s, D5:
        those lines were stamped at computation start, 20-30 s before publish).
    ``ttl_ms`` is shortened by the same amount so the entry still expires at
    ``entry.ts + ttl``.  The entry dict is untouched; a line-level ``vt`` is
    copied onto entries that lack one so the resolvers can branch on it.
    """
    path = path or HISTORY_PATH
    now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    cutoff = now_ms - int(hours * 3600 * 1000)
    index = {}
    cycles = bad = samples = 0
    first_ts = last_ts = None
    try:
        f = open(path, encoding="utf-8")
    except FileNotFoundError:
        return {}, {"path": path, "cycles": 0, "samples": 0, "span_hours": 0.0,
                    "exists": False}
    with f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except Exception:
                bad += 1
                continue
            ts = int(doc.get("ts") or 0)
            if ts <= 0:
                bad += 1
                continue
            cycles += 1
            if first_ts is None:
                first_ts = ts
            last_ts = ts
            if ts < cutoff:
                continue
            sigs = doc.get("signals") or {}
            if not isinstance(sigs, dict):
                continue
            doc_pub = _num(doc.get("pub_ts"), 0.0)
            doc_vt = doc.get("vt")
            for sym, entry in sigs.items():
                if not isinstance(entry, dict):
                    continue
                try:
                    ttl_ms = float(entry.get("ttl_sec") or 0.0) * 1000.0
                except (TypeError, ValueError):
                    continue
                if ttl_ms <= 0:
                    continue
                if doc_vt is not None and "vt" not in entry:
                    entry["vt"] = doc_vt
                ets = int(entry.get("ts") or ts)
                pub = _num(entry.get("pub_ts"), 0.0) or doc_pub
                if pub > 0:
                    avail = max(float(ets), pub)
                elif entry_vt(entry) >= 2:
                    avail = float(ets)
                else:
                    avail = ets + HISTORY_PUBLISH_LAG_MS
                ttl_eff = ets + ttl_ms - avail
                if ttl_eff <= 0:
                    continue
                index.setdefault(sym, []).append((int(avail), ttl_eff, entry))
                samples += 1
    for rows in index.values():
        rows.sort(key=lambda r: r[0])
    span_h = ((last_ts - first_ts) / 3600000.0) if (first_ts and last_ts) else 0.0
    info = {"path": path, "exists": True, "cycles": cycles, "samples": samples,
            "symbols": len(index), "span_hours": round(span_h, 2), "bad_lines": bad,
            "window_hours": float(hours), "short_history": span_h < config.V133_REPLAY_MIN_HOURS,
            "publish_lag_ms": HISTORY_PUBLISH_LAG_MS}
    return index, info


# -------------------------------------------------------------------- registry
def register():
    grid = {"min_conf": (0.0, 0.95), "max_spread": (2.0, 20.0)}
    strategies.register_signal("v133_ext", sig_v133_external, dict(grid))
    strategies.register_signal("v133_ext_src", sig_v133_external, dict(grid))
    strategies.register_signal("v133_hybrid", sig_v133_hybrid)
    strategies.register_signal("v133_swing", sig_v133_swing)
    strategies.register_signal("v133_swing_mtf", sig_v133_swing_mtf)
    strategies.set_context_hooks(push_replay_entry,
                                 ("v133_hybrid", "v133_swing", "v133_swing_mtf"),
                                 vote_time=vote_time_ms)
    log.info("v133_ext / v133_ext_src / v133_hybrid / v133_swing / v133_swing_mtf "
             "registered (feed %s)", FEED_PATH)


register()


def external_genome(name="v133_ext_a", scope="all", min_conf=0.5, **kw):
    """A ready-made genome for the feed family; insert it with ledger.upsert_strategy."""
    p = dict(strategies.DEFAULT_TIMING)
    p.update({"hold": 300, "tp": 60, "sl": 50, "cool": 60,
              "min_conf": min_conf, "max_spread": 30.0})
    p.update(kw)
    p["scope"] = scope
    return {"name": name, "family": "v133_ext", "params": p, "scope": scope}
