"""Layer 2 - 24/7 multi-strategy paper-trading arena (up to 300 strategies).

Consumes the collector's live 2-second snapshot batches, runs every active
parameter set in paper mode, charges the real Bybit taker fee and slippage on
both sides, and records each closed trade with its entry features, regime,
exit reason and net PnL. No exchange keys, no orders, no real money.

Hot-loop design for 300 strategies x 50 symbols per 2 s tick:
  * strategies are compiled once per reload into flat runtime records
    (name, family, signal function, timing constants) and bucketed by scope,
  * positions are nested {symbol: {strategy: position}} so a tick only touches
    the strategies eligible for that symbol,
  * per-strategy open counts are maintained incrementally instead of being
    recounted over every position on every tick.
"""
import inspect
import json
import logging
import math
import os
import signal
import sys
import time
import traceback
from collections import deque
from datetime import datetime, timezone

import numpy as np

import config
import ledger
import strategies
import vecsig

LIVE_PATH = os.path.join(config.STATE, "live_snapshot.json")
STATUS_PATH = os.path.join(config.STATE, "arena_status.json")
MODEL_PATH = os.path.join(config.STATE, "meta_filter.txt")
MODEL_META = os.path.join(config.STATE, "meta_filter.json")
# Open positions survive a restart through this snapshot (B5); trades that could
# not be booked in the ledger are spilled here instead of being dropped (B16).
POS_PATH = os.path.join(config.STATE, "arena_positions.json")
SPILL_PATH = os.path.join(config.STATE, "arena_unbooked.jsonl")
# D8: symbols the arena holds; the collector keeps quoting them after they leave top-N
HELD_PATH = os.path.join(config.STATE, "arena_held_symbols.json")

log = logging.getLogger("arena")


def sim_version():
    return int(getattr(config, "SIM_VERSION", 2))


def exit_price(side, bid, ask, slip_bps=None):
    """Executable exit price incl. slippage: a long sells below the bid, a short
    buys above the ask.  Until 2026-11-21 slippage was charged on entry only
    while the ledger recorded 2 x SLIP_BPS_FIXED (B6).  ``slip_bps`` None = the
    fixed floor; never below it."""
    s = max(float(config.SLIP_BPS_FIXED), float(slip_bps or 0.0)) / 1e4
    return bid * (1.0 - s) if side > 0 else ask * (1.0 + s)


def entry_price(side, bid, ask, slip_bps=None):
    s = max(float(config.SLIP_BPS_FIXED), float(slip_bps or 0.0)) / 1e4
    return ask * (1.0 + s) if side > 0 else bid * (1.0 - s)


def fill_slip_bps(row, buy, notional=None, table_bps=None):
    """Slippage (bps) of one taker fill on ``row`` (D9; shared contract with the replay).

    = max(SLIP_BPS_FIXED, table floor) + impact, so never below the fixed slip.
      table floor = ``table_bps`` (one-way cost from the mh L2 fill model, incl. the
                    taker fee and the half spread) - FEE_BPS_SIDE - this row's half
                    spread: the fill already crosses the spread and pays the fee;
      impact      = SLIP_IMPACT_BPS_PER_DEPTH x notional / same-side top-of-book USD
                    (a buy eats ``ask1_usd``, a sell ``bid1_usd``), capped at
                    SLIP_IMPACT_MAX_BPS; 0 when the row has no top-of-book size
                    (rows written before fv 2).
    """
    floor = float(config.SLIP_BPS_FIXED)
    row = row or {}
    if table_bps:
        bid = float(row.get("bid1") or 0.0)
        ask = float(row.get("ask1") or 0.0)
        hs = ((ask - bid) / ((ask + bid) / 2.0) * 1e4 / 2.0) if (bid > 0 and ask > bid) else 0.0
        floor = max(floor, float(table_bps) - float(config.FEE_BPS_SIDE) - hs)
    notional = float(config.PAPER_NOTIONAL_USD if notional is None else notional)
    try:
        depth = float(row.get("ask1_usd" if buy else "bid1_usd") or 0.0)
    except (TypeError, ValueError):
        depth = 0.0
    impact = 0.0
    if depth > 0 and notional > 0:
        impact = min(float(getattr(config, "SLIP_IMPACT_MAX_BPS", 50.0)),
                     float(getattr(config, "SLIP_IMPACT_BPS_PER_DEPTH", 10.0)) * notional / depth)
    return floor + impact


def _feed_ms(v):
    try:
        v = float(v or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return v if v > 0 else 0.0


def next_funding(after_ts, feed_next=0.0):
    """Next funding settlement strictly after ``after_ts`` -> (ts_ms, source).

    source "feed": the ticker's nextFundingTime (used when it is in the future
    and within 9 h); "grid": the 00/08/16 UTC fallback (``FUNDING_FALLBACK_HOURS``)."""
    feed_next = _feed_ms(feed_next)
    if after_ts < feed_next <= after_ts + 9 * 3600000.0:
        return feed_next, "feed"
    step = float(getattr(config, "FUNDING_FALLBACK_HOURS", 8)) * 3600000.0
    return (math.floor(after_ts / step) + 1.0) * step, "grid"


def next_funding_ts(after_ts, feed_next=0.0):
    """Timestamp-only form of ``next_funding`` (wave-1 API, kept)."""
    return next_funding(after_ts, feed_next)[0]


def funding_credit_mode():
    """'feed' (D4 default) | 'always' | 'never'.

    The wave-1 boolean ``FUNDING_CREDIT_RECEIVED`` wins when it is set explicitly
    (True -> always, False -> never); otherwise ``FUNDING_CREDIT_MODE`` decides.
    """
    legacy = getattr(config, "FUNDING_CREDIT_RECEIVED", None)
    if legacy is True:
        return "always"
    if legacy is False:
        return "never"
    m = getattr(config, "FUNDING_CREDIT_MODE", "feed")
    if m is True:
        return "always"
    if m is False or m is None:
        return "never"
    m = str(m).lower()
    return m if m in ("feed", "always", "never") else "feed"


def open_funding(side, ts, row=None):
    """Funding state of a position (or one pair leg) opened at ``ts`` on ``row``."""
    row = row or {}
    nxt, src = next_funding(ts, row.get("next_funding_ms"))
    return {"side": side, "fund_next": nxt, "fund_src": src,
            "fund_rate_bps": float(row.get("funding_bps") or 0.0), "funding_bps": 0.0,
            "fund_n": 0, "fund_feed_n": 0, "fund_grid_n": 0}


def accrue_funding(pos, ts, row=None, mode=None):
    """Apply the funding settlements a position crossed up to ``ts`` (B7 / D4).

    Pure function on the ``pos`` dict (shared contract with the replay):

    * reads ``side`` (+1 long / -1 short), ``fund_next`` (ms of the next
      settlement; missing/None -> no-op), ``fund_src`` ("feed"/"grid": where
      ``fund_next`` came from), ``fund_rate_bps`` (last rate seen BEFORE the
      settlement: the ticker already shows the next period's rate afterwards);
    * ``row`` (optional) supplies ``next_funding_ms`` / ``funding_bps`` of the
      current snapshot; without a row only the stored state is used;
    * at each settlement ``paid = side * rate``: a long pays a positive rate.
      paid > 0 is always charged.  paid < 0 (received) is credited when
      ``mode`` (default ``funding_credit_mode()``) is "always", or "feed" and
      that settlement's time came from the feed; never on the fallback grid;
    * writes ``funding_bps`` (+ = cost, - = credit), ``fund_n`` (settlements
      crossed), ``fund_feed_n`` / ``fund_grid_n`` (by source), ``fund_next``,
      ``fund_src`` and the new ``fund_rate_bps`` from ``row``.
    """
    nxt = pos.get("fund_next")
    if nxt is None:
        return
    mode = funding_credit_mode() if mode is None else mode
    feed_next = row.get("next_funding_ms") if row is not None else 0.0
    src = pos.get("fund_src") or "grid"
    guard = 0
    while ts >= nxt and guard < 64:
        guard += 1
        paid = pos["side"] * float(pos.get("fund_rate_bps") or 0.0)
        if paid > 0 or mode == "always" or (mode == "feed" and src == "feed"):
            pos["funding_bps"] = float(pos.get("funding_bps") or 0.0) + paid
        pos["fund_n"] = int(pos.get("fund_n") or 0) + 1
        key = "fund_feed_n" if src == "feed" else "fund_grid_n"
        pos[key] = int(pos.get(key) or 0) + 1
        nxt, src = next_funding(nxt, feed_next)
    # re-sync with the feed on every row: right after a settlement the ticker may
    # still show the old time (-> grid above); once it rolls to the real next
    # settlement of a 1 h / 4 h symbol, that time (and its "feed" source) wins
    fn = _feed_ms(feed_next)
    if ts < fn <= nxt:
        nxt, src = fn, "feed"
    pos["fund_next"] = nxt
    pos["fund_src"] = src
    if row is not None:
        pos["fund_rate_bps"] = float(row.get("funding_bps") or 0.0)


def funding_source_label(*states):
    """'feed' / 'grid' / 'mixed' over the settlements of one or more states; None if none."""
    feed = sum(int((s or {}).get("fund_feed_n") or 0) for s in states)
    grid = sum(int((s or {}).get("fund_grid_n") or 0) for s in states)
    if not feed and not grid:
        return None
    return "feed" if not grid else ("grid" if not feed else "mixed")


def _trail_hit(strat, best, gross):
    """Trailing stop shared with the replay (WP-B ``strategies.trail_hit``).

    A genome without ``trail_act`` behaves exactly as before (armed once the
    trade was ever in profit); the caller still gates on the compiled ``trail``.
    """
    fn = getattr(strategies, "trail_hit", None)
    if fn is None:
        return best > 0 and best - gross >= strat["trail_give"]
    return fn(strat["params"], best, gross)


_BRIDGE = {"mod": None, "tried": False}


def stale_reentry(strat, row, last_exit_ts):
    """C9 hook: refuse an entry that would re-trade a feed vote already traded.

    Only for ``strategies.STALE_GUARD_FAMILIES`` and only once the strategy has
    exited this symbol before; ``v133_bridge.stale_reentry`` decides (it also
    honours a genome's ``allow_stale_reentry``).  Without the bridge: no guard.
    """
    if not last_exit_ts or strat["family"] not in getattr(strategies, "STALE_GUARD_FAMILIES", ()):
        return False
    if not _BRIDGE["tried"]:
        _BRIDGE["tried"] = True
        try:
            import v133_bridge
            _BRIDGE["mod"] = v133_bridge if hasattr(v133_bridge, "stale_reentry") else None
        except Exception as exc:
            log.warning("stale re-entry guard unavailable: %r", exc)
    mod = _BRIDGE["mod"]
    if mod is None:
        return False
    return bool(mod.stale_reentry(row, strat["params"], last_exit_ts))


def feed_too_old(batch_ts, now_ms, max_age_ms):
    """B12: True when a live batch is too old to be traded as the current market."""
    return bool(max_age_ms) and (now_ms - float(batch_ts or 0)) > max_age_ms


_QUOTE_SEAM = {}


_BLOCK_SEAM = {}


def runner_takes_block(runner):
    """True when PairRunner.on_tick accepts ``block_symbols`` (per-pair entry block)."""
    cls = type(runner)
    hit = _BLOCK_SEAM.get(cls)
    if hit is None:
        try:
            hit = "block_symbols" in inspect.signature(runner.on_tick).parameters
        except (TypeError, ValueError):
            hit = False
        _BLOCK_SEAM[cls] = hit
    return hit


def runner_takes_quotes(runner):
    """True when PairRunner.on_tick has the (quotes, allow_entry) seam (WP-B)."""
    cls = type(runner)
    hit = _QUOTE_SEAM.get(cls)
    if hit is None:
        try:
            ps = inspect.signature(runner.on_tick).parameters
            hit = "quotes" in ps and "allow_entry" in ps
        except (TypeError, ValueError):
            hit = False
        _QUOTE_SEAM[cls] = hit
    return hit

# A position whose symbol stops appearing in the snapshot stream would stay open
# for ever: the 24 h universe rotation drops the symbol's collector state, so no
# further rows arrive and no TP/SL/time exit can ever fire (only retired
# *strategies* are flattened).  After this many seconds without a quote the
# position is marked out at the last book actually seen - gross P&L frozen at
# that price, exit_reason "stale" - so the paper ledger keeps a closed trade
# instead of a phantom open one.
STALE_POS_SEC = 180.0
# the replay's pair stale-flatten (strategies, config.PAIR_STALE_SEC) must use the
# same clock as the live arena, or replay and live book different "stale" trades
if float(getattr(config, "PAIR_STALE_SEC", STALE_POS_SEC)) != STALE_POS_SEC:
    raise RuntimeError("config.PAIR_STALE_SEC (%s) != arena.STALE_POS_SEC (%s)"
                       % (getattr(config, "PAIR_STALE_SEC", None), STALE_POS_SEC))
# One broken strategy must not spam the log at 50 symbols x 2 s.
STRAT_ERR_LOG_GAP = 300.0


def setup_logging():
    os.makedirs(config.LOGS, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    fh = logging.FileHandler(os.path.join(config.LOGS, "arena.log"))
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.setLevel(logging.INFO)
    log.addHandler(fh)
    log.addHandler(sh)


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, separators=(",", ":"), default=float)
    os.replace(tmp, path)


class MetaFilter:
    """Optional LightGBM shadow filter trained by evolve.py."""

    def __init__(self):
        self.booster = None
        self.columns = []
        self.threshold = config.META_PROB_THRESHOLD
        self.mtime = 0
        self.schema = 1
        self.family_codes = {}
        self.ctx_fn = None
        self.rejected_sha = 0
        self.load(force=True)

    @staticmethod
    def _sha256(path):
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def load(self, force=False):
        """(Re)load model + meta.  A meta carrying ``model_sha256`` must match the
        model file byte for byte, otherwise the pair is refused (a half-replaced
        model or a model/meta mix-up) and the load is retried next minute."""
        try:
            if not os.path.exists(MODEL_PATH) or not os.path.exists(MODEL_META):
                return
            mt = os.path.getmtime(MODEL_PATH)
            if not force and mt <= self.mtime:
                return
            with open(MODEL_META) as f:
                meta = json.load(f)
            want = meta.get("model_sha256")
            if want and self._sha256(MODEL_PATH) != want:
                self.rejected_sha += 1
                log.warning("meta filter NOT loaded: model sha256 does not match meta "
                            "(kept previous model, %d rejection(s))", self.rejected_sha)
                return
            ctx_fn = None
            schema = int(meta.get("schema") or 1)
            if schema >= 2:
                # schema 2 models were trained with context columns (side, the
                # genome's tp/sl/hold/trail, family code): serve the same columns
                import evolve
                ctx_fn = evolve.meta_context_features
            import lightgbm as lgb
            booster = lgb.Booster(model_file=MODEL_PATH)
            self.booster = booster
            self.columns = meta.get("columns", [])
            self.threshold = meta.get("threshold", config.META_PROB_THRESHOLD)
            self.schema = schema
            self.family_codes = meta.get("family_codes") or {}
            self.ctx_fn = ctx_fn
            self.mtime = mt
            log.info("meta filter loaded (schema %d, %d features, threshold %.2f)",
                     schema, len(self.columns), self.threshold)
        except Exception as exc:
            log.warning("meta filter load failed: %r", exc)

    def prob(self, f, side=None, family=None, params=None):
        """Shadow probability only (it never blocks a trade).

        The model gets exactly the columns named in its own meta, in that order: an
        old model lists the legacy book columns and gets the legacy values, a model
        trained on the corrected definition lists ``*_v2`` and gets the v2 values.
        A column the trade lacks is served as 0.0, the value evolve's training
        matrix uses for a missing entry feature (context genes stay NaN); an old
        name is never substituted for a new one or vice versa.
        """
        if self.booster is None or not self.columns:
            return None
        try:
            import numpy as np
            if self.schema >= 2:
                if self.ctx_fn is None:
                    return None             # would predict on columns it was not trained on
                f = dict(f)
                f.update(self.ctx_fn(side, family, params, self.family_codes))

            def val(c):
                v = f.get(c, 0.0)
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    return 0.0
                return v if v == v else float("nan")    # NaN ctx stays NaN (as in training)
            x = np.array([[val(c) for c in self.columns]], dtype="float64")
            return float(self.booster.predict(x)[0])
        except Exception:
            return None


def seed_strategies():
    existing = ledger.load_strategies(("active", "candidate", "retired"))
    names = {s["name"] for s in existing}
    live = sum(1 for s in existing if s["status"] in ("active", "candidate"))
    added = 0
    for g in strategies.default_genomes():
        if g["name"] in names:
            continue
        if live >= config.MAX_LIVE_STRATEGIES:
            log.warning("strategy cap %d reached; skipping remaining seeds", config.MAX_LIVE_STRATEGIES)
            break
        ledger.upsert_strategy(g["name"], g["family"], g["params"], g["scope"],
                               generation=0, status="active", parent=None, note="seed")
        added += 1
        live += 1
    if added:
        log.info("seeded %d strategies", added)
        ledger.log_event("arena", "seeded %d seed strategies" % added)


ENTRY_FEATURES = [
    "spread_bps", "imb_l1", "imb_l5", "imb_l25", "depth_usd_25",
    "ret_5s", "ret_15s", "ret_30s", "ret_60s", "ret_180s", "ret_300s",
    "vol_60s", "vol_300s", "vol_ratio", "range_60s_bps", "pos_range_60s",
    "delta_60s", "buy_ratio_60s", "trades_60s", "oi_d60", "oi_d300",
    "funding_bps", "liq_long_60s", "liq_short_60s",
    "btc_ret_30s", "btc_ret_60s", "rel_ret_60s", "hour", "dow",
    # 신규 축 4/5 features (order-flow and ATR); stored per entry so the meta
    # filter can learn on them once enough trades accumulate.
    "whale_buy_60s", "whale_sell_60s", "whale_net_60s", "whale_cnt_60s", "whale_burst",
    "vpin_60s", "vpin_300s", "vpin_trend",
    "wall_bid_usd", "wall_ask_usd", "wall_imb", "wall_imb_d60", "depth_surge",
    "atr_60s", "atr_300s",
]
# Corrected order-book columns (features.BOOK_V2_COLUMNS, fv >= 3 rows), recorded
# IN ADDITION to the legacy ones above so the meta filter can later train on the
# corrected definition.  Only stored when the row carries them (absent otherwise,
# never 0.0 and never the legacy value).
try:
    from features import BOOK_V2_COLUMNS as _BOOK_V2
except Exception:                                       # noqa: BLE001
    _BOOK_V2 = {"imb_l1": "imb_l1_v2", "imb_l5": "imb_l5_v2", "imb_l25": "imb_l25_v2",
                "ask_depth_usd_25": "ask_depth_usd_25_v2",
                "depth_usd_25": "depth_usd_25_v2", "depth_surge": "depth_surge_v2"}
ENTRY_FEATURES_V2 = tuple(_BOOK_V2.values())


def entry_features(row):
    """Entry features stored with a trade: legacy ENTRY_FEATURES exactly as before,
    plus every ``*_v2`` book column the row actually carries (finite numbers only)."""
    out = {k: float(row.get(k, 0.0) or 0.0) for k in ENTRY_FEATURES}
    for k in ENTRY_FEATURES_V2:
        v = row.get(k)
        if v is None:
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            out[k] = v
    return out


class Arena:
    def __init__(self):
        self.strats = []
        self.by_scope = {"all": [], "majors": [], "alts": []}
        self.by_name = {}
        self.active_names = set()
        self.loaded_at = 0
        self.pos = {}               # symbol -> {strategy name: position}
        self.open_count = {}        # strategy name -> open positions
        self.last_exit = {}         # symbol -> {strategy name: ts ms}
        self.seen_ts = 0
        self.trades_closed = 0
        self.trades_today = 0
        self.day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self.net_bps_sum = 0.0
        self.daily_count = {}
        self.recent = {}            # strategy name -> deque of close ts (rolling 24 h budget)
        self.started = time.time()
        self.meta = MetaFilter()
        self.tick_n = 0
        self.tick_ms_sum = 0.0
        self.tick_ms_max = 0.0
        self.pair_runners = {}      # strategy name -> (params sig, PairRunner)
        self.pair_strats = []
        self.pair_strat_ref = {}    # strategy name -> its runtime record at the last reload
        self.last_px = {}           # symbol -> mid, last tick seen
        self.last_quote = {}        # symbol -> (bid, ask, ts) last valid book seen
        self.sym_last_ts = {}       # symbol -> ts of its last valid quote (stale clock)
        self.last_tick_ts = 0       # ts of the previous processed tick (feed gap guard)
        self.stale_ms = STALE_POS_SEC * 1000.0
        self.stale_closed = 0       # positions flattened because their symbol left the feed
        self.stale_pairs = 0        # pair trades flattened for the same reason
        self.strat_errors = 0       # per-strategy exceptions isolated this process
        self.strat_error_by_name = {}
        self.strat_error_log = {}
        self._last_row = {}         # symbol -> last feature row (pair trade features)
        self.pending = []           # closed trades waiting for the per-tick batch insert
        # 축 3 (2026-11-15): vectorised signal path.  ``groups`` holds one
        # vecsig.Group per (family, scope); ``side_buf`` is the (strategies x
        # symbols) int8 side matrix rebuilt every tick; strategies of a family
        # without a vector implementation stay in ``scalar_by_scope``.
        self.groups = []
        self.scalar_by_scope = {"all": [], "majors": [], "alts": []}
        self.idx_of = {}
        self.side_buf = None
        self._seeded_at = 0.0
        self.vec_ticks = 0
        self.scalar_ticks = 0
        # --- sim v2 (2026-11-21) ---
        # B3: an entry signal on row t fills on the symbol's row t + fill_delay
        # (``pend`` holds the unfilled orders: symbol -> {strategy: order}); a
        # pending order occupies a position slot so max_open / one-per-symbol hold.
        self.fill_delay = int(getattr(config, "FILL_DELAY_ROWS", 1))
        self.fill_max_wait_ms = float(getattr(config, "FILL_MAX_WAIT_SEC", 10.0)) * 1000.0
        self.fill_step_ms = float(getattr(config, "SNAPSHOT_SEC", 2.0)) * 1000.0
        self.pend = {}
        self.entries_filled = 0
        self.entries_cancelled = 0
        self.funding_bps_sum = 0.0
        self.funding_trades = 0
        self.feed_stale_batches = 0
        self.feed_read_errors = 0
        self._feed_err_log = 0.0
        self.spilled = 0
        self.restored = {}
        self._pruned_at = time.time()
        self._spill_upto = 0        # leading rows of ``pending`` already in SPILL_PATH
        self._spill_dropped = 0     # spilled rows dropped from memory (booked on replay)
        # D9 slippage floor table (optional), D4 pair-leg funding, D8 held symbols
        self.cost_table = {}
        self._cost_table_mtime = 0.0
        self.pair_fund = {}         # (strategy, a, b, ts_open) -> {"a": leg state, "b": leg state}
        # D8: symbol -> ts of its last ``in_universe`` 0 row (quoted only because we
        # still hold it).  An entry expires after the stale window without such a
        # row: a symbol the collector stopped keeping alive must not block anything.
        self.off_universe = {}
        self._entries_ok = True
        self._held_written = None
        self._held_at = 0.0

    # ------------------------------------------------------------- strategies

    def _compile(self, s):
        p = s["params"]
        fn = strategies.SIGNALS.get(s["family"])
        if fn is None and s["family"] not in strategies.PAIR_FAMILIES:
            return None                # pair families execute through PairRunner, no row fn
        scope = p.get("scope", s["scope"])
        return {
            "name": s["name"], "family": s["family"], "fn": fn, "params": p,
            "scope": scope,
            "tp": float(p.get("tp", 45)), "sl": float(p.get("sl", 40)),
            "hold_ms": float(p.get("hold", 300)) * 1000.0,
            "trail": int(p.get("trail", 0) or 0),
            "trail_give": float(p.get("trail_give", 20)),
            "flip": int(p.get("flip", 0) or 0),
            "cool_ms": float(p.get("cool", 30)) * 1000.0,
            "budget": int(p.get("max_trades_per_day", config.MAX_TRADES_PER_STRATEGY_DAY)),
            "generation": int(s.get("generation") or 0),
        }

    def reload(self):
        # Seeding walks every status and parses every params blob; with a 20k
        # pool that is far too expensive to repeat every 60 s, and the seed set
        # only matters when a new genome is deployed.  Twice an hour is enough.
        if time.time() - self._seeded_at > 1800.0:
            seed_strategies()
            self._seeded_at = time.time()
        rows = ledger.load_strategies(("active", "candidate"))
        strats = []
        buckets = {"all": [], "majors": [], "alts": []}
        pair_strats = []
        unknown = 0
        for s in rows:
            if not s["params"]:
                continue
            rt = self._compile(s)
            if rt is None:
                unknown += 1
                continue
            strats.append(rt)
            if rt["family"] in strategies.PAIR_FAMILIES:
                pair_strats.append(rt)
                continue                        # pairs are evaluated once per tick
            buckets[rt["scope"] if rt["scope"] in buckets else "all"].append(rt)
        # keep positions of strategies that disappeared so they can be flattened
        self.strats = strats
        self.by_scope = buckets
        self.pair_strats = pair_strats
        self.by_name = {s["name"]: s for s in strats}
        self.active_names = {s["name"] for s in strats}
        self.open_count = {n: 0 for n in self.active_names}
        if self.strat_error_by_name:      # genome churn: forget retired names
            self.strat_error_by_name = {n: c for n, c in self.strat_error_by_name.items()
                                        if n in self.active_names}
            self.strat_error_log = {n: t for n, t in self.strat_error_log.items()
                                    if n in self.active_names}
        for book in (self.pos, self.pend):
            for sym, names in book.items():
                for n in names:
                    if n in self.open_count:
                        self.open_count[n] += 1
        self._pair_runners(pair_strats)
        # after _pair_runners: the fresh pair records carry their runner only now
        # (pruning before it saw no open pair and wiped the accrued leg funding)
        if time.time() - self._pruned_at > 1800.0:
            self._prune_name_dicts()
        self.attach_vector_path()
        self._load_cost_table()
        self.loaded_at = time.time()
        log.info("loaded %d strategies (all=%d majors=%d alts=%d pairs=%d, unknown family=%d)"
                 " | vec groups=%d vec strategies=%d scalar=%d",
                 len(strats), len(buckets["all"]), len(buckets["majors"]),
                 len(buckets["alts"]), len(pair_strats), unknown,
                 len(self.groups), int(sum(g.n for g in self.groups)),
                 sum(len(v) for v in self.scalar_by_scope.values()))

    def _prune_name_dicts(self):
        """Drop per-strategy state of genomes that left the pool (B14).

        ``recent``/``daily_count``/``last_exit`` are keyed by strategy name and
        were never pruned, so genome churn grew them without bound.  Names that
        still hold a position keep their entries.
        """
        self._pruned_at = time.time()
        keep = set(self.active_names)
        for book in (self.pos, self.pend):
            for names in book.values():
                keep.update(names)
        before = len(self.recent)
        self.recent = {n: d for n, d in self.recent.items() if n in keep}
        self.daily_count = {n: c for n, c in self.daily_count.items() if n in keep}
        for sym in list(self.last_exit):
            m = {n: t for n, t in self.last_exit[sym].items() if n in keep}
            if m:
                self.last_exit[sym] = m
            else:
                self.last_exit.pop(sym, None)
        if self.pair_fund:                 # funding states whose pair is no longer open
            live = {self._pf_key(name, pair, pos["ts_open"])
                    for name, pair, pos in self._open_pairs()}
            self.pair_fund = {k: v for k, v in self.pair_fund.items() if k in live}
        if before != len(self.recent):
            log.info("pruned per-strategy state of %d departed genome(s)", before - len(self.recent))

    def _open_pairs(self):
        """(strategy, pair, pos) of every open pair, over ``pair_runners`` (the
        authoritative map) and the runners attached to ``pair_strats``."""
        seen = set()
        runners = [(name, r) for name, (_sig, r) in self.pair_runners.items()]
        runners += [(st["name"], st.get("runner")) for st in self.pair_strats]
        for name, r in runners:
            if r is None or id(r) in seen:
                continue
            seen.add(id(r))
            for pair, pos in list((getattr(r, "pos", None) or {}).items()):
                yield name, pair, pos

    def attach_vector_path(self):
        """(Re)build the vector groups and the residual scalar buckets.

        ``reload()`` calls it after installing the compiled strategies; the
        benchmark and the tests call it after installing a synthetic pool, so
        both measure the same hot path the arena runs.
        """
        self.groups = vecsig.build_groups(self.strats)
        vec_names = set()
        for g in self.groups:
            vec_names.update(g.names)
        scalar = {"all": [], "majors": [], "alts": []}
        for st in self.strats:
            if st["name"] in vec_names or st["family"] in strategies.PAIR_FAMILIES:
                continue
            sc = st["scope"] if st["scope"] in scalar else "all"
            scalar[sc].append(st)
        self.scalar_by_scope = scalar
        self.idx_of = {st["name"]: i for i, st in enumerate(self.strats)}
        self.side_buf = None
        return len(vec_names)

    # ------------------------------------------------------- pair strategies
    def _pair_runners(self, pair_strats):
        """Keep a running PairRunner per pair strategy (spread windows must survive
        the 60 s reload; a genome whose params changed gets a fresh runner and any
        position it still held is flattened at the last seen prices).

        A runner is dropped in two cases, and both flatten what it held *before*
        the runner goes away: the genome's parameters changed, or the genome left
        the pool (retired/culled).  The old code popped the open legs only when a
        quote happened to be in ``last_px`` and never visited runners of removed
        genomes at all, so an open pair could vanish from the book with no
        ``retired`` row in ``trades`` (P2, 2026-11-19).
        """
        keep = {}
        now_ms = int(time.time() * 1000)
        for st in pair_strats:
            sig = json.dumps({k: v for k, v in st["params"].items()
                              if not str(k).startswith("_")}, sort_keys=True, default=str)
            prev = self.pair_runners.get(st["name"])
            if prev and prev[0] == sig:
                st["runner"] = prev[1]
                keep[st["name"]] = prev
                continue
            if prev:
                self._retire_pair_runner(st["name"], prev[1],
                                         self.pair_strat_ref.get(st["name"]) or st,
                                         now_ms, "params changed")
            runner = strategies.PairRunner(st["params"],
                                           strategies.resolve_pairs(st["params"]))
            st["runner"] = runner
            keep[st["name"]] = (sig, runner)
        for name, prev in list(self.pair_runners.items()):
            if name in keep:
                continue
            # genome left the pool: its runner is not visited by the loop above
            self._retire_pair_runner(name, prev[1],
                                     self.pair_strat_ref.get(name), now_ms, "left the pool")
        self.pair_runners = keep
        self.pair_strat_ref = {st["name"]: st for st in pair_strats}

    def _retire_pair_runner(self, name, runner, strat, ts, why):
        """Book every leg a dropped pair runner still holds as ``retired``.

        The position is popped *before* it is booked (the rule ``_flush_stale_pairs``
        follows) so a failing record cannot book the same pair twice.  The exit price
        falls back to the leg's own entry price when the symbol has no quote yet; a
        missing quote must not make the leg disappear unrecorded.  Returns the number
        of legs booked.
        """
        n_open = runner.open_positions()
        if not n_open:
            return 0
        if strat is None:
            strat = {"name": name, "generation": 0}
        booked = 0
        for pair in list(runner.pos):
            pos = runner.pos.pop(pair, None)
            if pos is None:
                continue
            runner.last_exit[pair] = ts
            w = runner.windows.get(pair)
            if w is not None:
                w.rows.clear()          # its spread history ends with the runner
            pa, pb = self._pair_exit_legs(runner, pair, pos)
            try:
                t = runner._close(pair, pos, ts, pa, pb, "retired")
                t.setdefault("sim_ver", sim_version() if runner_takes_quotes(runner) else 1)
                self._attach_pair_funding(name, t, ts)
                self._record_pair(name, t, strat)
                booked += 1
            except Exception as exc:
                log.warning("retired pair %s-%s record failed (position already dropped): %r",
                            pair[0], pair[1], exc)
        log.warning("pair strategy %s %s; flattened %d/%d open pair(s)",
                    name, why, booked, n_open)
        return booked

    def _pair_exit_legs(self, runner, pair, pos, prices=None):
        """Exit prices of a pair's two legs when the arena itself closes it.

        With the quote seam (sim v2) the legs are priced at the executable side
        of the last book seen: leg A (held ``side``) and leg B (held ``-side``)
        each cross the spread.  A legacy mid-priced runner keeps mid exits so a
        trade is never half mid, half bid/ask.  Missing quotes fall back to the
        last mid, then to the entry price (a leg is never dropped unrecorded).
        """
        prices = prices or {}
        side = pos.get("side", 1)
        out = []
        for leg, leg_side, key in ((pair[0], side, "entry_a"), (pair[1], -side, "entry_b")):
            px = None
            if runner_takes_quotes(runner):
                q = self.last_quote.get(leg)
                if q and q[0] > 0 and q[1] > 0:
                    px = q[0] if leg_side > 0 else q[1]
            if not px:
                px = prices.get(leg) or self.last_px.get(leg) or pos.get(key)
            out.append(px)
        return out[0], out[1]

    def _fresh_quotes(self, prices):
        """{sym: (bid, ask)} of the symbols in ``prices`` with a valid last book."""
        out = {}
        for sym in prices:
            q = self.last_quote.get(sym)
            if q and q[0] > 0 and q[1] > 0 and q[0] < q[1]:
                out[sym] = (q[0], q[1])
        return out

    # -------------------------------------------------------------- positions

    def _close(self, strat, pos, row, flip_side=None):
        """Close on TP/SL/trail/flip/time. Returns True when a trade is booked.

        ``flip_side`` is the strategy's signal for this symbol this tick when the
        caller already computed it in the vectorised side matrix; None means the
        scalar signal function must be asked (the path the arena always used).
        """
        side = pos["side"]
        bid, ask = row["bid1"], row["ask1"]
        if bid <= 0 or ask <= 0:
            return False
        accrue_funding(pos, row["ts"], row)
        exit_px = self._exit_px(pos, row)
        gross = (exit_px / pos["entry_px"] - 1.0) * 1e4 * side
        if gross > pos["best"]:
            pos["best"] = gross
        best = pos["best"]
        tp = pos.get("tp", strat["tp"])
        sl = pos.get("sl", strat["sl"])
        if gross >= tp:
            reason = "tp"
        elif gross <= -sl:
            reason = "sl"
        elif strat["trail"] and _trail_hit(strat, best, gross):
            reason = "trail"
        elif strat["flip"] and (flip_side if flip_side is not None
                                else strat["fn"](row, strat["params"])) == -side:
            reason = "flip"
        elif (row["ts"] - pos["ts_open"]) >= strat["hold_ms"]:
            reason = "time"
        else:
            return False
        return self._record(strat["name"], pos, row, exit_px, gross, reason)

    def _force_close(self, name, pos, row):
        """Flatten a position whose strategy is no longer in the pool."""
        bid, ask = row["bid1"], row["ask1"]
        if bid <= 0 or ask <= 0:
            return False
        side = pos["side"]
        accrue_funding(pos, row["ts"], row)
        exit_px = self._exit_px(pos, row)
        gross = (exit_px / pos["entry_px"] - 1.0) * 1e4 * side
        return self._record(name, pos, row, exit_px, gross, "retired")

    # ------------------------------------------------------- slippage (D9)
    def _load_cost_table(self):
        """Per-symbol one-way cost floor from the mh fill model (optional file)."""
        path = getattr(config, "SLIP_COST_TABLE_PATH", None)
        try:
            if not path or not os.path.exists(path):
                self.cost_table, self._cost_table_mtime = {}, 0.0
                return
            mt = os.path.getmtime(path)
            if mt == self._cost_table_mtime:
                return
            with open(path) as f:
                doc = json.load(f)
            tbl = {str(k).upper(): float(v) for k, v in (doc.get("by_symbol") or {}).items()
                   if v is not None}
            if doc.get("default_bps") is not None:
                tbl["*"] = float(doc["default_bps"])
            self.cost_table, self._cost_table_mtime = tbl, mt
            log.info("slippage cost table loaded: %d symbols%s", len(tbl) - ("*" in tbl),
                     " + default" if "*" in tbl else "")
        except Exception as exc:
            log.warning("slippage cost table unreadable (floor + impact only): %r", exc)

    def _table_bps(self, sym):
        t = self.cost_table
        return t.get(sym, t.get("*")) if t else None

    def _slip(self, row, buy):
        return fill_slip_bps(row, buy, table_bps=self._table_bps(row.get("symbol")))

    def _exit_px(self, pos, row):
        """Exit price on ``row`` with this fill's slippage; remembers the slip charged."""
        side = pos["side"]
        slip = self._slip(row, buy=side < 0)
        pos["slip_exit_bps"] = slip
        return exit_price(side, row["bid1"], row["ask1"], slip)

    def _record(self, name, pos, row, exit_px, gross, reason):
        side = pos["side"]
        fee = config.FEE_BPS_ROUND_TRIP
        # slippage lives in the prices (entry and, since sim v2, exit) and so in
        # gross; funding paid during the hold is its own cost line (B7)
        funding = float(pos.get("funding_bps") or 0.0)
        net = gross - fee - funding
        notional = config.PAPER_NOTIONAL_USD
        ts_close = int(row["ts"])
        day = datetime.fromtimestamp(ts_close / 1000, timezone.utc).strftime("%Y-%m-%d")
        meta_prob = None
        if self.meta.booster is not None:
            st = self.by_name.get(name) or {}
            meta_prob = self.meta.prob(pos["features"], side, st.get("family"), st.get("params"))
        rec = {
            "ts_open": int(pos["ts_open"]), "ts_close": ts_close,
            "strategy": name, "symbol": row["symbol"], "side": side,
            "notional_usd": notional, "entry_px": pos["entry_px"], "exit_px": exit_px,
            "gross_bps": gross, "fee_bps": fee,
            "slip_bps": float(pos.get("slip_entry_bps", config.SLIP_BPS_FIXED))
                        + float(pos.get("slip_exit_bps", config.SLIP_BPS_FIXED)),
            "net_bps": net, "net_usd": net / 1e4 * notional,
            "hold_sec": (ts_close - pos["ts_open"]) / 1000.0,
            "exit_reason": reason, "generation": pos.get("generation", 0),
            "features": pos["features"], "meta_prob": meta_prob, "day": day,
            "sim_ver": int(pos.get("sim_ver") or 1), "funding_bps": funding,
            "funding_src": funding_source_label(pos),
        }
        if funding:
            self.funding_bps_sum += funding
            self.funding_trades += 1
        self.pending.append(rec)
        self.trades_closed += 1
        self.daily_count[name] = self.daily_count.get(name, 0) + 1
        dq = self.recent.get(name)
        if dq is None:
            dq = self.recent[name] = deque(maxlen=2000)
        dq.append(ts_close)
        if self.day != day:
            self.day = day
            self.trades_today = 0
            self.daily_count = {}
        self.trades_today += 1
        self.net_bps_sum += net
        sym = row["symbol"]
        self.last_exit.setdefault(sym, {})[name] = ts_close
        return True

    def _open(self, strat, row, side):
        """Entry signal on ``row``.  With ``fill_delay`` >= 1 (sim v2) the order is
        queued and fills on the symbol's ``fill_delay``-th later row at that row's
        book (B3); 0 reproduces the old same-snapshot fill."""
        if row["ask1"] <= 0 or row["bid1"] <= 0:
            return False
        sym = row["symbol"]
        order = {
            "side": side, "sig_ts": row["ts"], "rows_left": self.fill_delay,
            "generation": strat["generation"],
            # the strategy decided on this row: its features and its ATR-scaled
            # exit levels are the ones it saw, not the fill row's
            "features": entry_features(row),
            "levels": strategies.exit_levels(strat["family"], strat["params"], row),
        }
        if self.fill_delay <= 0:
            if not self._fill(strat["name"], order, row):
                return False
        else:
            self.pend.setdefault(sym, {})[strat["name"]] = order
        self.open_count[strat["name"]] = self.open_count.get(strat["name"], 0) + 1
        return True

    def _fill(self, name, order, row):
        side = order["side"]
        slip = self._slip(row, buy=side > 0)
        entry = entry_price(side, row["bid1"], row["ask1"], slip)
        if entry <= 0:
            return False
        ts = row["ts"]
        pos = open_funding(side, ts, row)
        pos.update({
            "entry_px": entry, "ts_open": ts, "best": -1e9,
            "generation": order["generation"], "features": order["features"],
            "sim_ver": sim_version() if self.fill_delay >= 1 else 1,
            "slip_entry_bps": slip,
        })
        if order.get("levels") is not None:   # ATR-scaled family: freeze TP/SL at entry
            pos["tp"], pos["sl"] = order["levels"]
        self.pos.setdefault(row["symbol"], {})[name] = pos
        self.entries_filled += 1
        return True

    def _has_pending(self, sym, name):
        p = self.pend.get(sym)
        return bool(p) and name in p

    def _drop_pending(self, sym, name):
        p = self.pend.get(sym)
        if p and p.pop(name, None) is not None:
            self.open_count[name] = max(0, self.open_count.get(name, 1) - 1)
            self.entries_cancelled += 1
            if not p:
                self.pend.pop(sym, None)

    def _fill_pending(self, sym, row):
        """Fill this symbol's queued entries whose delay ran out (valid book rows only)."""
        p = self.pend.get(sym)
        if not p:
            return 0
        ts = row["ts"]
        n = 0
        for nm, order in list(p.items()):
            if ts <= order["sig_ts"]:
                continue                        # the signal row itself (or older)
            if nm not in self.active_names:     # genome retired before its fill
                self._drop_pending(sym, nm)
                continue
            order["rows_left"] -= 1
            if order["rows_left"] > 0:
                continue
            del p[nm]
            # a fill row older than the wait window + one snapshot (a whole-feed stall:
            # _expire_pending never ran in between) is no fill - the replay
            # (simulate_series) cancels exactly here
            if ts - order["sig_ts"] > self.fill_max_wait_ms + self.fill_step_ms:
                self.open_count[nm] = max(0, self.open_count.get(nm, 1) - 1)
                self.entries_cancelled += 1
                continue
            if self._fill(nm, order, row):
                n += 1
            else:
                self.open_count[nm] = max(0, self.open_count.get(nm, 1) - 1)
                self.entries_cancelled += 1
        if not p:
            self.pend.pop(sym, None)
        return n

    def _cancel_stale_pending(self, sym, ts):
        """Cancel this symbol's orders older than FILL_MAX_WAIT_SEC + one snapshot
        on a valid row BEFORE the signal checks (after a whole-feed stall the
        end-of-tick expiry never ran).  Same rule and order as the replay
        (``simulate_series``: cancelled -> the row falls through to the signal)."""
        p = self.pend.get(sym)
        if not p:
            return
        lim = self.fill_max_wait_ms + self.fill_step_ms
        for nm, order in list(p.items()):
            if ts - order["sig_ts"] > lim:
                self._drop_pending(sym, nm)

    def _expire_pending(self, ts):
        """Cancel orders that found no fill row within FILL_MAX_WAIT_SEC (no trade)."""
        if not self.pend:
            return
        cutoff = ts - self.fill_max_wait_ms
        for sym in list(self.pend):
            for nm, order in list(self.pend.get(sym, {}).items()):
                if order["sig_ts"] < cutoff:
                    self._drop_pending(sym, nm)

    def _record_pair(self, name, t, strat):
        """Book one closed market-neutral pair trade (both legs, 24 bps of cost)."""
        ts_close = int(t["ts_close"])
        day = datetime.fromtimestamp(ts_close / 1000, timezone.utc).strftime("%Y-%m-%d")
        notional = config.PAPER_NOTIONAL_USD
        net = float(t["net_bps"])
        # entry-row features (kept since the pair opened); a pair whose entry was not
        # seen (opened before this process, restored from an old snapshot) stores
        # none - never the close row, which would leak the outcome
        feats = dict(t.get("entry_features") or {})
        meta_prob = None
        if self.meta.booster is not None and feats:
            try:
                meta_prob = self.meta.prob(feats,
                                           int(t["side"]), strat.get("family"), strat.get("params"))
            except Exception:
                meta_prob = None
        # recorded fee + slip == the cost the runner actually charged (net = gross -
        # cost_bps), so a genome whose cost drifted is visible in the ledger
        try:
            cost = float(t.get("cost_bps"))
        except (TypeError, ValueError):
            cost = config.PAIR_COST_BPS
        fee = min(config.PAIR_FEE_BPS, cost)
        rec = {
            "ts_open": int(t["ts_open"]), "ts_close": ts_close,
            "strategy": name, "symbol": t["pair"], "side": int(t["side"]),
            "notional_usd": notional, "entry_px": float(t["entry_a"]),
            "exit_px": float(t["exit_a"]),
            "gross_bps": float(t["gross_bps"]), "fee_bps": fee,
            "slip_bps": max(0.0, cost - fee), "net_bps": net,
            "net_usd": net / 1e4 * notional,
            "hold_sec": float(t["hold_sec"]), "exit_reason": t["exit_reason"],
            "generation": int(strat.get("generation", 0)),
            "features": feats,
            "meta_prob": meta_prob, "day": day,
            # bid/ask legs need the quote seam; a legacy runner prices at mid (v1).
            # Funding of both legs (D4) is already inside t["net_bps"]; see
            # _attach_pair_funding.
            "sim_ver": int(t.get("sim_ver") or 1),
            "funding_bps": float(t.get("funding_bps") or 0.0),
            "funding_src": t.get("funding_src"),
        }
        if t.get("edge_bps") is not None:      # 진입 필터가 본 기대 수렴폭(증거 보관)
            rec["features"]["pair_edge_bps"] = float(t["edge_bps"])
        self.pending.append(rec)
        self.trades_closed += 1
        self.daily_count[name] = self.daily_count.get(name, 0) + 1
        dq = self.recent.get(name)
        if dq is None:
            dq = self.recent[name] = deque(maxlen=2000)
        dq.append(ts_close)
        if self.day != day:
            self.day = day
            self.trades_today = 0
            self.daily_count = {}
        self.trades_today += 1
        self.net_bps_sum += net
        return True

    def _fresh_prices(self, ts):
        """Mids of the symbols that quoted within the staleness window.

        A rotated-out symbol keeps its last mid in ``last_px`` for ever; feeding
        that frozen price to a pair runner would keep its spread window and its
        exits looking alive on a symbol nobody quotes any more.
        """
        cutoff = ts - self.stale_ms
        out = {}
        for sym, mid in self.last_px.items():
            last = self.sym_last_ts.get(sym)
            # no clock yet (symbol never quoted in this process) is not evidence
            # of absence: only a quote we have seen and lost makes a price stale
            if mid and (last is None or last >= cutoff):
                out[sym] = mid
        return out

    def _flatten_stale(self, ts):
        """Close positions whose symbol vanished from the snapshot feed.

        Called once per tick.  The exit price is the last book actually observed
        (``last_quote``), so no P&L is invented: a symbol that leaves the
        universe is marked out flat at its last price instead of hanging open
        for ever.
        """
        if ts and self.off_universe:
            self._off_symbols(ts)            # D8: forget symbols no longer kept alive
        if not ts or not self.pos:
            return
        cutoff = ts - self.stale_ms
        for sym in list(self.pos):
            sym_pos = self.pos.get(sym)
            if not sym_pos:
                continue
            last = self.sym_last_ts.get(sym)
            if last is None or last >= cutoff:
                continue                    # still quoted, or never quoted yet
            bid, ask = self.last_quote.get(sym, (0.0, 0.0, 0))[:2]
            px = self.last_px.get(sym) or 0.0
            if bid <= 0 or ask <= 0:
                if px <= 0:
                    continue                # no price ever seen: cannot mark it out
                bid = ask = px
            out = {"symbol": sym, "ts": ts}
            closed = 0
            for nm, pos in list(sym_pos.items()):
                side = pos["side"]
                accrue_funding(pos, ts)
                lr = dict(self._last_row.get(sym) or {}, symbol=sym, bid1=bid, ask1=ask)
                slip = self._slip(lr, buy=side < 0)
                pos["slip_exit_bps"] = slip
                exit_px = exit_price(side, bid, ask, slip)
                entry = pos.get("entry_px") or 0.0
                gross = ((exit_px / entry - 1.0) * 1e4 * side) if entry > 0 else 0.0
                if self._record(nm, pos, out, exit_px, gross, "stale"):
                    del sym_pos[nm]
                    self.open_count[nm] = max(0, self.open_count.get(nm, 1) - 1)
                    self.stale_closed += 1
                    closed += 1
            if not sym_pos:
                self.pos.pop(sym, None)
            if closed:
                log.info("stale symbol %s (%.0fs without a quote): flattened %d position(s) at %.10g",
                         sym, max(0.0, (ts - last) / 1000.0), closed, bid)

    def _rearm_after_gap(self, ts):
        """A feed outage is not a symbol leaving the universe.

        When ticks stop for longer than the staleness window (collector restart,
        evolve replay stalling the box), every held symbol looks stale on the
        first tick back and one whose book is not ready yet would be flattened at
        a pre-outage price.  Re-arm the clocks of the symbols we still hold, so
        only a symbol that fails to quote *after* the feed is back can be marked
        out.
        """
        prev = self.last_tick_ts
        self.last_tick_ts = ts
        if prev and (ts - prev) > self.stale_ms and self.pos:
            for sym in self.pos:
                self.sym_last_ts[sym] = ts
            log.warning("feed gap %.0fs: re-armed the staleness clock of %d held symbol(s)",
                        (ts - prev) / 1000.0, len(self.pos))

    def _audit_counts(self):
        """Re-derive the per-strategy open counts; repair and report any drift."""
        counts = {}
        for book in (self.pos, self.pend):        # a queued entry holds a slot too
            for sym_pos in book.values():
                for nm in sym_pos:
                    counts[nm] = counts.get(nm, 0) + 1
        drift = {n: (self.open_count.get(n, 0), counts.get(n, 0))
                 for n in set(self.open_count) | set(counts)
                 if self.open_count.get(n, 0) != counts.get(n, 0)}
        self.open_count = counts
        if drift:
            log.warning("open_count drift repaired for %d strategies: %s", len(drift),
                        list(drift.items())[:5])

    def _note_strat_error(self, name, exc):
        """Count a strategy exception and log it without flooding the log."""
        self.strat_errors += 1
        cnt = self.strat_error_by_name.get(name, 0) + 1
        self.strat_error_by_name[name] = cnt
        now = time.time()
        last = self.strat_error_log.get(name, 0.0)
        if cnt <= 3 or now - last >= STRAT_ERR_LOG_GAP:
            log.warning("strategy %s raised (%d so far, isolated): %r", name, cnt, exc)
            if cnt <= 3:                    # first hits: keep the arena's own bugs visible
                log.warning("strategy %s traceback:\n%s", name, traceback.format_exc())
            self.strat_error_log[name] = now

    def _flush_stale_pairs(self, strat, runner, prices, ts):
        """Mark out pairs whose leg stopped quoting.

        Runs before the daily-budget gate: a strategy that used up its budget must
        still be able to exit a position.  The position is popped *before* it is
        booked so a failing record cannot book the same pair twice.
        """
        if not runner.pos:
            return
        name = strat["name"]
        for pair in list(runner.pos):
            if pair[0] in prices and pair[1] in prices:
                continue
            pos = runner.pos.pop(pair, None)
            if pos is None:
                continue
            runner.last_exit[pair] = ts
            w = runner.windows.get(pair)
            if w is not None:
                w.rows.clear()          # its spread history ended with the missing leg
            pa, pb = self._pair_exit_legs(runner, pair, pos, prices)
            try:
                t = runner._close(pair, pos, ts, pa, pb, "stale")
                t.setdefault("sim_ver", sim_version() if runner_takes_quotes(runner) else 1)
                self._attach_pair_funding(name, t, ts)
                self._record_pair(name, t, strat)
                self.stale_pairs += 1
                log.info("pair %s-%s: a leg left the feed, flattened at the last seen prices",
                         pair[0], pair[1])
            except Exception as exc:
                log.warning("stale pair %s-%s record failed (position already dropped): %r",
                            pair[0], pair[1], exc)

    # ----------------------------------------------- pair-leg funding (D4)
    @staticmethod
    def _pf_key(name, pair, ts_open):
        return (name, pair[0], pair[1], int(ts_open))

    def _pair_fund_track(self, name, runner, ts, prices):
        """Accrue funding on every open leg of ``runner`` up to ``ts``; start the
        state of pairs opened since the last call.  Leg A is held ``side``, leg B
        ``-side``; each leg is charged/credited on its own symbol's feed (same
        rule as single legs), in bps of its notional (= the pair trade's unit)."""
        for pair, pos in list(runner.pos.items()):
            k = self._pf_key(name, pair, pos["ts_open"])
            st = self.pair_fund.get(k)
            ra = self._last_row.get(pair[0]) if pair[0] in prices else None
            rb = self._last_row.get(pair[1]) if pair[1] in prices else None
            if st is None:
                t0 = pos["ts_open"]
                # first sight of this pair = its entry tick: keep the entry row's
                # features for the trade record / meta filter (the close row would
                # leak the outcome into meta-filter training)
                er = self._last_row.get(pair[0])
                self.pair_fund[k] = {"a": open_funding(pos["side"], t0, ra),
                                     "b": open_funding(-pos["side"], t0, rb),
                                     "feat": entry_features(er) if er else None}
                continue
            accrue_funding(st["a"], ts, ra)
            accrue_funding(st["b"], ts, rb)

    def _attach_pair_funding(self, name, t, ts):
        """Move the legs' funding into a closing pair trade (net reduced by it)."""
        st = self.pair_fund.pop(self._pf_key(name, (t["a"], t["b"]), t["ts_open"]), None)
        if st is None:
            return t
        accrue_funding(st["a"], ts)
        accrue_funding(st["b"], ts)
        f = float(st["a"].get("funding_bps") or 0.0) + float(st["b"].get("funding_bps") or 0.0)
        if st.get("feat") is not None:
            t["entry_features"] = st["feat"]
        t["funding_bps"] = f
        t["funding_src"] = funding_source_label(st["a"], st["b"])
        t["net_bps"] = float(t["net_bps"]) - f
        if f:
            self.funding_bps_sum += f
            self.funding_trades += 1
        return t

    @staticmethod
    def _runner_tick(runner, ts, prices, quotes, allow_entry, block_symbols=None):
        """One PairRunner tick through the quote seam, or its legacy equivalent.

        Seam (WP-B): ``on_tick(ts, prices, quotes=, allow_entry=)`` prices legs at
        bid/ask and, with ``allow_entry=False``, still manages exits.  A legacy
        runner gets the same no-entry behaviour by a temporary ``max_open = 0``
        (its exits run before the entry check), and its mid-priced trades are
        stamped sim_ver 1.
        """
        if runner_takes_quotes(runner):
            if block_symbols and runner_takes_block(runner):
                out = runner.on_tick(ts, prices, quotes=quotes, allow_entry=allow_entry,
                                     block_symbols=set(block_symbols))
            else:
                out = runner.on_tick(ts, prices, quotes=quotes, allow_entry=allow_entry)
            ver = sim_version()
        elif allow_entry:
            out = runner.on_tick(ts, prices)
            ver = 1
        else:
            saved = runner.max_open
            runner.max_open = 0
            try:
                out = runner.on_tick(ts, prices)
            finally:
                runner.max_open = saved
            ver = 1
        for t in out or ():
            v = ver
            # WP-B's runner reports how each side was priced; a leg that fell back
            # to mid (no book) makes the trade a v1-priced one
            if v >= 2 and (t.get("px_mode_open", "quote") != "quote"
                           or t.get("px_mode_close", "quote") != "quote"):
                v = 1
            t.setdefault("sim_ver", v)
        return out or []

    def _pair_step(self, ts):
        """Evaluate every pair strategy once per tick with this tick's prices.

        A strategy over its rolling 24 h budget still runs: it may not open, but
        its open pairs keep their z/TP/SL/time exits (B8 - the old code skipped
        the whole tick, so a budget-capped pair could not exit at all).
        """
        if not self.pair_strats:
            return
        prices = self._fresh_prices(ts)
        quotes = self._fresh_quotes(prices) or None    # no book seen yet -> mid (seam default)
        off = self._off_symbols(ts)
        budget = config.MAX_TRADES_PER_STRATEGY_DAY
        for strat in self.pair_strats:
            runner = strat.get("runner")
            if runner is None:
                continue
            try:
                self._flush_stale_pairs(strat, runner, prices, ts)
            except Exception as exc:
                log.warning("stale pair flush %s failed: %r", strat["name"], exc)
            allow = True
            dq = self.recent.get(strat["name"])
            if dq is not None:
                cutoff = ts - 86400000.0
                while dq and dq[0] < cutoff:
                    dq.popleft()
                if len(dq) >= budget:
                    allow = False
            block = None
            if off:
                # D8: kept-alive symbols are for exits only.  A runner with the
                # per-pair seam blocks just the pairs touching them; otherwise the
                # whole runner may not open while one of its idle pairs touches one.
                if runner_takes_quotes(runner) and runner_takes_block(runner):
                    block = off
                elif allow and self._pair_touches_off(runner, off):
                    allow = False
            try:
                self._pair_fund_track(strat["name"], runner, ts, prices)
                for t in self._runner_tick(runner, ts, prices, quotes, allow, block):
                    self._attach_pair_funding(strat["name"], t, ts)
                    self._record_pair(strat["name"], t, strat)
                self._pair_fund_track(strat["name"], runner, ts, prices)   # new opens
            except Exception as exc:
                log.warning("pair step %s failed: %r", strat["name"], exc)

    def _off_symbols(self, ts=None):
        """Kept-alive (exit-only) symbols seen within the stale window; prunes the rest."""
        if not self.off_universe:
            return set()
        if ts:
            cutoff = ts - self.stale_ms
            for sym in [s for s, t in self.off_universe.items() if t < cutoff]:
                del self.off_universe[sym]
        return set(self.off_universe)

    def _pair_touches_off(self, runner, off=None):
        off = self._off_symbols() if off is None else off
        for pair in getattr(runner, "pairs", ()):
            if pair not in runner.pos and (pair[0] in off or pair[1] in off):
                return True
        return False

    def on_rows(self, rows):
        """One snapshot batch: exits first, then the entries whose side fired.

        축 3 (2026-11-15): the per-strategy signal of every vectorised family is
        computed once for the whole tick as a NumPy matrix, so the Python work
        left is (a) the positions actually open and (b) the entries that fired,
        not 2,416 strategies x 50 symbols of interpreted calls.
        """
        if not self.groups:
            self.scalar_ticks += 1
            return self._on_rows_scalar(rows)
        self.vec_ticks += 1
        P = vecsig.Panel(rows)
        strats = self.strats
        N = len(strats)
        S = P.S
        buf = self.side_buf
        if buf is None or buf.shape != (N, S):
            buf = np.zeros((N, S), dtype=np.int8)
            self.side_buf = buf
        else:
            buf.fill(0)
        for g in self.groups:
            res = g.side(P)
            if res is None:
                continue
            mat, cols = res
            if mat is None or cols.size == 0:
                continue
            buf[np.ix_(g.idx, cols)] = mat

        pos_by_sym = self.pos
        open_count = self.open_count
        by_name = self.by_name
        active = self.active_names
        idx_of = self.idx_of
        max_open = config.MAX_OPEN_PER_STRATEGY
        px = self.last_px
        last_row = self._last_row
        last_exit = self.last_exit
        majors = strategies.MAJORS
        scalar = self.scalar_by_scope
        has_scalar = bool(scalar["all"] or scalar["majors"] or scalar["alts"])
        daily_count = self.daily_count
        ts = 0

        for j, row in enumerate(rows):
            sym = row["symbol"]
            bid = row["bid1"]
            ask = row["ask1"]
            ts = row["ts"]
            last_row[sym] = row
            self._entries_ok = self._note_universe(sym, row)
            if bid > 0 and ask > 0:
                self.last_quote[sym] = (bid, ask, ts)
                self.sym_last_ts[sym] = ts
            mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else row.get("mid") or 0.0
            if mid > 0:
                px[sym] = mid
            sym_pos = pos_by_sym.get(sym)
            if sym_pos:
                self._close_retired(sym_pos, row, active, open_count)
            if bid <= 0 or ask <= 0:
                continue
            closed_here = None
            if sym_pos:
                for nm, pos in list(sym_pos.items()):
                    st = by_name.get(nm)
                    if st is None:                 # retired: already force-closed
                        continue
                    si = idx_of.get(nm)
                    fs = int(buf[si, j]) if si is not None else None
                    try:
                        closed = self._close(st, pos, row, fs)
                    except Exception as exc:       # B12: one genome must not stop the tick
                        self._note_strat_error(nm, exc)
                        continue
                    if closed:
                        del sym_pos[nm]
                        open_count[nm] = max(0, open_count.get(nm, 1) - 1)
                        if closed_here is None:
                            closed_here = set()
                        closed_here.add(nm)
            # queued entries of this symbol are filled at the END of the row (after
            # every exit check, vec and scalar), so a position filled on this row is
            # first evaluated for exit on the symbol's next row in both paths; the
            # queued names block a second entry meanwhile.  An order already too old
            # (feed stall) is cancelled first, so this row may signal a new entry.
            if self.pend:
                self._cancel_stale_pending(sym, ts)
            sym_pend = self.pend.get(sym)
            col = buf[:, j]
            for si in (np.flatnonzero(col) if self._entries_ok else ()):
                st = strats[int(si)]
                nm = st["name"]
                # a strategy that closed here does not re-enter on this tick
                # (the scalar loop returned straight after the close)
                if closed_here is not None and nm in closed_here:
                    continue
                if sym_pos and nm in sym_pos:
                    continue
                if sym_pend and nm in sym_pend:
                    continue
                if open_count.get(nm, 0) >= max_open:
                    continue
                dq = self.recent.get(nm)
                if dq:
                    cutoff = ts - 86400000.0
                    while dq and dq[0] < cutoff:
                        dq.popleft()
                    if len(dq) >= st["budget"]:
                        continue
                le = last_exit.get(sym)
                if le is not None and (ts - le.get(nm, -1e18)) < st["cool_ms"]:
                    continue
                try:
                    if le is not None and stale_reentry(st, row, le.get(nm)):
                        continue                   # C9: same feed vote already traded
                    self._open(st, row, int(col[si]))
                except Exception as exc:
                    self._note_strat_error(nm, exc)
                if sym_pend is None:
                    sym_pend = self.pend.get(sym)
            if has_scalar:
                sym_pos = pos_by_sym.get(sym)
                scoped = scalar["majors"] if sym in majors else scalar["alts"]
                for st in scalar["all"]:
                    try:
                        self._step(st, row, sym_pos, sym, bid, ask, open_count,
                                   daily_count, last_exit, max_open)
                    except Exception as exc:
                        self._note_strat_error(st["name"], exc)
                for st in scoped:
                    try:
                        self._step(st, row, sym_pos, sym, bid, ask, open_count,
                                   daily_count, last_exit, max_open)
                    except Exception as exc:
                        self._note_strat_error(st["name"], exc)
            if self.pend:
                self._fill_pending(sym, row)
        self._end_of_tick(ts)

    def _note_universe(self, sym, row):
        """D8: a row flagged ``in_universe`` 0 is a symbol the collector keeps quoting
        only because we hold it: exits run on its live book, no new entry or
        pending fill.  Rows without the flag (older collector) count as in."""
        if row.get("in_universe", 1) in (0, 0.0, False):
            self.off_universe[sym] = row.get("ts") or 0
            p = self.pend.get(sym)
            if p:
                for nm in list(p):
                    self._drop_pending(sym, nm)
            return False
        if sym in self.off_universe:
            del self.off_universe[sym]
        return True

    def held_symbols(self):
        """Symbols with an open position, a queued entry or an open pair leg."""
        out = {s for s, sp in self.pos.items() if sp}
        out.update(s for s, p in self.pend.items() if p)
        for st in self.pair_strats:
            r = st.get("runner")
            for pair in (getattr(r, "pos", None) or {}):
                out.update(pair)
        for _sig, r in self.pair_runners.values():
            for pair in (getattr(r, "pos", None) or {}):
                out.update(pair)
        return out

    def save_held(self, path=None, force=False):
        """Publish the held symbols for the collector (D8, atomic, ~every 10 s)."""
        path = path or HELD_PATH
        held = sorted(self.held_symbols())
        if not force and held == self._held_written and time.time() - self._held_at < 10.0:
            return False
        try:
            write_json_atomic(path, {"ts": int(time.time() * 1000), "symbols": held})
            self._held_written, self._held_at = held, time.time()
            return True
        except Exception as exc:
            log.warning("held-symbols file not written: %r", exc)
            return False

    def _end_of_tick(self, ts):
        self._entries_ok = True
        if ts:
            self._rearm_after_gap(ts)
            self._flatten_stale(ts)
            self._expire_pending(ts)
        if self.pair_strats and ts:
            self._pair_step(ts)
        self._flush_trades()

    def _close_retired(self, sym_pos, row, active, open_count):
        """Flatten positions of strategies retired/replaced since the last reload."""
        for nm in [n for n in sym_pos if n not in active]:
            try:
                closed = self._force_close(nm, sym_pos[nm], row)
            except Exception as exc:
                self._note_strat_error(nm, exc)
                continue
            if closed:
                del sym_pos[nm]
                open_count[nm] = max(0, open_count.get(nm, 1) - 1)

    def _on_rows_scalar(self, rows):
        """The original per-strategy loop (fallback when no vector group exists)."""
        by_scope = self.by_scope
        all_strats = by_scope["all"]
        majors = strategies.MAJORS
        active = self.active_names
        pos_by_sym = self.pos
        open_count = self.open_count
        daily_count = self.daily_count
        last_exit = self.last_exit
        max_open = config.MAX_OPEN_PER_STRATEGY
        px = self.last_px
        last_row = self._last_row
        ts = 0

        for row in rows:
            sym = row["symbol"]
            bid = row["bid1"]
            ask = row["ask1"]
            ts = row["ts"]
            last_row[sym] = row
            self._entries_ok = self._note_universe(sym, row)
            if bid > 0 and ask > 0:
                self.last_quote[sym] = (bid, ask, ts)
                self.sym_last_ts[sym] = ts
            mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else row.get("mid") or 0.0
            if mid > 0:
                px[sym] = mid
            sym_pos = pos_by_sym.get(sym)
            # flatten positions of strategies retired/replaced since last reload
            if sym_pos:
                self._close_retired(sym_pos, row, active, open_count)
            if bid <= 0 or ask <= 0:
                continue
            if self.pend:
                self._cancel_stale_pending(sym, ts)
            scoped = by_scope["majors"] if sym in majors else by_scope["alts"]
            for strat in all_strats:
                try:
                    self._step(strat, row, sym_pos, sym, bid, ask, open_count, daily_count,
                               last_exit, max_open)
                except Exception as exc:        # one genome must not stop the tick
                    self._note_strat_error(strat["name"], exc)
            for strat in scoped:
                try:
                    self._step(strat, row, sym_pos, sym, bid, ask, open_count, daily_count,
                               last_exit, max_open)
                except Exception as exc:
                    self._note_strat_error(strat["name"], exc)
            if self.pend:
                # after the exits: a position filled on this row is first evaluated
                # for exit on the symbol's next row, as in the vector path
                self._fill_pending(sym, row)
        self._end_of_tick(ts)

    def _flush_trades(self):
        """One batched transaction per tick: a mass-close tick must stay inside 2 s.

        A failed insert keeps every row for the next tick (the old code kept only
        the newest 2,000 and silently dropped the rest - B16/I16).  Each failure
        also APPENDS the rows not yet on disk to ``SPILL_PATH`` (incremental: the
        snapshot no longer re-serialises up to 200k unbooked trades every 10 s);
        past ``PENDING_TRADES_MAX`` only rows already on disk leave memory.  Once
        an insert succeeds again the spill file is replayed against the ledger
        (dedupe on strategy/symbol/ts_open), which books any row dropped from
        memory and renames the file.
        """
        if not self.pending:
            return
        rows, self.pending = self.pending, []
        try:
            ledger.insert_trades(rows)
        except Exception as exc:
            log.warning("batch insert of %d trades failed (kept for retry): %r", len(rows), exc)
            self.pending = rows + self.pending
            new = self.pending[self._spill_upto:]
            if new and self._spill(new):
                self._spill_upto = len(self.pending)
            cap = int(getattr(config, "PENDING_TRADES_MAX", 200000))
            if len(self.pending) > cap:
                drop = min(len(self.pending) - cap, self._spill_upto)   # on disk only
                if drop > 0:
                    self.pending = self.pending[drop:]
                    self._spill_upto -= drop
                    self._spill_dropped += drop
            return
        if self._spill_upto or self._spill_dropped:
            # everything in memory is booked; the file may still hold rows that
            # were dropped from memory (or a previous process's unreplayed rows)
            try:
                self.replay_spill()
                self._spill_upto = 0
                self._spill_dropped = 0
            except Exception as exc:
                log.warning("spill replay after recovery failed (file kept): %r", exc)

    def _spill(self, rows):
        """Append unbooked trades to SPILL_PATH (jsonl).  True when written."""
        try:
            with open(SPILL_PATH, "a") as f:
                for t in rows:
                    f.write(json.dumps(t, separators=(",", ":"), default=float) + "\n")
            self.spilled += len(rows)
            log.error("ledger unavailable: spilled %d unbooked trade(s) to %s", len(rows), SPILL_PATH)
            return True
        except Exception as exc:
            log.error("spill of %d trades failed (kept in memory): %r", len(rows), exc)
            return False

    @staticmethod
    def _booked_keys(min_ts_open):
        """{(strategy, symbol, ts_open)} already in the ledger from ``min_ts_open`` on."""
        con = ledger.connect()
        try:
            rows = con.execute("SELECT strategy, symbol, ts_open FROM trades WHERE ts_open >= ?",
                               (int(min_ts_open),)).fetchall()
        finally:
            con.close()
        return {(r[0], r[1], int(r[2])) for r in rows}

    def replay_spill(self):
        """Book trades a previous process spilled; the file is renamed once booked."""
        if not os.path.exists(SPILL_PATH):
            return 0
        rows = []
        with open(SPILL_PATH) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        continue
        if rows:
            booked = self._booked_keys(min(int(t["ts_open"]) for t in rows))
            rows = [t for t in rows
                    if (t["strategy"], t["symbol"], int(t["ts_open"])) not in booked]
            ledger.insert_trades(rows)
        os.replace(SPILL_PATH, SPILL_PATH + ".booked-%d" % int(time.time()))
        log.warning("booked %d spilled trade(s) from %s", len(rows), SPILL_PATH)
        return len(rows)

    # ------------------------------------------------- restart persistence (B5)

    def snapshot_positions(self):
        """Everything needed to resume (or honestly book) the open book after a restart."""
        singles = [{"symbol": sym, "strategy": nm, "pos": pos}
                   for sym, sp in self.pos.items() for nm, pos in sp.items()]
        pairs = []
        for name, (_sig, runner) in self.pair_runners.items():
            st = self.pair_strat_ref.get(name) or {}
            for pair, pos in runner.pos.items():
                pairs.append({"strategy": name, "a": pair[0], "b": pair[1], "pos": pos,
                              "fund": self.pair_fund.get(self._pf_key(name, pair, pos["ts_open"])),
                              "cost_bps": getattr(runner, "cost", config.PAIR_COST_BPS),
                              "generation": int(st.get("generation") or 0),
                              "quotes_seam": bool(runner_takes_quotes(runner))})
        return {
            "ts": int(time.time() * 1000), "seen_ts": int(self.seen_ts or 0),
            "sim_ver": sim_version(), "positions": singles, "pairs": pairs,
            "quotes": {s: list(q) for s, q in self.last_quote.items()},
            "px": dict(self.last_px),
            "depth": {s: [float(r.get("bid1_usd") or 0.0), float(r.get("ask1_usd") or 0.0)]
                      for s, r in self._last_row.items()
                      if s in self.pos or s in self.pend},
        }

    def save_positions(self, path=None):
        path = path or POS_PATH
        try:
            write_json_atomic(path, self.snapshot_positions())
            return True
        except Exception as exc:
            log.warning("position snapshot failed: %r", exc)
            return False

    def restore_positions(self, path=None, now_ms=None):
        """Resume the open book of the previous process (B5).

        * trades it had not booked yet (``unbooked``) are booked now;
        * single-leg positions are resumed when the snapshot is younger than
          ``RESTORE_MAX_AGE_SEC`` (their symbols' stale clocks are re-armed, so a
          symbol that never quotes again is flattened at its last book), else
          booked as ``restart`` exits at the last book of the snapshot;
        * pair positions are always booked as ``restart`` (their spread windows
          do not survive the process);
        * anything the ledger already holds (same strategy, symbol, ts_open) is
          skipped, so a crash between a booking and the next snapshot cannot
          book a trade twice.
        """
        path = path or POS_PATH
        if not os.path.exists(path):
            return {}
        with open(path) as f:
            snap = json.load(f)
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        snap_ts = int(snap.get("seen_ts") or snap.get("ts") or now_ms)
        resume = (now_ms - int(snap.get("ts") or 0)) <= \
            float(getattr(config, "RESTORE_MAX_AGE_SEC", 1800.0)) * 1000.0
        singles = snap.get("positions") or []
        pairs = snap.get("pairs") or []
        unbooked = snap.get("unbooked") or []
        opens = [int(x["pos"]["ts_open"]) for x in singles + pairs] + \
                [int(t["ts_open"]) for t in unbooked]
        booked = self._booked_keys(min(opens)) if opens else set()
        quotes = {s: tuple(q) for s, q in (snap.get("quotes") or {}).items()}
        pxs = snap.get("px") or {}
        depths = {s: tuple(v) for s, v in (snap.get("depth") or {}).items()}
        out = {"unbooked": 0, "resumed": 0, "restart": 0, "pairs_restart": 0, "skipped": 0}
        for t in unbooked:
            if (t["strategy"], t["symbol"], int(t["ts_open"])) in booked:
                out["skipped"] += 1
                continue
            self.pending.append(t)
            booked.add((t["strategy"], t["symbol"], int(t["ts_open"])))
            out["unbooked"] += 1
        for item in singles:
            sym, nm, pos = item["symbol"], item["strategy"], item["pos"]
            if (nm, sym, int(pos["ts_open"])) in booked:
                out["skipped"] += 1
                continue
            for s in (sym,):
                if s not in self.last_quote and s in quotes:
                    self.last_quote[s] = quotes[s]
                if s not in self.last_px and pxs.get(s):
                    self.last_px[s] = pxs[s]
            if resume:
                self.pos.setdefault(sym, {})[nm] = pos
                self.sym_last_ts[sym] = now_ms
                out["resumed"] += 1
                continue
            q = quotes.get(sym)
            side = pos["side"]
            if q and q[0] > 0 and q[1] > 0:
                # the live exit's slip (D9): floor/table + size impact on the depth
                # the snapshot recorded for this symbol
                dep = depths.get(sym) or (0.0, 0.0)
                lr = {"symbol": sym, "bid1": q[0], "ask1": q[1],
                      "bid1_usd": dep[0], "ask1_usd": dep[1]}
                slip = self._slip(lr, buy=side < 0)
                px = exit_price(side, q[0], q[1], slip)
            else:
                # no book: last mid (or the entry price) with the fixed slip, so the
                # recorded slip is what the price was charged
                slip = float(config.SLIP_BPS_FIXED)
                ref = float(pxs.get(sym) or pos["entry_px"])
                px = exit_price(side, ref, ref, slip)
            pos["slip_exit_bps"] = slip
            accrue_funding(pos, snap_ts)
            gross = (px / pos["entry_px"] - 1.0) * 1e4 * side if pos["entry_px"] > 0 else 0.0
            self._record(nm, pos, {"symbol": sym, "ts": snap_ts}, px, gross, "restart")
            out["restart"] += 1
        for item in pairs:
            pos = item["pos"]
            key = (item["strategy"], "%s|%s" % (item["a"], item["b"]), int(pos["ts_open"]))
            if key in booked:
                out["skipped"] += 1
                continue
            side = pos["side"]
            legs = []
            for leg, leg_side, ek in ((item["a"], side, "entry_a"), (item["b"], -side, "entry_b")):
                q = quotes.get(leg)
                if item.get("quotes_seam") and q and q[0] > 0 and q[1] > 0:
                    legs.append(q[0] if leg_side > 0 else q[1])
                else:
                    legs.append(float(pxs.get(leg) or pos[ek]))
            pa, pb = legs
            ra = (pa / pos["entry_a"] - 1.0) if pos["entry_a"] > 0 else 0.0
            rb = (pb / pos["entry_b"] - 1.0) if pos["entry_b"] > 0 else 0.0
            gross = (ra - rb) * 1e4 * side
            cost = float(item.get("cost_bps") or config.PAIR_COST_BPS)
            t = {"pair": key[1], "a": item["a"], "b": item["b"], "side": side,
                 "ts_open": int(pos["ts_open"]), "ts_close": snap_ts,
                 "entry_a": pos["entry_a"], "exit_a": pa, "entry_b": pos["entry_b"],
                 "exit_b": pb, "gross_bps": gross, "net_bps": gross - cost,
                 "hold_sec": (snap_ts - pos["ts_open"]) / 1000.0, "exit_reason": "restart",
                 "cost_bps": cost, "edge_bps": pos.get("edge_bps"),
                 "sim_ver": sim_version() if item.get("quotes_seam") else 1}
            fund = item.get("fund")
            if fund:                                # D4: legs' funding up to the snapshot
                self.pair_fund[self._pf_key(item["strategy"], (item["a"], item["b"]),
                                            pos["ts_open"])] = fund
                self._attach_pair_funding(item["strategy"], t, snap_ts)
            self._record_pair(item["strategy"], t, {"generation": item.get("generation", 0)})
            out["pairs_restart"] += 1
        self._audit_counts()
        self.restored = out
        log.warning("restart restore (%s, snapshot %.0fs old): %s",
                    "resume" if resume else "book", (now_ms - int(snap.get("ts") or 0)) / 1000.0,
                    out)
        return out

    def _step(self, strat, row, sym_pos, sym, bid, ask, open_count, daily_count, last_exit, max_open):
        name = strat["name"]
        if sym_pos:
            pos = sym_pos.get(name)
            if pos is not None:
                if self._close(strat, pos, row):
                    del sym_pos[name]
                    open_count[name] = max(0, open_count.get(name, 1) - 1)
                return
        if self.pend and self._has_pending(sym, name):
            return
        if not self._entries_ok:            # D8: symbol quoted only for exits
            return
        if open_count.get(name, 0) >= max_open:
            return
        dq = self.recent.get(name)
        if dq:
            cutoff = row["ts"] - 86400000.0
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= strat["budget"]:
                return
        side = strat["fn"](row, strat["params"])
        if side == 0:
            return
        le = last_exit.get(sym)
        if le is not None and (row["ts"] - le.get(name, -1e18)) < strat["cool_ms"]:
            return
        if le is not None and stale_reentry(strat, row, le.get(name)):
            return                                 # C9: same feed vote already traded
        self._open(strat, row, side)

    def _seed_budget(self):
        """Restore the rolling 24 h trade budget from the ledger on startup."""
        try:
            cutoff = int((time.time() - 86400) * 1000)
            con = ledger.connect()
            rows = con.execute("SELECT strategy, ts_close FROM trades WHERE ts_close >= ? "
                               "ORDER BY ts_close", (cutoff,)).fetchall()
            con.close()
            for r in rows:
                dq = self.recent.get(r["strategy"])
                if dq is None:
                    dq = self.recent[r["strategy"]] = deque(maxlen=2000)
                dq.append(int(r["ts_close"] or 0))
            log.info("rolling budget restored for %d strategies from %d trades",
                     len(self.recent), len(rows))
        except Exception as exc:
            log.warning("rolling budget restore failed: %r", exc)

    # ------------------------------------------------------------------ loop

    def _status(self):
        avg_tick = (self.tick_ms_sum / self.tick_n) if self.tick_n else 0.0
        pair_open = sum(r.open_positions() for _s, r in self.pair_runners.values())
        pair_blocked = sum(int(r.blocked) for _s, r in self.pair_runners.values())
        edges = [e for _s, r in self.pair_runners.values()
                 for e in list(r.last_edge_bps.values())[:4]]
        return {
            "ts": int(time.time() * 1000),
            "pid": os.getpid(),
            "uptime_s": time.time() - self.started,
            "strategies": len(self.strats),
            "pair_strategies": len(self.pair_strats),
            "pair_entries_blocked": pair_blocked,
            "pair_min_edge_bps": config.MIN_EDGE_BPS,
            "pair_last_edges_bps": [round(float(x), 1) for x in edges[:8]],
            "open_positions": sum(len(v) for v in self.pos.values()) + pair_open,
            "open_pair_legs": pair_open * 2,
            "trades_total": self.trades_closed,
            "trades_today": self.trades_today,
            "avg_net_bps": (self.net_bps_sum / self.trades_closed) if self.trades_closed else 0.0,
            "meta_filter": self.meta.booster is not None,
            "last_snapshot_ts": self.seen_ts,
            "lag_s": max(0.0, (time.time() * 1000 - self.seen_ts) / 1000.0) if self.seen_ts else None,
            "tick_avg_ms": round(avg_tick, 2),
            "tick_max_ms": round(self.tick_ms_max, 2),
            "ticks": self.tick_n,
            "stale_pos_sec": STALE_POS_SEC,
            "stale_closed": self.stale_closed,
            "stale_pairs": self.stale_pairs,
            "strategy_errors": self.strat_errors,
            "tick_path": "vec" if self.groups else "scalar",
            "vec_groups": len(self.groups),
            "vec_strategies": int(sum(g.n for g in self.groups)),
            "scalar_strategies": sum(len(v) for v in self.scalar_by_scope.values()),
            "vec_ticks": self.vec_ticks,
            "scalar_ticks": self.scalar_ticks,
            "strategy_error_top": [[n, c] for n, c in
                                    sorted(self.strat_error_by_name.items(),
                                           key=lambda kv: -kv[1])[:3]],
            # sim v2 (2026-11-21)
            "sim_ver": sim_version(),
            "fill_delay_rows": self.fill_delay,
            "pending_entries": sum(len(v) for v in self.pend.values()),
            "entries_filled": self.entries_filled,
            "entries_cancelled": self.entries_cancelled,
            "funding_trades": self.funding_trades,
            "funding_bps_sum": round(self.funding_bps_sum, 3),
            "feed_stale_batches": self.feed_stale_batches,
            "feed_read_errors": self.feed_read_errors,
            "unbooked_trades": len(self.pending),
            "spilled_trades": self.spilled,
            "restored": self.restored,
        }

    def run(self):
        stop = False

        def _stop(*_a):
            nonlocal stop
            stop = True

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, _stop)
        strategies.load_plugins()
        self.reload()
        self._seed_budget()
        try:
            self.replay_spill()
        except Exception as exc:
            log.error("spilled-trade replay failed (file kept): %r", exc)
        try:
            self.restore_positions()
        except Exception as exc:
            # keep the evidence: the save below would overwrite it with this book
            log.error("position restore failed (snapshot kept aside): %r", exc)
            try:
                if os.path.exists(POS_PATH):
                    os.replace(POS_PATH, POS_PATH + ".failed-%d" % int(time.time()))
            except OSError:
                pass
        self._flush_trades()
        self.save_positions()
        last_status = 0
        last_model = 0
        last_snap = time.time()
        last_ckpt = time.time()
        feed_max_ms = float(getattr(config, "FEED_MAX_AGE_SEC", 0) or 0) * 1000.0
        log.info("arena running: %d strategies", len(self.strats))
        ledger.log_event("arena", "arena started with %d strategies" % len(self.strats))
        while not stop:
            time.sleep(0.5)
            try:
                with open(LIVE_PATH) as f:
                    batch = json.load(f)
            except Exception as exc:
                # B12: a missing/unreadable feed is counted and logged, not swallowed
                self.feed_read_errors += 1
                if time.time() - self._feed_err_log >= 60.0:
                    self._feed_err_log = time.time()
                    log.warning("live snapshot unreadable (%d so far): %r",
                                self.feed_read_errors, exc)
                continue
            ts = batch.get("ts", 0)
            if ts <= self.seen_ts:
                continue
            rows = batch.get("rows") or []
            if not rows:
                continue
            if feed_too_old(ts, time.time() * 1000.0, feed_max_ms):
                # B12: an old batch (collector stalled/dead, arena restarted on a
                # stale file) is not traded as the current market
                self.feed_stale_batches += 1
                self.seen_ts = ts
                if time.time() - self._feed_err_log >= 60.0:
                    self._feed_err_log = time.time()
                    log.warning("live snapshot %.1fs old: not traded (%d stale batches)",
                                (time.time() * 1000.0 - ts) / 1000.0, self.feed_stale_batches)
                continue
            t0 = time.perf_counter()
            try:
                self.on_rows(rows)
            except Exception as exc:
                log.warning("on_rows failed: %r", exc)
            dt = (time.perf_counter() - t0) * 1000.0
            self.tick_n += 1
            if self.tick_n % 600 == 0:        # ~20 min: repair any hot-path drift
                try:
                    self._audit_counts()
                except Exception as exc:
                    log.warning("open_count audit failed: %r", exc)
            self.tick_ms_sum += dt
            if dt > self.tick_ms_max:
                self.tick_ms_max = dt
            self.seen_ts = ts
            self.save_held()
            if time.time() - self.loaded_at > 60:
                try:
                    self.reload()
                except Exception as exc:
                    log.warning("reload failed: %r", exc)
            if time.time() - last_model > 60:
                self.meta.load()
                last_model = time.time()
            if time.time() - last_status >= 10:
                last_status = time.time()
                try:
                    write_json_atomic(STATUS_PATH, self._status())
                except Exception:
                    pass
            if time.time() - last_snap >= float(getattr(config, "POS_SNAPSHOT_SEC", 10.0)):
                last_snap = time.time()
                self.save_positions()
            if time.time() - last_ckpt >= float(getattr(config, "WAL_CHECKPOINT_SEC", 600.0)):
                last_ckpt = time.time()
                res = ledger.checkpoint("PASSIVE")
                if res is not None and res[1] > 0 and res[2] < res[1]:
                    log.info("wal checkpoint partial: %s (busy readers)", res)
        # B5: the open book survives the restart (resumed or booked as "restart"
        # by the next process); unbooked trades are retried, then spilled.
        self._flush_trades()
        new = self.pending[self._spill_upto:]
        if self.pending and (not new or self._spill(new)):
            self.pending = []           # all of them are in SPILL_PATH now
        self.save_positions()
        self.save_held(force=True)
        log.info("arena stopping (%d open, %d queued entries dropped; positions saved to %s)",
                 sum(len(v) for v in self.pos.values()),
                 sum(len(v) for v in self.pend.values()), POS_PATH)


if __name__ == "__main__":
    setup_logging()
    config.ensure_dirs()
    ledger.init()
    Arena().run()
