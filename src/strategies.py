"""Parameterised micro-strategies for the paper arena.

Every family is a pure function of the feature row (no look-ahead): it returns
+1 (long), -1 (short) or 0. Position management (TP/SL/hold/flip/trailing) is
applied by the arena and by the replay backtester with an identical cost model,
so a parameter set scores the same live and in evolution.

Adding a new family
-------------------
1. write ``def sig_my_family(f, p) -> int`` and add it to ``SIGNALS`` (or call
   ``register_signal("my_family", fn, grid)`` from a plugin module such as
   ``v133_bridge.py``), and
2. add its tunable ranges to ``PARAM_GRID`` so ``mutate()`` can explore them.
No other module needs to change: the arena and the replay both go through
``signal()``.
"""
import importlib
import logging
import math

import config

log = logging.getLogger("strategies")

MAJORS = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"}

DEFAULT_TIMING = {
    "hold": 300,        # max holding time, seconds
    "tp": 45,           # take profit, bps (gross, before fees)
    "sl": 40,           # stop loss, bps
    "trail": 0,         # 1 -> give-back trailing stop in bps (trail_give)
    "trail_give": 20,
    "flip": 0,          # 1 -> exit when the opposite signal appears
    "cool": 60,         # cooldown per (strategy,symbol) after an exit, seconds
}

# Timing presets used by the seed population: fast / medium / slow horizons.
TIMING_PRESETS = {
    "fast": {"hold": 120, "tp": 20, "sl": 20, "cool": 30, "trail_give": 10},
    "mid":  {"hold": 300, "tp": 45, "sl": 40, "cool": 60, "trail_give": 20},
    "slow": {"hold": 900, "tp": 90, "sl": 70, "cool": 120, "trail_give": 35},
    # mid-term swing (신규 축 5): 1-12 h holds, exits scaled by ATR at entry
    "swing": {"hold": 7200, "tp": 160, "sl": 110, "cool": 900, "trail_give": 60},
    # pair arbitrage: spread bps, reversion-first exit (z_exit), long hold allowed
    "pair": {"hold": 3600, "tp": 90, "sl": 90, "cool": 300, "trail_give": 30},
}

# --- cost-aware exit floors (C5, 2026-11-21) ------------------------------------
# A take-profit at or below the round-trip cost is a structurally losing exit:
# even a hit target books a net loss.  The floor is TP_MIN_COST_MULT x the cost a
# trade actually pays (single leg: 11 fee + 2 x 1 slip = 13 bps; pair: 24 bps).
_COST_SINGLE_BPS = float(config.FEE_BPS_ROUND_TRIP) + 2.0 * float(config.SLIP_BPS_FIXED)
_COST_PAIR_BPS = float(config.PAIR_COST_BPS)
TP_MIN_COST_MULT = float(getattr(config, "TP_MIN_COST_MULT", 1.5))
TP_FLOOR_SINGLE = float(math.ceil(_COST_SINGLE_BPS * TP_MIN_COST_MULT))   # 20 bps
TP_FLOOR_PAIR = float(math.ceil(_COST_PAIR_BPS * TP_MIN_COST_MULT))       # 36 bps
SL_MAX_TP_RATIO = 0.75          # sl <= 0.75 * tp, the exit_levels invariant

# Per-family limits for the timing parameters: a swing genome must be allowed a
# 12 h hold and a 3000 bps target, which the default 30 min / 200 bps grid would
# clip away.
TIMING_LIMITS = {
    "default": {"hold": (60, 1800), "tp": (TP_FLOOR_SINGLE, 200), "sl": (15, 200),
                "cool": (5, 300), "trail_give": (5, 60)},
    "swing":   {"hold": (1800, 43200), "tp": (40, 3000), "sl": (40, 3000),
                "cool": (60, 3600), "trail_give": (10, 300)},
    "pair":    {"hold": (900, 14400), "tp": (TP_FLOOR_PAIR, 300), "sl": (15, 300),
                "cool": (60, 1800), "trail_give": (5, 100)},
}

# Keys that are never mutated or blended: the pair cost model is a property of
# the exchange, not a gene (C1).  A child takes the stricter of its parents.
FROZEN_KEYS = ("cost_bps", "min_edge_bps")
# Version markers: a genome that carries one uses the corrected definition of a
# feature or parameter; a genome without it keeps the behaviour it was evolved
# under.  Mutation/crossover inherit them, they are never switched on silently.
VERSION_KEYS = ("pair_ver", "atr_ver", "feed_ver", "rule_ver", "fv", "book_ver")
# 보유 기간이 구조적으로 긴 패밀리 (config.SWING_FAMILIES 가 단일 출처).
SWING_TIMING_FAMILIES = set(getattr(config, "SWING_FAMILIES", ())) | {"v133_swing", "swing_atr"}
PAIR_TIMING_FAMILIES = {"pair_arb"}
# 신규 5대 축 패밀리: evolve.py 가 이 패밀리에서도 부모를 뽑아 변이/교배 압력을
# 처음부터 준다(새 전략은 72h 성적이 없어 top-10 부모에 못 들기 때문).
NEW_AXIS_FAMILIES = ("v133_hybrid", "pair_arb", "whale_burst", "vpin_tox",
                     "wall_pressure", "v133_swing", "swing_atr", "funding_settle",
                     # 2026-11-15 스윙·중기 보유 축: 15 m/1 h/4 h 다중 타임프레임
                     "swing_mtf", "swing_flow", "swing_break", "v133_swing_mtf")


def horizon_of(family, params=None):
    """'swing' | 'scalp' - the holding horizon a genome is actually traded on.

    Structural swing families are swing whatever their hold says; structural
    scalp families stay scalp (they are the fee-heavy class the pool is moving
    away from, and a 30 min hold on a 1-minute trigger is still a scalp).
    Feed / hybrid families are horizon-agnostic: the *same* votes traded over
    30 min-12 h are the swing hypothesis (v133_swing), so their hold decides.
    """
    fam = family or ""
    if fam in SWING_TIMING_FAMILIES:
        return "swing"
    if fam in getattr(config, "SCALP_FAMILIES", ()):
        return "scalp"
    try:
        hold = float((params or {}).get("hold") or 0.0)
    except (TypeError, ValueError):
        hold = 0.0
    return "swing" if hold >= getattr(config, "SCALP_HOLD_SEC", 1800) else "scalp"


def timing_limits(family=None, params=None):
    """Timing grid for a mutation / burst.

    ``params`` matters for horizon-agnostic families: a v133_ext_src genome
    already traded over 2 h must not be dragged back under 30 min by a mutation,
    otherwise the swing share can never grow out of the feed pool.
    """
    if family in SWING_TIMING_FAMILIES:
        return TIMING_LIMITS["swing"]
    if family in PAIR_TIMING_FAMILIES:
        return TIMING_LIMITS["pair"]
    if params is not None and horizon_of(family, params) == "swing":
        return getattr(config, "SWING_TIMING_GRID", TIMING_LIMITS["swing"])
    return TIMING_LIMITS["default"]


def is_swing(family, params=None):
    return horizon_of(family, params) == "swing"


def _ver(p, key):
    """Integer version marker of a genome (1 when absent or unreadable)."""
    try:
        v = (p or {}).get(key)
        return int(v) if v is not None else 1
    except (TypeError, ValueError):
        return 1


def tp_floor(family):
    return TP_FLOOR_PAIR if family in PAIR_TIMING_FAMILIES else TP_FLOOR_SINGLE


def enforce_exit_invariants(p, family=None):
    """Make a freshly mutated / crossed / policy-tuned genome's exits non-losing.

    Applied wherever a genome is *produced* (mutate, crossover, grid_burst,
    apply_exit_policy); a stored genome is never rewritten in place.

      * tp >= the family's cost floor (and its timing-limit floor),
      * sl >= its timing floor and sl <= 0.75 * tp (tp is raised when the
        sl floor would otherwise break the ratio),
      * trail on -> ``trail_act`` (bps of open profit before the give-back stop
        arms) >= trail_give + round-trip cost, so a trail exit cannot book a
        net loss.  ``trail_act`` absent = the old behaviour (arms at best > 0).
    Returns ``p`` (modified in place).
    """
    if not isinstance(p, dict):
        return p
    lim = timing_limits(family, params=p)
    lo_tp = max(float(lim.get("tp", (0.0, 0.0))[0]), tp_floor(family))
    lo_sl = float(lim.get("sl", (0.0, 0.0))[0])
    tp = _cross_float(p.get("tp"))
    sl = _cross_float(p.get("sl"))
    if tp is not None:
        tp = round(max(tp, lo_tp), 2)
        if sl is not None:
            sl = max(sl, lo_sl)
            if sl > SL_MAX_TP_RATIO * tp:
                sl = SL_MAX_TP_RATIO * tp
            if sl < lo_sl:                       # floor and ratio collide: lift tp
                tp = math.ceil(lo_sl / SL_MAX_TP_RATIO * 100.0) / 100.0
                sl = lo_sl
            sl = math.floor(sl * 100.0 + 1e-9) / 100.0
            if sl != _cross_float(p.get("sl")):      # untouched values keep their type
                p["sl"] = sl
        if tp != _cross_float(p.get("tp")):
            p["tp"] = tp
    if family not in PAIR_TIMING_FAMILIES and p.get("trail"):
        give = _cross_float(p.get("trail_give"))
        if give is None:
            give = float(DEFAULT_TIMING["trail_give"])
        cost = _COST_SINGLE_BPS
        act = _cross_float(p.get("trail_act")) or 0.0
        p["trail_act"] = round(max(act, give + cost), 2)
    return p


def trail_hit(p, best, gross):
    """Give-back trailing stop shared by the arena and the replay.

    Old genomes (no ``trail_act``) arm as soon as the trade was ever in profit;
    a genome with ``trail_act`` arms only after the open profit reached it.
    """
    if not p.get("trail"):
        return False
    give = p.get("trail_give", 20)
    act = p.get("trail_act")
    if act is not None:
        try:
            if best < float(act):
                return False
        except (TypeError, ValueError):
            pass
    return best > 0 and best - gross >= give

PARAM_GRID = {
    "imb_momo":     {"t_imb": (0.10, 0.40), "r_min": (3.0, 20.0), "max_spread": (2.5, 12.0)},    "imb_fade":     {"t_imb": (0.20, 0.60), "r_prev": (8.0, 40.0), "max_spread": (2.5, 12.0)},
    "oi_thrust":    {"oi_min": (0.05, 0.60), "r_min": (2.0, 15.0), "t_imb": (-0.10, 0.30)},
    "btc_lead":     {"btc_min": (6.0, 25.0), "lag_max": (0.2, 0.9), "t_imb": (-0.05, 0.25)},
    "range_break":  {"vol_ratio_min": (1.1, 2.5), "pos_hi": (0.90, 0.995), "max_spread": (3.0, 15.0)},
    "revert_z":     {"z_thr": (1.5, 4.0), "t_imb": (-0.20, 0.25), "max_spread": (3.0, 15.0)},
    "funding_fade": {"fund_thr": (1.0, 8.0), "r_min": (0.0, 20.0), "t_imb": (-0.10, 0.30)},
    "liq_fade":     {"liq_min": (5e4, 5e6), "r_prev": (5.0, 35.0), "t_imb": (-0.20, 0.25)},
    "cvd_absorb":   {"buy_ratio": (0.55, 0.80), "r_max": (-10.0, 5.0), "t_imb": (-0.10, 0.30)},
    "squeeze_break": {"vol_ratio_max": (0.4, 0.9), "range_max": (10.0, 40.0), "pos_hi": (0.85, 0.99)},
    "momo_1m":      {"r60_min": (8.0, 40.0), "vol_ratio_min": (0.8, 2.0), "max_spread": (3.0, 15.0)},
    "tight_spread": {"max_spread": (0.8, 3.0), "t_imb_l1": (0.25, 0.75), "r_min": (0.0, 12.0)},
    "whale_burst":  {"burst_min": (0.8, 6.0), "w_net_min": (0.10, 0.85), "r_min": (0.0, 20.0),
                     "max_spread": (2.5, 20.0)},
    "vpin_tox":     {"vpin_min": (0.05, 0.60), "vpin_ratio": (0.80, 1.60), "delta_min": (0.05, 0.50),
                     "r_min": (1.0, 30.0), "max_spread": (2.5, 20.0)},
    "wall_pressure": {"wall_thr": (0.15, 0.90), "surge_min": (0.80, 2.20), "r_abs_max": (5.0, 40.0),
                     "wall_flip": (0.10, 0.60), "r_min": (0.0, 20.0), "max_spread": (2.5, 20.0)},
    "funding_settle": {"fund_thr": (0.5, 8.0), "pre_min": (5.0, 120.0), "post_min": (0.0, 120.0),
                     "r_min": (0.0, 25.0), "max_spread": (2.5, 20.0)},
    "swing_atr":    {"r_min": (5.0, 150.0), "oi_min": (-1.0, 2.0), "vol_max": (1.0, 3.0),
                     "atr_min": (0.0, 80.0), "max_spread": (2.5, 25.0),
                     "trend_min": (0.0, 1.5), "dip_min": (0.0, 30.0)},
    "swing_mtf":    {"trend_min": (0.2, 2.0), "n4_tol": (0.0, 1.5), "pb_bps": (2.0, 25.0),
                     "flow_min": (-0.40, 0.30), "atr_min": (3.0, 40.0),
                     "vol_max": (1.2, 3.0), "max_spread": (2.5, 30.0)},
    "swing_flow":   {"trend_min": (0.2, 1.8), "flow_min": (-0.10, 0.40), "whale_min": (0.0, 0.5),
                     "wall_gate": (0.0, 0.6), "liq_min": (0.0, 2e6), "atr_min": (3.0, 40.0),
                     "vol_max": (1.2, 3.0), "max_spread": (2.5, 30.0)},
    "swing_break":  {"pos_hi": (0.70, 0.98), "pos4_min": (0.30, 0.90), "vol_min": (0.8, 2.5),
                     "flow_min": (-0.10, 0.40), "max_ext": (1.0, 4.0), "atr_min": (3.0, 40.0),
                     "max_spread": (2.5, 30.0)},
    "v133_swing_mtf": {"min_conf": (0.0, 0.5), "trend_min": (-0.5, 1.5), "n4_tol": (0.0, 2.0),
                     "atr_min": (3.0, 40.0), "max_spread": (2.5, 30.0)},
    "v133_swing":   {"min_conf": (0.0, 0.5), "tp_atr": (0.6, 4.5), "sl_atr": (0.4, 3.0),
                     "max_spread": (2.5, 30.0)},
    # A hybrid genome carries the direction-gate knobs plus the grid of whichever
    # microstructure family its ``entry`` names, so mutate() can explore both.
    "v133_hybrid":  {"t_imb": (-0.30, 0.60), "t_imb_l1": (0.20, 0.80), "r_min": (0.0, 30.0),
                     "r_prev": (5.0, 40.0), "r_max": (-10.0, 5.0), "r60_min": (5.0, 40.0),
                     "z_thr": (1.2, 4.0), "liq_min": (5e4, 5e6), "buy_ratio": (0.50, 0.85),
                     "vol_ratio_min": (0.8, 2.5), "vol_ratio_max": (0.3, 0.95),
                     "range_max": (10.0, 40.0), "pos_hi": (0.85, 0.995),
                     "dir_min_conf": (0.0, 0.6), "max_spread": (2.0, 30.0)},
    "pair_arb":     {"z_entry": (1.2, 3.2), "z_exit": (0.0, 0.9), "window_sec": (600.0, 3600.0),
                     "min_corr": (0.30, 0.90), "max_open_pairs": (1.0, 2.0)},
}


def _g(f, k, d=0.0):
    """Numeric getter with a fast path for the float rows the arena builds."""
    v = f.get(k)
    if v is None:
        return d
    if type(v) is float:
        return d if v != v else v          # NaN check without math.isnan
    if type(v) is int:
        return float(v)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return d
    if math.isnan(v):
        return d
    return v


# --------------------------------------------------------------------- signals

def sig_imb_momo(f, p):
    if _g(f, "spread_bps") > p["max_spread"] or _g(f, "depth_usd_25") < 2000:
        return 0
    i = _g(f, "imb_l5")
    if i >= p["t_imb"] and _g(f, "ret_30s") >= p["r_min"]:
        return 1
    if i <= -p["t_imb"] and _g(f, "ret_30s") <= -p["r_min"]:
        return -1
    return 0


def sig_imb_fade(f, p):
    if _g(f, "spread_bps") > p["max_spread"] or _g(f, "depth_usd_25") < 2000:
        return 0
    i = _g(f, "imb_l25")
    if i >= p["t_imb"] and _g(f, "ret_30s") >= p["r_prev"]:
        return -1
    if i <= -p["t_imb"] and _g(f, "ret_30s") <= -p["r_prev"]:
        return 1
    return 0


def sig_oi_thrust(f, p):
    oi = _g(f, "oi_d60")
    if abs(oi) < p["oi_min"]:
        return 0
    if oi > 0 and _g(f, "ret_60s") >= p["r_min"] and _g(f, "imb_l5") >= p["t_imb"]:
        return 1
    if oi > 0 and _g(f, "ret_60s") <= -p["r_min"] and _g(f, "imb_l5") <= -p["t_imb"]:
        return -1
    return 0


def sig_btc_lead(f, p):
    b = _g(f, "btc_ret_30s")
    r = _g(f, "ret_30s")
    if b >= p["btc_min"] and r < b * p["lag_max"] and _g(f, "imb_l5") >= p["t_imb"]:
        return 1
    if b <= -p["btc_min"] and r > b * p["lag_max"] and _g(f, "imb_l5") <= -p["t_imb"]:
        return -1
    return 0


def sig_range_break(f, p):
    if _g(f, "vol_ratio") < p["vol_ratio_min"] or _g(f, "spread_bps") > p["max_spread"]:
        return 0
    pos = _g(f, "pos_range_60s", 0.5)
    if pos >= p["pos_hi"] and _g(f, "ret_15s") > 0 and _g(f, "imb_l5") > 0:
        return 1
    if pos <= 1 - p["pos_hi"] and _g(f, "ret_15s") < 0 and _g(f, "imb_l5") < 0:
        return -1
    return 0


def sig_revert_z(f, p):
    if _g(f, "spread_bps") > p["max_spread"]:
        return 0
    vol = max(_g(f, "vol_60s"), 0.5)
    z = _g(f, "ret_60s") / (vol * math.sqrt(30.0))
    if z <= -p["z_thr"] and _g(f, "imb_l25") >= p["t_imb"]:
        return 1
    if z >= p["z_thr"] and _g(f, "imb_l25") <= -p["t_imb"]:
        return -1
    return 0


def sig_funding_fade(f, p):
    fb = _g(f, "funding_bps")
    if fb <= -p["fund_thr"] and _g(f, "ret_30s") >= -p["r_min"] and _g(f, "imb_l5") >= p["t_imb"]:
        return 1
    if fb >= p["fund_thr"] and _g(f, "ret_30s") <= p["r_min"] and _g(f, "imb_l5") <= -p["t_imb"]:
        return -1
    return 0


def sig_liq_fade(f, p):
    ll = _g(f, "liq_long_60s")
    ls = _g(f, "liq_short_60s")
    if ll >= p["liq_min"] and _g(f, "ret_60s") <= -p["r_prev"] and _g(f, "imb_l25") >= p["t_imb"]:
        return 1
    if ls >= p["liq_min"] and _g(f, "ret_60s") >= p["r_prev"] and _g(f, "imb_l25") <= -p["t_imb"]:
        return -1
    return 0


def sig_cvd_absorb(f, p):
    br = _g(f, "buy_ratio_60s", 0.5)
    if br >= p["buy_ratio"] and _g(f, "ret_60s") <= p["r_max"] and _g(f, "imb_l5") >= p["t_imb"]:
        return 1
    if (1 - br) >= p["buy_ratio"] and _g(f, "ret_60s") >= -p["r_max"] and _g(f, "imb_l5") <= -p["t_imb"]:
        return -1
    return 0


def sig_squeeze_break(f, p):
    if _g(f, "vol_ratio") > p["vol_ratio_max"] or _g(f, "range_60s_bps") > p["range_max"]:
        return 0
    pos = _g(f, "pos_range_60s", 0.5)
    if pos >= p["pos_hi"] and _g(f, "imb_l5") > 0:
        return 1
    if pos <= 1 - p["pos_hi"] and _g(f, "imb_l5") < 0:
        return -1
    return 0


def sig_momo_1m(f, p):
    if _g(f, "spread_bps") > p["max_spread"] or _g(f, "vol_ratio") < p["vol_ratio_min"]:
        return 0
    if _g(f, "ret_60s") >= p["r60_min"] and _g(f, "delta_60s") > 0 and _g(f, "imb_l5") > 0:
        return 1
    if _g(f, "ret_60s") <= -p["r60_min"] and _g(f, "delta_60s") < 0 and _g(f, "imb_l5") < 0:
        return -1
    return 0


def sig_tight_spread(f, p):
    if _g(f, "spread_bps") > p["max_spread"]:
        return 0
    i = _g(f, "imb_l1")
    if i >= p["t_imb_l1"] and _g(f, "ret_15s") >= p["r_min"]:
        return 1
    if i <= -p["t_imb_l1"] and _g(f, "ret_15s") <= -p["r_min"]:
        return -1
    return 0


# ------------------------------------------------ order-flow families (신규 축 4)

def sig_whale_burst(f, p):
    """A burst of whale prints (single fills >= 50k USD) in one direction.

    ``whale_burst`` is the 60 s count of whale prints divided by the symbol's own
    per-minute baseline over the previous 5 minutes, so a quiet alt and BTC are
    compared against themselves, never against each other.  The direction comes
    from the whale notional imbalance and must be confirmed by the last 30 s of
    price, which keeps a single iceberg print from being traded on its own.
    """
    if _g(f, "spread_bps") > p["max_spread"]:
        return 0
    if _g(f, "whale_burst") < p["burst_min"] or _g(f, "whale_cnt_60s") < 1:
        return 0
    net = _g(f, "whale_net_60s")
    if abs(net) < p["w_net_min"]:
        return 0
    if net > 0 and _g(f, "ret_30s") >= p["r_min"]:
        return 1
    if net < 0 and _g(f, "ret_30s") <= -p["r_min"]:
        return -1
    return 0


def sig_vpin_tox(f, p):
    """VPIN toxicity: follow informed flow, or fade an extreme exhaustion print.

    ``vpin_60s``/``vpin_300s`` are volume-bucket buy-sell imbalances (0 = balanced,
    1 = one-sided).  Entry needs both an absolute floor and the short window to sit
    at ``vpin_ratio`` times its own 5-minute level, i.e. toxicity *rising* now.
    """
    if _g(f, "spread_bps") > p["max_spread"]:
        return 0
    v = _g(f, "vpin_60s")
    base = _g(f, "vpin_300s")
    if v < p["vpin_min"]:
        return 0
    if base > 0 and v < base * p["vpin_ratio"]:
        return 0
    d = _g(f, "delta_60s")
    if abs(d) < p["delta_min"]:
        return 0
    side = 1 if d > 0 else -1
    if p.get("fade", 0):
        # exhaustion: toxic one-sided flow into a stretched move reverses
        if side > 0 and _g(f, "ret_60s") >= p["r_min"]:
            return -1
        if side < 0 and _g(f, "ret_60s") <= -p["r_min"]:
            return 1
        return 0
    if side > 0 and _g(f, "ret_30s") >= p["r_min"]:
        return 1
    if side < 0 and _g(f, "ret_30s") <= -p["r_min"]:
        return -1
    return 0


def sig_wall_pressure(f, p):
    """Large 25-level book wall: absorption at the wall, or a wall pulled away.

    ``wall_imb`` > 0 means the biggest bid level is larger than the biggest ask
    level (support).  ``depth_surge`` is total 25-level depth vs its own 5-minute
    mean.  ``mode`` selects absorption (trade into the wall side), pull (follow the
    move when a wall of ``wall_flip`` size vanished in the last minute) or both.
    """
    if _g(f, "spread_bps") > p["max_spread"]:
        return 0
    mode = str(p.get("mode") or "both")
    wall = _g(f, "wall_imb")
    surge = _g(f, "depth_surge", 1.0)
    if mode in ("absorb", "both"):
        if abs(wall) >= p["wall_thr"] and surge >= p["surge_min"]:
            r30 = _g(f, "ret_30s")
            if wall > 0 and r30 >= -p["r_abs_max"]:
                return 1
            if wall < 0 and r30 <= p["r_abs_max"]:
                return -1
    if mode in ("pull", "both"):
        d60 = _g(f, "wall_imb_d60")
        if abs(d60) >= p["wall_flip"]:
            r30 = _g(f, "ret_30s")
            if d60 < 0 and r30 >= p["r_min"]:
                return 1          # bid wall pulled -> follow the break up
            if d60 > 0 and r30 <= -p["r_min"]:
                return -1
    return 0


def sig_funding_settle(f, p):
    """Funding-settlement window: fade extreme funding before 00/08/16 UTC.

    Bybit perps settle funding every 8 h at 00/08/16 UTC.  In the ``pre_min``
    minutes before a settlement, a crowded side (|funding| >= ``fund_thr`` bps)
    pays to hold, so the position is taken against that crowd.  In the ``post_min``
    minutes after the settlement the snap-back of the crowd is faded.
    """
    ts = _g(f, "ts") / 1000.0
    if ts <= 0:
        return 0
    fb = _g(f, "funding_bps")
    if abs(fb) < p["fund_thr"]:
        return 0
    if _g(f, "spread_bps") > p["max_spread"]:
        return 0
    to_settle = 28800.0 - (ts % 28800.0)          # seconds until the next 00/08/16 UTC
    pre = float(p.get("pre_min", 30)) * 60.0
    post = float(p.get("post_min", 10)) * 60.0
    crowd = -1 if fb > 0 else 1                   # positive funding = longs pay = fade longs
    if to_settle <= pre:
        side = crowd
    elif to_settle >= 28800.0 - post:
        side = -crowd                             # post-settlement unwind bounce
    else:
        return 0
    r30 = _g(f, "ret_30s")
    if side > 0 and r30 < -p["r_min"]:
        return 0
    if side < 0 and r30 > p["r_min"]:
        return 0
    return side


def sig_swing_atr(f, p):
    """Row-only mid-term swing: 1 h 추세 정렬 + 5 m 되돌림, ATR 비례 손익절.

    2026-11-15 수정.  기존 구현은 5 분 수익률이 +r_min(최대 150 bps) 만큼 이미
    달린 뒤에 같은 방향으로 들어갔다 - 2~4 시간을 보유하면서 5 분 모멘텀을
    쫓는 구조라 고점 매수·저점 매도가 되었고, ATR 손절이 목표보다 넓은 게놈이
    많아 swing_atr 는 -57 bps 를 냈다.  이제 1 시간 추세(ATR 배수)가 같은
    방향일 때만, 그리고 5 분이 되돌림/횡보일 때 진입한다.  손익절 폭은
    ``exit_levels`` 가 sl <= 0.75*tp 로 조인다.
    """
    if _g(f, "spread_bps") > p["max_spread"]:
        return 0
    atr = _g(f, p.get("atr_src") or "atr_300s")
    amin = _g(p, "atr_min", 0.0)
    if atr <= 0 or (amin > 0 and atr < amin):
        return 0
    vmax = _g(p, "vol_max", 3.0)
    if _g(f, "vol_ratio", 1.0) > vmax:
        return 0
    if _g(f, "oi_d300") < _g(p, "oi_min", -9.9):
        return 0
    a1h = _g(f, atr_1h_key(p))
    if _ver(p, "atr_ver") >= 2:
        if a1h <= 0:
            return 0              # hourly ATR missing: no signal, no 5 m fallback
    elif not a1h:
        a1h = atr                 # old genomes: the old `or atr` fallback
    trend = (_g(f, "ret_3600s") / a1h) if a1h > 0 else 0.0
    tmin = _g(p, "trend_min", 0.25)
    dip = max(0.0, _g(p, "dip_min", 0.0))
    r300 = _g(f, "ret_300s")
    delta = _g(f, "delta_60s")
    if trend >= tmin and r300 <= dip and delta > -0.35:
        return 1
    if trend <= -tmin and r300 >= -dip and delta < 0.35:
        return -1
    return 0


# ------------------------------------------- 스윙·중기 보유 축 (2026-11-15)
# 세 패밀리는 같은 재료를 다르게 쓴다.  모두 1 분봉 완성 바에서 만든
# 15 분/1 시간/4 시간 문맥(mtf.py)을 읽고, 손익절은 ``exit_levels`` 의 ATR
# 비례 동적 레벨을 쓴다 (30 분~12 시간 보유, 수수료 11 bps 를 넘기는 목표).

def atr_1h_key(p):
    """Feature that plays "the 1 h ATR" for this genome (C6, 2026-11-21).

    ``atr_3600s`` is the mean true range of the last 60 *one-minute* bars, i.e. a
    1-minute ATR measured over an hour, about sqrt(60) ~ 8x smaller than an
    hourly ATR.  Genomes evolved on it keep it (their ``trend_min`` / ``atr_min``
    thresholds were selected on that scale).  A genome with ``atr_ver >= 2`` reads
    ``atr_1h_bps`` (mtf.py), the true range of 60-minute blocks.
    """
    return "atr_1h_bps" if _ver(p, "atr_ver") >= 2 else "atr_3600s"


def _swing_gates(f, p):
    """(atr_1h, n1, n4) or None when the symbol is not tradable right now."""
    if _g(f, "spread_bps") > _g(p, "max_spread", 25.0):
        return None
    atr = _g(f, atr_1h_key(p))
    amin = _g(p, "atr_min", 3.0)
    if atr <= 0 or atr < amin:
        return None
    vmax = _g(p, "vol_max", 3.0)
    if _g(f, "vol_ratio", 1.0) > vmax:
        return None
    return atr, _g(f, "ret_3600s") / atr, _g(f, "ret_14400s") / atr


def sig_swing_mtf(f, p):
    """15 m/1 h/4 h 추세 정렬 + 5 m 되돌림 진입 (1~12 h 보유).

    long: 1 h 이동이 ATR 의 trend_min 배 이상이고 4 h 추세가 강하게 반대가 아니며,
    5 m 가 pb_bps 이상 눌렸는데 15 m 는 아직 추세를 유지하고, 15 m 테이커 흐름이
    흐 무너지지 않았을 때.  추세를 쫓지 않고 추세 안에서 산다.
    """
    ctx = _swing_gates(f, p)
    if ctx is None:
        return 0
    atr, n1, n4 = ctx
    tmin = _g(p, "trend_min", 0.5)
    tol = _g(p, "n4_tol", 0.5) * atr
    pb = _g(p, "pb_bps", 8.0)
    fl = _g(f, "flow_900s")
    fmin = _g(p, "flow_min", -0.25)
    r300 = _g(f, "ret_300s")
    r900 = _g(f, "ret_900s")
    if n1 >= tmin and _g(f, "ret_14400s") >= -tol:
        if r300 <= -pb and r900 >= -0.5 * atr and fl >= fmin:
            return 1
    if n1 <= -tmin and _g(f, "ret_14400s") <= tol:
        if r300 >= pb and r900 <= 0.5 * atr and fl <= -fmin:
            return -1
    return 0


def sig_swing_flow(f, p):
    """1 h 추세 + 테이커 흐름·고래·호가벽이 같은 방향일 때 보유 (1~12 h).

    추세를 꺾는 흐름(15 m 불균형이 반대), 반대편 호가벽, 반대 방향 고래 체결이
    있으면 들어가지 않는다.  청산 폭주는 선택적 확인 사항(liq_min, 0 = 끔).
    """
    ctx = _swing_gates(f, p)
    if ctx is None:
        return 0
    atr, n1, n4 = ctx
    tmin = _g(p, "trend_min", 0.4)
    fl = _g(f, "flow_900s")
    fl60 = _g(f, "flow_3600s")
    fmin = _g(p, "flow_min", 0.05)
    whale = _g(f, "whale_net_60s")
    wmin = _g(p, "whale_min", 0.0)
    wall = _g(p, "wall_gate", 0.0)
    lmin = _g(p, "liq_min", 0.0)
    if n1 >= tmin and fl >= fmin and fl60 >= -0.15 and whale >= wmin:
        if wall <= 0 or _g(f, "wall_imb") > -wall:
            if lmin <= 0 or _g(f, "liq_short_60s") >= lmin * 0.5:
                return 1
    if n1 <= -tmin and fl <= -fmin and fl60 <= 0.15 and whale <= -wmin:
        if wall <= 0 or _g(f, "wall_imb") < wall:
            if lmin <= 0 or _g(f, "liq_long_60s") >= lmin * 0.5:
                return -1
    return 0


def sig_swing_break(f, p):
    """1 h/4 h 레인지 밖으로 나가는 돌파를 흐름·거래량 확인 후 보유 (2~12 h).

    직전 1 h 레인지의 상·하단(pos_range_3600s)과 4 h 레인지 위치를 모두 넘어서고,
    15 m 테이커 흐름이 같은 방향이며, 1 h 이동이 너무 과열(max_ext ATR 초과)되지
    않았을 때 진입한다.
    """
    ctx = _swing_gates(f, p)
    if ctx is None:
        return 0
    atr, n1, n4 = ctx
    pos1 = _g(f, "pos_range_3600s", 0.5)
    pos4 = _g(f, "pos_14400s", 0.5)
    phi = _g(p, "pos_hi", 0.90)
    p4 = _g(p, "pos4_min", 0.5)
    fl = _g(f, "flow_900s")
    fmin = _g(p, "flow_min", 0.05)
    mext = _g(p, "max_ext", 2.5)
    vr = _g(f, "vol_ratio", 1.0)
    vmin = _g(p, "vol_min", 1.0)
    if vr < vmin:
        return 0
    if pos1 >= phi and pos4 >= p4 and fl >= fmin and n1 <= mext:
        return 1
    if pos1 <= 1.0 - phi and pos4 <= 1.0 - p4 and fl <= -fmin and n1 >= -mext:
        return -1
    return 0


SIGNALS = {
    "imb_momo": sig_imb_momo, "imb_fade": sig_imb_fade, "oi_thrust": sig_oi_thrust,
    "btc_lead": sig_btc_lead, "range_break": sig_range_break, "revert_z": sig_revert_z,
    "funding_fade": sig_funding_fade, "liq_fade": sig_liq_fade,
    "cvd_absorb": sig_cvd_absorb, "squeeze_break": sig_squeeze_break,
    "momo_1m": sig_momo_1m, "tight_spread": sig_tight_spread,
    "whale_burst": sig_whale_burst, "vpin_tox": sig_vpin_tox,
    "wall_pressure": sig_wall_pressure, "funding_settle": sig_funding_settle,
    "swing_atr": sig_swing_atr,
    "swing_mtf": sig_swing_mtf, "swing_flow": sig_swing_flow, "swing_break": sig_swing_break,
}


# ------------------------------------------- corrected book columns (wave 3, 2026-11-21)
# features._sums sorted the ask side descending, so imb_l1/l5/l25, ask_depth_usd_25,
# depth_usd_25 and depth_surge were always built from the FARTHEST ask levels.
# The old columns keep that definition (stored history and evolved genomes use
# it); features.py writes corrected columns beside them (``BOOK_V2_COLUMNS``,
# rows stamped fv 3).  A genome with ``book_ver >= 2`` reads the corrected column
# wherever its signal reads one of the six, and on a row without it (history
# before fv 3) it produces no signal - never a silent fallback to the old value.
_BOOK_V2_FALLBACK = {
    "imb_l1": "imb_l1_v2", "imb_l5": "imb_l5_v2", "imb_l25": "imb_l25_v2",
    "ask_depth_usd_25": "ask_depth_usd_25_v2", "depth_usd_25": "depth_usd_25_v2",
    "depth_surge": "depth_surge_v2",
}
_BOOK_MAP = []


def book_v2_map():
    """old column -> corrected column (features.BOOK_V2_COLUMNS, literal fallback)."""
    if not _BOOK_MAP:
        m = dict(_BOOK_V2_FALLBACK)
        try:
            import features
            m = dict(getattr(features, "BOOK_V2_COLUMNS", None) or m)
        except Exception:                               # noqa: BLE001
            pass
        _BOOK_MAP.append(m)
    return _BOOK_MAP[0]


# the book columns each row family reads (scalar and vector path alike)
FAMILY_BOOK_COLS = {
    "imb_momo": ("depth_usd_25", "imb_l5"), "imb_fade": ("depth_usd_25", "imb_l25"),
    "oi_thrust": ("imb_l5",), "btc_lead": ("imb_l5",), "range_break": ("imb_l5",),
    "revert_z": ("imb_l25",), "funding_fade": ("imb_l5",), "liq_fade": ("imb_l25",),
    "cvd_absorb": ("imb_l5",), "squeeze_break": ("imb_l5",), "momo_1m": ("imb_l5",),
    "tight_spread": ("imb_l1",), "wall_pressure": ("depth_surge",),
}


def book_v2(params):
    return _ver(params, "book_ver") >= 2


def book_cols_of(family, params):
    """Old-name book columns a genome's signal reads (a hybrid: its entry family's)."""
    if family == "v133_hybrid":
        return FAMILY_BOOK_COLS.get(str((params or {}).get("entry") or ""), ())
    return FAMILY_BOOK_COLS.get(family, ())


def _present(v):
    if v is None:
        return False
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return f == f and f not in (float("inf"), float("-inf"))


class _BookRow:
    """Read-through view of a row that serves the corrected book columns."""

    __slots__ = ("r", "m")

    def __init__(self, r, m):
        self.r = r
        self.m = m

    def get(self, k, d=None):
        return self.r.get(self.m.get(k, k), d)

    def __getitem__(self, k):
        return self.r[self.m.get(k, k)]

    def __contains__(self, k):
        return self.m.get(k, k) in self.r


def book_row_ok(row, cols):
    """Every corrected column in ``cols`` (old names) present and finite on ``row``."""
    m = book_v2_map()
    return all(_present(row.get(m.get(c, c))) for c in cols)


def _book_wrap(fn, family):
    cols = FAMILY_BOOK_COLS[family]

    def signal_fn(f, p):
        if p and p.get("book_ver") is not None and book_v2(p):
            if not book_row_ok(f, cols):
                return 0
            return fn(_BookRow(f, book_v2_map()), p)
        return fn(f, p)

    signal_fn.__name__ = getattr(fn, "__name__", family)
    signal_fn.__wrapped__ = fn
    return signal_fn


for _fam in list(FAMILY_BOOK_COLS):
    if _fam in SIGNALS:
        SIGNALS[_fam] = _book_wrap(SIGNALS[_fam], _fam)
del _fam


def register_signal(family, fn, grid=None):
    """Make an extra strategy family available to the arena and the replay.

    Plugins (e.g. ``v133_bridge``) call this at import time so V133 or any other
    external engine can contribute signals without editing the arena.
    """
    if not family or not callable(fn):
        raise ValueError("register_signal needs a family name and a callable")
    SIGNALS[family] = fn
    if grid:
        PARAM_GRID[family] = dict(grid)
    return family


def load_plugins(modules=None):
    """Import configured plugin modules (idempotent; missing ones are skipped)."""
    loaded = []
    for name in (modules if modules is not None else getattr(config, "PLUGIN_MODULES", ())):
        try:
            importlib.import_module(name)
            loaded.append(name)
        except ModuleNotFoundError:
            continue
        except Exception as exc:                     # a broken plugin must not kill the arena
            log.warning("plugin %s failed to load: %r", name, exc)
    return loaded


def scope_ok(scope, symbol):
    if scope == "all":
        return True
    if scope == "majors":
        return symbol in MAJORS
    if scope == "alts":
        return symbol not in MAJORS
    return True


# Families whose signal comes from a live external feed file rather than from the
# feature row alone.  Their live paper trades are real; a historical replay uses
# the feed's own history file (``state/v133_signal_history.jsonl``) when evolve.py
# supplies one through ``set_feed_history``.  Without it the replay returns no
# trades instead of inventing a score.
FEED_FAMILIES = {"v133_ext", "v133_ext_src"}
# Families whose signal reads the V133 feed as *context* and the feature row for
# the trigger (hybrid / mid-term swing).  v133_bridge registers them and provides
# the replay entry pusher, so live and replay see the same published votes.
CONTEXT_FAMILIES = set()
CONTEXT_PUSH = None      # fn(entry or None) -> None, set by v133_bridge.set_context_hooks
PAIR_FAMILIES = {"pair_arb"}
DYNAMIC_EXIT_FAMILIES = {"v133_swing", "v133_swing_mtf", "swing_atr",
                        "swing_mtf", "swing_flow", "swing_break"}
FEED_AWARE_FAMILIES = FEED_FAMILIES | PAIR_FAMILIES


def feed_aware(family):
    return family in FEED_AWARE_FAMILIES or family in CONTEXT_FAMILIES


def set_context_hooks(push=None, families=None, vote_time=None):
    """Register the replay hook + context families (called by v133_bridge)."""
    global CONTEXT_PUSH, CONTEXT_FAMILIES, FEED_AWARE_FAMILIES, FEED_VOTE_TIME
    if push is not None:
        CONTEXT_PUSH = push
    if vote_time is not None:
        FEED_VOTE_TIME = vote_time
    if families:
        CONTEXT_FAMILIES = set(families)
    FEED_AWARE_FAMILIES = FEED_FAMILIES | PAIR_FAMILIES | set(CONTEXT_FAMILIES)
    return len(CONTEXT_FAMILIES)


FEED_INDEX = {}          # symbol -> [(ts_ms, ttl_ms, feed entry), ...] by ts
FEED_RESOLVER = None     # fn(entry, params[, now_ms]) -> (side, conf), set by v133_bridge
_RESOLVER_TIMED = False  # the resolver accepts now_ms (sequence mode ages to the row)
FEED_VOTE_TIME = None    # fn(entry, params) -> ms the deciding votes fired, set by v133_bridge
# Families whose *side* comes from the feed votes: after an exit they must not
# re-enter on the same (stale) vote (C9).  The hybrid's side is a row trigger.
STALE_GUARD_FAMILIES = {"v133_ext", "v133_ext_src", "v133_swing", "v133_swing_mtf"}


def _resolver_takes_now(fn):
    try:
        import inspect
        return "now_ms" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def set_feed_history(index=None, resolver=None):
    """Give the replay backtester the V133 feed history (evolve.py calls this).

    ``index`` maps symbol -> list of (ts_ms, ttl_ms, entry) sorted ascending;
    ``resolver`` is the feed family's vote combiner (``v133_bridge.resolve``).
    Multprocessing workers inherit this through fork/COW, so it is set once in
    the parent before the pool starts.
    """
    global FEED_INDEX, FEED_RESOLVER, _RESOLVER_TIMED
    FEED_INDEX = index or {}
    if resolver is not None:
        FEED_RESOLVER = resolver
        _RESOLVER_TIMED = _resolver_takes_now(resolver)
    return len(FEED_INDEX)


def _is_sequence(params):
    return str((params or {}).get("mode") or "").lower() == "sequence"


def _feed_spread_ok(row, params):
    """``max_spread`` of a feed genome: dead before feed_ver 2, a live gate after."""
    if _ver(params, "feed_ver") < 2:
        return True
    ms = _cross_float(params.get("max_spread"))
    return ms is None or _g(row, "spread_bps") <= ms


def _feed_side_fn(entries, params):
    """Replay one symbol's feed entries as a per-row side function.

    Mirrors the live path: the entry published last at or before the row and
    still inside its TTL is the one the arena would have read.  The replay is
    strict about "at or before" (no future entry), so it never looks ahead.
    Resolutions are cached per entry index, so the cost is one resolve per feed
    cycle rather than one per 2 s row - except ``mode="sequence"``, whose
    trigger window is aged to the row time (C8) and is resolved per row.
    ``side_at.entry`` is the entry the last call read (stale re-entry guard).
    """
    resolver = FEED_RESOLVER
    timed = _RESOLVER_TIMED and _is_sequence(params)
    pos = [-1]
    cache = {}
    n = len(entries)
    min_conf = _g(params, "min_conf", 0.0)

    def side_at(row):
        ts = row["ts"]
        i = pos[0]
        limit = ts                      # no future entry: replay must not look ahead
        while i + 1 < n and entries[i + 1][0] <= limit:
            i += 1
        pos[0] = i
        side_at.entry = None
        if i < 0:
            return 0
        ets, ttl_ms, entry = entries[i]
        age = ts - ets
        if age < 0.0 or age > ttl_ms:
            return 0
        side_at.entry = entry
        if not _feed_spread_ok(row, params):
            return 0
        if timed:
            side, conf = resolver(entry, params, now_ms=ts)
            return side if (side in (1, -1) and conf >= min_conf) else 0
        s = cache.get(i)
        if s is None:
            side, conf = resolver(entry, params)
            s = side if (side in (1, -1) and conf >= min_conf) else 0
            cache[i] = s
        return s

    side_at.entry = None
    return side_at


# Parameters the scalar signal function reads with ``p[key]`` (a missing or
# non-numeric one raises there, i.e. the genome never trades).  The vector path
# masks such genomes with ``params_ok`` so both paths agree (C7).
REQUIRED_KEYS = {
    "imb_momo": ("max_spread", "t_imb", "r_min"),
    "imb_fade": ("max_spread", "t_imb", "r_prev"),
    "oi_thrust": ("oi_min", "r_min", "t_imb"),
    "btc_lead": ("btc_min", "lag_max", "t_imb"),
    "range_break": ("vol_ratio_min", "max_spread", "pos_hi"),
    "revert_z": ("max_spread", "z_thr", "t_imb"),
    "funding_fade": ("fund_thr", "r_min", "t_imb"),
    "liq_fade": ("liq_min", "r_prev", "t_imb"),
    "cvd_absorb": ("buy_ratio", "r_max", "t_imb"),
    "squeeze_break": ("vol_ratio_max", "range_max", "pos_hi"),
    "momo_1m": ("max_spread", "vol_ratio_min", "r60_min"),
    "tight_spread": ("max_spread", "t_imb_l1", "r_min"),
    "whale_burst": ("max_spread", "burst_min", "w_net_min", "r_min"),
    "vpin_tox": ("max_spread", "vpin_min", "vpin_ratio", "delta_min", "r_min"),
    "funding_settle": ("fund_thr", "max_spread", "r_min"),
    "swing_atr": ("max_spread",),
}
_WALL_KEYS = {"absorb": ("max_spread", "wall_thr", "surge_min", "r_abs_max"),
              "pull": ("max_spread", "wall_flip", "r_min")}


def _real(v):
    return type(v) in (int, float, bool) and v == v and v not in (float("inf"), float("-inf"))


def required_keys(family, params):
    if family == "wall_pressure":
        mode = str((params or {}).get("mode") or "both")
        if mode in _WALL_KEYS:
            return _WALL_KEYS[mode]
        if mode == "both":
            return tuple(dict.fromkeys(_WALL_KEYS["absorb"] + _WALL_KEYS["pull"]))
        return ("max_spread",)
    return REQUIRED_KEYS.get(family, ())


def params_ok(family, params):
    """False when a genome lacks a numeric parameter its signal reads with p[...]."""
    p = params or {}
    for k in required_keys(family, p):
        if not _real(p.get(k)):
            return False
    return True


def hybrid_entry_ok(entry):
    """A hybrid trigger must be a plain row family (no feed / context / pair)."""
    e = str(entry or "")
    return (e in SIGNALS and e not in FEED_FAMILIES and e not in CONTEXT_FAMILIES
            and e not in PAIR_FAMILIES)


def signal(family, params, row):
    fn = SIGNALS.get(family)
    if fn is None or not params_ok(family, params):
        return 0
    return fn(row, params)


# ------------------------------------------------------- dynamic exit levels
def exit_levels(family, params, row):
    """-> (tp_bps, sl_bps) fixed at entry for ATR-scaled families, else None.

    The arena and the replay both call this on the entry row, so a 12 h swing
    keeps the target that its own volatility implied when it was opened (a later
    volatility spike must not move a live stop).
    """
    if family not in DYNAMIC_EXIT_FAMILIES:
        return None
    atr = _g(row, params.get("atr_src") or "atr_300s")
    if atr <= 0:
        atr = max(1.0, _g(row, "vol_300s") * math.sqrt(30.0))
    hold = float(params.get("hold", 3600) or 3600)
    scale = max(0.5, min(6.0, math.sqrt(max(hold, 300.0) / 300.0)))
    base = atr * scale
    tp_atr = float(params.get("tp_atr", 2.0) or 2.0)
    sl_atr = float(params.get("sl_atr", 1.2) or 1.2)
    # 2026-11-15: swing_atr 가 -57 bps 를 낸 구조적 원인 중 하나가 손절이 목표보다
    # 넓은 게놈이었다 (sl_atr 최대 3.0 vs tp_atr 최소 0.6).  랜덤워크에서 목표보다
    # 넓은 손절은 기대값을 음수로 만든다.  sl 은 tp 의 75 % 이내로 묶고, 절대값도
    # 제한한다 (250 bps 상한, 15 bps 하한).  tp 는 수수료 11 bps 의 3 배 미만을
    # 목표로 삼지 않는다.
    sl_atr = min(sl_atr, max(0.6, tp_atr * 0.75))
    tp = tp_atr * base
    sl = sl_atr * base
    tp = min(3000.0, max(30.0, tp))
    sl = min(250.0, max(15.0, sl))
    sl = min(sl, 0.75 * tp)          # 바닥값을 적용한 뒤에도 sl 은 tp 의 75 % 이내
    return round(tp, 2), math.floor(sl * 100.0) / 100.0


# ---------------------------------------------------- pair arbitrage engine
PAIR_MIN_SAMPLES = 30
PAIR_MIN_RETS = 10           # return samples a pair_ver 2 correlation needs


def _pair_key(a, b):
    return (a, b) if a <= b else (b, a)


def resolve_pairs(params, universe=None):
    """-> [(a, b), ...] for a pair strategy, filtered to the live universe.

    A-B and B-A are the same spread with the opposite sign, so only the first
    orientation listed is kept (C13): two runners on one spread would double
    the position and count every convergence twice.
    """
    raw = params.get("pairs")
    items = list(raw) if isinstance(raw, (list, tuple, set)) else str(raw or "").split(",")
    out = []
    seen = set()
    for item in items:
        s = str(item).strip()
        if not s:
            continue
        parts = [x.strip().upper() for x in s.replace("/", "|").replace(":", "|")
                 .replace("-", "|").split("|") if x.strip()]
        if len(parts) != 2 or parts[0] == parts[1]:
            continue
        a, b = parts
        if universe is not None and (a not in universe or b not in universe):
            continue
        key = _pair_key(a, b)
        if key in seen:
            continue
        seen.add(key)
        out.append((a, b))
    return out


class PairWindow:
    """Rolling log-price window for one pair -> beta, spread z-score, correlation."""

    __slots__ = ("window_sec", "rows")

    def __init__(self, window_sec):
        self.window_sec = float(window_sec)
        self.rows = []          # [(ts, log a, log b)] chronological

    def push(self, ts, pa, pb):
        if pa <= 0 or pb <= 0:
            return
        self.rows.append((ts, math.log(pa), math.log(pb)))
        cutoff = ts - self.window_sec * 1000.0
        drop = 0
        while len(self.rows) - drop > PAIR_MIN_SAMPLES and self.rows[drop][0] < cutoff:
            drop += 1
        if drop:
            del self.rows[:drop]

    def stats(self):
        """pair_ver 1 (the definition the existing pair genomes were evolved on).

        z is the residual of ``a - beta * b`` with ``beta = cov / var(a)`` and the
        correlation is that of the log-price *levels*.  Kept bit-for-bit for
        genomes without ``pair_ver``; see ``stats_v2`` for the corrected one.
        """
        n = len(self.rows)
        if n < PAIR_MIN_SAMPLES:
            return None
        sa = sb = 0.0
        for _t, a, b in self.rows:
            sa += a
            sb += b
        ma = sa / n
        mb = sb / n
        va = vb = cov = 0.0
        for _t, a, b in self.rows:
            da = a - ma
            db = b - mb
            va += da * da
            vb += db * db
            cov += da * db
        if va <= 0 or vb <= 0:
            return None
        beta = cov / va
        beta = min(2.5, max(0.4, beta))
        resid = [(a - ma) - beta * (b - mb) for _t, a, b in self.rows]
        mu = sum(resid) / n
        var = sum((x - mu) ** 2 for x in resid) / (n - 1) if n > 1 else 0.0
        if var <= 0:
            return None
        z = (resid[-1] - mu) / math.sqrt(var)
        corr = cov / math.sqrt(va * vb)
        return beta, z, corr

    def stats_v2(self, step_ms=None):
        """pair_ver 2 (C2): the signal measures what the position trades.

        The position is equal notional in both legs, so its P&L is the move of
        the 1:1 log spread ``log a - log b``; z is that spread's z-score.  The
        correlation is the correlation of *returns* sampled every ``step_ms``
        (2 s mid returns are mostly bid/ask bounce), and beta is the return
        hedge ratio of a on b (reported, not traded).
        """
        n = len(self.rows)
        if n < PAIR_MIN_SAMPLES:
            return None
        st = self.spread_bps()
        if st is None or st[0] <= 0:
            return None
        z = st[1] / st[0]
        if step_ms is None:
            step_ms = float(getattr(config, "PAIR_CORR_RET_SEC", 30.0)) * 1000.0
        kept = [self.rows[0]]
        for r in self.rows[1:]:
            if r[0] - kept[-1][0] >= step_ms:
                kept.append(r)
        if len(kept) - 1 < PAIR_MIN_RETS:
            return None
        ra = [kept[i][1] - kept[i - 1][1] for i in range(1, len(kept))]
        rb = [kept[i][2] - kept[i - 1][2] for i in range(1, len(kept))]
        m = len(ra)
        ma = sum(ra) / m
        mb = sum(rb) / m
        va = vb = cov = 0.0
        for x, y in zip(ra, rb):
            va += (x - ma) ** 2
            vb += (y - mb) ** 2
            cov += (x - ma) * (y - mb)
        if va <= 0 or vb <= 0:
            return None
        return cov / vb, z, cov / math.sqrt(va * vb)

    def spread_bps(self):
        """1:1 log-spread -> ``(std_bps, dev_bps)``, or None on a short window.

        The pair P&L is realised on equal notional in both legs
        (``(ret_a - ret_b) * side``), so the spread whose convergence the
        position can actually capture is ``log(pa) - log(pb)`` - not the
        beta-weighted residual that drives the pair_ver 1 z-score.  The entry
        filter multiplies the z distance still to travel by this std to get the
        expected convergence in the same bps the cost model charges.
        """
        n = len(self.rows)
        if n < PAIR_MIN_SAMPLES:
            return None
        s = 0.0
        for _t, a, b in self.rows:
            s += a - b
        m = s / n
        var = 0.0
        for _t, a, b in self.rows:
            d = (a - b) - m
            var += d * d
        if var <= 0:
            return None
        std = math.sqrt(var / (n - 1)) if n > 1 else 0.0
        cur = (self.rows[-1][1] - self.rows[-1][2]) - m
        return std * 1e4, cur * 1e4


def _quote(quotes, sym):
    """(bid, ask) of a symbol when a usable book top is given, else None."""
    if not quotes:
        return None
    q = quotes.get(sym)
    if not q:
        return None
    try:
        bid, ask = float(q[0]), float(q[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not (bid > 0 and ask > 0) or bid > ask:
        return None
    return bid, ask


def pair_is_auto(params):
    """D7: a ``pair_ver`` >= 2 genome with ``pairs="auto"`` (or scope "auto") picks
    its own pairs point-in-time; every other genome keeps its explicit list."""
    p = params or {}
    if _ver(p, "pair_ver") < 2:
        return False
    return str(p.get("pairs") or "").strip().lower() == "auto" or \
        str(p.get("scope") or "").strip().lower() == "auto"


class AutoPairHub:
    """One trailing-return sample store + selection cache per tick stream (review fix 2).

    Every ``pairs="auto"`` runner of a process reads the same market, so they
    share one series of 30 s log-mid buckets and one cached selection per
    (key, epoch) - key = (scope, min_corr, cap, lookback, min window).  The
    arena's runners use the module hub ``LIVE_AUTO_HUB``; every replay builds
    its own hub (a replay must never see another stream's data).

    No look-ahead: a selection for the tick at ``ts`` reads only buckets strictly
    before ``floor(ts / step)``, so it does not matter whether this tick was
    already ingested by another runner.  A stream that jumps back in time (a new
    replay / test on the live hub) resets the hub.
    """

    def __init__(self):
        self.step_ms = float(getattr(config, "PAIR_CORR_RET_SEC", 30.0)) * 1000.0
        self.series = {}           # symbol -> {bucket: log mid}
        self.last_ts = None
        self.max_look_b = 0
        self.cache = {}            # (key, epoch) -> [(a, b), ...]
        self.selections = 0        # selections actually computed
        self.select_sec = 0.0      # time spent computing them

    def reset(self):
        self.series = {}
        self.last_ts = None
        self.cache = {}

    def ingest(self, ts, prices):
        if self.last_ts is not None and ts < self.last_ts:
            self.reset()
        if ts == self.last_ts:
            return                 # several runners on one tick: record it once
        self.last_ts = ts
        b = int(ts // self.step_ms)
        for sym, px in prices.items():
            if px and px > 0:
                s = self.series.get(sym)
                if s is None:
                    s = self.series[sym] = {}
                s[b] = math.log(px)

    def prune(self, b_now):
        lo = b_now - self.max_look_b - 2
        for sym in list(self.series):
            s = self.series[sym]
            for k in [k for k in s if k < lo]:
                del s[k]
            if not s:
                del self.series[sym]

    def selection(self, key, epoch, b_now, look_b, min_b, cap, min_corr, scope):
        hit = self.cache.get((key, epoch))
        if hit is not None:
            return hit
        import time as _t
        t0 = _t.perf_counter()
        self.max_look_b = max(self.max_look_b, look_b)
        self.prune(b_now)
        sel = _select_pairs(self.series, b_now, look_b, min_b, cap, min_corr, scope)
        self.select_sec += _t.perf_counter() - t0
        self.selections += 1
        for k in [k for k in self.cache if k[1] < epoch - 1]:
            del self.cache[k]
        self.cache[(key, epoch)] = sel
        return sel


def _select_pairs(series, b_now, look_b, min_b, cap, min_corr, scope):
    """Vectorised pair selection (same result as the per-genome loop it replaced).

    Window [b_now - look_b, b_now).  A symbol needs >= ``min_b`` buckets there and
    >= ``min_b - 1`` one-bucket returns (both buckets inside the window); a pair
    needs >= max(PAIR_MIN_RETS, min_b - 1) common returns and a return
    correlation >= ``min_corr``.  Top ``cap`` by correlation (rounded to 12
    decimals), ties by symbol names.
    """
    import numpy as np
    lo = b_now - look_b
    syms = []
    cols = []
    L = look_b
    for sym in sorted(series):
        if not scope_ok(scope, sym):
            continue
        s = series[sym]
        v = np.full(L, np.nan)
        n_in = 0
        for k, x in s.items():
            if lo <= k < b_now:
                v[k - lo] = x
                n_in += 1
        if n_in < min_b:
            continue
        r = v[1:] - v[:-1]                         # return of bucket k uses k-1 >= lo
        if np.count_nonzero(~np.isnan(r)) < min_b - 1:
            continue
        syms.append(sym)
        cols.append(r)
    if len(syms) < 2:
        return []
    R = np.vstack(cols)                            # (n, L-1)
    M = (~np.isnan(R)).astype(np.float64)
    Rz = np.where(M > 0, R, 0.0)
    cnt = M @ M.T
    sa = Rz @ M.T                                  # sum of a's returns on the common support
    sb = sa.T
    saa = (Rz * Rz) @ M.T
    sbb = saa.T
    sab = Rz @ Rz.T
    need = max(PAIR_MIN_RETS, min_b - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(cnt > 0, cnt, 1.0)
        cov = sab - sa * sb / m
        va = saa - sa * sa / m
        vb = sbb - sb * sb / m
        corr = cov / np.sqrt(va * vb)
    iu, ju = np.triu_indices(len(syms), k=1)
    out = []
    for i, j in zip(iu, ju):
        if cnt[i, j] < need or not (va[i, j] > 0 and vb[i, j] > 0):
            continue
        c = float(corr[i, j])
        if c == c and c >= min_corr:
            out.append((-round(c, 12), syms[i], syms[j]))
    out.sort()
    return [(a, b) for _c, a, b in out[:cap]]


LIVE_AUTO_HUB = AutoPairHub()


class AutoPairs:
    """Point-in-time pair universe from trailing return correlation (D7, 2026-11-21).

    Shared by the arena and ``simulate_pairs`` - both feed it the same
    (ts, {symbol: mid}) ticks, so both pick the same pairs:

      * every tick's mids are sampled onto a fixed clock grid of
        ``PAIR_CORR_RET_SEC`` buckets (last mid seen in a bucket);
      * at each ``PAIR_AUTO_RESELECT_SEC`` boundary (epoch = floor(ts / cadence))
        the selection is recomputed from the *completed* buckets of the last
        ``PAIR_AUTO_LOOKBACK_SEC`` only (strictly before the current bucket - no
        data of the current row or later);
      * a symbol needs ``PAIR_AUTO_MIN_WINDOW_SEC`` of buckets in that window,
        a pair needs as many common return samples (and >= PAIR_MIN_RETS);
      * a pair qualifies with a return correlation >= max(``min_corr``,
        ``PAIR_AUTO_MIN_CORR``); the top ``auto_max_pairs`` (default
        ``PAIR_AUTO_MAX_PAIRS``) by correlation are kept, ties broken by the
        symbol names (pairs are always (a, b) with a < b);
      * the genome's ``scope`` (all / majors / alts) filters both legs.
    The data and the selection live in a shared ``AutoPairHub`` (one per tick
    stream); this object only holds the genome's key and current epoch.  The
    runner keeps a pair that still holds a position until it is closed.
    """

    def __init__(self, params, hub=None):
        p = params or {}
        self.hub = hub if hub is not None else LIVE_AUTO_HUB
        self.step_ms = self.hub.step_ms
        self.look_b = max(2, int(float(getattr(config, "PAIR_AUTO_LOOKBACK_SEC", 14400.0)) * 1000.0
                                 / self.step_ms))
        self.min_b = max(PAIR_MIN_RETS + 1,
                         int(float(getattr(config, "PAIR_AUTO_MIN_WINDOW_SEC", 3600.0)) * 1000.0
                             / self.step_ms))
        self.cadence_ms = float(getattr(config, "PAIR_AUTO_RESELECT_SEC", 3600.0)) * 1000.0
        try:
            cap = int(p.get("auto_max_pairs") or getattr(config, "PAIR_AUTO_MAX_PAIRS", 8))
        except (TypeError, ValueError):
            cap = int(getattr(config, "PAIR_AUTO_MAX_PAIRS", 8))
        self.cap = max(1, cap)
        try:
            mc = float(p.get("min_corr", 0.5) or 0.0)
        except (TypeError, ValueError):
            mc = 0.5
        self.min_corr = max(mc, float(getattr(config, "PAIR_AUTO_MIN_CORR", 0.3)))
        sc = str(p.get("scope") or "all")
        self.scope = sc if sc in ("all", "majors", "alts") else "all"
        self.key = (self.scope, round(self.min_corr, 9), self.cap, self.look_b, self.min_b)
        self.epoch = None
        self.selected = []
        self.selections = 0

    @property
    def series(self):
        return self.hub.series

    def observe(self, ts, prices):
        """Record one tick; -> (selected pairs, True when re-selected on this tick)."""
        b = int(ts // self.step_ms)
        ep = int(ts // self.cadence_ms)
        changed = False
        if self.hub.last_ts is not None and ts < self.hub.last_ts:
            self.hub.reset()                   # a new stream on this hub
            self.epoch = None
        if ep != self.epoch:
            self.epoch = ep
            self.selected = self.hub.selection(self.key, ep, b, self.look_b, self.min_b,
                                               self.cap, self.min_corr, self.scope)
            self.selections += 1
            changed = True
        self.hub.ingest(ts, prices)
        return self.selected, changed


class PairRunner:
    """Entry/exit state machine for one pair strategy (shared by arena + replay).

    Both legs use the same notional, so the combined return in bps of that
    notional is ``(ret_a - ret_b) * side`` and the cost is the full two-leg round
    trip: ``max(genome cost_bps, config.PAIR_COST_BPS)`` (24 bps = 2 x (11 fee +
    1 slip)); a genome can only make it stricter (C1).

    ``on_tick(ts, prices, quotes=None, allow_entry=True)``: ``prices`` are mids
    (z-score / windows); with ``quotes`` = {sym: (bid, ask)} each leg is priced at
    its executable side - buy at the ask, sell at the bid - for entry and exit,
    so the four half-spreads are paid (B4).  ``allow_entry=False`` still updates
    the windows and manages/exits open pairs but opens nothing (B8).

    Entry filter: the expected convergence of the spread - the z distance still
    to travel to the exit level, ``(|z| - z_exit)``, times the 1:1 spread std,
    minus the quoted spreads of both legs when quotes are given - must be at
    least ``min_edge_bps`` (>= 1.5 x the round-trip cost, i.e. 36 bps).  The
    correlation must be positive and >= ``min_corr``.  When several pairs pass
    z/corr/cooldown, they are tried from the highest |z| down and the first one
    that clears the edge gate is opened (one new pair per tick).

    ``pair_ver`` 2 genomes use ``PairWindow.stats_v2`` (1:1 spread z-score,
    return correlation); genomes without it keep the original statistics.
    """

    def __init__(self, params, pairs, hub=None, fill_delay_rows=None):
        self.p = params
        self.ver = _ver(params, "pair_ver")
        # review seam (b): an entry signalled on a tick fills on the tick
        # FILL_DELAY_ROWS snapshots later at that tick's executable quotes (arena
        # sim v2 for single legs); cancelled after FILL_MAX_WAIT_SEC
        if fill_delay_rows is None:
            fill_delay_rows = getattr(config, "FILL_DELAY_ROWS", 1)
        self.fill_delay = max(0, int(fill_delay_rows or 0))
        self.fill_max_wait_ms = float(getattr(config, "FILL_MAX_WAIT_SEC", 10.0)) * 1000.0
        self.pend = {}             # pair -> queued entry (side, sig_ts, left, z, beta, edge)
        self.entries_cancelled = 0
        self.pairs = list(pairs)
        self.z_entry = float(params.get("z_entry", 2.0) or 2.0)
        self.z_exit = float(params.get("z_exit", 0.3) or 0.0)
        floor_cost = float(config.PAIR_COST_BPS)
        try:
            own = float(params.get("cost_bps", floor_cost))
        except (TypeError, ValueError):
            own = floor_cost
        if own != own:
            own = floor_cost
        self.cost = max(own, floor_cost)
        # The 1.5x-cost floor is a hard invariant: a genome (mutated, crossed or
        # imported) can only ask for a *stricter* edge, never a looser one.
        floor = self.cost * float(getattr(config, "MIN_EDGE_COST_MULT", 1.5))
        try:
            want = float(params.get("min_edge_bps"))
        except (TypeError, ValueError):
            want = floor
        if want != want:
            want = floor
        self.min_edge_bps = max(want, floor)
        self.tp = float(params.get("tp", 90) or 90)
        self.sl = float(params.get("sl", 90) or 90)
        self.hold_ms = float(params.get("hold", 3600) or 3600) * 1000.0
        self.cool_ms = float(params.get("cool", 300) or 0) * 1000.0
        self.min_corr = float(params.get("min_corr", 0.5) or 0.0)
        self.max_open = max(1, int(params.get("max_open_pairs", 1) or 1))
        self.windows = {k: PairWindow(params.get("window_sec", 1800)) for k in self.pairs}
        self.window_ms = float(params.get("window_sec", 1800) or 1800) * 1000.0
        # D7: pairs="auto" (pair_ver 2) -> point-in-time universe, see AutoPairs
        self.auto = AutoPairs(params, hub) if pair_is_auto(params) else None
        if self.auto is not None:
            self.pairs = []
            self.windows = {}
        self.pos = {}
        self.last_exit = {}
        self.blocked = 0            # refused entry episodes (one per pair per minute)
        self.blocked_edges = []      # recent (pair, edge_bps) refusals, bounded
        self.blocked_at = {}         # pair -> ts of the last refusal
        self.last_edge_bps = {}      # pair -> last edge seen at a would-be entry

    def _stats(self, pair):
        w = self.windows[pair]
        return w.stats_v2() if self.ver >= 2 else w.stats()

    # -- entry filter --------------------------------------------------
    def spread_cost_bps(self, pair, quotes):
        """Full quoted spread of both legs in bps (= 4 half-spreads), 0 without quotes."""
        out = 0.0
        for sym in pair:
            q = _quote(quotes, sym)
            if q is None:
                continue
            mid = (q[0] + q[1]) / 2.0
            out += (q[1] - q[0]) / mid * 1e4
        return out

    def expected_edge_bps(self, pair, z, quotes=None):
        """Expected convergence left in the spread, in bps of the pair notional.

        Only the z distance to the exit level can be captured (the position is
        closed at ``z_exit``), and the quoted spreads are paid on top of the
        modelled cost.
        """
        st = self.windows[pair].spread_bps()
        if st is None:
            return 0.0
        # a negative z_exit (exit beyond the mean) must not widen the edge: only
        # the distance to the mean is counted then (review fix 4)
        travel = max(0.0, abs(z) - max(self.z_exit, 0.0))
        return travel * st[0] - self.spread_cost_bps(pair, quotes)

    def _gate(self, pair, z, ts, quotes=None):
        """-> edge bps if the entry is allowed, else None (and count the refusal)."""
        edge = self.expected_edge_bps(pair, z, quotes)
        self.last_edge_bps[pair] = round(edge, 1)
        if edge >= self.min_edge_bps:
            return edge
        last = self.blocked_at.get(pair)
        if last is None or (ts - last) >= 60000.0:
            self.blocked += 1
        self.blocked_at[pair] = ts
        if len(self.blocked_edges) < 40:
            self.blocked_edges.append(("%s-%s" % pair, round(edge, 1)))
        return None

    # -- state ---------------------------------------------------------
    def open_positions(self):
        return len(self.pos)

    def leg_prices(self, pair, side, prices, quotes=None, opening=True):
        """-> (pa, pb, mode): executable price of each leg, or the mid without a quote.

        side +1 = long A / short B.  Opening buys A at the ask and sells B at the
        bid; closing reverses both.  ``mode`` is "quote" only when both legs had
        a usable book top.
        """
        buy_a = (side > 0) == bool(opening)
        out = []
        n_q = 0
        for sym, buy in ((pair[0], buy_a), (pair[1], not buy_a)):
            q = _quote(quotes, sym)
            if q is None:
                out.append(prices.get(sym))
            else:
                out.append(q[1] if buy else q[0])
                n_q += 1
        return out[0], out[1], ("quote" if n_q == 2 else ("mixed" if n_q else "mid"))

    def _gross(self, pos, pa, pb):
        ret_a = (pa / pos["entry_a"] - 1.0) if pos["entry_a"] > 0 else 0.0
        ret_b = (pb / pos["entry_b"] - 1.0) if pos["entry_b"] > 0 else 0.0
        return (ret_a - ret_b) * 1e4 * pos["side"]

    def _close(self, pair, pos, ts, pa, pb, reason, px_mode=None):
        gross = self._gross(pos, pa, pb)
        if gross > pos["best"]:
            pos["best"] = gross
        return {
            "pair": "%s|%s" % (pair[0], pair[1]), "a": pair[0], "b": pair[1],
            "side": pos["side"], "ts_open": int(pos["ts_open"]), "ts_close": int(ts),
            "entry_a": pos["entry_a"], "exit_a": pa, "entry_b": pos["entry_b"], "exit_b": pb,
            "gross_bps": gross, "net_bps": gross - self.cost,
            "hold_sec": (ts - pos["ts_open"]) / 1000.0, "exit_reason": reason,
            "cost_bps": self.cost, "z_entry": pos.get("z"), "beta": pos.get("beta"),
            "edge_bps": pos.get("edge_bps"), "pair_ver": self.ver,
            "px_mode_open": pos.get("px_mode", "mid"), "px_mode_close": px_mode or "mid",
        }

    def _exit_reason(self, pair, pos, ts, pa, pb):
        gross = self._gross(pos, pa, pb)
        if gross > pos["best"]:
            pos["best"] = gross
        st = self._stats(pair)
        if st is not None and pos["side"] * st[1] >= -self.z_exit:
            return "z_exit"
        if gross >= self.tp:
            return "tp"
        if gross <= -self.sl:
            return "sl"
        if (ts - pos["ts_open"]) >= self.hold_ms:
            return "time"
        return None

    def _set_pairs(self, selected):
        """Adopt a new auto selection; a pair holding a position stays until it exits."""
        keep = list(selected) + [p for p in list(self.pos) + list(self.pend)
                                 if p not in selected]
        keep = list(dict.fromkeys(keep))
        for p in keep:
            if p not in self.windows:
                self.windows[p] = PairWindow(self.window_ms / 1000.0)
        for p in list(self.windows):
            if p not in keep:
                del self.windows[p]
        self.pairs = keep

    def _fill(self, pair, order, ts, prices, quotes):
        ea, eb, mode = self.leg_prices(pair, order["side"], prices, quotes, opening=True)
        self.pos[pair] = {"side": order["side"], "entry_a": ea, "entry_b": eb, "ts_open": ts,
                          "best": -1e9, "z": order["z"], "beta": order["beta"],
                          "edge_bps": order["edge_bps"], "px_mode": mode,
                          "sig_ts": order["sig_ts"]}

    def on_tick(self, ts, prices, quotes=None, allow_entry=True, block_symbols=None):
        """Feed one 2 s tick -> list of closed pair trades (normally 0 or 1).

        ``block_symbols`` (review seam a): symbols that may not be newly entered -
        a candidate or queued entry with such a leg is dropped; open positions on
        them are still managed and exited.
        """
        closed = []
        cands = []
        block = block_symbols or ()
        if self.auto is not None:
            sel, changed = self.auto.observe(ts, prices)
            if changed:
                self._set_pairs(sel)
            elif any(p not in self.pos and p not in self.pend and p not in sel
                     for p in self.pairs):
                self._set_pairs(sel)            # a kept pair closed: drop it now
        for pair in self.pairs:
            pa = prices.get(pair[0])
            pb = prices.get(pair[1])
            if not pa or not pb:
                continue
            w = self.windows[pair]
            w.push(ts, pa, pb)
            order = self.pend.get(pair)
            if order is not None:
                if (pair[0] in block or pair[1] in block
                        or ts - order["sig_ts"] > self.fill_max_wait_ms):
                    del self.pend[pair]
                    self.entries_cancelled += 1
                    continue
                order["left"] -= 1
                if order["left"] <= 0:
                    del self.pend[pair]
                    self._fill(pair, order, ts, prices, quotes)
                continue                        # first exit check on the next tick
            pos = self.pos.get(pair)
            if pos is not None:
                xa, xb, mode = self.leg_prices(pair, pos["side"], prices, quotes, opening=False)
                reason = self._exit_reason(pair, pos, ts, xa, xb)
                if reason:
                    closed.append(self._close(pair, pos, ts, xa, xb, reason, mode))
                    del self.pos[pair]
                    self.last_exit[pair] = ts
                continue
            if not allow_entry:
                continue
            if self.auto is not None and (len(w.rows) < 2 or
                                          w.rows[-1][0] - w.rows[0][0] < 0.9 * self.window_ms):
                continue                        # a newly selected pair warms its window up first
            st = self._stats(pair)
            if st is None:
                continue
            beta, z, corr = st
            # a pair must co-move: a negative correlation is not a spread (C2)
            if abs(z) < self.z_entry or corr <= 0 or corr < self.min_corr:
                continue
            if (ts - self.last_exit.get(pair, -1e18)) < self.cool_ms:
                continue
            if pair[0] in block or pair[1] in block:
                continue
            cands.append((abs(z), pair, z, beta))
        if allow_entry and cands and len(self.pos) + len(self.pend) < self.max_open:
            cands.sort(key=lambda c: -c[0])
            for _s, pair, z, beta in cands:
                edge = self._gate(pair, z, ts, quotes)  # 기대 수렴폭 >= 36 bps 진입 필터
                if edge is None:
                    continue
                side = -1 if z > 0 else 1        # A rich vs B -> short A / long B
                order = {"side": side, "sig_ts": ts, "left": self.fill_delay,
                         "z": round(z, 3), "beta": round(beta, 3), "edge_bps": round(edge, 1)}
                if self.fill_delay <= 0:
                    self._fill(pair, order, ts, prices, quotes)
                else:
                    self.pend[pair] = order
                break
        return closed


def funding_source_label(*states):
    """'feed' / 'grid' / 'mixed' over the settlements of states; None if none (arena)."""
    feed = sum(int((st or {}).get("fund_feed_n") or 0) for st in states)
    grid = sum(int((st or {}).get("fund_grid_n") or 0) for st in states)
    if not feed and not grid:
        return None
    return "feed" if not grid else ("grid" if not feed else "mixed")


class _PairFundReplay:
    """Funding of both legs of replayed pairs (arena._pair_fund_track / _attach_pair_funding).

    Leg A is held ``side``, leg B ``-side``; each leg settles on its own row's
    rate and settlement time, in bps of its notional; the closing pair trade's
    net is reduced by the sum.
    """

    def __init__(self):
        self.st = {}

    def track(self, runner, ts, prices, rows):
        for pair, pos in list(runner.pos.items()):
            k = (pair, int(pos["ts_open"]))
            ra = rows.get(pair[0]) if pair[0] in prices else None
            rb = rows.get(pair[1]) if pair[1] in prices else None
            st = self.st.get(k)
            if st is None:
                t0 = pos["ts_open"]
                self.st[k] = {"a": replay_open_funding({"side": pos["side"]}, t0, ra),
                              "b": replay_open_funding({"side": -pos["side"]}, t0, rb)}
                continue
            replay_accrue_funding(st["a"], ts, ra)
            replay_accrue_funding(st["b"], ts, rb)

    def attach(self, t, ts):
        st = self.st.pop(((t["a"], t["b"]), int(t["ts_open"])), None)
        if st is None:
            return t
        replay_accrue_funding(st["a"], ts)
        replay_accrue_funding(st["b"], ts)
        f = float(st["a"].get("funding_bps") or 0.0) + float(st["b"].get("funding_bps") or 0.0)
        t["funding_bps"] = f
        t["funding_src"] = funding_source_label(st["a"], st["b"])
        t["net_bps"] = float(t["net_bps"]) - f
        return t


def simulate_pairs(hist, params, universe=None, generation=0, mark_open=False,
                   use_quotes=True):
    """Replay one pair strategy across all symbols' feature history.

    Legs are priced at the executable side of each row's book top (bid1/ask1)
    exactly as the arena does with ``quotes`` (``use_quotes=False`` restores the
    mid-price replay).  ``mark_open`` closes pairs still open at the end of the
    window at the last seen prices with ``exit_reason="window_end"``.  Funding
    of both legs is charged/credited like the arena (D4, ``_PairFundReplay``).
    """
    universe = set(hist) if universe is None else universe
    if pair_is_auto(params):
        return _simulate_pairs_auto(hist, params, universe, generation, mark_open, use_quotes)
    pairs = resolve_pairs(params, universe)
    if not pairs:
        return []
    runner = PairRunner(params, pairs)
    px = {}
    qx = {}
    rx = {}
    timeline = set()
    for a, b in pairs:
        for s in (a, b):
            if s in px:
                continue
            m = {}
            q = {}
            rr = {}
            for r in hist.get(s, ()):
                bid = r.get("bid1") or 0
                ask = r.get("ask1") or 0
                p = r.get("mid") or ((bid + ask) / 2.0)
                if p and p > 0:
                    t = int(r["ts"])
                    m[t] = p
                    rr[t] = r
                    timeline.add(t)
                    if bid and ask and bid > 0 and ask >= bid:
                        q[t] = (float(bid), float(ask))
            px[s] = m
            qx[s] = q
            rx[s] = rr
    sim_ver = getattr(config, "SIM_VERSION", 2)
    trades = []
    last_p, last_q = {}, {}
    fund = _PairFundReplay()
    ts = None
    for ts in sorted(timeline):
        prices = {}
        quotes = {} if use_quotes else None
        for a, b in pairs:
            pa = px.get(a, {}).get(ts)
            pb = px.get(b, {}).get(ts)
            if pa and pb:
                prices[a] = pa
                prices[b] = pb
                if use_quotes:
                    for s in (a, b):
                        q = qx[s].get(ts)
                        if q is not None:
                            quotes[s] = q
        if not prices:
            continue
        last_p.update(prices)
        if quotes:
            last_q.update(quotes)
        rows_now = {sym: rx[sym][ts] for sym in prices if ts in rx.get(sym, {})}
        blk = {sym for sym, r in rows_now.items() if exit_only_row(r)}
        fund.track(runner, ts, prices, rows_now)
        for t in runner.on_tick(ts, prices, quotes, block_symbols=blk or None):
            fund.attach(t, ts)
            t["generation"] = generation
            t["sim_ver"] = sim_ver
            trades.append(t)
        fund.track(runner, ts, prices, rows_now)          # new opens
    if mark_open and runner.pos:
        ts_end = max(timeline)
        for pair in list(runner.pos):
            pos = runner.pos.pop(pair)
            xa, xb, mode = runner.leg_prices(pair, pos["side"], last_p,
                                             last_q if use_quotes else None, opening=False)
            if not xa or not xb:
                continue
            t = runner._close(pair, pos, ts_end, xa, xb, "window_end", mode)
            fund.attach(t, ts_end)
            t["generation"] = generation
            t["sim_ver"] = sim_ver
            trades.append(t)
    return trades


def _simulate_pairs_auto(hist, params, universe, generation=0, mark_open=False,
                         use_quotes=True):
    """Replay of a ``pairs="auto"`` genome, tick by tick exactly as the arena feeds it.

    The arena hands a pair runner the last mid (and book top) of every symbol
    that quoted within its staleness window (``arena._fresh_prices`` /
    ``_fresh_quotes``, 180 s).  The replay rebuilds those dicts on the union
    timeline of all symbols, so the AutoPairs selector sees the same ticks and
    picks the same pairs (test_upg_b checks the parity against the arena).
    """
    stale_ms = float(getattr(config, "PAIR_STALE_SEC", 180.0)) * 1000.0
    by_ts = {}
    for sym in sorted(universe):
        for r in hist.get(sym, ()):
            bid = r.get("bid1") or 0
            ask = r.get("ask1") or 0
            p = r.get("mid") or ((bid + ask) / 2.0)
            if not (p and p > 0):
                continue
            q = (float(bid), float(ask)) if (bid and ask and bid > 0 and ask >= bid) else None
            by_ts.setdefault(int(r["ts"]), []).append((sym, float(p), q, r))
    if not by_ts:
        return []
    runner = PairRunner(params, [], hub=AutoPairHub())   # a replay never shares a hub
    sim_ver = getattr(config, "SIM_VERSION", 2)
    last_px, last_q, last_ts, last_row = {}, {}, {}, {}
    off = {}                                             # D8: sym -> ts of its in_universe 0 row
    fund = _PairFundReplay()
    trades = []
    ts = None
    for ts in sorted(by_ts):
        for sym, p, q, r in by_ts[ts]:
            last_px[sym] = p
            last_ts[sym] = ts
            last_row[sym] = r
            if q is not None:
                last_q[sym] = q
            if exit_only_row(r):
                off[sym] = ts
            else:
                off.pop(sym, None)
        cutoff = ts - stale_ms
        prices = {s: m for s, m in last_px.items() if last_ts[s] >= cutoff}
        quotes = None
        if use_quotes:
            quotes = {s: last_q[s] for s in prices if s in last_q} or None
        for pair in list(runner.pos):                 # arena._flush_stale_pairs
            if pair[0] in prices and pair[1] in prices:
                continue
            pos = runner.pos.pop(pair)
            runner.last_exit[pair] = ts
            w = runner.windows.get(pair)
            if w is not None:
                w.rows.clear()
            legs = []                                 # arena._pair_exit_legs
            for leg, leg_side, key in ((pair[0], pos["side"], "entry_a"),
                                       (pair[1], -pos["side"], "entry_b")):
                px_ = None
                q = last_q.get(leg) if use_quotes else None
                if q and q[0] > 0 and q[1] > 0:
                    px_ = q[0] if leg_side > 0 else q[1]
                legs.append(px_ or prices.get(leg) or last_px.get(leg) or pos[key])
            t = runner._close(pair, pos, ts, legs[0], legs[1], "stale")
            fund.attach(t, ts)
            t["generation"] = generation
            t["sim_ver"] = sim_ver
            trades.append(t)
        for sym in [x for x, t0 in off.items() if t0 < cutoff]:
            del off[sym]
        fund.track(runner, ts, prices, last_row)
        for t in runner.on_tick(ts, prices, quotes, block_symbols=set(off) or None):
            fund.attach(t, ts)
            t["generation"] = generation
            t["sim_ver"] = sim_ver
            trades.append(t)
        fund.track(runner, ts, prices, last_row)      # new opens
    if mark_open and runner.pos:
        for pair in list(runner.pos):
            pos = runner.pos.pop(pair)
            xa, xb, mode = runner.leg_prices(pair, pos["side"], last_px,
                                             last_q if use_quotes else None, opening=False)
            if not xa or not xb:
                continue
            t = runner._close(pair, pos, ts, xa, xb, "window_end", mode)
            fund.attach(t, ts)
            t["generation"] = generation
            t["sim_ver"] = sim_ver
            trades.append(t)
    return trades


# ------------------------------------------------------- replay backtester

def _feed_ms(v):
    try:
        v = float(v or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return v if v > 0 else 0.0


def _funding_next(after_ts, feed_next=0.0):
    """-> (next settlement ms strictly after ``after_ts``, "feed" | "grid") - arena.next_funding.

    The ticker's nextFundingTime when plausible (future, within 9 h), else the
    00/08/16 UTC grid (``FUNDING_FALLBACK_HOURS``).  Rows without
    ``next_funding_ms`` (stored before FEATURE_SCHEMA_VERSION 2) use the grid.
    """
    feed_next = _feed_ms(feed_next)
    if after_ts < feed_next <= after_ts + 9 * 3600000.0:
        return feed_next, "feed"
    step = float(getattr(config, "FUNDING_FALLBACK_HOURS", 8)) * 3600000.0
    return (math.floor(after_ts / step) + 1.0) * step, "grid"


def replay_next_funding_ts(after_ts, feed_next=0.0):
    """Next funding settlement strictly after ``after_ts`` (ms) - arena.next_funding_ts."""
    return _funding_next(after_ts, feed_next)[0]


def funding_credit_mode():
    """'feed' (D4 default) | 'always' | 'never' - same rule as arena.funding_credit_mode.

    The wave-1 boolean ``FUNDING_CREDIT_RECEIVED`` wins when set explicitly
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


def replay_open_funding(pos, ts, row=None):
    """Funding state of a replayed position filled at ``ts`` (arena.open_funding)."""
    row = row or {}
    nxt, src = _funding_next(ts, row.get("next_funding_ms"))
    pos.update({"fund_next": nxt, "fund_src": src, "fund_rate_bps": _g(row, "funding_bps"),
                "funding_bps": 0.0, "fund_n": 0, "fund_feed_n": 0, "fund_grid_n": 0})
    return pos


def replay_accrue_funding(pos, ts, row=None, mode=None):
    """Settle the funding a replayed position crossed up to ``ts`` (arena.accrue_funding, D4).

    At each settlement ``paid = side * rate`` (rate = last one seen before it):
    paid > 0 is always charged; paid < 0 (received) is credited when the mode
    is "always", or "feed" and that settlement's time came from the feed - never
    on the fallback grid.  ``funding_bps`` is the net cost (a credit lowers it).
    Only deviation from the arena: a NaN ``funding_bps`` reads as 0 here (the
    arena's ``float(x or 0)`` would carry the NaN into the trade).
    """
    if not pos:
        return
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
            if paid < 0:
                pos["funding_credit_bps"] = float(pos.get("funding_credit_bps") or 0.0) - paid
        pos["fund_n"] = int(pos.get("fund_n") or 0) + 1
        key = "fund_feed_n" if src == "feed" else "fund_grid_n"
        pos[key] = int(pos.get(key) or 0) + 1
        nxt, src = _funding_next(nxt, feed_next)
    fn = _feed_ms(feed_next)
    if ts < fn <= nxt:
        nxt, src = fn, "feed"
    pos["fund_next"] = nxt
    pos["fund_src"] = src
    if row is not None:
        pos["fund_rate_bps"] = _g(row, "funding_bps")


def replay_fill_slip_bps(row, buy, notional=None, table_bps=None):
    """Slippage (bps) of one taker fill on ``row`` - arena.fill_slip_bps (D9).

    = max(SLIP_BPS_FIXED, table floor) + impact: table floor = ``table_bps`` (mh
    L2 one-way cost incl. fee and half spread) - FEE_BPS_SIDE - this row's half
    spread; impact = SLIP_IMPACT_BPS_PER_DEPTH x notional / same-side top-of-book
    USD (``ask1_usd`` for a buy, ``bid1_usd`` for a sell), capped at
    SLIP_IMPACT_MAX_BPS, 0 when the row has no top-of-book size.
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


def _context_side_fn(entries, params, fn):
    """Replay a context family (hybrid / swing): push the feed entry, then ask the
    row-based signal.  The entry is the last one published at or before the row and
    still inside its TTL, exactly what the live arena would have read."""
    pos = [-1]
    n = len(entries)
    push = CONTEXT_PUSH

    def side_at(row):
        ts = row["ts"]
        i = pos[0]
        while i + 1 < n and entries[i + 1][0] <= ts:
            i += 1
        pos[0] = i
        entry = None
        if i >= 0:
            ets, ttl_ms, ent = entries[i]
            if 0 <= ts - ets <= ttl_ms:
                entry = ent
        side_at.entry = entry
        if push is not None:
            push(entry)
        return fn(row, params)

    side_at.entry = None
    return side_at


def exit_only_row(row):
    """D8: ``in_universe`` == 0 -> the symbol is quoted only for exits (null/missing = 1)."""
    v = row.get("in_universe")
    if v is None:
        return False
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return f == 0.0


SIM_CUSTOM_OFFSET = 1000     # replay trades with non-arena settings: sim_ver 1002, ...


def simulate_series(rows, family, params, symbol, generation=0, slip_bps=None,
                    mark_open=False, fill_delay_rows=None, slip_table=None):
    """Replay one symbol's feature rows and return net-of-cost paper trades.

    Uses the arena's execution and cost model.  Feed families
    (``v133_ext``/``v133_ext_src``) replay from the feed history handed over by
    ``set_feed_history``; context families (``v133_hybrid``, ``v133_swing``) get
    the same history pushed in front of their row-based signal; with no history
    they yield no trades so no score is invented.

    Execution (SIM_VERSION 2, C4/C12):
      * slippage is paid on the entry AND the exit fill (buy at ask x (1 +
        slip), sell at bid x (1 - slip)).  ``slip_bps`` given -> that fixed value;
        None -> the arena's per-fill model ``replay_fill_slip_bps`` (fixed floor
        + depth impact, optional mh L2 floor from ``slip_table`` {symbol|"*": bps}).
      * ``fill_delay_rows`` (None -> ``config.FILL_DELAY_ROWS``, default 1): an
        entry signalled on row i is queued and fills on the ``fill_delay_rows``-th
        later valid row at that row's book (``ts_open`` = fill time), with the
        signal row's ATR exit levels; an order that cannot fill within
        ``config.FILL_MAX_WAIT_SEC`` is cancelled.  Exits fill on the triggering
        row (no delay); the first exit check is on the row after the fill.
        0 = the old same-row fill.  This is arena sim v2 (arena._open/_fill/_close).
      * funding (B7): settlements crossed during the hold are charged exactly like
        ``arena.accrue_funding`` (rate ``funding_bps`` last seen before the
        settlement, ``next_funding_ms`` or the 00/08/16 UTC grid; D4: received
        funding is credited when the settlement time is feed-sourced, never on
        the fallback grid); net = gross - fee - funding, ``funding_bps`` (net
        cost) and ``funding_credit_bps`` are recorded on the trade.
      * ``mark_open``: a position still open when the rows end is closed on the
        last valid row with ``exit_reason="window_end"``; an entry still waiting
        for its fill is dropped.  Without it such positions are left out (old
        behaviour).
      * feed-side families do not re-enter on the vote that was already traded
        (C9): after an exit, a new entry needs a deciding vote that fired after
        that exit (``allow_stale_reentry=1`` switches the guard off).
    """
    if not scope_ok(params.get("scope", "all"), symbol):
        return []
    if family in FEED_FAMILIES:
        entries = FEED_INDEX.get(symbol) or ()
        if not entries or FEED_RESOLVER is None:
            return []
        side_at = _feed_side_fn(entries, params)
    elif family in CONTEXT_FAMILIES:
        entries = FEED_INDEX.get(symbol) or ()
        fn = SIGNALS.get(family)
        if not entries or fn is None or FEED_RESOLVER is None:
            return []
        side_at = _context_side_fn(entries, params, fn)
    elif family in PAIR_FAMILIES:
        return []                      # pairs replay through simulate_pairs()
    else:
        fn = SIGNALS.get(family)
        if fn is None or not params_ok(family, params):
            return []

        def side_at(row, _fn=fn, _p=params):
            return _fn(row, _p)

    fixed_slip = None if slip_bps is None else float(slip_bps)
    tbl = slip_table or {}
    table_bps = tbl.get(symbol, tbl.get("*")) if tbl else None

    def slip_of(f, buy):
        """bps of one fill: the explicit ``slip_bps`` or the arena's per-row model."""
        if fixed_slip is not None:
            return fixed_slip
        return replay_fill_slip_bps(f, buy, table_bps=table_bps)

    if fill_delay_rows is None:
        fill_delay_rows = getattr(config, "FILL_DELAY_ROWS", 1)
    delay = max(0, int(fill_delay_rows or 0))
    max_wait_ms = float(getattr(config, "FILL_MAX_WAIT_SEC", 10.0)) * 1000.0
    step_ms = float(getattr(config, "SNAPSHOT_SEC", 2.0)) * 1000.0
    # sim_ver = the arena's simulator version when the replay runs with the arena's
    # own settings (config FILL_DELAY_ROWS, per-fill slip model, no override table);
    # any other setting is still a v2 model (exit slip, funding) but not the
    # arena's, so it gets the distinct marker SIM_VERSION + 1000 - never 1.
    sim_ver = int(getattr(config, "SIM_VERSION", 2))
    if (delay != int(getattr(config, "FILL_DELAY_ROWS", 1)) or slip_bps is not None):
        sim_ver += SIM_CUSTOM_OFFSET
    hold_ms = max(1.0, float(params.get("hold", 300))) * 1000.0
    tp0, sl0 = params["tp"], params["sl"]
    tp, sl = tp0, sl0
    flip = params.get("flip", 0)
    cool_ms = float(params.get("cool", 30)) * 1000.0
    dynamic = family in DYNAMIC_EXIT_FAMILIES
    vote_time = FEED_VOTE_TIME
    stale_guard = (family in STALE_GUARD_FAMILIES and vote_time is not None
                   and not params.get("allow_stale_reentry"))
    trades = []
    side = 0
    pos = None                      # funding state of the open position (arena layout)
    entry_px = 0.0
    entry_slip = 0.0
    entry_ts = 0
    best = -1e9
    last_exit_ts = -1e18
    pend = None                     # [side, signal ts, rows left, tp, sl]
    last_valid = None
    n = len(rows)

    def book(f, reason):
        nonlocal side, last_exit_ts
        bid, ask = f["bid1"], f["ask1"]
        xs = slip_of(f, side < 0) / 1e4
        exit_px = bid * (1.0 - xs) if side > 0 else ask * (1.0 + xs)
        gross = (exit_px / entry_px - 1.0) * 1e4 * side
        ts = f["ts"]
        funding = float(pos.get("funding_bps") or 0.0)
        trades.append({
            "ts_open": int(entry_ts), "ts_close": int(ts), "symbol": symbol,
            "side": side, "entry_px": entry_px, "exit_px": exit_px,
            "gross_bps": gross, "net_bps": gross - config.FEE_BPS_ROUND_TRIP - funding,
            "funding_bps": funding, "funding_n": int(pos.get("fund_n") or 0),
            "funding_credit_bps": float(pos.get("funding_credit_bps") or 0.0),
            "funding_feed_n": int(pos.get("fund_feed_n") or 0),
            "funding_grid_n": int(pos.get("fund_grid_n") or 0),
            "hold_sec": (ts - entry_ts) / 1000.0, "exit_reason": reason,
            "generation": generation, "sim_ver": sim_ver,
            "slip_bps": entry_slip + xs * 1e4, "slip_entry_bps": entry_slip,
            "slip_exit_bps": xs * 1e4, "fill_delay_rows": delay,
        })
        side = 0
        last_exit_ts = ts

    def fill(f, s, etp, esl):
        nonlocal side, tp, sl, entry_px, entry_ts, best, pos, entry_slip
        side = s
        tp, sl = etp, esl
        entry_slip = slip_of(f, s > 0)
        es = entry_slip / 1e4
        entry_px = f["ask1"] * (1.0 + es) if s > 0 else f["bid1"] * (1.0 - es)
        entry_ts = f["ts"]
        best = -1e9
        pos = replay_open_funding({"side": s}, entry_ts, f)

    for i in range(n):
        f = rows[i]
        ts = f["ts"]
        bid = f["bid1"]
        ask = f["ask1"]
        if bid <= 0 or ask <= 0:
            continue
        last_valid = i
        if side:
            # the arena's _close: funding first, then TP/SL/trail/flip/time on the
            # executable exit price (book top incl. exit slippage); the exit fills
            # on this triggering row, no delay
            replay_accrue_funding(pos, ts, f)
            mark = bid if side > 0 else ask
            ms_ = slip_of(f, side < 0) / 1e4
            mark = mark * (1.0 - ms_) if side > 0 else mark * (1.0 + ms_)
            gross = (mark / entry_px - 1.0) * 1e4 * side
            if gross > best:
                best = gross
            reason = None
            if gross >= tp:
                reason = "tp"
            elif gross <= -sl:
                reason = "sl"
            elif trail_hit(params, best, gross):
                reason = "trail"
            elif flip and side_at(f) == -side:
                reason = "flip"
            elif (ts - entry_ts) >= hold_ms:
                reason = "time"
            if reason:
                book(f, reason)
            continue
        # D8: a row flagged in_universe 0 is quoted only because positions are held
        # there: exits run (above), queued orders are dropped and nothing new opens
        off = exit_only_row(f)
        if pend is not None:
            # arena _fill_pending: runs after the strategy step on each later valid
            # row.  The arena expires an unfilled order at the end of the first tick
            # past FILL_MAX_WAIT_SEC, so on a row one snapshot beyond that the order
            # is already gone and this row may signal a new entry (review fix 1).
            if ts <= pend[1]:
                continue
            if off or ts - pend[1] > max_wait_ms + step_ms:
                pend = None                 # cancelled: fall through to the signal check
            else:
                pend[2] -= 1
                if pend[2] > 0:
                    continue
                s, sig_ts, _left, etp, esl = pend
                pend = None
                fill(f, s, etp, esl)
                continue                    # first exit check on the next row
        if off:
            continue
        if ts - last_exit_ts < cool_ms:
            continue
        s = side_at(f)
        if s == 0:
            continue
        if stale_guard and last_exit_ts > -1e17:
            ent = getattr(side_at, "entry", None)
            if ent is not None:
                vt = vote_time(ent, params)
                if vt is not None and vt <= last_exit_ts:
                    continue                # same vote that was already traded
        etp, esl = tp0, sl0
        if dynamic:                         # exit levels from the SIGNAL row
            lv = exit_levels(family, params, f)
            if lv is not None:
                etp, esl = lv
        if delay:
            pend = [s, ts, delay, etp, esl]
            continue
        fill(f, s, etp, esl)
    if mark_open and side and last_valid is not None:
        replay_accrue_funding(pos, rows[last_valid]["ts"], rows[last_valid])
        book(rows[last_valid], "window_end")
    return trades


# ------------------------------------------------------------- default set

def _genome(name, family, scope, timing="mid", **kw):
    p = dict(DEFAULT_TIMING)
    p.update(TIMING_PRESETS.get(timing, TIMING_PRESETS["mid"]))
    p.update(kw)
    p["scope"] = scope
    return {"name": name, "family": family, "params": p, "scope": scope}


def default_genomes():
    """60 seed strategies: ~4 parameterisations per family across fast/mid/slow
    horizons and all/majors/alts scopes plus the 12-strategy V133 external-feed
    family (``v133_ext``), so the arena starts with a rich, diverse population
    and leaves ~240 slots for evolved candidates (cap 300).
    """
    g = []

    def add(name, family, scope, timing="mid", **kw):
        g.append(_genome(name, family, scope, timing, **kw))

    # --- order-book imbalance momentum (fast continuation of imbalance + move)
    add("imb_momo_a", "imb_momo", "all", t_imb=0.15, r_min=8.0, max_spread=8.0,
        hold=180, tp=35, sl=30, flip=1)
    add("imb_momo_b", "imb_momo", "alts", t_imb=0.28, r_min=18.0, max_spread=15.0,
        hold=420, tp=70, sl=45)
    add("imb_momo_c", "imb_momo", "alts", "fast", t_imb=0.10, r_min=5.0, max_spread=6.0, flip=1)
    add("imb_momo_d", "imb_momo", "all", "slow", t_imb=0.22, r_min=12.0, max_spread=10.0)

    # --- imbalance fade (crowded book + stretched move -> reversion)
    add("imb_fade_a", "imb_fade", "all", t_imb=0.35, r_prev=15.0, max_spread=10.0,
        hold=240, tp=40, sl=40, flip=1)
    add("imb_fade_b", "imb_fade", "majors", t_imb=0.25, r_prev=8.0, max_spread=4.0,
        hold=600, tp=30, sl=60)
    add("imb_fade_c", "imb_fade", "majors", "fast", t_imb=0.45, r_prev=8.0, max_spread=3.5)
    add("imb_fade_d", "imb_fade", "alts", t_imb=0.30, r_prev=25.0, max_spread=14.0,
        hold=420, tp=60, sl=50)

    # --- open-interest thrust (new positioning + move)
    add("oi_thrust_a", "oi_thrust", "all", t_imb=0.0, oi_min=0.08, r_min=5.0,
        hold=420, tp=55, sl=45)
    add("oi_thrust_b", "oi_thrust", "alts", t_imb=0.10, oi_min=0.20, r_min=10.0,
        hold=900, tp=90, sl=70)
    add("oi_thrust_c", "oi_thrust", "all", "fast", t_imb=-0.05, oi_min=0.03, r_min=2.0)
    add("oi_thrust_d", "oi_thrust", "all", "slow", t_imb=0.15, oi_min=0.35, r_min=18.0)

    # --- BTC lead-lag (alts lag a BTC impulse)
    add("btc_lead_a", "btc_lead", "alts", btc_min=8.0, lag_max=0.5, t_imb=0.0,
        hold=180, tp=30, sl=30)
    add("btc_lead_b", "btc_lead", "all", btc_min=15.0, lag_max=0.7, t_imb=0.10,
        hold=300, tp=45, sl=40)
    add("btc_lead_c", "btc_lead", "majors", "fast", btc_min=4.0, lag_max=0.3, t_imb=-0.10)
    add("btc_lead_d", "btc_lead", "alts", t_imb=0.20, btc_min=20.0, lag_max=0.85,
        hold=480, tp=65, sl=55)

    # --- range breakout (vol expansion through the 60s high/low)
    add("range_break_a", "range_break", "all", vol_ratio_min=1.4, pos_hi=0.97, max_spread=12.0,
        hold=240, tp=45, sl=35, trail=1, trail_give=18)
    add("range_break_b", "range_break", "all", "fast", vol_ratio_min=1.2, pos_hi=0.985,
        max_spread=8.0, trail=1)
    add("range_break_c", "range_break", "all", "slow", vol_ratio_min=2.0, pos_hi=0.995,
        max_spread=14.0)
    add("range_break_d", "range_break", "majors", vol_ratio_min=1.1, pos_hi=0.94,
        max_spread=3.0, hold=300, tp=35, sl=30)
    add("range_break_e", "range_break", "alts", "fast", vol_ratio_min=1.6, pos_hi=0.98,
        max_spread=10.0)

    # --- z-score reversion
    add("revert_z_a", "revert_z", "all", z_thr=2.2, t_imb=0.0, max_spread=12.0,
        hold=300, tp=40, sl=45)
    add("revert_z_b", "revert_z", "majors", z_thr=1.6, t_imb=-0.10, max_spread=4.0,
        hold=180, tp=25, sl=35)
    add("revert_z_c", "revert_z", "majors", "fast", z_thr=1.3, t_imb=-0.05, max_spread=3.0)
    add("revert_z_d", "revert_z", "alts", "slow", z_thr=3.2, t_imb=0.10, max_spread=15.0)
    add("revert_z_e", "revert_z", "all", z_thr=2.8, t_imb=0.05, max_spread=9.0,
        hold=420, tp=50, sl=55)

    # --- funding fade
    add("funding_fade_a", "funding_fade", "all", fund_thr=1.5, r_min=5.0, t_imb=0.0,
        hold=900, tp=60, sl=60)
    add("funding_fade_b", "funding_fade", "majors", fund_thr=1.0, r_min=2.0, t_imb=0.05,
        hold=300, tp=30, sl=35)
    add("funding_fade_c", "funding_fade", "alts", "slow", fund_thr=4.0, r_min=10.0, t_imb=-0.05)
    add("funding_fade_d", "funding_fade", "all", fund_thr=2.5, r_min=0.0, t_imb=0.10,
        hold=600, tp=50, sl=55)

    # --- liquidation fade (forced flow exhaustion)
    add("liq_fade_a", "liq_fade", "all", liq_min=3e5, r_prev=10.0, t_imb=0.0,
        hold=240, tp=50, sl=45)
    add("liq_fade_b", "liq_fade", "all", "fast", liq_min=1e5, r_prev=6.0, t_imb=0.05)
    add("liq_fade_c", "liq_fade", "all", "slow", liq_min=2e6, r_prev=20.0, t_imb=-0.05)

    # --- taker-flow absorption
    add("cvd_absorb_a", "cvd_absorb", "all", buy_ratio=0.62, r_max=0.0, t_imb=0.0,
        hold=300, tp=40, sl=40)
    add("cvd_absorb_b", "cvd_absorb", "majors", "fast", buy_ratio=0.58, r_max=2.0, t_imb=0.05)
    add("cvd_absorb_c", "cvd_absorb", "alts", buy_ratio=0.70, r_max=-5.0, t_imb=0.10,
        hold=600, tp=55, sl=50)
    add("cvd_absorb_d", "cvd_absorb", "majors", "slow", buy_ratio=0.66, r_max=-2.0, t_imb=0.0)

    # --- volatility squeeze breakout
    add("squeeze_break_a", "squeeze_break", "all", vol_ratio_max=0.75, range_max=25.0,
        pos_hi=0.95, hold=300, tp=50, sl=35)
    add("squeeze_break_b", "squeeze_break", "majors", "fast", vol_ratio_max=0.60,
        range_max=15.0, pos_hi=0.90)
    add("squeeze_break_c", "squeeze_break", "alts", "slow", vol_ratio_max=0.85,
        range_max=35.0, pos_hi=0.98)

    # --- one-minute momentum
    add("momo_1m_a", "momo_1m", "all", r60_min=15.0, vol_ratio_min=1.2, max_spread=12.0,
        hold=420, tp=60, sl=40)
    add("momo_1m_b", "momo_1m", "all", "fast", r60_min=8.0, vol_ratio_min=1.3, max_spread=8.0)
    add("momo_1m_c", "momo_1m", "all", "slow", r60_min=30.0, vol_ratio_min=1.0, max_spread=15.0)
    add("momo_1m_d", "momo_1m", "majors", r60_min=12.0, vol_ratio_min=1.1, max_spread=3.5,
        hold=480, tp=50, sl=40)

    # --- tight-spread scalping (L1 imbalance where crossing cost is lowest)
    add("tight_spread_a", "tight_spread", "majors", max_spread=2.5, t_imb_l1=0.40, r_min=3.0,
        hold=120, tp=20, sl=20, cool=10)
    add("tight_spread_b", "tight_spread", "all", max_spread=6.0, t_imb_l1=0.55, r_min=6.0,
        hold=180, tp=30, sl=25, cool=10)
    # 2026-11-21 (C5): tp 12 / sl 12 was below the 13 bps round trip - a hit
    # target booked a net loss.  A DB row inserted earlier keeps its own values.
    add("tight_spread_c", "tight_spread", "majors", "fast", max_spread=1.5, t_imb_l1=0.50,
        r_min=1.5, hold=60, tp=20, sl=15, cool=5)
    add("tight_spread_d", "tight_spread", "alts", max_spread=9.0, t_imb_l1=0.65, r_min=8.0,
        hold=240, tp=35, sl=30, cool=20)

    # --- V133 (d159026) external indicator feed -------------------------------
    # state/v133_signals.json is written by v133_feeder.py, which runs the V133
    # server/ind_local modules (prism, ult_beam, ult_cluster, ult_ltzone, echo,
    # ult_cloud, bb_multi, key_levels, liner, pandora, ob_walls) on public
    # klines.  `sources` listens to a subset of the feed's per-source votes;
    # an empty `sources` trades the aggregate side/conf of the whole feed.
    add("v133_all_a", "v133_ext", "all", min_conf=0.0, hold=180, tp=30, sl=30, cool=45, flip=1)
    add("v133_all_b", "v133_ext", "all", min_conf=0.30, hold=300, tp=40, sl=35, cool=60)
    add("v133_all_c", "v133_ext", "all", "slow", min_conf=0.45, hold=900, tp=80, sl=60, cool=120)
    add("v133_maj_a", "v133_ext", "majors", "fast", min_conf=0.25, hold=120, tp=20, sl=20, cool=30, flip=1)
    add("v133_alts_a", "v133_ext", "alts", min_conf=0.25, hold=300, tp=45, sl=40, cool=60)
    add("v133_conf50", "v133_ext", "all", min_conf=0.50, hold=420, tp=55, sl=45, cool=60)
    add("v133_conf70", "v133_ext", "all", min_conf=0.70, hold=600, tp=70, sl=55, cool=90)
    add("v133_zone_a", "v133_ext", "all", min_conf=0.15, hold=300, tp=45, sl=40, cool=60,
        sources="prism,ult_cluster,ult_ltzone,key_levels")
    add("v133_zone_b", "v133_ext", "majors", "slow", min_conf=0.15, hold=900, tp=80, sl=60, cool=120,
        sources="prism,ult_cluster,ult_ltzone,key_levels")
    add("v133_echo_a", "v133_ext", "all", min_conf=0.10, hold=600, tp=60, sl=50, cool=90,
        sources="echo")
    add("v133_flow_a", "v133_ext", "all", "fast", min_conf=0.10, hold=180, tp=30, sl=30, cool=30,
        sources="ult_beam,pandora,liner,ob_walls")
    add("v133_cloud_a", "v133_ext", "all", min_conf=0.10, hold=420, tp=50, sl=45, cool=60,
        sources="ult_cloud,bb_multi")

    # --- V133 group-3 (data-type) feed: liq / bubble / vp / delta / cvd --------
    # v133_feeder.py computes these from the public liquidation recorder and the
    # official trade archive / live taker flow (feedrec + flowbackfill).  Each
    # source is subscribed on its own so the arena can price them separately and
    # in combination.
    add("v133_liq_a", "v133_ext_src", "all", min_conf=0.05, hold=600, tp=60, sl=50, cool=90,
        sources="liq")
    add("v133_liq_maj", "v133_ext_src", "majors", "slow", min_conf=0.05, hold=900, tp=80, sl=60,
        sources="liq")
    add("v133_bubble_a", "v133_ext_src", "all", min_conf=0.08, hold=300, tp=40, sl=35, cool=45,
        sources="bubble")
    add("v133_bubble_alts", "v133_ext_src", "alts", min_conf=0.05, hold=420, tp=50, sl=40, cool=60,
        sources="bubble")
    add("v133_vp_a", "v133_ext_src", "all", min_conf=0.10, hold=600, tp=55, sl=45, cool=60,
        sources="vp")
    add("v133_delta_a", "v133_ext_src", "all", "fast", min_conf=0.05, hold=180, tp=30, sl=30, cool=30,
        flip=1, sources="delta")
    add("v133_cvd_a", "v133_ext_src", "all", min_conf=0.08, hold=420, tp=45, sl=40, cool=60,
        sources="cvd")
    add("v133_liq_vp_a", "v133_ext_src", "all", min_conf=0.12, hold=600, tp=60, sl=50, cool=90,
        sources="liq,vp")
    add("v133_bubble_vp_a", "v133_ext_src", "all", min_conf=0.12, hold=480, tp=50, sl=45, cool=60,
        sources="bubble,vp")
    add("v133_liq_delta_a", "v133_ext_src", "all", min_conf=0.10, hold=300, tp=40, sl=35, cool=45,
        sources="liq,delta")
    add("v133_flow3_a", "v133_ext_src", "all", min_conf=0.10, hold=300, tp=40, sl=35, cool=45,
        sources="bubble,delta,cvd")
    add("v133_new5_a", "v133_ext_src", "all", "slow", min_conf=0.12, hold=600, tp=60, sl=50, cool=90,
        sources="liq,bubble,vp,delta,cvd")
    add("v133_new5_maj", "v133_ext_src", "majors", "slow", min_conf=0.10, hold=900, tp=80, sl=60,
        sources="liq,bubble,vp,delta,cvd")
    # --- V133 g2 star/gate selectors: panterra (BTC 1m), atropos (5m), alt_hexagon ---
    add("v133_atropos_a", "v133_ext_src", "all", min_conf=0.10, hold=420, tp=45, sl=40, cool=60,
        sources="atropos")
    add("v133_atropos_maj", "v133_ext_src", "majors", min_conf=0.08, hold=600, tp=60, sl=50, cool=90,
        sources="atropos")
    add("v133_hex_a", "v133_ext_src", "all", "slow", min_conf=0.08, hold=900, tp=80, sl=60, cool=120,
        sources="alt_hexagon")
    add("v133_panterra_a", "v133_ext_src", "all", "fast", min_conf=0.10, hold=300, tp=30, sl=30, cool=45,
        sources="panterra")
    add("v133_star_a", "v133_ext_src", "all", min_conf=0.10, hold=420, tp=45, sl=40, cool=60,
        sources="atropos,panterra,alt_hexagon")
    add("v133_starflow_a", "v133_ext_src", "all", min_conf=0.12, hold=420, tp=45, sl=40, cool=60,
        sources="atropos,delta,vp")

    g.extend(new_family_genomes())
    g.extend(swing_genomes())
    return g


# ---------------------------------------------- 신규 5대 전략·로직 축 (2026-11-14)
# Seeds for the five axes the user selected.  They are part of default_genomes()
# so a fresh arena (or any restart) re-creates them, and each one is a distinct
# hypothesis that the 2-hour evolution can then mutate / cross.
#   축 1  v133_hybrid   V133 방향 게이트 × 내장 미시구조 타점
#   축 2  v133_ext_src mode=sequence / mode=veto (시간차 진입, 거부권)
#   축 3  pair_arb      50종목 페어 스프레드 Z-score 시장중립
#   축 4  whale_burst / vpin_tox / wall_pressure (체결·독성·호가벽)
#   축 5  v133_swing + swing_atr + funding_settle (1~12h, ATR 동적 손익절)
HYBRID_SEEDS = [
    # name, scope, entry family, grid params, dir gate
    ("v133_hyb_revert", "all", "revert_z", {"z_thr": 2.2, "t_imb": 0.0, "max_spread": 10.0},
     "ult_cloud,key_levels,echo", "quorum", 0.15),
    ("v133_hyb_liq", "all", "liq_fade", {"liq_min": 150000.0, "r_prev": 12.0, "t_imb": 0.0},
     "ult_cloud,key_levels,echo", "sum", 0.10),
    ("v133_hyb_imb", "alts", "imb_momo", {"t_imb": 0.22, "r_min": 8.0, "max_spread": 12.0},
     "ult_cloud,key_levels", "all", 0.12),
    ("v133_hyb_cvd", "all", "cvd_absorb", {"buy_ratio": 0.62, "r_max": 2.0, "t_imb": 0.0},
     "ult_cloud,prism,key_levels", "quorum", 0.15),
    ("v133_hyb_squeeze", "alts", "squeeze_break", {"vol_ratio_max": 0.85, "range_max": 28.0,
                                                    "pos_hi": 0.95},
     "ult_cloud,key_levels,echo", "sum", 0.10),
    ("v133_hyb_tight", "majors", "tight_spread", {"max_spread": 2.5, "t_imb_l1": 0.40,
                                                  "r_min": 3.0},
     "ult_cloud,key_levels,echo", "quorum", 0.18),
    ("v133_hyb_range", "alts", "range_break", {"vol_ratio_min": 1.5, "pos_hi": 0.95,
                                               "max_spread": 12.0},
     "prism,ult_beam,ult_cloud", "sum", 0.08),
    ("v133_hyb_momo1m", "all", "momo_1m", {"r60_min": 20.0, "vol_ratio_min": 1.2,
                                           "max_spread": 12.0},
     "ult_cloud,key_levels,echo", "quorum", 0.15),
]

SEQ_SEEDS = [
    # name, first (선행 트리거), confirm (후행 확인), window s, flip, sources, mode
    ("v133_seq_liq_delta", "liq", "delta,cvd", 120, 0, "delta,cvd"),
    ("v133_seq_bub_delta", "bubble", "delta,ob_walls", 180, 0, "delta,ob_walls"),
    ("v133_seq_atr_prz", "atropos", "prism,key_levels", 240, 0, "prism,key_levels"),
    ("v133_seq_ucl_delta", "ult_cluster", "delta,vp", 180, 0, "delta,vp"),
    ("v133_seq_liq_flip", "liq", "vp,key_levels", 120, 1, "vp,key_levels"),
    ("v133_seq_bub_beam", "bubble", "ult_beam,delta", 300, 0, "ult_beam,delta"),
]

VETO_SEEDS = [
    # name, main sources, veto sources, veto threshold
    ("v133_veto_delta_kl", "delta,key_levels", "cvd,ob_walls", 0.40),
    ("v133_veto_bb_uc", "bb_multi,ult_cloud", "delta", 0.50),
    ("v133_veto_vp_kl", "vp,key_levels", "liq,atropos", 0.30),
    ("v133_veto_flow", "delta,vp,cvd", "key_levels", 0.45),
    ("v133_veto_delta_uc", "delta,ult_cloud", "ob_walls,vp", 0.35),
]

PAIR_SEEDS = [
    # name, scope, pairs, timing, extra
    ("pair_arb_majors", "majors", "BTCUSDT-ETHUSDT,ETHUSDT-SOLUSDT,BTCUSDT-SOLUSDT",
     {"z_entry": 2.0, "z_exit": 0.3, "window_sec": 1800, "tp": 90, "sl": 90, "hold": 3600,
      "cool": 300, "min_corr": 0.70, "max_open_pairs": 1}),
    ("pair_arb_memes", "alts", "DOGEUSDT-1000PEPEUSDT,TRUMPUSDT-FARTCOINUSDT,USELESSUSDT-FARTCOINUSDT",
     {"z_entry": 2.2, "z_exit": 0.25, "window_sec": 1200, "tp": 120, "sl": 100, "hold": 1800,
      "cool": 240, "min_corr": 0.45, "max_open_pairs": 1}),
    ("pair_arb_l1", "alts", "SOLUSDT-AVAXUSDT,XRPUSDT-XLMUSDT,LTCUSDT-BCHUSDT,XMRUSDT-ZECUSDT",
     {"z_entry": 1.8, "z_exit": 0.2, "window_sec": 2400, "tp": 110, "sl": 90, "hold": 7200,
      "cool": 300, "min_corr": 0.40, "max_open_pairs": 2}),
    ("pair_arb_pool", "all",
     "BTCUSDT-ETHUSDT,ETHUSDT-SOLUSDT,SOLUSDT-AVAXUSDT,ARBUSDT-OPUSDT,DOGEUSDT-1000PEPEUSDT,"
     "XRPUSDT-XLMUSDT,LTCUSDT-BCHUSDT,AAVEUSDT-UNIUSDT,ONDOUSDT-ENAUSDT,XMRUSDT-ZECUSDT,"
     "NEARUSDT-TIAUSDT,ARBUSDT-ZROUSDT",
     {"z_entry": 2.5, "z_exit": 0.35, "window_sec": 1800, "tp": 100, "sl": 100, "hold": 3600,
      "cool": 300, "min_corr": 0.55, "max_open_pairs": 2}),
    ("pair_arb_tight", "all", "BTCUSDT-ETHUSDT,ETHUSDT-SOLUSDT,DOGEUSDT-1000PEPEUSDT,AAVEUSDT-UNIUSDT",
     {"z_entry": 1.6, "z_exit": 0.15, "window_sec": 3600, "tp": 60, "sl": 60, "hold": 5400,
      "cool": 300, "min_corr": 0.60, "max_open_pairs": 2}),
]


def new_family_genomes():
    """Seeds for the 5 new axes (whale/vpin/wall, pair, swing, funding, hybrid, gate)."""
    g = []

    def add(name, family, scope, timing="mid", **kw):
        g.append(_genome(name, family, scope, timing, **kw))

    # --- 축 4a: whale print bursts
    add("whale_burst_a", "whale_burst", "all", burst_min=2.0, w_net_min=0.35, r_min=6.0,
        max_spread=12.0, hold=180, tp=40, sl=30, cool=45)
    add("whale_burst_b", "whale_burst", "alts", "fast", burst_min=3.0, w_net_min=0.50, r_min=10.0,
        max_spread=15.0, tp=30, sl=25)
    add("whale_burst_c", "whale_burst", "majors", "slow", burst_min=1.5, w_net_min=0.25, r_min=3.0,
        max_spread=10.0, tp=80, sl=60)
    # --- 축 4b: VPIN toxicity
    add("vpin_tox_a", "vpin_tox", "all", vpin_min=0.25, vpin_ratio=1.10, delta_min=0.15,
        r_min=5.0, max_spread=12.0, hold=240, tp=45, sl=35, cool=60)
    add("vpin_tox_b", "vpin_tox", "alts", "fast", vpin_min=0.35, vpin_ratio=1.25,
        delta_min=0.25, r_min=8.0, max_spread=15.0, tp=35, sl=30)
    add("vpin_tox_fade", "vpin_tox", "all", vpin_min=0.30, vpin_ratio=1.00, delta_min=0.20,
        r_min=12.0, max_spread=15.0, fade=1, hold=300, tp=50, sl=45)
    # --- 축 4c: book walls
    add("wall_pressure_a", "wall_pressure", "all", wall_thr=0.40, surge_min=1.20,
        r_abs_max=15.0, wall_flip=0.25, r_min=4.0, max_spread=12.0, mode="absorb",
        hold=180, tp=35, sl=30)
    add("wall_pressure_b", "wall_pressure", "alts", "fast", wall_thr=0.55, surge_min=1.40,
        r_abs_max=20.0, wall_flip=0.20, r_min=5.0, max_spread=15.0, mode="pull")
    add("wall_pressure_c", "wall_pressure", "majors", "slow", wall_thr=0.30, surge_min=1.00,
        r_abs_max=12.0, wall_flip=0.30, r_min=3.0, max_spread=10.0, mode="both",
        tp=80, sl=60)

    # --- 축 5a: funding settlement windows (00/08/16 UTC)
    add("funding_settle_a", "funding_settle", "all", fund_thr=1.5, pre_min=30.0, post_min=10.0,
        r_min=6.0, max_spread=12.0, hold=1800, tp=60, sl=50, cool=300)
    add("funding_settle_b", "funding_settle", "alts", "slow", fund_thr=3.0, pre_min=60.0,
        post_min=20.0, r_min=10.0, max_spread=15.0, tp=90, sl=70, cool=600)

    # --- 축 5b: row-only ATR swing (V133 feed 없는 쪽)
    add("swing_atr_a", "swing_atr", "all", "swing", r_min=25.0, oi_min=0.05, vol_max=1.8,
        atr_min=5.0, max_spread=15.0, tp_atr=2.0, sl_atr=1.2, hold=7200, tp=160, sl=110)
    add("swing_atr_b", "swing_atr", "majors", "swing", r_min=15.0, oi_min=0.0, vol_max=2.0,
        atr_min=3.0, max_spread=10.0, tp_atr=2.5, sl_atr=1.5, hold=14400, tp=220, sl=150)
    add("swing_atr_c", "swing_atr", "alts", "swing", r_min=40.0, oi_min=0.10, vol_max=1.6,
        atr_min=8.0, max_spread=18.0, tp_atr=1.5, sl_atr=1.0, hold=3600, tp=130, sl=90)

    # --- 축 5c: V133 중장기 지표 + ATR 동적 손익절 (v133_swing, context family)
    add("v133_swing_mid", "v133_swing", "all", "swing", sources="ult_cloud,key_levels,bb_multi,vp",
        mode="quorum", min_conf=0.15, atr_src="atr_300s", tp_atr=2.0, sl_atr=1.2,
        hold=7200, tp=160, sl=110, cool=600)
    add("v133_swing_long", "v133_swing", "majors", "swing", sources="prism,ult_ltzone,ult_cloud",
        mode="all", min_conf=0.10, atr_src="atr_300s", tp_atr=2.5, sl_atr=1.5,
        hold=21600, tp=260, sl=180, cool=1800)
    add("v133_swing_cvd", "v133_swing", "all", "swing", sources="cvd,vp,key_levels", mode="sum",
        min_conf=0.12, atr_src="atr_60s", tp_atr=1.6, sl_atr=1.0, hold=3600, tp=130, sl=90,
        cool=600)

    # --- 축 3: 50종목 페어 트레이딩 (시장중립, 양다리 비용 24bps 차감)
    for name, scope, pairs, extra in PAIR_SEEDS:
        p = dict(TIMING_PRESETS["pair"])
        p.update({"scope": scope, "pairs": pairs, "cost_bps": config.PAIR_COST_BPS,
                  "min_edge_bps": config.MIN_EDGE_BPS})
        p.update(extra)
        g.append({"name": name, "family": "pair_arb", "params": p, "scope": scope})

    # --- 축 1: V133 방향 게이트 × 미시구조 진입
    for name, scope, entry, grid, dirs, dmode, dconf in HYBRID_SEEDS:
        p = dict(TIMING_PRESETS["mid"])
        p.update({"scope": scope, "entry": entry, "dir_sources": dirs, "dir_mode": dmode,
                  "dir_min_conf": dconf, "max_spread": grid.get("max_spread", 12.0),
                  "hold": 300, "tp": 45, "sl": 40, "cool": 60})
        p.update(grid)
        g.append({"name": name, "family": "v133_hybrid", "params": p, "scope": scope})

    # --- 축 2a: 순차 진입 (선행 트리거 -> 후행 확인)
    for name, first, confirm, window, flip, srcs in SEQ_SEEDS:
        p = dict(TIMING_PRESETS["mid"])
        p.update({"scope": "all", "mode": "sequence", "sources": srcs, "seq_first": first,
                  "seq_confirm": confirm, "seq_window_sec": window, "seq_flip": flip,
                  "min_conf": 0.15, "max_spread": 30.0, "hold": 420, "tp": 50, "sl": 45,
                  "cool": 90})
        g.append({"name": name, "family": "v133_ext_src", "params": p, "scope": "all"})

    # --- 축 2b: 거부권 게이팅 (주 지표 방향 + 거부권 지표가 반대면 차단)
    for name, srcs, vetoes, thr in VETO_SEEDS:
        p = dict(TIMING_PRESETS["mid"])
        p.update({"scope": "all", "mode": "veto", "sources": srcs, "veto_sources": vetoes,
                  "veto_thr": thr, "min_conf": 0.15, "max_spread": 30.0, "hold": 420,
                  "tp": 50, "sl": 45, "cool": 90})
        g.append({"name": name, "family": "v133_ext_src", "params": p, "scope": "all"})
    return g


# ------------------------------------------------- 스윙·중기 보유 시드 (2026-11-15)
# 지시: "단타 비중을 줄이고 포지션을 좀 들고가는 전략의 비중을 대폭 확대해줘".
# 실측에서 hold < 30 m 는 72 h 77,480 건 -11.40 bps, 30 m-2 h +71.10 bps,
# 2 h-12 h +126.29 bps 였다.  같은 재료를 30 m-12 h 보유로 쓰는 시드를
# 스윙 패밀리(swing_mtf / swing_flow / swing_break / v133_swing_mtf /
# swing_atr)와 V133 피드 스윙 버전(v133_ext_src, hold >= 30 m)으로 대량 편입한다.
# 모두 exit_levels 의 ATR 비례 동적 손익절을 쓰고, trail 을 켜서 이익 반납을 줄인다.
SWING_FEED_SEEDS = [
    # name, sources, mode, scope, hold, min_conf
    ("v133sw_kl_uc", "key_levels,ult_cloud", "all", "all", 7200, 0.25),
    ("v133sw_uc_vp", "ult_cloud,vp", "all", "majors", 14400, 0.20),
    ("v133sw_bb_kl", "bb_multi,key_levels", "all", "all", 7200, 0.25),
    ("v133sw_dl_kl_ow", "delta,key_levels,ob_walls", "all", "all", 10800, 0.28),
    ("v133sw_dl_uc_vp", "delta,ult_cloud,vp", "quorum", "alts", 7200, 0.22),
    ("v133sw_cvd_kl", "cvd,key_levels", "all", "all", 3600, 0.18),
    ("v133sw_liq_vp", "liq,vp", "sum", "all", 21600, 0.12),
    ("v133sw_bb_vp_kl", "bb_multi,vp,key_levels", "sum", "all", 7200, 0.15),
]

V133_SWING_MTF_SEEDS = [
    # name, sources, mode, scope, min_conf, trend_min, hold
    ("v133swmtf_uc_kl", "ult_cloud,key_levels,bb_multi,vp", "quorum", "all", 0.15, 0.20, 7200),
    ("v133swmtf_prz_ltz", "prism,ult_ltzone,ult_cloud", "all", "majors", 0.10, 0.30, 21600),
    ("v133swmtf_cvd_vp", "cvd,vp,key_levels", "sum", "all", 0.12, 0.10, 3600),
    ("v133swmtf_dl_ow", "delta,key_levels,ob_walls", "all", "alts", 0.20, 0.15, 10800),
    ("v133swmtf_liq_dl", "liq,delta,vp", "sum", "all", 0.10, 0.00, 14400),
    ("v133swmtf_bb_kl_vp", "bb_multi,key_levels,vp", "quorum", "all", 0.18, 0.25, 7200),
]


def swing_genomes():
    """스윙·중기 보유 시드 (~46): 30 m-12 h 보유, ATR 동적 손익절."""
    g = []

    def add(name, family, scope, timing="swing", **kw):
        g.append(_genome(name, family, scope, timing, **kw))

    # --- swing_mtf: 15 m/1 h/4 h 정렬 추세 안의 5 m 되돌림
    add("swing_mtf_a", "swing_mtf", "all", trend_min=0.5, n4_tol=0.5, pb_bps=8.0,
        flow_min=-0.25, atr_min=5.0, vol_max=2.0, max_spread=20.0, hold=7200,
        tp_atr=2.0, sl_atr=1.0, cool=600, trail=1, trail_give=45)
    add("swing_mtf_b", "swing_mtf", "majors", trend_min=0.4, n4_tol=0.4, pb_bps=5.0,
        flow_min=-0.30, atr_min=4.0, vol_max=1.8, max_spread=8.0, hold=3600,
        tp_atr=1.8, sl_atr=0.9, cool=300, trail=1, trail_give=30)
    add("swing_mtf_c", "swing_mtf", "alts", trend_min=0.7, n4_tol=0.8, pb_bps=12.0,
        flow_min=-0.20, atr_min=8.0, vol_max=2.2, max_spread=25.0, hold=14400,
        tp_atr=2.6, sl_atr=1.2, cool=900, trail=1, trail_give=60)
    add("swing_mtf_d", "swing_mtf", "all", trend_min=0.3, n4_tol=0.6, pb_bps=6.0,
        flow_min=0.0, atr_min=5.0, hold=10800, tp_atr=2.4, sl_atr=1.1, cool=600)
    add("swing_mtf_e", "swing_mtf", "majors", trend_min=0.8, n4_tol=1.0, pb_bps=10.0,
        flow_min=-0.15, atr_min=3.0, max_spread=6.0, hold=7200, tp_atr=2.2, sl_atr=1.0)
    add("swing_mtf_f", "swing_mtf", "alts", trend_min=0.6, n4_tol=0.7, pb_bps=15.0,
        flow_min=-0.10, atr_min=10.0, max_spread=28.0, hold=21600, tp_atr=3.0,
        sl_atr=1.5, cool=1800, trail=1, trail_give=80)
    # 30 분 보유 시드는 실측(12 h 리플레이)에서 수수료를 못 넘겨 1 시간으로 올렸다.
    add("swing_mtf_g", "swing_mtf", "all", trend_min=0.6, pb_bps=4.0, atr_min=6.0,
        hold=3600, tp_atr=1.7, sl_atr=0.9, cool=300, trail=1, trail_give=30)
    add("swing_mtf_h", "swing_mtf", "all", trend_min=0.25, pb_bps=8.0, flow_min=0.10,
        atr_min=5.0, hold=7200, tp_atr=2.0, sl_atr=1.0, cool=600)
    add("swing_mtf_i", "swing_mtf", "alts", trend_min=0.9, n4_tol=1.2, pb_bps=12.0,
        atr_min=8.0, max_spread=28.0, hold=43200, tp_atr=3.2, sl_atr=1.6, cool=3600,
        trail=1, trail_give=100)
    add("swing_mtf_j", "swing_mtf", "majors", trend_min=0.5, pb_bps=4.0, atr_min=6.0,
        max_spread=5.0, hold=7200, tp_atr=1.6, sl_atr=0.9, cool=600, trail=1, trail_give=35)

    # --- swing_flow: 1 h 추세 + 테이커 흐름·고래·호가벽·청산 확인
    add("swing_flow_a", "swing_flow", "all", trend_min=0.4, flow_min=0.05, whale_min=0.10,
        wall_gate=0.25, atr_min=5.0, max_spread=20.0, hold=7200, tp_atr=2.0, sl_atr=1.0,
        cool=600, trail=1, trail_give=45)
    add("swing_flow_b", "swing_flow", "majors", trend_min=0.3, flow_min=0.0, whale_min=0.05,
        wall_gate=0.15, atr_min=4.0, max_spread=8.0, hold=3600, tp_atr=1.7, sl_atr=0.85,
        cool=300)
    add("swing_flow_c", "swing_flow", "alts", trend_min=0.6, flow_min=0.10, whale_min=0.20,
        atr_min=8.0, max_spread=25.0, hold=14400, tp_atr=2.6, sl_atr=1.3, cool=900,
        trail=1, trail_give=60)
    add("swing_flow_d", "swing_flow", "all", trend_min=0.5, flow_min=0.08, whale_min=0.0,
        wall_gate=0.35, liq_min=200000.0, atr_min=6.0, hold=10800, tp_atr=2.4, sl_atr=1.1)
    add("swing_flow_e", "swing_flow", "majors", trend_min=0.5, flow_min=0.02, whale_min=0.0,
        liq_min=0.0, atr_min=3.0, max_spread=6.0, hold=7200, tp_atr=2.0, sl_atr=0.95)
    add("swing_flow_f", "swing_flow", "alts", trend_min=0.7, flow_min=0.12, whale_min=0.25,
        atr_min=9.0, max_spread=28.0, hold=21600, tp_atr=3.0, sl_atr=1.5, cool=1800,
        trail=1, trail_give=80)
    add("swing_flow_g", "swing_flow", "all", trend_min=0.4, flow_min=0.05, whale_min=0.15,
        atr_min=5.0, hold=3600, tp_atr=1.7, sl_atr=0.9, cool=300, trail=1, trail_give=30)
    add("swing_flow_h", "swing_flow", "all", trend_min=0.25, flow_min=0.03, whale_min=0.0,
        wall_gate=0.20, atr_min=5.0, hold=10800, tp_atr=2.2, sl_atr=1.05, cool=600)
    add("swing_flow_i", "swing_flow", "alts", trend_min=0.8, flow_min=0.15, atr_min=8.0,
        max_spread=25.0, hold=43200, tp_atr=3.4, sl_atr=1.7, cool=3600,
        trail=1, trail_give=100)
    add("swing_flow_j", "swing_flow", "majors", trend_min=0.35, flow_min=0.0, whale_min=0.10,
        atr_min=4.0, max_spread=7.0, hold=14400, tp_atr=2.4, sl_atr=1.2, cool=900)

    # --- swing_break: 1 h/4 h 레인지 돌파 + 흐름·거래량 확인
    add("swing_break_a", "swing_break", "all", pos_hi=0.92, pos4_min=0.55, vol_min=1.1,
        flow_min=0.05, max_ext=2.5, atr_min=5.0, max_spread=20.0, hold=7200, tp_atr=2.0,
        sl_atr=1.0, cool=600, trail=1, trail_give=45)
    add("swing_break_b", "swing_break", "majors", pos_hi=0.95, pos4_min=0.50, vol_min=1.0,
        flow_min=0.0, max_ext=2.0, atr_min=4.0, max_spread=8.0, hold=3600, tp_atr=1.6,
        sl_atr=0.8, cool=300)
    add("swing_break_c", "swing_break", "alts", pos_hi=0.90, pos4_min=0.60, vol_min=1.2,
        flow_min=0.10, max_ext=3.0, atr_min=8.0, max_spread=25.0, hold=14400, tp_atr=2.6,
        sl_atr=1.3, cool=900, trail=1, trail_give=60)
    add("swing_break_d", "swing_break", "all", pos_hi=0.97, pos4_min=0.70, vol_min=1.3,
        flow_min=0.08, max_ext=2.0, atr_min=10.0, hold=10800, tp_atr=2.4, sl_atr=1.1)
    add("swing_break_e", "swing_break", "all", pos_hi=0.85, pos4_min=0.45, vol_min=1.0,
        flow_min=0.05, max_ext=1.8, atr_min=6.0, hold=3600, tp_atr=1.6, sl_atr=0.85,
        cool=300, trail=1, trail_give=30)
    add("swing_break_f", "swing_break", "alts", pos_hi=0.93, pos4_min=0.65, vol_min=1.15,
        flow_min=0.12, max_ext=3.5, atr_min=7.0, max_spread=28.0, hold=21600, tp_atr=3.0,
        sl_atr=1.4, cool=1800)
    add("swing_break_g", "swing_break", "majors", pos_hi=0.90, pos4_min=0.55, vol_min=1.05,
        flow_min=0.05, max_ext=2.2, atr_min=3.0, max_spread=6.0, hold=7200, tp_atr=1.8,
        sl_atr=0.9, cool=600)
    add("swing_break_h", "swing_break", "all", pos_hi=0.92, pos4_min=0.50, vol_min=1.1,
        flow_min=0.05, max_ext=2.5, atr_min=6.0, hold=43200, tp_atr=3.2, sl_atr=1.6,
        cool=3600, trail=1, trail_give=100)

    # --- v133_swing_mtf: V133 방향 + 1 h/4 h 추세 정렬 (v133_bridge 가 등록)
    for name, srcs, mode, scope, conf, trend, hold in V133_SWING_MTF_SEEDS:
        add(name, "v133_swing_mtf", scope, sources=srcs, mode=mode, min_conf=conf,
            trend_min=trend, n4_tol=0.75 if hold <= 7200 else 1.2, atr_min=5.0,
            max_spread=30.0, hold=hold, tp_atr=2.2, sl_atr=1.05,
            cool=min(3600, max(300, hold // 4)), trail=1,
            trail_give=min(100, max(30, hold // 120)))

    # --- V133 피드 스윙 버전: 같은 표를 30 m-6 h 보유로 거래 (v133_ext_src)
    for name, srcs, mode, scope, hold, conf in SWING_FEED_SEEDS:
        p = dict(TIMING_PRESETS["swing"])
        p.update({"scope": scope, "sources": srcs, "mode": mode, "min_conf": conf,
                  "max_spread": 30.0, "hold": hold, "tp": 220, "sl": 150,
                  "cool": min(3600, max(300, hold // 4)), "trail": 1,
                  "trail_give": min(120, max(30, hold // 100)), "flip": 0})
        g.append({"name": name, "family": "v133_ext_src", "params": p, "scope": scope})

    # --- swing_atr 재설계본: 1 h 추세 정렬 + 5 m 되돌림, 손절은 목표의 75 % 이내
    add("swing_atr_d", "swing_atr", "all", "swing", trend_min=0.35, dip_min=6.0,
        r_min=0.0, oi_min=0.0, vol_max=2.0, atr_min=5.0, max_spread=18.0,
        tp_atr=2.0, sl_atr=1.0, hold=7200, cool=600, trail=1, trail_give=45)
    add("swing_atr_e", "swing_atr", "majors", "swing", trend_min=0.5, dip_min=4.0,
        r_min=0.0, oi_min=-0.2, vol_max=1.8, atr_min=4.0, max_spread=8.0,
        tp_atr=1.8, sl_atr=0.9, hold=3600, cool=300, trail=1, trail_give=30)
    add("swing_atr_f", "swing_atr", "alts", "swing", trend_min=0.3, dip_min=10.0,
        r_min=0.0, oi_min=0.0, vol_max=2.2, atr_min=8.0, max_spread=25.0,
        tp_atr=2.6, sl_atr=1.2, hold=14400, cool=900, trail=1, trail_give=60)
    add("swing_atr_g", "swing_atr", "all", "swing", trend_min=0.6, dip_min=8.0,
        r_min=0.0, oi_min=0.0, vol_max=2.0, atr_min=6.0, max_spread=20.0,
        tp_atr=2.4, sl_atr=1.1, hold=21600, cool=1800, trail=1, trail_give=80)
    return g


# --------------------------------------------- corrected-definition seeds (2026-11-21)
# Not part of default_genomes(): existing rows keep the definitions they were
# evolved on.  ``seed_new_strategies.py --corrected`` inserts these as candidates
# so the corrected definitions get their own lineage:
#   pair_ver 2  1:1 spread z-score + return correlation (C2), pairs="auto" (D7)
#   atr_ver 2   swing trend / ATR gates on the true hourly ATR ``atr_1h_bps`` (C6)
#   feed_ver 2  the feed genome's ``max_spread`` is a live gate (C9)
#   book_ver 2  best-level book columns (imb_*_v2, depth_*_v2) instead of the
#               farthest-ask ones (wave 3)
def corrected_genomes():
    out = []
    for name, scope, pairs, extra in PAIR_SEEDS:
        p = dict(TIMING_PRESETS["pair"])
        p.update({"scope": scope, "pairs": pairs, "cost_bps": config.PAIR_COST_BPS,
                  "min_edge_bps": config.MIN_EDGE_BPS, "pair_ver": 2})
        p.update(extra)
        # D7: no hand-picked list - the universe is chosen point-in-time
        p["pairs"] = "auto"
        # return correlations of 30 s returns sit well below level correlations
        p["min_corr"] = round(min(0.6, max(0.3, float(p.get("min_corr", 0.5)) - 0.15)), 2)
        enforce_exit_invariants(p, "pair_arb")
        out.append({"name": name + "_v2", "family": "pair_arb", "params": p, "scope": scope})
    for g in swing_genomes():
        if g["family"] not in ("swing_mtf", "swing_flow", "swing_break", "swing_atr",
                               "v133_swing_mtf"):
            continue
        p = dict(g["params"], atr_ver=2)
        enforce_exit_invariants(p, g["family"])
        out.append({"name": g["name"] + "_h1", "family": g["family"], "params": p,
                    "scope": g["scope"]})
    for name, srcs, mode, scope, hold, conf in SWING_FEED_SEEDS:
        p = dict(TIMING_PRESETS["swing"])
        p.update({"scope": scope, "sources": srcs, "mode": mode, "min_conf": conf,
                  "max_spread": 20.0, "hold": hold, "tp": 220, "sl": 150,
                  "cool": min(3600, max(300, hold // 4)), "trail": 1,
                  "trail_give": min(120, max(30, hold // 100)), "flip": 0, "feed_ver": 2})
        enforce_exit_invariants(p, "v133_ext_src")
        out.append({"name": name + "_f2", "family": "v133_ext_src", "params": p, "scope": scope})
    # wave 3: book_ver 2 (corrected best-level book columns) for every seed whose
    # signal reads imb_l1/l5/l25, depth_usd_25 or depth_surge (incl. hybrid entries)
    for g in default_genomes():
        if not book_cols_of(g["family"], g["params"]):
            continue
        p = dict(g["params"], book_ver=2)
        enforce_exit_invariants(p, g["family"])
        out.append({"name": g["name"] + "_b2", "family": g["family"], "params": p,
                    "scope": g["scope"]})
    return out


# ------------------------------------------- V133 simultaneous-entry combos
# Deterministic seed set of large-scale AND / QUORUM / SUM combinations over the
# 19 V133 indicators.  Each genome is a distinct hypothesis (which indicators
# must fire together, on which horizon and scope) and is inserted by
# ``seed_v133_combos.py`` as a `candidate` so the arena can price it live.
#
# Pair choice follows the feeder's own vote co-occurrence: key_levels/echo/
# ult_cloud vote on almost every cycle, delta/vp/ob_walls/bb_multi/cvd/ult_cluster/
# ult_ltzone on a meaningful share, while prism/pandora/ult_beam/liner/bubble/
# atropos/panterra/alt_hexagon only emit on rare pattern events (the brief's
# named pairs are kept anyway, they simply fire only when those stars trigger).
V133_ABBR = {
    "prism": "prz", "pandora": "pan", "ult_beam": "beam", "ult_cluster": "ucl",
    "ult_ltzone": "ltz", "liner": "lin", "bb_multi": "bb", "ult_cloud": "uc",
    "key_levels": "kl", "echo": "ec", "ob_walls": "ow", "liq": "liq",
    "bubble": "bub", "vp": "vp", "delta": "dl", "cvd": "cvd",
    "atropos": "atr", "panterra": "ptr", "alt_hexagon": "hex",
}

# 2-way strict AND: pairs that actually co-vote in the live feed (same-sign
# share from 1.5 h of published cycles in brackets in the comment).
V133_AND_PAIRS = [
    ("key_levels", "ult_cloud"),      # .98
    ("ult_cloud", "vp"),              # .96
    ("key_levels", "vp"),             # .94
    ("bb_multi", "ult_cloud"),        # .91
    ("bb_multi", "key_levels"),       # .90
    ("bb_multi", "vp"),               # .90
    ("bb_multi", "delta"),            # .72
    ("ob_walls", "vp"),               # .66
    ("ob_walls", "ult_ltzone"),       # .66
    ("key_levels", "ob_walls"),       # .61
    ("ult_cloud", "ob_walls"),        # .60
    ("ult_cluster", "echo"),          # .60
    ("delta", "ult_cloud"),           # .58
    ("delta", "key_levels"),          # .57
    ("delta", "vp"),                  # .57
    ("cvd", "echo"),                  # .56
    ("bb_multi", "ult_ltzone"),       # .55
    ("delta", "ult_ltzone"),          # .54
    ("cvd", "key_levels"),            # .51
    ("cvd", "delta"),                 # .51
    ("cvd", "ult_cloud"),             # .50
    ("delta", "ob_walls"),            # .48
    ("cvd", "vp"),                    # .48
    ("ob_walls", "ult_cluster"),      # .46
    ("ult_ltzone", "key_levels"),
    ("ult_ltzone", "ult_cloud"),
    ("ult_ltzone", "vp"),
    ("echo", "ob_walls"),
    ("echo", "ult_cloud"),
    ("echo", "delta"),
    ("echo", "vp"),
    # liq is a rare cascade event source: an AND with it means "only on a
    # liquidation cascade that also agrees with ..."
    ("liq", "vp"),
    ("liq", "delta"),
    ("liq", "ob_walls"),
    ("liq", "cvd"),
]

# The brief's named pairs whose trigger indicator is rare (fires only when the
# star/gate/pattern fires).  Kept for coverage; they stay quiet otherwise.
V133_AND_PAIRS_RARE = [
    ("atropos", "ult_beam"), ("atropos", "ult_cluster"), ("atropos", "prism"),
    ("atropos", "liq"), ("atropos", "vp"), ("ult_beam", "ult_cluster"),
    ("ult_beam", "prism"), ("ult_beam", "delta"), ("prism", "ult_cluster"),
    ("prism", "bb_multi"), ("panterra", "ult_beam"), ("alt_hexagon", "ult_cluster"),
    ("bubble", "vp"), ("bubble", "delta"), ("pandora", "ult_beam"),
]

# trigger + context + orderflow/structure triples that co-vote in practice
V133_AND_TRIPLES = [
    ("delta", "key_levels", "ob_walls"), ("delta", "ult_cloud", "vp"),
    ("delta", "key_levels", "vp"), ("delta", "ult_cloud", "bb_multi"),
    ("delta", "vp", "bb_multi"), ("delta", "key_levels", "bb_multi"),
    ("delta", "ob_walls", "vp"), ("delta", "ult_cloud", "ob_walls"),
    ("delta", "key_levels", "ult_ltzone"), ("delta", "bb_multi", "ult_ltzone"),
    ("cvd", "delta", "key_levels"), ("cvd", "delta", "ult_cloud"),
    ("cvd", "delta", "vp"), ("cvd", "key_levels", "vp"),
    ("cvd", "bb_multi", "key_levels"), ("cvd", "bb_multi", "ult_cloud"),
    ("cvd", "ob_walls", "key_levels"), ("bb_multi", "key_levels", "vp"),
    ("bb_multi", "ult_cloud", "vp"), ("bb_multi", "ob_walls", "key_levels"),
    ("bb_multi", "ob_walls", "vp"), ("bb_multi", "key_levels", "ult_ltzone"),
    ("ob_walls", "key_levels", "vp"), ("ob_walls", "ult_cloud", "vp"),
    ("ob_walls", "key_levels", "ult_ltzone"), ("ob_walls", "delta", "key_levels"),
    ("liq", "delta", "key_levels"), ("liq", "vp", "ult_cloud"),
    ("liq", "ob_walls", "key_levels"), ("liq", "delta", "vp"),
    ("ult_cluster", "echo", "key_levels"), ("ult_cluster", "ob_walls", "echo"),
    ("ult_ltzone", "ob_walls", "key_levels"), ("ult_ltzone", "bb_multi", "vp"),
    ("ult_ltzone", "echo", "key_levels"), ("echo", "ult_cloud", "vp"),
    ("echo", "key_levels", "vp"), ("echo", "delta", "vp"),
    ("echo", "bb_multi", "key_levels"), ("echo", "ob_walls", "vp"),
    # rare triggers as the entry star, with context + orderflow
    ("atropos", "delta", "key_levels"), ("ult_beam", "delta", "vp"),
    ("prism", "bb_multi", "ult_cloud"), ("pandora", "key_levels", "vp"),
    ("bubble", "delta", "vp"), ("atropos", "ult_cloud", "ob_walls"),
    ("ult_beam", "key_levels", "ob_walls"), ("prism", "vp", "ult_cloud"),
    ("alt_hexagon", "key_levels", "vp"), ("liner", "delta", "key_levels"),
]

V133_AND_QUADS = [
    ("delta", "key_levels", "ult_cloud", "vp"),
    ("delta", "key_levels", "ob_walls", "vp"),
    ("delta", "ult_cloud", "bb_multi", "vp"),
    ("key_levels", "ult_cloud", "bb_multi", "vp"),
    ("delta", "key_levels", "ult_cloud", "bb_multi"),
    ("cvd", "delta", "key_levels", "vp"),
    ("delta", "ob_walls", "key_levels", "vp"),
    ("key_levels", "ult_cloud", "ob_walls", "vp"),
    ("bb_multi", "key_levels", "ult_ltzone", "vp"),
    ("cvd", "bb_multi", "delta", "key_levels"),
]

# quorum sets: default min_agree = max(2, n-1) -> 2-of-3, 3-of-4, 3-of-5, 4-of-5
V133_QUORUM = [
    ("delta", "vp", "key_levels"), ("delta", "ob_walls", "ult_cloud"),
    ("delta", "bb_multi", "key_levels"), ("cvd", "delta", "key_levels"),
    ("bb_multi", "vp", "ult_cloud"), ("ob_walls", "vp", "ult_cloud"),
    ("liq", "delta", "vp"), ("ult_cluster", "ob_walls", "echo"),
    ("ult_ltzone", "ob_walls", "key_levels"), ("delta", "ult_ltzone", "vp"),
    ("echo", "delta", "key_levels"), ("bb_multi", "ob_walls", "delta"),
    ("cvd", "vp", "key_levels"), ("ob_walls", "key_levels", "ult_cloud"),
    ("echo", "ult_cloud", "vp"), ("delta", "key_levels", "ob_walls"),
    ("bb_multi", "delta", "ult_ltzone"), ("liq", "key_levels", "vp"),
    ("ult_cluster", "echo", "vp"), ("cvd", "ob_walls", "vp"),
    ("delta", "vp", "key_levels", "ult_cloud"),
    ("delta", "ob_walls", "vp", "ult_cloud"),
    ("cvd", "delta", "bb_multi", "key_levels"),
    ("bb_multi", "ob_walls", "vp", "delta"),
    ("delta", "key_levels", "ult_cloud", "ult_ltzone"),
    ("cvd", "delta", "key_levels", "vp"),
    ("bb_multi", "key_levels", "ult_cloud", "vp"),
    ("ob_walls", "delta", "key_levels", "ult_ltzone"),
    ("atropos", "delta", "key_levels", "vp"),
    ("ult_beam", "delta", "key_levels", "vp"),
    ("prism", "bb_multi", "vp", "ult_cloud"),
    ("delta", "vp", "key_levels", "ult_cloud", "bb_multi"),
    ("delta", "ob_walls", "key_levels", "ult_cloud", "vp"),
    ("cvd", "delta", "vp", "key_levels", "bb_multi"),
    ("liq", "delta", "vp", "key_levels"),
]

# explicit 2-of-4 / 2-of-5: tolerate two quiet indicators, still need two
V133_QUORUM_LOOSE = [
    ("delta", "vp", "key_levels", "ult_cloud"),
    ("delta", "ob_walls", "vp", "ult_cloud"),
    ("cvd", "delta", "bb_multi", "key_levels"),
    ("bb_multi", "ob_walls", "vp", "delta"),
    ("liq", "delta", "vp", "ob_walls"),
    ("ult_cluster", "ob_walls", "echo", "vp"),
    ("ult_ltzone", "ob_walls", "key_levels", "vp"),
    ("atropos", "ult_beam", "delta", "key_levels"),
    ("prism", "bubble", "vp", "delta"),
    ("delta", "vp", "key_levels", "ult_cloud", "bb_multi"),
]

# plain net-sum over several sources: the backward-compatible baseline
V133_SUM_SETS = [
    ("delta", "key_levels", "ob_walls"), ("delta", "vp", "ult_cloud"),
    ("bb_multi", "key_levels", "vp"), ("cvd", "delta", "vp"),
    ("liq", "vp", "ult_cloud"), ("delta", "bb_multi", "ob_walls", "key_levels"),
    ("atropos", "delta", "key_levels"), ("ult_beam", "delta", "vp"),
    ("prism", "bb_multi", "ult_cloud"), ("delta", "ult_cloud", "ob_walls", "vp"),
    ("key_levels", "ult_cloud", "vp"), ("echo", "delta", "vp"),
    ("ult_cluster", "ob_walls", "delta"), ("ult_ltzone", "vp", "delta"),
    ("cvd", "bb_multi", "key_levels", "vp"),
    ("delta", "vp", "key_levels", "ult_cloud", "bb_multi"),
]


def v133_combo_genomes():
    """~200 deterministic V133 AND / QUORUM / SUM combination genomes.

    Names are unique across the whole set (and disjoint from the 60 default
    genomes), scopes rotate all/majors/alts and horizons rotate fast/mid/slow so
    the arena measures each combination under several timing hypotheses.
    """
    out = []
    seen = set()
    profiles = ("fast", "mid", "slow")
    scopes = ("all", "majors", "alts")

    def add(prefix, srcs, mode, idx, **extra):
        srcs = list(dict.fromkeys(s for s in srcs if s in V133_ABBR))
        if len(srcs) < 2:
            return False
        name = prefix + "_" + "_".join(V133_ABBR[s] for s in srcs)
        if name in seen:
            return False
        seen.add(name)
        timing = profiles[(idx // 3) % 3]
        scope = scopes[idx % 3]
        base_conf = {"all": 0.30, "quorum": 0.32, "sum": 0.18}[mode]
        base_conf += 0.05 * max(0, len(srcs) - 2)
        p = dict(DEFAULT_TIMING)
        p.update(TIMING_PRESETS[timing])
        p.update({"sources": ",".join(srcs), "mode": mode,
                  "min_conf": round(base_conf, 2), "max_spread": 30.0, "scope": scope})
        if mode == "quorum" and prefix.startswith("v133q2"):
            p["min_agree"] = 2
        if idx % 5 == 2:
            p["flip"] = 1
        if idx % 7 == 3:
            p["trail"] = 1
        p.update(extra)
        out.append({"name": name, "family": "v133_ext_src", "params": p, "scope": scope})
        return True

    i = 0
    for pair in V133_AND_PAIRS:
        add("v133and2", pair, "all", i)
        i += 1
    for pair in V133_AND_PAIRS_RARE:
        add("v133and2r", pair, "all", i)
        i += 1
    for triple in V133_AND_TRIPLES:
        add("v133and3", triple, "all", i)
        i += 1
    for quad in V133_AND_QUADS:
        add("v133and4", quad, "all", i)
        i += 1
    for qs in V133_QUORUM:
        add("v133q", qs, "quorum", i)
        i += 1
    for qs in V133_QUORUM_LOOSE:
        add("v133q2of", qs, "quorum", i)
        i += 1
    for ss in V133_SUM_SETS:
        add("v133sum", ss, "sum", i)
        i += 1
    # second realisation of the strongest 2-way AND pairs on another horizon
    for j, pair in enumerate(V133_AND_PAIRS[:18]):
        add("v133and2b", pair, "all", i + 1 + j)
    i += 18
    # 6-source quorum and 2-way AND quorum hybrids
    for qs in [("delta", "vp", "key_levels", "ult_cloud", "bb_multi", "ob_walls"),
               ("cvd", "delta", "vp", "key_levels", "ult_ltzone", "ult_cloud")]:
        add("v133q6", qs, "quorum", i)
        i += 1
    for pair in [("delta", "ult_ltzone"), ("cvd", "ult_ltzone"), ("bb_multi", "cvd"),
                 ("ult_cluster", "delta"), ("liq", "ult_cloud"), ("liq", "bb_multi")]:
        add("v133q2", pair, "quorum", i)
        i += 1
    return out


def mutate(params, rng, family=None):
    """Perturb numeric params inside their grid (timing params too).

    Feed families also get combination operators on ``sources``/``mode``/
    ``min_agree``, so V133 simultaneous-entry combos can evolve (add / remove /
    swap one of the 19 indicators, toggle AND / QUORUM / SUM).
    """
    p = {k: v for k, v in params.items() if not str(k).startswith("_")}
    grid = PARAM_GRID.get(family or "", {})
    for k, (lo, hi) in grid.items():
        if k in p and rng.random() < 0.7:
            span = (hi - lo)
            p[k] = float(min(hi, max(lo, p[k] * (1.0 + rng.uniform(-0.35, 0.35)) + rng.uniform(-0.1, 0.1) * span)))
            if isinstance(lo, int) and isinstance(hi, int):
                p[k] = int(round(p[k]))
    for k, (lo, hi) in timing_limits(family, params=p).items():
        if rng.random() < 0.5:
            p[k] = float(min(hi, max(lo, p.get(k, 300) * (1.0 + rng.uniform(-0.3, 0.3)))))
            if k in ("hold", "cool", "trail_give"):
                p[k] = int(round(p[k] / 5.0) * 5)
    if family in DYNAMIC_EXIT_FAMILIES:
        for k, (lo, hi) in (("tp_atr", (0.6, 4.5)), ("sl_atr", (0.4, 3.0))):
            if rng.random() < 0.6:
                p[k] = round(min(hi, max(lo, float(p.get(k, 2.0)) * (1.0 + rng.uniform(-0.3, 0.3)))), 2)
    if family not in PAIR_FAMILIES:          # PairRunner has no flip/trail: dead genes
        if rng.random() < 0.2:
            p["flip"] = 1 - int(p.get("flip", 0))
        if rng.random() < 0.2:
            p["trail"] = 1 - int(p.get("trail", 0))
    if family in FEED_FAMILIES:
        _mutate_feed_combo(p, rng)
    elif family in CONTEXT_FAMILIES:
        if family == "v133_hybrid":
            _mutate_dir_combo(p, rng)
        else:
            _mutate_feed_combo(p, rng)
        _mutate_seq_keys(p, rng)
    if family in PAIR_FAMILIES:
        _mutate_pairs(p, rng)
    # FROZEN_KEYS (cost_bps / min_edge_bps) are in no mutation grid, so mutate
    # copies them unchanged; crossover/_light_mutate exclude them via _NO_BLEND.
    enforce_exit_invariants(p, family)
    if family:
        p["_family"] = family
    return p


def _mutate_pairs(p, rng):
    """Swap one pair of a pair-arb genome for another liquid candidate."""
    if pair_is_auto(p):
        return                      # D7: the auto universe is not a list to edit
    pool = [x for x in getattr(config, "PAIR_CANDIDATES", ()) if x]
    cur = [s.strip() for s in str(p.get("pairs") or "").split(",") if s.strip()]
    r = rng.random()
    if r < 0.30 and len(cur) > 1:
        cur.remove(rng.choice(cur))
    elif r < 0.75 and pool:
        extra = [x for x in pool if x not in cur]
        if extra:
            cur.append(rng.choice(extra))
    elif cur and pool:
        cur[rng.randrange(len(cur))] = rng.choice(pool)
    if len(cur) > 10:
        rng.shuffle(cur)
        cur = cur[:10]
    if cur:
        p["pairs"] = ",".join(dict.fromkeys(cur))


def _pick_sources(p, key, universe, rng, allow_empty=True):
    """Mutate one comma-separated source list parameter in place."""
    srcs = [s.strip() for s in str(p.get(key) or "").split(",") if s.strip()]
    srcs = [s for s in srcs if s in universe]
    r = rng.random()
    if not srcs:
        srcs = [rng.choice(universe)]
    elif r < 0.30:
        if len(srcs) > 1:
            srcs.remove(rng.choice(srcs))
    elif r < 0.72:
        pool = [s for s in universe if s not in srcs]
        if pool:
            srcs.append(rng.choice(pool))
    else:
        pool = [s for s in universe if s not in srcs]
        if pool:
            srcs[rng.randrange(len(srcs))] = rng.choice(pool)
    if len(srcs) > 5:
        rng.shuffle(srcs)
        srcs = srcs[:5]
    if not srcs and not allow_empty:
        srcs = [rng.choice(universe)]
    if srcs:
        p[key] = ",".join(sorted(set(srcs)))
    return srcs


def _mutate_dir_combo(p, rng):
    """Direction-gate mutation for a context family (dir_sources / dir_mode / min_conf)."""
    universe = list(getattr(config, "V133_SOURCES", ())) or ["echo", "ult_cloud"]
    dirs = list(getattr(config, "V133_DIR_SOURCES", ())) or universe
    if p.get("dir_sources") or rng.random() < 0.5:
        _pick_sources(p, "dir_sources", dirs, rng)
    if rng.random() < 0.30:
        p["dir_mode"] = rng.choice(["all", "quorum", "sum"])
    if rng.random() < 0.40:
        p["dir_min_conf"] = round(rng.uniform(0.0, 0.45), 2)
    if p.get("sources"):
        _pick_sources(p, "sources", universe, rng)
    if (p.get("mode") or p.get("dir_mode")) == "veto":
        if rng.random() < 0.4 or not p.get("veto_sources"):
            _pick_sources(p, "veto_sources", universe, rng)


def _mutate_seq_keys(p, rng):
    """Sequence/veto gating parameters for a strategy that carries them."""
    if "seq_window_sec" in p and rng.random() < 0.5:
        p["seq_window_sec"] = int(min(600, max(30, float(p.get("seq_window_sec", 180)) *
                                                (1.0 + rng.uniform(-0.3, 0.3)))))
    if "seq_flip" in p and rng.random() < 0.2:
        p["seq_flip"] = 1 - int(p.get("seq_flip", 0) or 0)
    if "veto_thr" in p and rng.random() < 0.4:
        p["veto_thr"] = round(min(0.9, max(0.1, float(p.get("veto_thr", 0.4)) *
                                          (1.0 + rng.uniform(-0.3, 0.3)))), 2)
    if "veto_sources" in p and rng.random() < 0.35:
        universe = list(getattr(config, "V133_SOURCES", ())) or ["echo"]
        _pick_sources(p, "veto_sources", universe, rng)


def _mutate_feed_combo(p, rng):
    """Combination-level mutation for a feed strategy (sources / mode / gating)."""
    universe = list(getattr(config, "V133_SOURCES", ())) or ["echo", "ult_cloud"]
    srcs = [s.strip() for s in str(p.get("sources") or "").split(",") if s.strip()]
    srcs = [s for s in srcs if s in universe]
    r = rng.random()
    if not srcs:
        srcs = [rng.choice(universe)]
    elif r < 0.35:
        if len(srcs) > 1:
            srcs.remove(rng.choice(srcs))
    elif r < 0.78:
        pool = [s for s in universe if s not in srcs]
        if pool:
            srcs.append(rng.choice(pool))
    else:
        pool = [s for s in universe if s not in srcs]
        if pool:
            srcs[rng.randrange(len(srcs))] = rng.choice(pool)
    if len(srcs) > 5:
        rng.shuffle(srcs)
        srcs = srcs[:5]
    p["sources"] = ",".join(sorted(set(srcs)))
    if len(srcs) >= 2 and rng.random() < 0.3:
        p["mode"] = rng.choice(["all", "quorum", "quorum", "sum", "sequence", "veto"])
    elif len(srcs) < 2:
        p["mode"] = "sum"
    mode = p.get("mode") or "sum"
    if mode == "quorum":
        if len(srcs) >= 3 and rng.random() < 0.5:
            p["min_agree"] = int(max(2, len(srcs) - 1))
        else:
            p.pop("min_agree", None)
    else:
        p.pop("min_agree", None)
    if mode == "all" and rng.random() < 0.25:
        p["min_vote"] = round(rng.uniform(0.0, 0.3), 2)
    elif mode != "all":
        p.pop("min_vote", None)
    if mode == "sequence":
        # a sequence needs a prior trigger group and a later confirmation group;
        # both are drawn from the same 19-indicator universe (and may overlap the
        # base ``sources``, which still select the confirmation side).
        _pick_sources(p, "seq_first", universe, rng, allow_empty=False)
        if not p.get("seq_confirm"):
            p["seq_confirm"] = p.get("sources") or rng.choice(universe)
        if rng.random() < 0.5:
            p["seq_window_sec"] = int(rng.choice([60, 90, 120, 180, 240, 300]))
        if rng.random() < 0.25:
            p["seq_flip"] = 1 - int(p.get("seq_flip", 0) or 0)
    else:
        p.pop("seq_first", None)
        p.pop("seq_confirm", None)
        p.pop("seq_window_sec", None)
        p.pop("seq_flip", None)
    if mode == "veto":
        if not p.get("veto_sources") or rng.random() < 0.4:
            _pick_sources(p, "veto_sources", universe, rng, allow_empty=False)
        if rng.random() < 0.5:
            p["veto_thr"] = round(rng.uniform(0.2, 0.7), 2)
    else:
        p.pop("veto_sources", None)
        p.pop("veto_thr", None)
    if rng.random() < 0.4:
        p["min_conf"] = round(rng.uniform(0.0, 0.45), 2)


# --------------------------------------------------------- 2-parent crossover
# ``mutate`` above walks one parent's genome.  ``crossover`` builds a child from
# two parents, so a cycle can recombine improvements discovered separately (a
# good horizon from A with a good entry gate from B) instead of waiting for one
# lineage to find both.  The child is always a valid genome of a single family:
# two parents are crossed only when they belong to the same family, or when both
# are V133 feed families (``v133_ext`` / ``v133_ext_src`` share one signal
# function, grid and ``sources``/``mode`` semantics).  Otherwise ``None`` is
# returned and the caller uses another pair.

CROSSOVER_TIMING_LIMITS = {
    "hold": (60, 1800), "tp": (15, 200), "sl": (15, 200),
    "cool": (5, 300), "trail_give": (5, 60),
}
_CROSSOVER_TIMING = ("hold", "tp", "sl", "cool", "trail_give")
_CROSSOVER_FLAGS = ("flip", "trail")
_FEED_ONLY_KEYS = ("sources", "mode", "min_agree", "min_vote")
_SCOPES = ("all", "majors", "alts")


def _cross_clean(params):
    """Parent params without the private per-process cache keys (``_v133srcs``)."""
    if not isinstance(params, dict):
        return None
    return {k: v for k, v in params.items() if not str(k).startswith("_")}


def _cross_genome(parent):
    """-> (params without private keys, declared family).

    Accepts a params dict (a ``_family`` tag written by ``mutate``/``crossover``
    is honoured) or a strategy record (``{"name", "family", "params", ...}``).
    """
    if not isinstance(parent, dict):
        return None, None
    if isinstance(parent.get("params"), dict):
        p, fam = parent["params"], parent.get("family")
    else:
        p, fam = parent, None
    if not fam and isinstance(p, dict):
        fam = p.get("_family")
    return _cross_clean(p), fam


def _cross_float(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def _cross_blend(va, vb, rng, lo=None, hi=None):
    """Mid-parent value by default, sometimes one parent's own value.

    A grid bound is widened to cover both parents, so a parameter that lives
    outside its nominal grid in the seed set (e.g. ``max_spread=30``) is never
    pulled out of the range its parents actually use.
    """
    r = rng.random()
    if r < 0.60:
        v = va + (vb - va) * rng.uniform(0.25, 0.75)
    elif r < 0.80:
        v = va
    else:
        v = vb
    if lo is not None and hi is not None:
        v = min(max(hi, va, vb), max(min(lo, va, vb), v))
    return v


def _cross_timing(out, a, b, regime, rng, family=None):
    """Horizon params (hold/tp/sl/cool/trail_give) as one coherent regime.

    The whole preset comes from one parent: a parameter-by-parameter mix would
    put a 900 s hold on a 20 bps take-profit, which is a genome neither parent
    proposed.  A quarter of the children instead scale the whole horizon toward
    the other parent's, so a cross can still move it while keeping hold/tp/sl
    in proportion.  Limits follow the family, so a swing child keeps a 1-12 h
    horizon while a microstructure child stays inside its 30 min grid.
    """
    other = b if regime is a else a
    limits = timing_limits(family, params=regime)
    scale = 1.0
    if rng.random() < 0.25:
        base_hold = _cross_float(regime.get("hold"))
        other_hold = _cross_float(other.get("hold"))
        if base_hold and other_hold:
            target = min(2.5, max(0.4, other_hold / base_hold))
            scale = 1.0 + (target - 1.0) * rng.uniform(0.15, 0.5)
    for k in _CROSSOVER_TIMING:
        v = _cross_float(regime.get(k))
        if v is None:
            v = _cross_float(other.get(k))
        if v is None:
            continue
        lo, hi = limits[k]
        v = min(hi, max(lo, v * scale))
        out[k] = int(round(v / 5.0) * 5) if k in ("hold", "cool", "trail_give") else round(v, 2)


def _cross_grid(out, a, b, rng, family):
    """Family-specific numeric parameters, blended inside their grid."""
    for k, (lo, hi) in PARAM_GRID.get(family or "", {}).items():
        va, vb = _cross_float(a.get(k)), _cross_float(b.get(k))
        if va is None and vb is None:
            continue
        if va is None or vb is None:
            v = va if vb is None else vb
        else:
            v = _cross_blend(va, vb, rng, float(lo), float(hi))
        if isinstance(lo, int) and isinstance(hi, int):
            out[k] = int(round(v))
        else:
            out[k] = round(float(v), 4)


def _cross_flags_scope(out, a, b, rng):
    """Boolean exit flags from either parent; scope from either parent."""
    for k in _CROSSOVER_FLAGS:
        va = 1 if a.get(k) else 0
        vb = 1 if b.get(k) else 0
        v = va if rng.random() < 0.5 else vb
        if rng.random() < 0.08:                     # light mutation of the flag
            v = 1 - v
        out[k] = v
    scopes = [s for s in (a.get("scope"), b.get("scope")) if s in _SCOPES]
    if scopes and rng.random() < 0.90:
        out["scope"] = rng.choice(scopes)
    else:
        out["scope"] = rng.choice(_SCOPES)


def _src_list(p, universe):
    raw = p.get("sources") or ""
    items = raw if isinstance(raw, (list, tuple, set)) else str(raw).split(",")
    out = []
    for x in items:
        s = str(x).strip()
        if s and s in universe and s not in out:
            out.append(s)
    return out


def _cross_sources(sa, sb, rng, universe):
    """1-2 indicators from A plus 1-2 from B (else a subset of their union)."""
    def pick(pool, k):
        return rng.sample(list(pool), min(max(1, k), len(pool))) if pool else []

    if sa and sb and rng.random() < 0.65:
        take = pick(sa, rng.randint(1, min(2, len(sa)))) + \
               pick(sb, rng.randint(1, min(2, len(sb))))
    elif sa or sb:
        union = list(dict.fromkeys(sa + sb))
        take = pick(union, rng.randint(1, min(4, len(union))))
    else:                                           # both parents were aggregate feed genomes
        take = pick(list(universe), rng.randint(2, 3))
    srcs = list(dict.fromkeys(take))                # no duplicate names, ever
    if len(srcs) < 2 and rng.random() < 0.75:       # a 1-source AND/quorum is degenerate
        extra = [s for s in universe if s not in srcs]
        if extra:
            srcs.append(rng.choice(extra))
    if len(srcs) > 5:
        srcs = rng.sample(srcs, 5)
    return sorted(srcs)


def _cross_feed_gates(out, a, b, rng, n_src):
    """mode / min_conf / min_agree / min_vote for a recombined feed strategy."""
    modes = [m for m in (a.get("mode"), b.get("mode")) if m in ("sum", "all", "quorum")]
    if modes and rng.random() < 0.85:
        mode = rng.choice(modes)
    else:                                           # exploration: a mode neither parent used
        mode = rng.choice(("all", "quorum", "quorum", "sum"))
    if n_src < 2:
        mode = "sum"                                # match _mutate_feed_combo's rule
    out["mode"] = mode

    ca, cb = _cross_float(a.get("min_conf")), _cross_float(b.get("min_conf"))
    if ca is not None and cb is not None:
        conf = _cross_blend(ca, cb, rng, 0.0, 0.95)
    else:
        conf = ca if cb is None else cb
    if conf is None:
        conf = rng.uniform(0.05, 0.40)
    out["min_conf"] = round(min(0.95, max(0.0, conf)), 2)

    if mode == "quorum":
        vals = [int(v) for v in (a.get("min_agree"), b.get("min_agree"))
                if isinstance(v, (int, float)) and not isinstance(v, bool)]
        agree = rng.choice(vals) if vals else max(2, n_src - 1)
        out["min_agree"] = int(min(n_src, max(2, agree)))
        out.pop("min_vote", None)
    elif mode == "all":
        out.pop("min_agree", None)
        mv = [float(v) for v in (a.get("min_vote"), b.get("min_vote")) if _cross_float(v) is not None]
        if mv:
            out["min_vote"] = round(min(1.0, max(0.0, rng.choice(mv))), 2)
        elif rng.random() < 0.25:
            out["min_vote"] = round(rng.uniform(0.0, 0.30), 2)
    else:
        out.pop("min_agree", None)
        out.pop("min_vote", None)


# disc_rule: ``norm[symbol]`` is a positional list of (center, scale) for each
# entry of ``feats`` - the three keys are one gene and always come from one parent (C11).
_RULE_BLOCK = ("feats", "norm", "bias", "discover")
_NO_BLEND = set(FROZEN_KEYS) | set(VERSION_KEYS) | set(_RULE_BLOCK) | {"trail_act"}


def _cross_frozen(out, a, b):
    """Cost-model keys: the stricter (larger) of the parents', never blended."""
    for k in FROZEN_KEYS:
        vals = [v for v in (_cross_float(a.get(k)), _cross_float(b.get(k))) if v is not None]
        if vals:
            out[k] = max(vals)


def _cross_versions(out, a, b):
    for k in VERSION_KEYS:
        if k in a:
            out[k] = a[k]
        elif k in b:
            out[k] = b[k]


def _versions_match(a, b):
    """Parents on different definitions (pair z, ATR scale, ...) do not interbreed."""
    return all(_ver(a, k) == _ver(b, k) for k in VERSION_KEYS)


def _crossover_numeric(pa, pb, rng, family):
    """Microstructure parents: blend numeric parameters, inherit the horizon."""
    a, b = pa, pb
    regime = a if rng.random() < 0.5 else b
    out = {}
    _cross_timing(out, a, b, regime, rng, family)
    _cross_grid(out, a, b, rng, family)
    _cross_flags_scope(out, a, b, rng)
    if family in PAIR_FAMILIES:
        out["pairs"] = _cross_pair_list(a, b, rng)
    if any(k in a or k in b for k in _RULE_BLOCK):
        donor = a if rng.random() < 0.5 else b
        if not any(k in donor for k in _RULE_BLOCK):
            donor = b if donor is a else a
        for k in _RULE_BLOCK:
            if k in donor:
                out[k] = donor[k]
    _cross_frozen(out, a, b)
    _cross_versions(out, a, b)
    handled = set(out) | set(_CROSSOVER_TIMING) | set(_CROSSOVER_FLAGS) |         {"scope"} | set(_FEED_ONLY_KEYS) | _NO_BLEND
    for k in sorted(set(a) | set(b)):               # anything a plugin family carries
        if k in handled:
            continue
        va, vb = _cross_float(a.get(k)), _cross_float(b.get(k))
        if va is not None and vb is not None:
            v = _cross_blend(va, vb, rng)
            both_int = isinstance(a.get(k), int) and isinstance(b.get(k), int)
            out[k] = int(round(v)) if both_int else round(float(v), 4)
        else:
            src = a if rng.random() < 0.5 else b
            if k in src:
                out[k] = src[k]
    return out


def _crossover_feed(pa, pb, rng, family):
    """V133 feed parents: recombine ``sources`` plus mode/gating and horizon."""
    a, b = pa, pb
    universe = list(getattr(config, "V133_SOURCES", ())) or ["echo", "ult_cloud"]
    srcs = _cross_sources(_src_list(a, universe), _src_list(b, universe), rng, universe)
    out = {"sources": ",".join(srcs)}
    regime = a if rng.random() < 0.5 else b
    _cross_timing(out, a, b, regime, rng, family)
    _cross_feed_gates(out, a, b, rng, len(srcs))
    _cross_flags_scope(out, a, b, rng)
    va, vb = _cross_float(a.get("max_spread")), _cross_float(b.get("max_spread"))
    if va is not None or vb is not None:
        if va is not None and vb is not None:
            out["max_spread"] = round(_cross_blend(va, vb, rng, 2.0, 60.0), 2)
        else:
            out["max_spread"] = round(float(va if vb is None else vb), 2)
    return out


def _cross_pair_list(a, b, rng):
    """Pair genomes: keep a pair from each parent (or take the parent with more)."""
    def lst(p):
        raw = p.get("pairs")
        items = list(raw) if isinstance(raw, (list, tuple, set)) else str(raw or "").split(",")
        return [str(x).strip() for x in items if str(x).strip()]
    la, lb = lst(a), lst(b)
    if not la and not lb:
        return ""
    take = []
    for pool in (la, lb):
        if pool:
            take.extend(rng.sample(pool, min(len(pool), rng.randint(1, max(1, min(4, len(pool)))))))
    take = list(dict.fromkeys(take))
    if len(take) > 8:
        take = rng.sample(take, 8)
    return ",".join(take)


def _crossover_feedctx(pa, pb, rng, family):
    """v133_swing / v133_swing_mtf (C10): feed sources + gates + the family's own grid.

    The old path ran these through the hybrid recipe: it only blended the hybrid
    grid, so ``trend_min`` / ``n4_tol`` / ``atr_min`` of ``v133_swing_mtf`` (and
    its ``tp_atr`` / ``sl_atr``) were dropped - the child silently lost its trend
    filter - ``mode`` was never carried, and a junk ``entry`` / ``dir_*`` gate
    was invented.  Now: sources and mode/min_conf/min_agree/min_vote as for the
    feed families, the family grid blended inside its bounds, ATR exit keys and
    any other numeric gene both parents carry blended, versions inherited.
    """
    a, b = pa, pb
    universe = list(getattr(config, "V133_SOURCES", ())) or ["echo", "ult_cloud"]
    out = {}
    sa, sb = _src_list(a, universe), _src_list(b, universe)
    srcs = _cross_sources(sa, sb, rng, universe) if (sa or sb) else []
    if srcs:
        out["sources"] = ",".join(srcs)
    regime = a if rng.random() < 0.5 else b
    _cross_timing(out, a, b, regime, rng, family)
    _cross_feed_gates(out, a, b, rng, len(srcs) if srcs else 0)
    if not srcs:
        out.pop("mode", None)                       # aggregate feed genome stays aggregate
    _cross_flags_scope(out, a, b, rng)
    _cross_grid(out, a, b, rng, family)
    for k in ("tp_atr", "sl_atr"):
        va, vb = _cross_float(a.get(k)), _cross_float(b.get(k))
        if va is not None and vb is not None:
            out[k] = round(_cross_blend(va, vb, rng, 0.4, 4.5), 2)
        elif va is not None or vb is not None:
            out[k] = round(float(va if vb is None else vb), 2)
    if a.get("atr_src") or b.get("atr_src"):
        out["atr_src"] = rng.choice([x for x in (a.get("atr_src"), b.get("atr_src")) if x])
    _cross_frozen(out, a, b)
    _cross_versions(out, a, b)
    skip = set(out) | set(_CROSSOVER_TIMING) | set(_CROSSOVER_FLAGS) | {"scope"} |         set(_FEED_ONLY_KEYS) | _NO_BLEND | {"min_conf", "entry", "dir_sources", "dir_mode",
                                           "dir_min_conf", "seq_first", "seq_confirm",
                                           "seq_window_sec", "seq_flip", "veto_sources",
                                           "veto_thr", "veto_sum"}
    for k in sorted(set(a) | set(b)):
        if k in skip:
            continue
        va, vb = _cross_float(a.get(k)), _cross_float(b.get(k))
        if va is not None and vb is not None:
            out[k] = round(_cross_blend(va, vb, rng), 4)
        elif va is not None or vb is not None:
            out[k] = round(float(va if vb is None else vb), 4)
    return out


def _crossover_context(pa, pb, rng, family):
    """Context families (v133_hybrid / v133_swing): direction gate from the V133
    feed + the row-side family parameters, recombined inside their own grids.

    A hybrid's ``entry`` names a microstructure family, and each entry family has
    its own threshold keys.  Two hybrids with different entries can still cross:
    the child takes one parent's entry *with that parent's thresholds* (a child is
    then a valid genome of a real entry family) and recombines the direction gate
    and horizon from both parents.
    """
    if family != "v133_hybrid":
        return _crossover_feedctx(pa, pb, rng, family)
    a, b = pa, pb
    universe = list(getattr(config, "V133_SOURCES", ())) or ["echo", "ult_cloud"]
    dirs = list(getattr(config, "V133_DIR_SOURCES", ())) or universe
    out = {}
    da = _src_list(a, dirs) or _src_list(a, universe)
    db = _src_list(b, dirs) or _src_list(b, universe)
    if da or db:
        out["dir_sources"] = ",".join(_cross_sources(da, db, rng, dirs))
    modes = [m for m in (a.get("dir_mode"), b.get("dir_mode")) if m in ("sum", "all", "quorum")]
    out["dir_mode"] = rng.choice(modes) \
        if modes and rng.random() < 0.85 else rng.choice(("all", "quorum", "quorum", "sum"))
    ca, cb = _cross_float(a.get("dir_min_conf")), _cross_float(b.get("dir_min_conf"))
    if ca is not None and cb is not None:
        out["dir_min_conf"] = round(_cross_blend(ca, cb, rng, 0.0, 0.9), 2)
    else:
        c = ca if cb is None else cb
        out["dir_min_conf"] = round(min(0.9, max(0.0, c)), 2) if c is not None \
            else round(rng.uniform(0.0, 0.4), 2)

    # --- the trigger half: one parent's entry family, with its own thresholds
    ae, be = a.get("entry"), b.get("entry")
    if ae and be and ae == be:
        out["entry"] = ae
        donor, other = (a, b) if rng.random() < 0.5 else (b, a)
        blend_ok = True
    elif ae or be:
        donor = a if ae else b
        other = b if ae else a
        out["entry"] = donor.get("entry")
        blend_ok = False                    # different entry families: donor's thresholds verbatim
    else:
        donor = other = a
        blend_ok = False
        out["entry"] = rng.choice(list(getattr(config, "HYBRID_ENTRY_FAMILIES", ("revert_z",))))
    grid = PARAM_GRID.get("v133_hybrid", {})
    reserved = {"tp_atr", "sl_atr", "atr_src", "dir_sources", "dir_mode", "dir_min_conf",
                "entry", "scope", "sources", "mode", "min_conf", "atr_min", "vol_max",
                "oi_min", "r_min"} if family == "v133_swing" else None
    for k in grid:
        if k.startswith("dir_") or (reserved and k in reserved):
            continue
        va, vb = _cross_float(donor.get(k)), _cross_float(other.get(k))
        if va is None and vb is None:
            continue
        if blend_ok and va is not None and vb is not None:
            lo, hi = grid[k]
            out[k] = round(_cross_blend(va, vb, rng, float(lo), float(hi)), 4)
        else:
            out[k] = round(float(va if va is not None else vb), 4)

    if family in ("v133_swing", "swing_atr"):
        for k in ("tp_atr", "sl_atr"):
            va, vb = _cross_float(a.get(k)), _cross_float(b.get(k))
            if va is not None and vb is not None:
                out[k] = round(_cross_blend(va, vb, rng, 0.4, 4.5), 2)
            elif va is not None or vb is not None:
                out[k] = round(float(va if vb is None else vb), 2)
        if a.get("atr_src") or b.get("atr_src"):
            out["atr_src"] = rng.choice([x for x in (a.get("atr_src"), b.get("atr_src")) if x])
        for k in ("r_min", "oi_min", "vol_max", "atr_min"):
            va, vb = _cross_float(a.get(k)), _cross_float(b.get(k))
            if va is not None and vb is not None:
                out[k] = round(_cross_blend(va, vb, rng), 4)
            elif va is not None or vb is not None:
                out[k] = round(float(va if vb is None else vb), 4)
    if a.get("sources") or b.get("sources"):
        sa, sb = _src_list(a, universe), _src_list(b, universe)
        if sa or sb:
            out["sources"] = ",".join(_cross_sources(sa, sb, rng, universe))
            cm = [x for x in (a.get("min_conf"), b.get("min_conf")) if _cross_float(x) is not None]
            if cm:
                out["min_conf"] = round(float(rng.choice(cm)), 2)
    regime = a if rng.random() < 0.5 else b
    _cross_timing(out, a, b, regime, rng, family)
    _cross_flags_scope(out, a, b, rng)
    va, vb = _cross_float(a.get("max_spread")), _cross_float(b.get("max_spread"))
    if va is not None or vb is not None:
        out["max_spread"] = round(_cross_blend(va, vb, rng, 2.0, 40.0), 2) \
            if va is not None and vb is not None else round(float(va if vb is None else vb), 2)
    _cross_frozen(out, a, b)
    _cross_versions(out, a, b)
    if rng.random() < 0.5 and (a.get("seq_window_sec") or b.get("seq_window_sec")):
        vals = [_cross_float(v) for v in (a.get("seq_window_sec"), b.get("seq_window_sec"))
                if _cross_float(v) is not None]
        if vals:
            out["seq_window_sec"] = int(max(30, min(600, rng.choice(vals))))
    return out


GRID_BURST_STEPS = (0.04, 0.08, 0.14)     # 엘리트 주변 ±4/8/14 % 격자


def _burst_keys(p, family):
    """(key, lo, hi) 격자로 훑을 핵심 파라미터 목록 (엘리트 주변 버스트용).

    진입 임계치(PARAM_GRID) + 타이밍(tp/sl/hold/cool) + 패밀리별 동적 손익절
    (tp_atr/sl_atr) / 신뢰도 게이트(min_conf, dir_min_conf).  값이 없는 키는
    부모 게놈에 없는 것이므로 건드리지 않는다.
    """
    out = []
    grid = PARAM_GRID.get(family or "", {})
    for k, (lo, hi) in grid.items():
        if _cross_float(p.get(k)) is not None:
            out.append((k, float(lo), float(hi)))
    lim = timing_limits(family, params=p)
    for k in ("tp", "sl", "hold", "cool"):
        lo_hi = lim.get(k)
        if lo_hi and _cross_float(p.get(k)) is not None:
            out.append((k, float(lo_hi[0]), float(lo_hi[1])))
    if family in DYNAMIC_EXIT_FAMILIES:
        for k, (lo, hi) in (("tp_atr", (0.6, 4.5)), ("sl_atr", (0.4, 3.0))):
            if _cross_float(p.get(k)) is not None:
                out.append((k, lo, hi))
    for k, (lo, hi) in (("min_conf", (0.0, 0.45)), ("dir_min_conf", (0.0, 0.6)),
                        ("min_agree", (1.0, 5.0)), ("min_vote", (0.05, 0.9))):
        if _cross_float(p.get(k)) is not None:
            out.append((k, lo, hi))
    return out


def _burst_sources(p, rng, family):
    """sources 조합 버스트: 1개 추가 / 1개 제거 / 1개 교체 (유니버스 안에서만).

    부모가 실제로 쓰는 키만 건드린다 (피드 패밀리는 sources, 하이브리드는
    dir_sources/sources).  부모에 없는 키를 만들어 넣지 않는다.
    """
    keys = []
    if family in FEED_FAMILIES or family in CONTEXT_FAMILIES:
        if p.get("sources"):
            keys.append(("sources", list(getattr(config, "V133_SOURCES", ()))))
        if family in CONTEXT_FAMILIES and p.get("dir_sources"):
            keys.append(("dir_sources", list(getattr(config, "V133_DIR_SOURCES", ()))))
    out = []
    for key, universe in keys:
        universe = [s for s in universe if s]
        if not universe:
            continue
        cur = [s.strip() for s in str(p.get(key) or "").split(",") if s.strip()]
        cur = [s for s in cur if s in universe]
        if not cur:
            cur = [universe[0]]
        extra = [s for s in universe if s not in cur]
        if extra:                                    # 하나 추가
            for s in rng.sample(extra, min(2, len(extra))):
                out.append((key, ",".join(cur + [s])))
        if len(cur) > 1:                             # 하나 제거
            for s in rng.sample(cur, min(2, len(cur) - 1)):
                out.append((key, ",".join([x for x in cur if x != s])))
        if extra:                                    # 하나 교체
            out.append((key, ",".join([rng.choice(extra)] + cur[1:]) if len(cur) > 1
                        else ",".join([rng.choice(extra), cur[0]])))
    return out


def _burst_valid(p, family):
    """버스트 자식이 그 패밀리의 유효한 게놈인지 마지막으로 확인한다.

    자식에 실제로 들어 있는 키만 검사한다 (부모에 없는 키를 요구하지 않는다).
    """
    if family in PAIR_FAMILIES:
        return bool(str(p.get("pairs") or "").strip())
    if "sources" in p:
        uni = set(getattr(config, "V133_SOURCES", ()))
        srcs = [s for s in str(p.get("sources") or "").split(",") if s.strip()]
        if not srcs or any(s not in uni for s in srcs):
            return False
        if p.get("mode") in ("all", "quorum", "sequence", "veto") and len(srcs) < 2:
            return False
        if p.get("min_agree") is not None and float(p["min_agree"]) > len(srcs):
            return False
    if "dir_sources" in p:
        dirs = set(getattr(config, "V133_DIR_SOURCES", ()))
        ds = [s for s in str(p.get("dir_sources") or "").split(",") if s.strip()]
        if not ds or any(s not in dirs for s in ds):
            return False
        if "entry" in p and p.get("entry") not in getattr(config, "HYBRID_ENTRY_FAMILIES", ()):
            return False
    return True


def apply_exit_policy(params, family, policy):
    """축 2: 오프라인 손익비 튜닝 정책을 게놈의 청산 설정에 적용 (2026-11-21 개정, C3).

    예전 구현은 변이·교배·버스트로 만든 모든 자식의 tp/sl/hold 를 전역 정책값으로
    덮어써, 부모의 청산 유전자가 전달되지 않았고 청산만 다른 자식이 완전한
    중복이 되었다.  이제 정책은 게놈에 **없는** 키만 채운다:
      * tp 없음  -> 정책 ``tp_median`` (패밀리 한도 안으로),
      * hold 없음 -> 정책 ``hold_median``,
      * sl 없음  -> tp x 정책 ``sl_to_tp`` (0.25~0.75).
    게놈 자신의 tp/sl/hold 는 그대로 두고, 불변식(tp >= 비용 하한, sl <= 0.75 tp,
    trail 활성화 기준)만 ``enforce_exit_invariants`` 로 강제한다.  정책이 없으면
    입력을 그대로 돌려준다.  신호·필터 파라미터는 건드리지 않는다.
    """
    if not policy:
        return params
    cfg = (policy.get("by_family") or {}).get(family) or policy.get("global")
    if not cfg:
        return params
    q = dict(params or {})
    limits = timing_limits(family, params=q)
    lo_tp, hi_tp = limits.get("tp", (15.0, 200.0))
    lo_sl, hi_sl = limits.get("sl", (15.0, 200.0))
    lo_h, hi_h = limits.get("hold", (60.0, 1800.0))
    if _cross_float(q.get("hold")) is None:
        h = _g(cfg, "hold_median", 0.0)
        if h > 0:
            q["hold"] = int(min(hi_h, max(lo_h, h)))
            limits = timing_limits(family, params=q)
            lo_tp, hi_tp = limits.get("tp", (lo_tp, hi_tp))
            lo_sl, hi_sl = limits.get("sl", (lo_sl, hi_sl))
    if _cross_float(q.get("tp")) is None:
        t = _g(cfg, "tp_median", 0.0)
        if t > 0:
            q["tp"] = round(min(hi_tp, max(lo_tp, t)), 2)
    if _cross_float(q.get("sl")) is None and _cross_float(q.get("tp")) is not None:
        ratio = _g(cfg, "sl_to_tp", 0.0) or 0.65
        ratio = min(SL_MAX_TP_RATIO, max(0.25, ratio))
        q["sl"] = round(min(hi_sl, max(lo_sl, float(q["tp"]) * ratio)), 2)
    enforce_exit_invariants(q, family)
    return q


def grid_burst(params, rng, family=None, n=24, steps=GRID_BURST_STEPS):
    """엘리트 부모 주위의 촘촘한 국소 격자 자식 (전략당 수십 개).

    ``mutate`` 는 게놈 하나를 무작위로 크게 흔들고, ``crossover`` 는 두 부모를
    섞는다.  ``grid_burst`` 는 실체결 기대값이 플러스이거나 상위 엘리트인 부모의
    핵심 파라미터를 ±4/8/14 % 단계로 하나씩(때로는 두 개씩) 훑어, 부모 바로
    옆의 더 나은 지점을 찾는다.  자식은 부모 사본에서 시작하므로 패밀리 불변식
    (sources/mode/entry/pairs)은 그대로 유지되고, 마지막에 한 번 더 확인한다.
    """
    base = {k: v for k, v in (params or {}).items() if not str(k).startswith("_")}
    keys = _burst_keys(base, family)
    moves = []                      # [(key, value)] 한 키만 바꾸는 후보
    for k, lo, hi in keys:
        v = _cross_float(base.get(k))
        if v is None:
            continue
        for f in steps:
            for sign in (1.0, -1.0):
                nv = v * (1.0 + sign * f)
                if lo <= v <= hi:            # 격자 안의 값만 격자 안으로 자른다
                    nv = min(hi, max(lo, nv))
                if abs(nv - v) <= 1e-9:
                    continue
                moves.append((k, nv))
    moves += _burst_sources(base, rng, family)
    rng.shuffle(moves)
    out, seen = [], set()

    def sig(p):
        return tuple(sorted((k, str(v)) for k, v in p.items() if k != "scope"))

    for k, nv in moves:
        if len(out) >= n:
            break
        c = dict(base)
        c[k] = nv
        if isinstance(base.get(k), int) and isinstance(nv, float):
            c[k] = int(round(nv))
        enforce_exit_invariants(c, family)
        if not _burst_valid(c, family) or sig(c) in seen or sig(c) == sig(base):
            continue
        seen.add(sig(c))
        out.append(c)
    # 자식이 모자라면 두 키를 동시에 옮긴다 (같은 방향 소폭)
    t = 0
    while len(out) < n and keys and t < n * 12:
        t += 1
        k1, lo1, hi1 = keys[rng.randrange(len(keys))]
        k2, lo2, hi2 = keys[rng.randrange(len(keys))]
        if k1 == k2:
            continue
        c = dict(base)
        ok = True
        for k, lo, hi in ((k1, lo1, hi1), (k2, lo2, hi2)):
            v = _cross_float(base.get(k))
            if v is None:
                ok = False
                break
            nv = v * (1.0 + rng.choice((-1.0, 1.0)) * rng.choice(steps))
            if lo <= v <= hi:
                nv = min(hi, max(lo, nv))
            c[k] = int(round(nv)) if isinstance(base.get(k), int) else nv
        if ok:
            enforce_exit_invariants(c, family)
        if not ok or not _burst_valid(c, family) or sig(c) in seen or sig(c) == sig(base):
            continue
        seen.add(sig(c))
        out.append(c)
    if family:
        for c in out:
            c["_family"] = family
    return out


def _light_mutate(p, rng, family=None):
    """Small perturbation after recombination: the child stays near its parents.

    A parameter that sits outside its own grid in the parent (e.g. a seed's
    ``max_spread=30``) is left alone instead of being dragged into the grid.
    The inherited horizon is not touched: crossover recombines, and a single
    parent's ``mutate`` is still the operator that explores the timing.
    """
    grid = PARAM_GRID.get(family or "", {})
    skip = set(_FEED_ONLY_KEYS) | set(_CROSSOVER_FLAGS) | set(_CROSSOVER_TIMING) | {"scope"} |         _NO_BLEND
    tu = [k for k in p if k not in skip and _cross_float(p.get(k)) is not None]
    if tu:
        for k in rng.sample(tu, min(len(tu), rng.randint(1, 3))):
            v = _cross_float(p.get(k))
            lo, hi = grid.get(k) or timing_limits(family, params=p).get(k, (None, None))
            if lo is not None and not (lo <= v <= hi):
                continue
            v = v * (1.0 + rng.uniform(-0.12, 0.12))
            if lo is not None:
                v = min(hi, max(lo, v))
                if k in ("hold", "cool", "trail_give"):
                    v = int(round(v / 5.0) * 5)
                elif k in ("tp", "sl"):
                    v = round(float(v), 2)
                else:
                    v = round(float(v), 4)
            p[k] = v
    for k in _CROSSOVER_FLAGS:
        if k in p and rng.random() < 0.06:
            p[k] = 1 - int(p.get(k, 0) or 0)
    return p


def crossover(parent_a, parent_b, rng, family=None):
    """Two-parent recombination: -> child params dict, or ``None`` if incompatible.

    ``parent_a`` / ``parent_b`` may be params dicts or strategy records
    (``{"name", "family", "params"}``).  ``family`` names the child's family; it
    is required unless the records declare one.

    Microstructure families (same family): the horizon comes from one parent and
    numeric parameters (``tp``/``sl``/``hold``/``cool``/``z_thr``/...) are
    blended from both, then lightly mutated, so a cross combines two parents'
    parameter settings rather than copying one.

    V133 feed combos (``v133_ext`` / ``v133_ext_src``): ``sources`` are
    recombined (1-2 indicators from each parent, de-duplicated, non-empty),
    ``mode``/``min_conf``/``min_agree``/``min_vote`` and the horizon are mixed,
    then lightly mutated.  No duplicate source names, never an empty source set.

    Hybrids (``v133_hybrid``): the direction gate is recombined from both parents
    and the trigger half is taken from one parent's ``entry`` family with that
    parent's own thresholds, so the child always stays a valid genome of one
    entry family.  Swing (``v133_swing``) and pair (``pair_arb``) parents blend
    their ATR multipliers / pair lists respectively.

    Different families -> ``None`` (a child must be a valid genome of one family).
    """
    pa, fa = _cross_genome(parent_a)
    pb, fb = _cross_genome(parent_b)
    if pa is None or pb is None or rng is None:
        return None
    fam = family or fa or fb
    if not fam:
        return None

    def compatible(x, y):
        """FEED families interbreed; every other family only with itself."""
        return x == y or (x in FEED_FAMILIES and y in FEED_FAMILIES)

    if fa and fb and not compatible(fa, fb):
        return None
    for f in (fa, fb):                       # the caller's family must fit both parents
        if f and not compatible(f, fam):
            return None
    if not _versions_match(pa, pb):          # different definitions do not interbreed
        return None
    if fam in PAIR_FAMILIES and pair_is_auto(pa) != pair_is_auto(pb):
        return None                          # an auto universe and a fixed list do not mix
    if fam in CONTEXT_FAMILIES:
        child = _crossover_context(pa, pb, rng, fam)
    elif fam in FEED_FAMILIES:
        child = _crossover_feed(pa, pb, rng, fam)
    else:
        child = _crossover_numeric(pa, pb, rng, fam)
    _light_mutate(child, rng, fam)
    _keep_family_keys(child, pa, pb, fam)
    if fam == "v133_hybrid":                         # final invariants for hybrid genomes
        dirs = list(getattr(config, "V133_DIR_SOURCES", ())) or \
            list(getattr(config, "V133_SOURCES", ())) or ["echo"]
        universe = list(getattr(config, "V133_SOURCES", ())) or dirs
        ds = [s for s in str(child.get("dir_sources") or "").split(",") if s.strip() in dirs]
        if not ds:
            ds = [rng.choice(dirs)]
        child["dir_sources"] = ",".join(sorted(set(ds)))
        if child.get("dir_mode") not in ("sum", "all", "quorum"):
            child["dir_mode"] = "sum"
        if child.get("entry") not in getattr(config, "HYBRID_ENTRY_FAMILIES", ()) \
                and fam == "v133_hybrid":
            child["entry"] = rng.choice(list(getattr(config, "HYBRID_ENTRY_FAMILIES", ("revert_z",))))
        if child.get("sources"):
            ss = [s for s in str(child.get("sources") or "").split(",") if s.strip() in universe]
            child["sources"] = ",".join(sorted(set(ss))) if ss else \
                ",".join(rng.sample(universe, min(2, len(universe))))
    if fam in FEED_FAMILIES:                         # final invariants for feed genomes
        universe = list(getattr(config, "V133_SOURCES", ())) or ["echo", "ult_cloud"]
        srcs = _src_list(child, universe)
        if not srcs:
            srcs = [rng.choice(universe)]
        if len(child.get("mode") or "") and child["mode"] not in ("sum", "all", "quorum", "sequence", "veto"):
            child["mode"] = "sum"
        if len(srcs) < 2 and child.get("mode") in ("all", "quorum", "sequence", "veto"):
            child["mode"] = "sum"
            child.pop("min_agree", None)
        child["sources"] = ",".join(srcs)
    if fam in CONTEXT_FAMILIES and fam != "v133_hybrid" and child.get("sources"):
        universe = list(getattr(config, "V133_SOURCES", ())) or ["echo", "ult_cloud"]
        srcs = _src_list(child, universe)
        if not srcs:
            srcs = sorted(rng.sample(universe, min(2, len(universe))))
        child["sources"] = ",".join(srcs)
        if len(srcs) < 2 and child.get("mode") in ("all", "quorum", "sequence", "veto"):
            child["mode"] = "sum"
            child.pop("min_agree", None)
    enforce_exit_invariants(child, fam)
    child["_family"] = fam
    return child


def _keep_family_keys(child, a, b, fam):
    """A gene both parents carry must reach the child (C10 safety net).

    The family's grid keys and its exit multipliers define what the genome is
    (a swing_mtf trend filter, the ATR exits); a recombination path that forgets
    one would turn the child into a different strategy with the defaults.
    """
    keys = list(PARAM_GRID.get(fam or "", {}))
    if fam in DYNAMIC_EXIT_FAMILIES:
        keys += ["tp_atr", "sl_atr"]
    if fam == "disc_rule":
        keys += ["feats", "norm"]
    for k in keys:
        if k in child or k not in a or k not in b:
            continue
        child[k] = a[k]
