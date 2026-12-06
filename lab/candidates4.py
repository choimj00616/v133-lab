"""Track C runner, evaluator version 4 (list ``CR_C3`` and later crypto lists; ``lab/CANDIDATES.md`` section 12).

A copy of ``lab.candidates2`` (whose source is inside the hash of ``US_P3`` and must not change) that also evaluates
the G3E extension features ``e_*`` (open interest, premium index; ``lab.search.features_crypto2``) from the
extension store named by ``LAB_CRYPTO_EXT_DIR`` (research: ``lab_data_crypto_ext``; forward record: the forward
store's ``ext``). Those features never read past the last bar of the panel they are given, so a ledger-released
slice bounds them. Lists declare ``"evaluator": "lab.candidates4"`` and register as ``track_c4_<market>``.
For entries without ``e_*`` leaves everything is identical to ``lab.candidates2``.


CLI (repo root; ``LAB_DATA_DIR`` / ``LAB_CRYPTO_DATA_DIR`` as for the other runners)::

    python -m lab.candidates4 freeze --list US_C2|CR_C3 [--freeze-windows]
    python -m lab.candidates4 parity --list ...         # free: selection panel only, reproduces the gate t
    python -m lab.candidates4 run --list ... --stage prelim|confirm|reference|forward
    python -m lab.candidates4 status --list ...

The list hash covers the list file bytes, the evaluator sources (this module, the GP tree evaluator, the grammar
signal functions, the feature modules), the constants of the market and the market's frozen windows hash. ``run``
refuses unless the hash equals the registered one. Ordering after a read is charged (as track A): compute ->
``record_trials`` (one row per entry) -> ``record_result`` (the full summary) -> report files. A stage runs once.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import logging
import math
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from lab import labcfg
from lab import ledger as L
from lab import stats

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
HASH_VERSION = 1
TRACK = "C"
_LIST_RE = re.compile(r"^(US|CR)_C[0-9]+$")
EVALUATOR = "lab.candidates4"
SPEC_PREFIX = "track_c4_"
MARKET_OF = {"US": "us", "CR": "crypto"}
EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 2
PARITY_TOL = 0.05          # |t_official - gate_t| allowed on the gate days (same snapshot: expected ~1e-6)
SURVIVORS_BANNER = "살아남은 종목만으로 잰 예비 결과이며 검증된 결과가 아닙니다"
CONTAMINATED_BANNER = ("이 구간(2025-07-01~2026-11-27)은 옛 시스템이 탐색에 쓴 오염 구간입니다. "
                       "참고 확인일 뿐 통과로 세지 않습니다")

CONSTANTS: dict[str, dict] = {
    "us": {
        "alpha": 0.05, "K_prior": 32, "K_prior_lists": ["US_V0 (20)", "US_V1 (12)"],
        "delist_variants": {"rule": "every delisting row (finite ret, no close) is evaluated at the panel's value "
                                    "(labcfg.DELIST_RET_PERF -0.30 for unknown reasons) and again at 0.0; an entry "
                                    "passes only if it passes under both", "values": ["panel", 0.0]},
        "nw_lags": 5, "cost_mults": [1.0, 2.0], "stress_mult": 2.0, "periods_per_year": 252,
        "period": "year", "min_positive_share": 0.6, "min_period_days": 20,
        "beta_window": 60, "lag": 1, "weighting": "equal",
        "universes": {
            "us_pit_top300": {"fn": "lab.universe.build_universe", "n": 300, "refresh": 21, "min_history": 252,
                              "min_dollar_volume": 1.0e6, "min_turnover": 2.0e-4, "screen_window": 63,
                              "screen_min_obs": 20, "exclude": "QQQ hedge", "refresh_rows": 21},
            "us_dv_top300": {"fn": "lab.search.market.dv_universe", "n": 300, "refresh": 21, "min_history": 252,
                             "window": 63, "min_obs": 50, "min_dollar_volume": 1.0e6, "exclude": "QQQ hedge",
                             "refresh_rows": 21},
            "us_dv_top1000": {"fn": "lab.search.market.dv_universe", "n": 1000, "refresh": 21, "min_history": 252,
                              "window": 63, "min_obs": 50, "min_dollar_volume": 1.0e6, "exclude": "QQQ hedge",
                              "refresh_rows": 21},
        },
        "stages": {
            "prelim": {"window": "validation", "stat_days": ["2018-01-01", "2020-12-31"],
                       "purpose": "track_c_prelim", "meaning": "preliminary, informational"},
            "confirm": {"window": "sealed", "stat_days": "sealed window", "purpose": "track_c_confirm",
                        "meaning": "the judgment (needs grade pit; every entry judged)"},
        },
    },
    "crypto": {
        "alpha": 0.05, "K_prior": 0, "K_prior_lists": [],
        "nw_lags": 5, "cost_mults": [1.0, 2.0], "stress_mult": 2.0, "periods_per_year": 365,
        "period": "quarter", "min_positive_share": 0.6, "min_period_days": 20,
        "beta_window": 360, "lag": 1, "weighting": "equal", "costs": "lab.costs_crypto.DEFAULT_CRYPTO_COSTS",
        "universes": {
            "crypto_top50": {"fn": "lab.universe_crypto.build_universe", "n": 50, "lookback_days": 30,
                             "min_listing_age_days": 30, "min_history_days": 20, "exclude": "BTC perp hedge",
                             "refresh_rows": 6},
            "crypto_top100": {"fn": "lab.universe_crypto.build_universe", "n": 100, "lookback_days": 30,
                              "min_listing_age_days": 30, "min_history_days": 20, "exclude": "BTC perp hedge",
                              "refresh_rows": 6},
            "crypto_top200": {"fn": "lab.universe_crypto.build_universe", "n": 200, "lookback_days": 30,
                              "min_listing_age_days": 30, "min_history_days": 20, "exclude": "BTC perp hedge",
                              "refresh_rows": 6},
        },
        "ext_features": "F3E (lab.search.features_crypto2) from LAB_CRYPTO_EXT_DIR, cut at the panel's last bar",
        "c_age": "log1p(4h rows since the sid's first usable bar first_ts) -- equal to F3 c_age on panels that start "
                 "at the store start; slice-invariant",
        "stages": {
            "reference": {"window": "validation", "stat_days": ["2025-07-01", "2026-11-27"],
                          "purpose": "track_c_reference",
                          "meaning": "contaminated window (old system); reference only, never a pass"},
            "forward": {"window": "sealed", "stat_days": "sealed window", "purpose": "track_c_forward",
                        "meaning": "the judgment: forward record 2026-12-16..2027-12-15 (needs grade pit)",
                        "not_before": "2027-12-16"},
        },
    },
}


class Refusal(Exception):
    """Refused before (or without) any read."""


# ------------------------------------------------------------------------------------------------- the list
def list_path(list_id: str) -> Path:
    return REPO_ROOT / "lab" / f"CANDIDATES_{list_id}.json"


def parse_list_id(list_id: str) -> str:
    if not _LIST_RE.match(list_id):
        raise Refusal(f"list id must look like US_C1 / CR_C1, got {list_id!r}")
    return MARKET_OF[list_id[:2]]


def evaluator_sources() -> dict[str, str]:
    from lab.search import features, features_crypto, features_crypto2, features_fund, fund, gp, grammar
    from lab.search import market as MK
    gp_fns = [gp.parse, gp.from_key, gp._avg_rank_rows, gp._slots, gp._rank, gp._shift, gp._ranked, gp.eval_tree,
              gp._eval_node]
    return {
        "candidates4": inspect.getsource(sys.modules[__name__]),
        "gp_tree": "".join(inspect.getsource(f) for f in gp_fns) + repr((gp.UNARY, gp.BINARY)),
        "grammar": inspect.getsource(grammar.pct_rank) + inspect.getsource(grammar.signal_values),
        "dense_ranks": inspect.getsource(MK._dense_ranks) + inspect.getsource(MK.dv_universe),
        "features": features.module_source() if hasattr(features, "module_source") else inspect.getsource(features),
        "features_crypto": inspect.getsource(features_crypto),
        "features_crypto2": inspect.getsource(features_crypto2),
        "features_fund": inspect.getsource(features_fund),
        "fund": inspect.getsource(fund),
    }


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@dataclasses.dataclass
class FrozenList:
    list_id: str
    market: str
    doc: dict
    entries: list
    components: dict
    list_hash: str
    body: str
    K: int
    K_total: int
    t_threshold: float


def compute_list(led: L.Ledger, list_id: str) -> FrozenList:
    market = parse_list_id(list_id)
    raw = list_path(list_id).read_bytes()
    doc = json.loads(raw)
    if doc.get("list") != list_id or doc.get("market") != market:
        raise Refusal("list file 'list'/'market' do not match its name")
    if doc.get("evaluator") != EVALUATOR:
        raise Refusal(f"list {list_id} does not declare evaluator {EVALUATOR!r}")
    entries = doc["entries"]
    ids = [e["id"] for e in entries]
    if len(set(ids)) != len(ids) or not ids:
        raise Refusal("entry ids must be unique and non-empty")
    cons = CONSTANTS[market]
    for e in entries:
        if e["universe"] not in cons["universes"]:
            raise Refusal(f"{e['id']}: unknown universe {e['universe']!r}")
        if e["kind"] not in ("gp", "grammar"):
            raise Refusal(f"{e['id']}: unknown kind {e['kind']!r}")
        _parse_entry(e)
    c = led.counts(market)
    if not c["windows_frozen"]:
        raise Refusal(f"the windows of market {market!r} are not frozen")
    src = evaluator_sources()
    components = {"hash_version": HASH_VERSION, "list": list_id, "spec": f"{SPEC_PREFIX}{market}/{list_id}",
                  "list_file_sha256": _sha(raw),
                  "evaluator_sha256": {k: _sha(v.encode("utf-8")) for k, v in sorted(src.items())},
                  "constants_sha256": _sha(L.canonical_json(cons).encode("utf-8")),
                  "windows_sha256": c["windows_hash"]}
    list_hash = _sha(L.canonical_json(components).encode("utf-8"))
    K = len(entries)
    K_total = K + int(cons["K_prior"]) + int(doc.get("K_prior_lists", {}).get("K", 0))
    thr = float(stats.bonferroni_t(cons["alpha"], K_total))
    body = L.canonical_json({"spec": components["spec"], "list_hash": list_hash, "components": components,
                             "constants": cons, "entries": entries, "K": K, "K_total": K_total,
                             "t_threshold": thr, "list_file": f"lab/CANDIDATES_{list_id}.json"})
    return FrozenList(list_id, market, doc, entries, components, list_hash, body, K, K_total, thr)


def verified_list(led: L.Ledger, list_id: str) -> FrozenList:
    fl = compute_list(led, list_id)
    reg = led.get_spec(f"{SPEC_PREFIX}{fl.market}", list_id)
    if reg is None:
        raise Refusal(f"list {list_id} is not frozen (python -m lab.candidates freeze --list {list_id})")
    if reg["sha256"] != fl.list_hash:
        old = json.loads(reg["body"])["components"]
        diff = [k for k in sorted(set(old) | set(fl.components)) if old.get(k) != fl.components.get(k)]
        raise Refusal(f"list {list_id} changed since it was frozen; changed components: {diff}")
    return fl


# ------------------------------------------------------------------------------------------------ evaluation
def _parse_entry(e: dict) -> dict:
    expr, rb, q, mode = e["key"].rsplit("|", 3)
    if not (rb.startswith("rb") and q.startswith("q") and mode in ("ls", "lh")):
        raise Refusal(f"{e['id']}: malformed key {e['key']!r}")
    out = {"expr": expr, "rb": int(rb[2:]), "q": float(q[1:]), "mode": mode}
    if e["kind"] == "gp":
        from lab.search import gp as GP
        out["tree"] = GP.parse(expr)
        out["leaves"] = sorted(set(re.findall(r"f:([A-Za-z0-9_]+)", expr)))
    else:
        parts = expr.split("|")
        idx = {"S": (1,), "P": (1, 3), "X": (1, 2), "C": (1, 3)}.get(parts[0])
        if idx is None:
            raise Refusal(f"{e['id']}: unknown grammar signal kind in {expr!r}")
        out["leaves"] = sorted({parts[i] for i in idx})
    return out


def _trim_rows(panel, k: int, market: str):
    """Drop the first ``k`` rows (rebalance/universe phase alignment)."""
    if k == 0:
        return panel
    if market == "crypto":
        from lab import panel_crypto as PC
        fields = PC.ARRAY_FIELDS
    else:
        fields = ("close", "open", "high", "low", "volume", "ret", "mcap", "tradable")
    return dataclasses.replace(panel, dates=panel.dates[k:], meta=dict(panel.meta),
                               **{f: getattr(panel, f)[k:] for f in fields})


def phase_trim(g0: int, rb: int, refresh_rows: int) -> int:
    """Rows to drop so that row 0 of the panel sits on the search's rebalance and universe-refresh grid
    (``g0`` = global row index of the panel's row 0 counted from the list's anchor row)."""
    period = math.lcm(int(rb), int(refresh_rows))
    return (-int(g0)) % period


def delist_zero(panel):
    """The panel with every delisting-row return (finite ret on a row without a close) set to 0.0."""
    with np.errstate(invalid="ignore"):
        m = np.isfinite(panel.ret) & np.isnan(panel.close)
    ret = panel.ret.copy()
    ret[m] = 0.0
    meta = dict(panel.meta)
    meta["delist_variant"] = {"rows_set_to_zero": int(m.sum())}
    return dataclasses.replace(panel, ret=ret, meta=meta)


def build_universe(name: str, panel, market: str) -> np.ndarray:
    cons = CONSTANTS[market]["universes"][name]
    if market == "us":
        from lab import universe
        if cons["fn"] == "lab.universe.build_universe":
            return np.asarray(universe.build_universe(
                panel, n=cons["n"], refresh=cons["refresh"], min_history=cons["min_history"],
                exclude_sids=(universe.HEDGE_SID,), min_dollar_volume=cons["min_dollar_volume"],
                min_turnover=cons["min_turnover"], screen_window=cons["screen_window"],
                screen_min_obs=cons["screen_min_obs"]), dtype=bool)
        from lab.search.market import dv_universe
        return np.asarray(dv_universe(panel, exclude_sids=(universe.HEDGE_SID,), n=cons["n"],
                                      refresh=cons["refresh"], min_history=cons["min_history"],
                                      window=cons["window"], min_obs=cons["min_obs"],
                                      min_dollar_volume=cons["min_dollar_volume"]), dtype=bool)
    from lab import universe_crypto
    from lab.search.market import CRYPTO_HEDGE
    return np.asarray(universe_crypto.build_universe(
        panel, n=cons["n"], lookback_days=cons["lookback_days"], min_listing_age_days=cons["min_listing_age_days"],
        min_history_days=cons["min_history_days"], exclude_sids=(CRYPTO_HEDGE,)), dtype=bool)


def hedge_returns(panel, market: str) -> np.ndarray:
    from lab import universe
    if market == "us":
        return np.asarray(universe.hedge_returns(panel), dtype=float)
    from lab.search.market import CRYPTO_HEDGE
    return np.asarray(universe.hedge_returns(panel, CRYPTO_HEDGE), dtype=float)


def c_age(panel, cols: np.ndarray) -> np.ndarray:
    """Slice-invariant F3 ``c_age``: log1p(rows since first_ts) on the 4h grid, NaN before the first usable bar."""
    H = np.timedelta64(4, "h")
    ft = panel.first_ts[cols].astype("datetime64[h]")
    d = panel.dates.astype("datetime64[h]")
    rows = (d[:, None] - ft[None, :]) / H
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(rows) & (rows >= 0), np.log1p(np.maximum(rows, 0.0)), np.nan)


def features_for(market: str, panel, universe: np.ndarray, hedge: np.ndarray, cols: np.ndarray,
                 names: set[str]) -> dict[str, np.ndarray]:
    """(T, U) raw feature arrays (only ``names``) with the search's definitions."""
    if market == "crypto":
        from lab.search import features_crypto as F3
        out = F3.compute_all(panel, cols, hedge)
        if any(n.startswith("e_") for n in names):
            from lab.search import features_crypto2 as F3E
            out.update(F3E.compute_all(panel, cols))
        if "c_age" in names:
            alt = c_age(panel, cols)
            out["c_age"] = alt
        return {n: out[n] for n in names}
    from lab.search import features as F1
    out = F1.compute_all(F1.ctx_from_panel(panel, cols, hedge))
    fnames = names - set(out)
    if fnames:
        from lab.search import features_fund as F2
        from lab.search.prepare import fund_arrays
        fcols, frow0, farr, fin = fund_arrays(panel, universe)
        fund = {}
        for k, v in farr.items():
            a = np.full((panel.T, fcols.size), np.nan)
            a[frow0:] = v
            fund[k] = a
        out.update(F2.compute_all(fund, fcols, fin, panel.mcap, cols))
    missing = names - set(out)
    if missing:
        raise Refusal(f"unknown features {sorted(missing)}")
    return {n: out[n] for n in names}


def entry_signal(e: dict, pe: dict, panel, universe: np.ndarray, feats: dict, cols: np.ndarray) -> np.ndarray:
    """(T, N) signal on run_backtest's decision rows range(0, T, rb), members only, NaN elsewhere."""
    from lab.search import gp as GP
    from lab.search import grammar as GR
    from lab.search.market import _dense_ranks
    rb = pe["rb"]
    dec = np.arange(0, panel.T, rb)
    mem = universe[dec][:, cols]
    if e["kind"] == "gp":
        R = {n: _dense_ranks(feats[n][dec], mem) for n in pe["leaves"]}
        GP._MEMO.clear()
        V = GP.eval_tree(pe["tree"], R, mem)
        GP._MEMO.clear()
    else:
        raw = {n: np.where(mem, feats[n][dec], np.nan) for n in pe["leaves"]}
        rank = {n: GR.pct_rank(v) for n, v in raw.items()}
        V = GR.signal_values(pe["expr"], raw, rank)
    sig = np.full((panel.T, panel.N), np.nan)
    sig[dec[:, None], cols[None, :]] = np.where(mem, V, np.nan)
    return sig


def backtest_daily(market: str, panel, sig, universe, hedge, pe: dict, cost_mult: float) -> tuple[np.ndarray, ...]:
    """(days, net, gross, cost, turnover) per day (crypto rows compounded per UTC day)."""
    if market == "us":
        from lab.backtest import run_backtest
        from lab.costs_us import DEFAULT_COSTS
        r = run_backtest(panel, sig, universe, mode=pe["mode"], q=pe["q"], rebalance=pe["rb"], lag=1,
                         cost_mult=cost_mult, hedge_ret=hedge, weighting="equal", costs=DEFAULT_COSTS,
                         beta_window=CONSTANTS["us"]["beta_window"], trim=False)
        days = np.asarray(r.dates).astype("datetime64[D]")
        return days, r.gross - r.cost, r.gross, r.cost, r.turnover
    from lab.backtest_crypto import run_backtest_crypto
    r = run_backtest_crypto(panel, sig, universe, mode=pe["mode"], q=pe["q"], rebalance=pe["rb"], lag=1,
                            cost_mult=cost_mult, hedge_ret=hedge if pe["mode"] == "lh" else None,
                            beta_window=CONSTANTS["crypto"]["beta_window"], trim=False).result
    rows = np.asarray(r.dates).astype("datetime64[D]")
    days, inv = np.unique(rows, return_inverse=True)

    def comp(x):
        lg = np.zeros(days.size)
        np.add.at(lg, inv, np.log1p(np.maximum(np.asarray(x, float), -0.999999)))
        return np.expm1(lg)

    net = comp(r.gross - r.cost)
    gross = comp(r.gross)
    cost = gross - net
    turn = np.zeros(days.size)
    np.add.at(turn, inv, np.asarray(r.turnover, float))
    return days, net, gross, cost, turn


def period_share(days: np.ndarray, net: np.ndarray, period: str, min_days: int) -> tuple[int, int, list]:
    if period == "year":
        key = days.astype("datetime64[Y]").astype(int) + 1970
        lab_of = lambda k: str(k)
    else:
        m = days.astype("datetime64[M]").astype(int)
        key = (m // 3)
        lab_of = lambda k: f"{1970 + k // 4}Q{k % 4 + 1}"
    rows = []
    for k in np.unique(key):
        x = net[key == k]
        if x.size < min_days:
            continue
        rows.append({"period": lab_of(int(k)), "n_days": int(x.size), "cum_ret": float(np.prod(1 + x) - 1)})
    n_pos = sum(r["cum_ret"] > 0 for r in rows)
    return n_pos, len(rows), rows


def summarize(market: str, days, net, net2, cost, turn) -> dict:
    cons = CONSTANTS[market]
    ppy = cons["periods_per_year"]

    def sharpe(x):
        sd = float(np.std(x, ddof=1)) if x.size > 1 else float("nan")
        return float(np.mean(x) / sd * math.sqrt(ppy)) if sd and sd > 0 else float("nan")

    n_pos, n_per, rows = period_share(days, net, cons["period"], cons["min_period_days"])
    return {"n_days": int(net.size), "first_day": str(days[0]) if days.size else None,
            "last_day": str(days[-1]) if days.size else None,
            "t": float(stats.t_stat(net, nw_lags=cons["nw_lags"])) if net.size > 10 else float("nan"),
            "sharpe": sharpe(net), "sharpe_x2": sharpe(net2), "ann_ret": float(np.mean(net) * ppy),
            "ann_vol": float(np.std(net, ddof=1) * math.sqrt(ppy)) if net.size > 1 else float("nan"),
            "cost_ann": float(np.mean(cost) * ppy), "turnover_mean": float(np.mean(turn)),
            "n_positive_periods": int(n_pos), "n_periods": int(n_per),
            "positive_period_share": (n_pos / n_per) if n_per else float("nan"), "periods": rows}


def verdict(s: dict, thr: float, market: str) -> dict:
    cons = CONSTANTS[market]
    fin = lambda v: v is not None and isinstance(v, float) and math.isfinite(v)
    checks = {"t_at_least_threshold": fin(s["t"]) and s["t"] >= thr,
              "stress_sharpe_positive": fin(s["sharpe_x2"]) and s["sharpe_x2"] > 0,
              "positive_period_share_ok": fin(s["positive_period_share"])
              and s["positive_period_share"] >= cons["min_positive_share"]}
    return {"passed": all(checks.values()), "checks": checks}


def evaluate(fl: FrozenList, panel, g0: int, spans: dict[str, tuple[str, str]]) -> dict:
    """Every entry on ``panel`` (rows <= the released end only). ``spans``: name -> (first day, last day) the
    statistics are computed on ('stat' = the stage's days; 'gate' = the entry's own gate days if inside)."""
    market = fl.market
    cons = CONSTANTS[market]
    cache: dict = {}
    out = {}
    plan = []
    for e in fl.entries:
        pe = _parse_entry(e)
        refresh = cons["universes"][e["universe"]]["refresh_rows"]
        k = phase_trim(g0, pe["rb"], refresh)
        plan.append((e, pe, (k, e["universe"])))
    need_by = {}
    for _, pe, ck in plan:
        need_by.setdefault(ck, set()).update(pe["leaves"])
    for e, pe, ck in plan:
        if ck not in cache:
            k = ck[0]
            p = _trim_rows(panel, k, market)
            uni = build_universe(e["universe"], p, market)
            hedge = hedge_returns(p, market)
            first = int(np.argmax(uni.any(axis=1)))
            cols = np.flatnonzero(uni[first:].any(axis=0))
            feats = features_for(market, p, uni, hedge, cols, need_by[ck])
            cache[ck] = {"panel": p, "uni": uni, "hedge": hedge, "cols": cols, "feats": feats}
        c = cache[ck]
        t0 = time.time()
        sig = entry_signal(e, pe, c["panel"], c["uni"], c["feats"], c["cols"])
        runs, wiped = {}, {}
        for cm in cons["cost_mults"]:
            try:
                runs[cm] = backtest_daily(market, c["panel"], sig, c["uni"], c["hedge"], pe, cm)
            except Exception as exc:          # NAV <= 0: the entry fails (the search counted these as NaN)
                if "wiped out" not in str(exc):
                    raise
                m = re.search(r"row (\d+)", str(exc))
                row = int(m.group(1)) if m else None
                wiped[cm] = {"row": row, "ts": str(c["panel"].dates[row]) if row is not None else None,
                             "message": str(exc)[:200]}
        res = {"id": e["id"], "name": e.get("name"), "key": e["key"], "universe": e["universe"],
               "phase_trim_rows": k, "seconds": round(time.time() - t0, 1)}
        if wiped:
            res["wiped_out"] = {str(cm): v for cm, v in wiped.items()}
        if 1.0 in wiped:
            res["stat"] = None
            res["verdict"] = {"passed": False, "checks": {"t_at_least_threshold": False,
                                                          "stress_sharpe_positive": False,
                                                          "positive_period_share_ok": False},
                              "reason": "portfolio wiped out (NAV <= 0) at cost x1"}
            res["_daily"] = {"days": np.array([], dtype="datetime64[D]"), "net": np.array([]),
                             "net_x2": np.array([])}
            out[e["id"]] = res
            continue
        days, net, gross, cost, turn = runs[1.0]
        if cons["stress_mult"] in wiped:
            net2 = np.full(net.size, np.nan)        # stress Sharpe NaN -> the stress check fails
        else:
            net2 = runs[cons["stress_mult"]][1]
        for nm, span in spans.items():
            if span is None:
                continue
            a, b = span
            m = (days >= np.datetime64(a, "D")) & (days <= np.datetime64(b, "D"))
            if m.sum() < 20:
                res[nm] = None
                continue
            res[nm] = summarize(market, days[m], net[m], net2[m], cost[m], turn[m])
        if "stat" in res and res["stat"] is not None:
            res["verdict"] = verdict(res["stat"], fl.t_threshold, market)
            if cons["stress_mult"] in wiped:
                res["verdict"]["passed"] = False
                res["verdict"]["checks"]["stress_sharpe_positive"] = False
                res["verdict"]["reason"] = "portfolio wiped out at the stress cost"
        res["_daily"] = {"days": days, "net": net, "net_x2": net2}
        out[e["id"]] = res
    return out


# ------------------------------------------------------------------------------------------------- plumbing
def market_io(market: str) -> dict:
    if market == "us":
        from lab import store
        from lab.panel import build_panel
        return {"ledger": L.Ledger(), "build_panel": build_panel, "verify_manifest": store.verify_manifest,
                "read_manifest": store.read_manifest, "grade": labcfg.read_data_grade(),
                "report_dir": labcfg.data_dir() / "reports"}
    from lab import store_crypto as SC
    from lab import panel_crypto as PC
    from lab.search.market import crypto_ledger
    return {"ledger": crypto_ledger(), "build_panel": lambda: PC.build_panel("4h"),
            "verify_manifest": SC.verify_manifest, "read_manifest": SC.read_manifest,
            "grade": labcfg.read_crypto_data_grade(), "report_dir": labcfg.data_dir() / "reports"}


def anchor_index(full_dates: np.ndarray, anchor: str, market: str) -> int:
    """Global row index (in ``full_dates``) of the list's anchor row."""
    a = np.datetime64(anchor)
    d = full_dates.astype(a.dtype) if market == "crypto" else full_dates.astype("datetime64[D]")
    i = int(np.searchsorted(d, a if market == "crypto" else np.datetime64(anchor, "D")))
    if i >= d.size or d[i] != (a if market == "crypto" else np.datetime64(anchor, "D")):
        raise Refusal(f"anchor {anchor} is not a row of the panel")
    return i


def git_commit() -> tuple[str, bool]:
    import subprocess
    c = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    d = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "lab"], capture_output=True, text=True)
    return c.stdout.strip(), bool(d.stdout.strip())


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def cmd_freeze(list_id: str, freeze_windows: bool) -> int:
    market = parse_list_id(list_id)
    io = market_io(market)
    led = io["ledger"]
    if not led.counts(market)["windows_frozen"]:
        if not freeze_windows:
            raise Refusal(f"windows of {market} not frozen; pass --freeze-windows if lab/windows.json is final")
        print(f"windows of {market} frozen: {led.freeze_windows(market)}")
    fl = compute_list(led, list_id)
    reg = led.get_spec(f"{SPEC_PREFIX}{market}", list_id)
    if reg is not None:
        if reg["sha256"] == fl.list_hash:
            print(f"{list_id} already frozen: {fl.list_hash}")
            return EXIT_OK
        raise Refusal(f"{list_id} already frozen with other content; a changed list needs a new id")
    led.register_spec(f"{SPEC_PREFIX}{market}", list_id, fl.list_hash, fl.body)
    print(f"{list_id} frozen: K={fl.K} K_total={fl.K_total} t>={fl.t_threshold:.4f}\n{fl.list_hash}")
    return EXIT_OK


def cmd_parity(list_id: str) -> int:
    """Free pre-flight: the evaluator on the selection panel must reproduce each entry's gate t (no read)."""
    market = parse_list_id(list_id)
    io = market_io(market)
    fl = compute_list(io["ledger"], list_id)
    if io["verify_manifest"]():
        raise Refusal("store differs from its manifest")
    full = io["build_panel"]()
    sel = io["ledger"].selection_panel(full, market)
    g0 = anchor_index(np.asarray(sel.dates), fl.doc["anchor"], market)
    del full
    rows = []
    for e in fl.entries:
        sub = dataclasses.replace(fl, entries=[e])
        r = evaluate(sub, sel, -g0, {"gate": tuple(e["gate_days"])})[e["id"]]
        t = r["gate"]["t"] if r.get("gate") else float("nan")
        rows.append({"id": e["id"], "gate_t_search": e["gate_t"], "t_official": t,
                     "diff": t - e["gate_t"], "ok": bool(abs(t - e["gate_t"]) <= PARITY_TOL)})
        print(json.dumps(rows[-1]))
    rep = {"list": list_id, "list_hash": fl.list_hash, "snapshot_id": sel.snapshot_id
           if isinstance(sel.snapshot_id, str) else str(sel.snapshot_id), "tolerance": PARITY_TOL, "rows": rows,
           "all_ok": all(r["ok"] for r in rows), "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    p = io["report_dir"] / f"track_c_{list_id}_parity.json"
    p.write_text(json.dumps(_clean(rep), indent=1), encoding="utf-8")
    print(f"parity {'OK' if rep['all_ok'] else 'FAILED'}: {p}")
    return EXIT_OK if rep["all_ok"] else EXIT_REFUSED


def cmd_run(list_id: str, stage: str) -> int:
    market = parse_list_id(list_id)
    io = market_io(market)
    led = io["ledger"]
    fl = verified_list(led, list_id)
    st = CONSTANTS[market]["stages"].get(stage)
    if st is None:
        raise Refusal(f"stage {stage!r} is not defined for {market}")
    if st.get("not_before") and time.strftime("%Y-%m-%d") < st["not_before"]:
        raise Refusal(f"stage {stage} cannot run before {st['not_before']} (its window is not complete)")
    prev = [r for r in led.reads_for_spec(market, fl.list_hash, st["window"]) if r["purpose"] == st["purpose"]]
    if prev:
        r = prev[0]
        if r["closed_ts"] is None:
            raise Refusal(f"the {stage} read {r['id']} of this list was charged at {r['ts']} and never closed (crashed "
                          "run). The read is spent and a stage runs once; a corrected list needs a new id (its "
                          "entries count again).")
        print(f"stage {stage} already ran (read {r['id']}, closed {r['closed_ts']}); not re-run")
        return EXIT_OK
    par = io["report_dir"] / f"track_c_{list_id}_parity.json"
    if not par.exists() or json.loads(par.read_text())["list_hash"] != fl.list_hash \
            or not json.loads(par.read_text())["all_ok"]:
        raise Refusal("run 'parity' first: it must pass for this list hash (free, no read)")
    if io["verify_manifest"]():
        raise Refusal("store differs from its manifest")
    manifest = io["read_manifest"]()
    commit, dirty = git_commit()
    if dirty:
        raise Refusal("lab/ has uncommitted changes; commit first (the report records the commit)")
    full = io["build_panel"]()
    if str(full.snapshot_id) != manifest["snapshot_id"]:
        raise Refusal("panel snapshot differs from the manifest")
    a_idx = anchor_index(np.asarray(full.dates), fl.doc["anchor"], market)
    full_dates = np.asarray(full.dates)
    token = None
    try:
        if st["window"] == "validation":
            token = led.authorize_read(market, "validation", fl.list_hash, st["purpose"])
            ws = led.window_slice(full, market, "validation", token, include_selection=True)
            stat = tuple(st["stat_days"])
        else:
            clusters = [f"{list_id}:{e['id']}" for e in fl.entries]
            token = led.authorize_read(market, "sealed", fl.list_hash, st["purpose"], clusters=clusters)
            ws = led.window_slice(full, market, "sealed", token, warmup_days=L.MAX_WARMUP_DAYS)
            stat = (str(ws.eval_start), str(ws.eval_end))
        first = ws.panel.dates[0]
        g0 = int(np.searchsorted(full_dates, first)) - a_idx
        del full
        res = evaluate(fl, ws.panel, g0, {"stat": stat, "gate": None})
        if market == "us":
            alt = evaluate(fl, delist_zero(ws.panel), g0, {"stat": stat, "gate": None})
            for i, r in res.items():
                a_ = alt[i]
                r["delist_zero"] = {k: a_.get(k) for k in ("stat", "verdict", "wiped_out")}
                if "verdict" in r:
                    ok0 = bool(a_.get("verdict", {}).get("passed"))
                    r["verdict"]["passed_delist_panel"] = bool(r["verdict"]["passed"])
                    r["verdict"]["passed_delist_zero"] = ok0
                    r["verdict"]["passed"] = bool(r["verdict"]["passed"]) and ok0
        for e in fl.entries:
            led.record_trials(market, TRACK, e["id"], fl.list_hash, 1, window="selection",
                              note=f"stage={stage} read={token.id} list={list_id} stat={stat[0]}..{stat[1]}")
        passed_ids = sorted(i for i, r in res.items() if r.get("verdict", {}).get("passed"))
        rep = {"stage": stage, "meaning": st["meaning"], "market": market, "list": list_id,
               "list_hash": fl.list_hash, "read_id": token.id, "window": ws.window,
               "slice": {"warmup_start": str(ws.warmup_start), "eval_start": str(ws.eval_start),
                         "eval_end": str(ws.eval_end), "include_selection": ws.include_selection},
               "stat_days": list(stat), "data_grade": io["grade"], "snapshot_id": manifest["snapshot_id"],
               "code_commit": commit, "K": fl.K, "K_total": fl.K_total, "t_threshold": fl.t_threshold,
               "passed_ids": passed_ids, "entries": res, "constants": CONSTANTS[market],
               "reference_only": stage == "reference"}
        ledger_passed = bool(passed_ids) and stage != "reference"
        led.record_result(token, _clean(rep), ledger_passed, code_commit=commit, snapshot_id=manifest["snapshot_id"])
    except L.LedgerError:
        if token is None:
            raise
        traceback.print_exc()
        print(f"ERROR after read {token.id} was charged; it stays recorded", file=sys.stderr)
        return EXIT_ERROR
    except Exception:
        traceback.print_exc()
        print("ERROR " + (f"after read {token.id} was charged; it stays recorded" if token else "before any read"),
              file=sys.stderr)
        return EXIT_ERROR
    base = io["report_dir"] / f"track_c_{list_id}_{stage}_{manifest['snapshot_id'][:8]}"
    base.with_suffix(".json").write_text(json.dumps(_clean(rep), indent=1), encoding="utf-8")
    np.savez(base.with_name(base.name + "_daily.npz"),
             **{f"{i}__{k}": (v.astype(str) if k == "days" else v) for i, r in res.items()
                for k, v in r["_daily"].items()})
    base.with_suffix(".md").write_text(render(rep, fl), encoding="utf-8")
    print(f"stage {stage}: passed {passed_ids or 'none'} (t>={fl.t_threshold:.2f}); report {base.with_suffix('.md')}")
    return EXIT_OK


def render(rep: dict, fl: FrozenList) -> str:
    market = rep["market"]
    per = "분기" if CONSTANTS[market]["period"] == "quarter" else "연도"
    lines = [f"# Track C {rep['stage']} 결과: {rep['list']} ({market})", ""]
    if rep["data_grade"] != "pit":
        lines.append(f"> **{SURVIVORS_BANNER}.**")
    if rep["stage"] == "reference":
        lines.append(f"> **{CONTAMINATED_BANNER}.**")
    lines += ["", f"- 통계 구간: {rep['stat_days'][0]} ~ {rep['stat_days'][1]} (원장 읽기 #{rep['read_id']}, "
              f"{rep['window']})",
              f"- 후보 수 K={rep['K']}, 누적 K={rep['K_total']} → 통과 기준 t ≥ {rep['t_threshold']:.2f}, 비용 2배 "
              f"Sharpe > 0, 플러스 {per} 60% 이상",
              f"- 기준을 넘은 후보: {', '.join(rep['passed_ids']) or '없음'}"
              + (" (참고 확인이므로 통과로 세지 않습니다)" if rep["reference_only"] else ""), "",
              f"| ID | 이름 | 키 | t | Sharpe | 비용2배 Sharpe | 연수익 | 플러스 {per} | 판정 |",
              "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for e in fl.entries:
        r = rep["entries"][e["id"]]
        s = r.get("stat")
        if r.get("wiped_out", {}).get("1.0"):
            lines.append(f"| {e['id']} | {e.get('name','')} | `{e['key']}` | – | – | – | – | – | "
                         f"자산 소진({r['wiped_out']['1.0']['ts']}) → 탈락 |")
            continue
        if not s:
            lines.append(f"| {e['id']} | {e.get('name','')} | `{e['key']}` | – | – | – | – | – | 자료 부족 |")
            continue
        v = "기준 충족" if r["verdict"]["passed"] else "미달"
        lines.append(f"| {e['id']} | {e.get('name','')} | `{e['key']}` | {s['t']:.2f} | {s['sharpe']:.2f} | "
                     f"{s['sharpe_x2']:.2f} | {100*s['ann_ret']:.1f}% | {s['n_positive_periods']}/{s['n_periods']} | "
                     f"{v} |")
    lines += ["", "## 기록용 번호", "", f"- 목록 해시: {rep['list_hash']}", f"- 자료 스냅샷: {rep['snapshot_id']}",
              f"- 코드: {rep['code_commit']}", ""]
    return "\n".join(lines)


def cmd_status(list_id: str) -> int:
    market = parse_list_id(list_id)
    io = market_io(market)
    fl = compute_list(io["ledger"], list_id)
    reg = io["ledger"].get_spec(f"{SPEC_PREFIX}{market}", list_id)
    print(json.dumps({"list": list_id, "hash_now": fl.list_hash, "frozen": reg is not None,
                      "hash_registered": reg["sha256"] if reg else None, "K": fl.K, "K_total": fl.K_total,
                      "t_threshold": fl.t_threshold,
                      "reads": io["ledger"].reads_for_spec(market, fl.list_hash)}, indent=1, default=str))
    return EXIT_OK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.candidates4")
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("freeze")
    f.add_argument("--list", required=True)
    f.add_argument("--freeze-windows", action="store_true")
    for name in ("parity", "status"):
        sp.add_parser(name).add_argument("--list", required=True)
    r = sp.add_parser("run")
    r.add_argument("--list", required=True)
    r.add_argument("--stage", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if a.cmd == "freeze":
            return cmd_freeze(a.list, a.freeze_windows)
        if a.cmd == "parity":
            return cmd_parity(a.list)
        if a.cmd == "status":
            return cmd_status(a.list)
        return cmd_run(a.list, a.stage)
    except Refusal as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
