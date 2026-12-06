"""Track A runner: the pre-registered hypothesis list (``lab/HYPOTHESES_<LIST>.md``) run once per stage.

CLI (from the repo root)::

    python -m lab.track_a freeze --market us --list US_V0 [--freeze-windows]
    python -m lab.track_a run --stage prelim --market us --list US_V0
    python -m lab.track_a run --stage confirm --market us --list US_V0
    python -m lab.track_a status --market us --list US_V0

Exit codes: 0 done (or already done: the stored result is shown), 1 unexpected error, 2 refused (nothing read, or
see the message), 3 refused by the ledger's data-grade guard (sealed window needs ``pit`` data).

What is frozen (the list hash)
------------------------------
``list_hash = sha256(canonical JSON of the component dict)`` with components

* ``hypotheses_file_sha256``: sha256 of the raw bytes of ``lab/HYPOTHESES_<LIST>.md`` (no newline normalisation:
  a CRLF checkout changes it and the run is refused -- fail closed);
* ``registry_fingerprint``: ``signals.registry_fingerprint()`` (ids, names, signs, speeds, function sources and the
  whole ``signals.py`` source);
* ``portfolio_sha256``: sha256 of the canonical JSON of ``portfolio_constants(...)`` -- the one dict this runner
  reads every parameter from (universe n/refresh/min_history and hedge sid, q, lag, weighting, the rebalance map
  actually used, modes, beta window, ``costs_us`` defaults, cost multipliers incl. the stress multiplier 2,
  Newey-West lags 5, bootstrap settings, the pass rule and the evaluation-period rule);
* ``windows_sha256``: the market's frozen windows hash (the evaluation dates themselves);
* ``hash_version``, ``list``, ``spec`` (labels).

``freeze`` registers it with ``ledger.register_spec('track_a_<market>', '<V..>', list_hash, body)``; ``body`` is a
deterministic JSON document (components, the portfolio constants, the hypothesis table, K, the t threshold), so
re-freezing an unchanged list is a no-op and a changed list is a ``SpecConflict``. ``run`` recomputes every
component and refuses (exit 2), naming each changed component, unless the hash equals the registered one.

How later data is kept away from research code
----------------------------------------------
``run --stage prelim`` builds the full panel inside ``_acquire_slice``, charges one validation read
(``authorize_read``), obtains ``window_slice(..., include_selection=True)`` (rows up to the validation end only,
checked by the ledger) and drops the full panel there; only the ``WindowSlice`` leaves that function, and
``_evaluate`` (universe, hedge, signals, backtests) receives nothing else. ``_evaluate`` re-checks that the panel
it gets ends on or before ``eval_end``. The confirm stage asks the ledger for the sealed window, which the ledger
refuses unless the data grade is ``pit``. Before any read is charged, everything that can fail cheaply is checked
(list hash, store manifest, existing result, git commit, report directory, registry/hypotheses table agreement,
hedge coverage on the free selection panel).

Ordering after the read is charged: compute -> ``record_trials`` (one row per hypothesis and mode) ->
``record_result`` (the full summary, so the ledger alone holds every reported number) -> report files. Any
exception after authorisation leaves the read recorded (it was committed before data was released); the runner
prints that fact. A list is run once per stage: a closed earlier read prints its stored result (missing report
files are regenerated from the ledger), an unclosed one (crashed run) refuses -- the read is spent and the list
cannot be re-run; a corrected list needs a new version (counted as additional tests).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import sys
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from lab import ledger as L
from lab import stats
from lab.backtest import run_backtest
from lab.costs_us import DEFAULT_COSTS

log = logging.getLogger(__name__)

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
HASH_VERSION: int = 1
TRACK: str = "A"
PRELIM_PURPOSE: str = "track_a_prelim"
CONFIRM_PURPOSE: str = "track_a_confirm"
STAGES: tuple[str, ...] = ("prelim", "confirm")
EXIT_OK, EXIT_ERROR, EXIT_REFUSED, EXIT_DATA_GRADE = 0, 1, 2, 3
SURVIVORS_BANNER: str = "살아남은 종목만으로 잰 예비 결과이며 검증된 결과가 아닙니다"
EXPECTED_REBALANCE: dict[str, int] = {"slow": 21, "fast": 5}   # HYPOTHESES_US_V0.md "Portfolio rule"
_LIST_RE = re.compile(r"^([A-Z]{2})_(V[0-9]+)$")
_TABLE_ROW = re.compile(r"^\|\s*(H\d{2}|V\d+-\d{2})\s*\|\s*([^|]+?)\s*\|[^|]*\|\s*([+\-−])\s*\|\s*(slow|fast)\s*\|")
#: Per-list-version settings (added 2026-11-28 for V1; V0 uses none of them, so its list hash is unchanged).
#: ``signals``: module holding REGISTRY / compute / registry_fingerprint; ``K_prior``: hypotheses of earlier
#: lists added to K (cumulative Bonferroni, HYPOTHESES_US_V1.md "Verdict rule").
LIST_VERSIONS: dict[str, dict] = {"V1": {
    "signals": "lab.signals_v1", "K_prior": 20, "K_prior_lists": ["US_V0"],
    # the store snapshot the list is run on (hashed; the run refuses another snapshot)
    "data_snapshot": "24509288c51031e4fe4c810cee6dc0ca3ee56d90b7329ec859383f7b49535963",
    # reported alongside, not part of the verdict: the 2018-2020 part was never seen by track-B G2
    "sub_period_start": "2018-01-01",
    "confirm": "disabled for this list (confirm_enabled false): a confirmation protocol with per-hypothesis verdicts is "
               "registered as a separate spec before any sealed read; the sealed window stays closed until then",
}}


class Refusal(Exception):
    """The runner refuses (exit 2). Raised before a read is charged unless the message says otherwise."""

    exit_code = EXIT_REFUSED


class DataGradeRefusal(Refusal):
    """The ledger refused the sealed read because the data grade is not ``pit`` (exit 3)."""

    exit_code = EXIT_DATA_GRADE


# ------------------------------------------------------------------------------------------------ dependencies
@dataclasses.dataclass
class Deps:
    """Everything the runner calls, injectable for tests. ``None`` fields are filled lazily by ``resolved()`` from
    ``lab.ledger``, ``lab.panel``, ``lab.store``, ``lab.universe``, ``lab.signals`` and ``git``."""

    ledger: Any = None
    build_panel: Callable[[], Any] | None = None
    verify_manifest: Callable[[], list] | None = None
    read_manifest: Callable[[], dict] | None = None
    universe_fn: Callable[..., np.ndarray] | None = None
    hedge_fn: Callable[[Any], np.ndarray] | None = None
    universe_meta_fn: Callable[[Any, np.ndarray], dict] | None = None
    hedge_sid: str | None = None
    registry: Mapping[str, Any] | None = None
    rebalance: Mapping[str, int] | None = None
    compute_fn: Callable[[Any, str, np.ndarray], np.ndarray] | None = None
    fingerprint_fn: Callable[[], str] | None = None
    code_version_fn: Callable[[], dict] | None = None
    hypotheses_dir: Path | None = None
    report_dir: Path | None = None

    def resolved(self) -> "Deps":
        d = dataclasses.replace(self)
        if d.ledger is None:
            d.ledger = L.Ledger()
        if d.build_panel is None:
            from lab.panel import build_panel
            d.build_panel = build_panel
        if d.verify_manifest is None or d.read_manifest is None:
            from lab import store
            d.verify_manifest = d.verify_manifest or store.verify_manifest
            d.read_manifest = d.read_manifest or store.read_manifest
        if None in (d.universe_fn, d.hedge_fn, d.universe_meta_fn, d.hedge_sid):
            from lab import universe
            d.universe_fn = d.universe_fn or universe.build_universe
            d.hedge_fn = d.hedge_fn or universe.hedge_returns
            d.universe_meta_fn = d.universe_meta_fn or universe.universe_meta
            d.hedge_sid = d.hedge_sid or universe.HEDGE_SID
        if None in (d.registry, d.rebalance, d.compute_fn, d.fingerprint_fn):
            from lab import signals
            d.registry = d.registry if d.registry is not None else signals.REGISTRY
            d.rebalance = d.rebalance if d.rebalance is not None else signals.REBALANCE
            d.compute_fn = d.compute_fn or signals.compute
            d.fingerprint_fn = d.fingerprint_fn or signals.registry_fingerprint
        if d.code_version_fn is None:
            d.code_version_fn = git_code_version
        if d.hypotheses_dir is None:
            d.hypotheses_dir = REPO_ROOT / "lab"
        if d.report_dir is None:
            from lab import labcfg
            d.report_dir = labcfg.data_dir() / "reports"
        return d


def git_code_version(repo_root: Path = REPO_ROOT) -> dict:
    """``{'code_commit': HEAD sha, 'code_dirty_lab': bool}`` from read-only git calls; ``Refusal`` if git fails
    (every result must record its commit)."""
    try:
        head = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=30, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain", "--", "lab"],
                               capture_output=True, text=True, timeout=30, check=True).stdout.strip() != ""
    except (OSError, subprocess.SubprocessError) as exc:
        raise Refusal(f"cannot read the git commit ({type(exc).__name__}: {exc}); a result must record its commit")
    if not re.fullmatch(r"[0-9a-f]{40,64}", head):
        raise Refusal(f"git rev-parse HEAD returned {head!r}")
    return {"code_commit": head, "code_dirty_lab": dirty}


# ----------------------------------------------------------------------------------------------- frozen list
def parse_list_id(market: str, list_id: str) -> tuple[str, str, str]:
    """``('US_V0', 'track_a_us', 'V0')`` for market ``us``; ``Refusal`` if the list does not belong to the market."""
    m = _LIST_RE.match(list_id or "")
    if not m or m.group(1).lower() != market:
        raise Refusal(f"list {list_id!r} does not match market {market!r} (expected '{market.upper()}_V<n>')")
    return list_id, f"track_a_{market}", m.group(2)


def portfolio_constants(rebalance: Mapping[str, int], hedge_sid: str) -> dict:
    """Every parameter the runner uses (it reads them from this dict; the dict is hashed into the list hash)."""
    return {
        "universe": {"n": 300, "refresh": 21, "min_history": 252, "hedge_sid": hedge_sid, "exclude_hedge": True,
                     "min_dollar_volume": 1.0e6, "min_turnover": 2.0e-4, "screen_window": 63, "screen_min_obs": 20},
        "q": 0.2,
        "lag": 1,
        "weighting": "equal",
        "rebalance": {k: int(rebalance[k]) for k in sorted(rebalance)},
        "modes": ["lh", "ls"],
        "primary_mode": "lh",
        "beta_window": 60,
        "beta_fallback": 1.0,
        "costs": DEFAULT_COSTS.describe(),
        "cost_mults": [1.0, 2.0],
        "cost_stress_mult": 2.0,
        "nw_lags": 5,
        "bootstrap": {"block": 21, "n": 2000, "seed": 20261127, "alpha": 0.05, "stat": "sharpe_ann"},
        "pass_rule": {
            "alpha": 0.05, "K": "number of hypotheses in the registry",
            "t_threshold": "stats.bonferroni_t(alpha, K)",
            "statistic": "Newey-West t (nw_lags) of daily net returns, mode lh, cost_mult 1, evaluation period",
            "stress": "annualised net Sharpe of mode lh at cost_stress_mult must be > 0",
            "min_positive_year_share": 0.6,
            "positive_year": "calendar year whose compounded net return (lh, cost_mult 1) is > 0",
            "non_finite": "a NaN statistic fails its condition",
        },
        "evaluation": {
            "prelim": "one validation read for the whole list with include_selection: evaluation = selection "
                      "start .. validation end (us: 2012-01-01 .. 2020-12-31); full history before it is warm-up "
                      "only; no row after the validation end is read",
            "confirm": "disabled for this list (confirm_enabled false): the confirmation protocol -- per-hypothesis "
                       "verdicts and a warm-up long enough for H19's 5-year look-back -- is registered as a separate "
                       "spec before any sealed read; the sealed window stays closed until then",
            "confirm_enabled": False,
            "sub_period_start": "2015-01-01",
            "turnover": "mean over evaluation days of backtest turnover = sum |dw| traded at the close / NAV",
        },
    }


def _screen_kwargs(u: Mapping[str, Any]) -> dict:
    """Liquidity-screen arguments of ``universe.build_universe`` from the hashed constants (absent -> off)."""
    out = {k: float(u[k]) for k in ("min_dollar_volume", "min_turnover") if k in u}
    out.update({k: int(u[k]) for k in ("screen_window", "screen_min_obs") if k in u})
    return out


def parse_hypothesis_table(md_text: str) -> dict[str, dict]:
    """``{id: {'name', 'sign' (+1/-1), 'speed'}}`` from the markdown table rows ``| Hxx | name | def | sign | speed |``."""
    out: dict[str, dict] = {}
    for line in md_text.splitlines():
        m = _TABLE_ROW.match(line.strip())
        if m:
            hid, name, sign, speed = m.groups()
            if hid in out:
                raise Refusal(f"hypotheses file lists {hid} twice")
            out[hid] = {"name": name.strip(), "sign": 1 if sign == "+" else -1, "speed": speed}
    return out


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _check_registry(d: Deps, md_bytes: bytes) -> list[dict]:
    """Registry must equal the markdown table (ids, names, signs, speeds); speeds must be in the rebalance map and
    the map must be the frozen one. Returns the hypothesis rows sorted by id."""
    try:
        md_text = md_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise Refusal(f"hypotheses file is not UTF-8: {exc}")
    table = parse_hypothesis_table(md_text)
    if not table:
        raise Refusal("hypotheses file has no table rows '| Hxx | ... |'")
    reg = {}
    for key, spec in d.registry.items():
        if key != getattr(spec, "id", None):
            raise Refusal(f"registry key {key!r} differs from its spec id {getattr(spec, 'id', None)!r}")
        sign = int(spec.sign)
        if sign not in (1, -1):
            raise Refusal(f"{key}: sign must be +1/-1, got {spec.sign!r}")
        reg[key] = {"name": str(spec.name), "sign": sign, "speed": str(spec.speed)}
    if set(reg) != set(table):
        raise Refusal(f"registry ids {sorted(reg)} differ from the hypotheses table ids {sorted(table)}")
    bad = [k for k in sorted(reg) if reg[k] != table[k]]
    if bad:
        raise Refusal(f"registry and hypotheses table disagree for {bad}: "
                      + "; ".join(f"{k}: registry {reg[k]} vs table {table[k]}" for k in bad))
    if dict(d.rebalance) != EXPECTED_REBALANCE:
        raise Refusal(f"rebalance map {dict(d.rebalance)} differs from the frozen portfolio rule {EXPECTED_REBALANCE}")
    missing = sorted({r["speed"] for r in reg.values()} - set(d.rebalance))
    if missing:
        raise Refusal(f"speeds {missing} have no rebalance period")
    return [{"id": k, **reg[k]} for k in sorted(reg)]


@dataclasses.dataclass(frozen=True)
class FrozenList:
    list_id: str
    spec_name: str
    spec_version: str
    components: dict
    list_hash: str
    body: str
    constants: dict
    hypotheses: list
    K: int
    t_threshold: float


def compute_list(d: Deps, market: str, list_id: str) -> FrozenList:
    """Recompute every component, the list hash and the deterministic body (needs the market's windows frozen)."""
    list_id, spec_name, version = parse_list_id(market, list_id)
    path = Path(d.hypotheses_dir) / f"HYPOTHESES_{list_id}.md"
    try:
        md_bytes = path.read_bytes()
    except OSError as exc:
        raise Refusal(f"cannot read the hypotheses file {path}: {exc}")
    hyps = _check_registry(d, md_bytes)
    c = d.ledger.counts(market)
    if not c["windows_frozen"]:
        raise Refusal(f"the windows of market {market!r} are not frozen")
    constants = portfolio_constants(d.rebalance, d.hedge_sid)
    extra = LIST_VERSIONS.get(version)
    if extra:                                                     # V1+: cumulative K and the signal module
        constants = json.loads(json.dumps(constants))
        constants["pass_rule"].update({"K": "hypotheses in this list + K_prior (cumulative over earlier lists)",
                                       "K_prior": int(extra["K_prior"]), "K_prior_lists": list(extra["K_prior_lists"])})
        constants["signals_module"] = extra["signals"]
        if extra.get("data_snapshot"):
            snap_now = d.read_manifest()["snapshot_id"]
            if snap_now != extra["data_snapshot"]:
                raise Refusal(f"list {list_id} is pinned to store snapshot {extra['data_snapshot'][:12]}, the store "
                              f"is {snap_now[:12]}")
            constants["data_snapshot"] = extra["data_snapshot"]
        for k in ("sub_period_start", "confirm"):
            if k in extra:
                constants["evaluation"][k] = extra[k]
    fp = d.fingerprint_fn()
    if not isinstance(fp, str) or not fp:
        raise Refusal(f"registry fingerprint must be a non-empty string, got {fp!r}")
    components = {
        "hash_version": HASH_VERSION,
        "list": list_id,
        "spec": f"{spec_name}/{version}",
        "hypotheses_file_sha256": _sha256(md_bytes),
        "registry_fingerprint": fp,
        "portfolio_sha256": _sha256(L.canonical_json(constants).encode("utf-8")),
        "windows_sha256": c["windows_hash"],
    }
    list_hash = _sha256(L.canonical_json(components).encode("utf-8"))
    K = len(hyps)
    thr = stats.bonferroni_t(constants["pass_rule"]["alpha"], K + int(constants["pass_rule"].get("K_prior", 0)))
    body = L.canonical_json({"spec": f"{spec_name}/{version}", "list_hash": list_hash, "components": components,
                             "portfolio": constants, "hypotheses": hyps, "K": K, "t_threshold": thr,
                             "hypotheses_file": f"lab/HYPOTHESES_{list_id}.md"})
    return FrozenList(list_id, spec_name, version, components, list_hash, body, constants, hyps, K, thr)


def _component_diff(registered_body: str, current: FrozenList) -> list[str]:
    try:
        old = json.loads(registered_body)["components"]
    except (ValueError, KeyError, TypeError):
        return ["registered body is unreadable"]
    keys = sorted(set(old) | set(current.components))
    return [f"{k}: registered {str(old.get(k))[:16]}.. now {str(current.components.get(k))[:16]}.."
            for k in keys if old.get(k) != current.components.get(k)]


def verified_list(d: Deps, market: str, list_id: str) -> FrozenList:
    """The current list, refused unless it is registered with exactly this hash."""
    fl = compute_list(d, market, list_id)
    reg = d.ledger.get_spec(fl.spec_name, fl.spec_version)
    if reg is None:
        raise Refusal(f"list {list_id} is not frozen; run 'python -m lab.track_a freeze --market {market} "
                      f"--list {list_id}' first")
    if reg["sha256"] != fl.list_hash:  # the hash decides; the body is the human-readable record
        diff = _component_diff(reg["body"], fl)
        raise Refusal(f"list {list_id} changed since it was frozen (registered {reg['sha256'][:12]}, now "
                      f"{fl.list_hash[:12]}); changed components: {diff or ['body']}")
    return fl


# ------------------------------------------------------------------------------------------------- helpers
def _clean_json(o: Any) -> Any:
    """JSON-safe copy: numpy -> python, non-finite floats -> None, tuples -> lists, datetime64 -> str."""
    if isinstance(o, dict):
        return {str(k): _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean_json(v) for v in o.tolist()]
    if isinstance(o, np.datetime64):
        return str(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, Path):
        return str(o)
    return o


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _check_writable(directory: Path) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / f".probe.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        probe.write_bytes(b"ok")
        probe.unlink()
    except OSError as exc:
        raise Refusal(f"report directory {directory} is not writable: {exc}")


def _report_paths(d: Deps, market: str, list_id: str, stage: str, snapshot_id: str) -> dict[str, Path]:
    stem = f"track_a_{market}_{list_id.split('_', 1)[1]}_{stage}_{snapshot_id[:8]}"
    base = Path(d.report_dir)
    return {"json": base / f"{stem}.json", "md": base / f"{stem}.md", "daily": base / f"{stem}_daily.npz"}


def _f(x: Any, nd: int = 2) -> str:
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


# ---------------------------------------------------------------------------------------------- statistics
def summarize(res1: Any, res2: Any, constants: Mapping[str, Any]) -> dict:
    """Statistics of one (hypothesis, mode) from its cost x1 and cost x stress backtests (already trimmed)."""
    nw = int(constants["nw_lags"])
    bs = constants["bootstrap"]
    net = np.asarray(res1.net, dtype=float)
    dates = np.asarray(res1.dates)
    yt = stats.yearly_table(dates, net)
    n_years = int(len(yt))
    n_pos = int((yt["cum_ret"] > 0).sum()) if n_years else 0
    sub = dates >= np.datetime64(constants["evaluation"]["sub_period_start"], "D")
    lo, hi = stats.block_bootstrap_ci(net, block=int(bs["block"]), n=int(bs["n"]), seed=int(bs["seed"]),
                                      alpha=float(bs["alpha"]))
    return {
        "n_days": int(net.size),
        "first_date": str(dates[0]) if dates.size else None,
        "last_date": str(dates[-1]) if dates.size else None,
        "sharpe": stats.sharpe_ann(net),
        "t": stats.t_stat(net, nw_lags=nw),
        "sharpe_ci95": [lo, hi],
        "ann_ret": float(np.mean(net) * stats.PERIODS_PER_YEAR) if net.size else float("nan"),
        "ann_vol": float(np.std(net, ddof=1) * math.sqrt(stats.PERIODS_PER_YEAR)) if net.size > 1 else float("nan"),
        "gross_sharpe": stats.sharpe_ann(res1.gross),
        "cost_ann": float(np.mean(res1.cost) * stats.PERIODS_PER_YEAR) if net.size else float("nan"),
        "n_years": n_years,
        "n_positive_years": n_pos,
        "positive_year_share": (n_pos / n_years) if n_years else float("nan"),
        "turnover_mean": float(np.mean(res1.turnover)) if net.size else float("nan"),
        "turnover_mean_half_sum": float(np.mean(res1.turnover) / 2.0) if net.size else float("nan"),
        "n_long_mean": float(np.mean(res1.n_long)) if net.size else float("nan"),
        "n_short_mean": float(np.mean(res1.n_short)) if net.size else float("nan"),
        "hedge_notional_mean": float(np.mean(res1.hedge_notional)) if net.size else float("nan"),
        "sharpe_cost_stress": stats.sharpe_ann(res2.net),
        "t_cost_stress": stats.t_stat(res2.net, nw_lags=nw),
        "sharpe_from_sub_start": stats.sharpe_ann(net[sub]),
        "t_from_sub_start": stats.t_stat(net[sub], nw_lags=nw),
        "n_days_from_sub_start": int(sub.sum()),
        "yearly": [{"year": int(y), **{k: row[k] for k in ("n_days", "ann_ret", "sharpe", "cum_ret", "max_dd")}}
                   for y, row in yt.iterrows()],
        "meta": {k: res1.meta.get(k) for k in ("params_hash", "n_beta_fallback", "n_delist_cashouts",
                                                "n_frozen_untradable", "n_stale_positions_end", "rebalance")},
    }


def verdict(lh: Mapping[str, Any], t_threshold: float, constants: Mapping[str, Any]) -> dict:
    """The pass rule of the frozen list (a non-finite statistic fails its condition)."""
    rule = constants["pass_rule"]

    def ok(x: Any, pred: Callable[[float], bool]) -> bool:
        return x is not None and isinstance(x, (int, float)) and math.isfinite(x) and pred(float(x))

    checks = {
        "t_at_least_threshold": ok(lh["t"], lambda v: v >= t_threshold),
        "stress_sharpe_positive": ok(lh["sharpe_cost_stress"], lambda v: v > 0),
        "positive_year_share_ok": ok(lh["positive_year_share"], lambda v: v >= rule["min_positive_year_share"]),
    }
    return {"passed": all(checks.values()), "checks": checks}


# --------------------------------------------------------------------------------------------- evaluation
def _evaluate(ws: L.WindowSlice, d: Deps, fl: FrozenList, hyp_ids: Sequence[str]) -> tuple[dict, dict, dict]:
    """Universe, hedge, signals and backtests on the released slice only. Returns (per-hypothesis results,
    daily arrays, universe/panel info)."""
    panel = ws.panel
    P = fl.constants
    dates = np.asarray(panel.dates).astype("datetime64[D]")
    if dates.size == 0 or dates.max() > ws.eval_end:
        raise L.LedgerError(f"evaluation panel extends past eval_end {ws.eval_end}")  # never expected
    if getattr(panel, "eval_start", None) != ws.eval_start or getattr(panel, "eval_end", None) != ws.eval_end:
        raise L.LedgerError("evaluation panel does not carry the slice's eval_start/eval_end")
    u = P["universe"]
    universe = np.asarray(d.universe_fn(panel, n=u["n"], refresh=u["refresh"], min_history=u["min_history"],
                                        exclude_sids=(u["hedge_sid"],), **_screen_kwargs(u)), dtype=bool)
    hedge = np.asarray(d.hedge_fn(panel), dtype=float)
    results: dict[str, dict] = {}
    daily: dict[str, np.ndarray] = {}
    eval_dates = None
    for hid in hyp_ids:
        spec = d.registry[hid]
        rb = int(P["rebalance"][spec.speed])
        sig = np.asarray(d.compute_fn(panel, hid, hedge), dtype=float)
        per_mode = {}
        for mode in P["modes"]:
            runs = {}
            for cm in P["cost_mults"]:
                res = run_backtest(panel, sig, universe, mode=mode, q=P["q"], rebalance=rb, lag=P["lag"],
                                   cost_mult=cm, hedge_ret=hedge if mode == "lh" else None,
                                   weighting=P["weighting"], costs=DEFAULT_COSTS, beta_window=P["beta_window"],
                                   beta_fallback=P["beta_fallback"], spec_hash=fl.list_hash)
                res = res.trimmed(ws.eval_start, ws.eval_end)
                if res.dates.size == 0 or res.dates[0] < ws.eval_start or res.dates[-1] > ws.eval_end:
                    raise L.LedgerError(f"{hid}/{mode}: backtest output outside the evaluation range")
                if eval_dates is None:
                    eval_dates = res.dates
                elif not np.array_equal(eval_dates, res.dates):
                    raise L.LedgerError(f"{hid}/{mode}: evaluation dates differ between backtests")
                runs[cm] = res
                daily[f"{hid}__{mode}__x{cm:g}__net"] = res.net
                if cm == P["cost_mults"][0]:
                    for k in ("gross", "cost", "turnover"):
                        daily[f"{hid}__{mode}__x{cm:g}__{k}"] = getattr(res, k)
            per_mode[mode] = summarize(runs[P["cost_mults"][0]], runs[P["cost_stress_mult"]], P)
            per_mode[mode]["rebalance"] = rb
        v = verdict(per_mode[P["primary_mode"]], fl.t_threshold, P)
        results[hid] = {"id": hid, "name": str(spec.name), "sign": int(spec.sign), "speed": str(spec.speed),
                        **per_mode, "verdict": v}
    daily["dates"] = eval_dates.astype("datetime64[D]").astype(str) if eval_dates is not None else np.array([])
    e_mask = (dates >= ws.eval_start) & (dates <= ws.eval_end)
    with np.errstate(invalid="ignore"):
        delist_rows = np.isfinite(panel.ret) & np.isnan(panel.close)
    info = {
        "universe_meta": d.universe_meta_fn(panel, universe),
        "panel": {"n_rows": int(panel.T), "n_sids": int(panel.N), "first_date": str(dates[0]),
                  "last_date": str(dates[-1]), "n_eval_rows": int(e_mask.sum()),
                  "n_delist_returns_in_slice": int(delist_rows.sum()),
                  "n_delist_returns_in_eval": int(delist_rows[e_mask].sum()),
                  "delist_ret_perf": panel.meta.get("delist_ret_perf"),
                  "note": "construction counts of the full-history panel are not reported: they include rows "
                          "after the evaluation end"},
        "hedge_finite_share_eval": float(np.mean(np.isfinite(hedge[e_mask]))) if e_mask.any() else float("nan"),
    }
    return results, daily, info


def _acquire_slice(d: Deps, market: str, stage: str, fl: FrozenList, manifest: dict, clusters: Sequence[str],
                   state: dict) -> L.WindowSlice:
    """Build the full panel, run the free pre-flight on the selection panel, charge the read, release the slice
    and drop the full panel. Only the ``WindowSlice`` leaves this function."""
    try:
        full = d.build_panel()
    except _data_errors() as exc:
        raise Refusal(f"cannot build the panel from the store ({type(exc).__name__}: {exc}); nothing was read")
    if getattr(full, "snapshot_id", None) != manifest["snapshot_id"]:
        raise Refusal(f"panel snapshot {getattr(full, 'snapshot_id', None)!r} differs from the manifest "
                      f"{manifest['snapshot_id']!r}")
    if stage == "prelim":
        _hedge_preflight(d, d.ledger.selection_panel(full, market), fl)
        token = d.ledger.authorize_read(market, "validation", fl.list_hash, PRELIM_PURPOSE)
        state["token"] = token
        ws = d.ledger.window_slice(full, market, "validation", token, include_selection=True)
    else:
        try:
            token = d.ledger.authorize_read(market, "sealed", fl.list_hash, CONFIRM_PURPOSE, clusters=tuple(clusters))
        except L.DataGradeError as exc:
            raise DataGradeRefusal(f"the ledger refused the sealed read (DataGradeError): {exc}. On survivors-only data the sealed "
                                   "window stays closed; no sealed read was charged.") from exc
        state["token"] = token
        ws = d.ledger.window_slice(full, market, "sealed", token, warmup_days=int(
            fl.constants["evaluation"].get("confirm_warmup_days", L.MAX_WARMUP_DAYS)))
    del full
    return ws


def _data_errors() -> tuple[type[BaseException], ...]:
    """Store/panel errors that mean "the data is not usable" (a refusal before any read, not a crash)."""
    from lab.panel import PanelError
    from lab.store import StoreError
    return (StoreError, PanelError)


def _hedge_preflight(d: Deps, sel: Any, fl: FrozenList) -> None:
    """Free check on the selection panel: the hedge return must be finite on every row from the first row with a
    non-empty universe (``run_backtest`` raises when a held hedge has no return). No performance is computed."""
    u = fl.constants["universe"]
    uni = np.asarray(d.universe_fn(sel, n=u["n"], refresh=u["refresh"], min_history=u["min_history"],
                                   exclude_sids=(u["hedge_sid"],), **_screen_kwargs(u)), dtype=bool)
    if not uni.any():
        raise Refusal("the universe is empty on the whole selection panel")
    first = int(np.argmax(uni.any(axis=1)))
    h = np.asarray(d.hedge_fn(sel), dtype=float)
    bad = ~np.isfinite(h[first:])
    if bad.any():
        raise Refusal(f"hedge return is missing on {int(bad.sum())} selection rows after the universe starts "
                      f"(first {np.asarray(sel.dates)[first + int(np.argmax(bad))]}); the lh backtest would fail")


# ------------------------------------------------------------------------------------------------- reports
def _grade_banner(grade: str, stage: str) -> str:
    if grade == "survivors_only":
        return SURVIVORS_BANNER
    if stage == "prelim":
        return ("상장폐지된 종목까지 포함한 데이터로 잰 예비 결과입니다. 확인 단계를 거치기 전까지는 검증된 결과가 "
                "아닙니다")
    return "확인 단계 결과입니다. 봉인해 둔 기간의 데이터를 이번에 한 번만 열어 보았습니다"


def render_markdown(rep: Mapping[str, Any]) -> str:
    """Korean report for a non-statistician owner (plain sentences; only 'Sharpe' and 't값' as terms)."""
    stage = rep["stage"]
    title = "예비 결과" if stage == "prelim" else "확인 결과"
    hyps = rep["hypotheses"]
    passed = rep["passed_ids"]
    rem = rep["ledger_counts"]["remaining"]
    sub_year = str(rep.get("parameters", {}).get("evaluation", {}).get("sub_period_start", "2015-01-01"))[:4]
    k_note = (f" (이전 목록까지 누적 {rep['K_total']}개로 기준을 잡았습니다)"
              if rep.get("K_total") and rep["K_total"] != rep["K"] else "")
    period = ("선택 구간과 검증 구간을 합친 기간입니다. 검증 구간 읽기 기회를 1번 썼습니다"
              if stage == "prelim" else "봉인 구간입니다. 봉인 구간 읽기 기회를 1번 썼습니다")
    lines = [
        f"# Track A {title}: 미국 주식, 가설 목록 {rep['list']}",
        "",
        f"> **{_grade_banner(rep['data_grade'], stage)}.**",
        "",
        f"- 평가 기간: {rep['eval_start']} ~ {rep['eval_end']} ({period}).",
        f"- 시험한 가설 수: {rep['K']}개{k_note}. 가설이 많을수록 우연히 좋아 보이는 것이 섞이므로, 통과 기준 t값을 "
        f"{rep['t_threshold']:.2f} 이상으로 높게 잡았습니다.",
        f"- 통과한 가설: {len(passed)}개" + (f" ({', '.join(passed)})." if passed else "."),
        "",
        "## 결과 표",
        "",
        "| ID | 이름 | 헤지 방식 순 Sharpe | t값 | 비용 2배 Sharpe | 플러스 연도 비율 | 롱숏 방식 Sharpe | 일 회전율 "
        f"| {sub_year}년 이후 Sharpe | 판정 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for hid in sorted(hyps):
        h = hyps[hid]
        lh, ls = h["lh"], h["ls"]
        share = lh["positive_year_share"]
        share_s = "-" if share is None else f"{share * 100:.0f}% ({lh['n_positive_years']}/{lh['n_years']}년)"
        v = "통과 (확인 필요)" if h["verdict"]["passed"] and stage == "prelim" else (
            "통과" if h["verdict"]["passed"] else "탈락")
        lines.append(f"| {hid} | {h['name']} | {_f(lh['sharpe'])} | {_f(lh['t'])} | {_f(lh['sharpe_cost_stress'])} "
                     f"| {share_s} | {_f(ls['sharpe'])} | {_f(lh['turnover_mean'], 3)} "
                     f"| {_f(lh['sharpe_from_sub_start'])} | {v} |")
    n_bt = rep["counts_tested"]
    lines += [
        "",
        "## 읽는 법",
        "",
        "- Sharpe: 벌어들인 수익을 수익의 흔들림으로 나눈 값입니다. 0보다 크면 비용을 빼고도 벌었다는 뜻이고, "
        "클수록 꾸준하게 벌었다는 뜻입니다.",
        "- t값: 이 수익이 운으로 나왔을 가능성이 얼마나 낮은지를 나타내는 값입니다. 클수록 운이 아닐 가능성이 "
        "큽니다.",
        "- 헤지 방식은 좋아 보이는 종목을 사고, 같은 크기만큼 나스닥100 묶음(QQQ)을 팔아 시장 전체의 오르내림을 "
        "지운 방식입니다. 롱숏 방식은 좋아 보이는 종목을 사고 나빠 보이는 종목을 파는 방식입니다.",
        f"- 통과하려면 세 가지를 모두 채워야 합니다. 헤지 방식의 t값이 {rep['t_threshold']:.2f} 이상일 것, "
        "거래 비용을 2배로 잡아도 Sharpe가 0보다 클 것, 평가 기간의 해 가운데 60% 이상이 플러스로 끝났을 것.",
        "- 일 회전율은 하루에 사고판 금액을 전체 자산으로 나눈 값의 평균입니다. 클수록 거래가 잦고 비용이 큽니다.",
        f"- {sub_year}년 이후 Sharpe는 참고용입니다. 판정에는 쓰지 않습니다.",
    ]
    if stage == "prelim":
        lines.append("- 여기서 통과는 \"더 확인해 볼 가치가 있다\"는 뜻이지 \"검증되었다\"는 뜻이 아닙니다.")
    lines += [
        "",
        "## 이번에 시험한 것",
        "",
        f"- 가설 {n_bt['hypotheses']}개마다 두 방식(헤지, 롱숏)과 두 비용 수준(1배, 2배)으로 모두 "
        f"{n_bt['backtests']}번 계산했습니다.",
        f"- 기록장에 남은 시험 횟수(이 시장, 지금까지 전체): {rep['ledger_counts']['trials']['total_evals']}번.",
        "- 통과하지 못한 가설도 모두 '시험했고 탈락'으로 기록되며, 나중에 시험 횟수에 계속 포함됩니다.",
        "",
        "## 남은 읽기 기회",
        "",
        f"- 검증 구간: 이번 분기 {rem['validation_this_quarter']}번, 전체 {rem['validation_lifetime']}번 남았습니다.",
        f"- 봉인 구간: {rem['sealed_lifetime']}번 남았습니다. 봉인 구간은 상장폐지 종목까지 포함한 데이터가 "
        "갖춰져야 열 수 있습니다.",
        "",
        "## 기록용 번호",
        "",
        f"- 데이터 묶음 번호: {rep['snapshot_id']}",
        f"- 프로그램 버전 번호: {rep['code_commit']}" + (" (lab 폴더에 저장되지 않은 수정이 있었습니다)"
                                                      if rep.get("code_dirty_lab") else ""),
        f"- 가설 목록 고유번호: {rep['list_hash']}",
        f"- 읽기 기록 번호: {rep['read_id']}",
        "",
    ]
    return "\n".join(lines)


def _write_reports(paths: Mapping[str, Path], rep: Mapping[str, Any], daily: Mapping[str, np.ndarray] | None
                   ) -> None:
    _atomic_write(paths["json"], json.dumps(_clean_json(rep), indent=1, sort_keys=True,
                                            allow_nan=False).encode("utf-8"))
    _atomic_write(paths["md"], render_markdown(rep).encode("utf-8"))
    if daily is not None:
        tmp = paths["daily"].with_name(f".{paths['daily'].stem}.{uuid.uuid4().hex[:8]}.tmp.npz")
        try:
            np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in daily.items()})
            os.replace(tmp, paths["daily"])
        finally:
            if tmp.exists():
                tmp.unlink()


# ------------------------------------------------------------------------------------------------- commands
def _say(msg: str) -> None:
    print(msg, flush=True)


def cmd_freeze(d: Deps, market: str, list_id: str, freeze_windows: bool) -> int:
    """Freeze the list (one-way). Requires the market's windows frozen (or ``--freeze-windows``)."""
    if not d.ledger.counts(market)["windows_frozen"]:
        if not freeze_windows:
            raise Refusal(f"the windows of market {market!r} are not frozen. Freezing them is one-way; if "
                          f"lab/windows.json is final, pass --freeze-windows")
        h = d.ledger.freeze_windows(market)
        _say(f"windows of market {market} frozen: {h}")
    fl = compute_list(d, market, list_id)
    reg = d.ledger.get_spec(fl.spec_name, fl.spec_version)
    if reg is not None:
        if reg["sha256"] == fl.list_hash:
            _say(f"list {list_id} is already frozen (unchanged): {fl.list_hash}")
            return EXIT_OK
        raise Refusal(f"list {list_id} is already frozen with a different content; changed: "
                      f"{_component_diff(reg['body'], fl)}. A changed list needs a new version.")
    try:
        d.ledger.register_spec(fl.spec_name, fl.spec_version, fl.list_hash, fl.body)
    except L.SpecConflict as exc:
        raise Refusal(str(exc)) from exc
    _say(f"list {list_id} frozen as {fl.spec_name}/{fl.spec_version} (K={fl.K}, t threshold {fl.t_threshold:.4f})")
    _say(fl.list_hash)
    return EXIT_OK


def _stage_reads(d: Deps, market: str, list_hash: str, stage: str) -> list[dict]:
    window, purpose = ("validation", PRELIM_PURPOSE) if stage == "prelim" else ("sealed", CONFIRM_PURPOSE)
    return [r for r in d.ledger.reads_for_spec(market, list_hash, window) if r["purpose"] == purpose]


def _show_existing(d: Deps, market: str, prev: dict, stage: str) -> int:
    if prev["closed_ts"] is None:
        raise Refusal(f"the {stage} read {prev['id']} of this list was charged at {prev['ts']} and never closed "
                      "(crashed run). The read is spent and a list runs once per stage; nothing was re-run. A "
                      "corrected list needs a new version (it counts as additional tests).")
    res = prev["result"] or {}
    paths = {k: Path(v) for k, v in (res.get("report_paths") or {}).items()}
    _say(f"stage {stage} of this list already ran (read {prev['id']}, closed {prev['closed_ts']}, passed="
         f"{prev['passed']}); not re-running and no read charged.")
    missing = [k for k in ("json", "md") if k in paths and not paths[k].exists()]
    if missing:
        rep = dict(res)
        rep["ledger_counts"] = d.ledger.counts(market)
        rep["regenerated_from_ledger"] = True
        _write_reports(paths, rep, None)
        _say(f"report files {missing} were missing and were regenerated from the ledger record "
             "(daily series cannot be regenerated)")
    for k in ("json", "md", "daily"):
        if k in paths:
            _say(f"{k}: {paths[k]}" + ("" if paths[k].exists() else " (missing)"))
    return EXIT_OK


def cmd_run(d: Deps, market: str, list_id: str, stage: str) -> int:
    """Run one stage of the frozen list (see module docstring)."""
    if stage not in STAGES:
        raise Refusal(f"stage must be one of {STAGES}")
    fl = verified_list(d, market, list_id)
    if stage == "confirm" and not fl.constants["evaluation"].get("confirm_enabled", False):
        raise Refusal(f"the confirm stage is disabled for list {fl.list_id}: "
                      f"{fl.constants['evaluation'].get('confirm')}. No sealed read was spent.")
    prev = _stage_reads(d, market, fl.list_hash, stage)
    if prev:
        return _show_existing(d, market, prev[0], stage)
    clusters: list[str] = []
    hyp_ids = [h["id"] for h in fl.hypotheses]
    if stage == "confirm":
        pre = [r for r in _stage_reads(d, market, fl.list_hash, "prelim") if r["closed_ts"] is not None]
        if not pre:
            raise Refusal("the preliminary stage of this list has no closed result; run --stage prelim first")
        clusters = sorted((pre[0]["result"] or {}).get("passed_ids") or [])
        if not clusters:
            raise Refusal("no hypothesis passed the preliminary stage; nothing to confirm (no sealed read spent)")
        hyp_ids = clusters
    try:
        changed = d.verify_manifest()
        manifest = d.read_manifest()
    except _data_errors() as exc:
        raise Refusal(f"the store manifest cannot be verified ({type(exc).__name__}: {exc}); write the store and "
                      "its manifest first")
    if changed:
        raise Refusal(f"the store does not match its manifest ({len(changed)} files changed/added/removed, e.g. "
                      f"{changed[:3]}); write a new manifest (new snapshot) before running")
    counts0 = d.ledger.counts(market)
    grade = counts0["data_grade"]
    if manifest.get("data_grade") != grade:
        raise Refusal(f"data grade now {grade!r} but the snapshot manifest records {manifest.get('data_grade')!r}")
    code = d.code_version_fn()
    if not code.get("code_commit"):
        raise Refusal("no code commit available")
    paths = _report_paths(d, market, fl.list_id, stage, manifest["snapshot_id"])
    _check_writable(Path(d.report_dir))

    state: dict = {"token": None, "closed": False}
    try:
        ws = _acquire_slice(d, market, stage, fl, manifest, clusters, state)
        token = state["token"]
        results, daily, info = _evaluate(ws, d, fl, hyp_ids)
        passed_ids = sorted(h for h, r in results.items() if r["verdict"]["passed"])
        window_label = f"{ws.eval_start}..{ws.eval_end}"
        for hid in hyp_ids:
            for mode in fl.constants["modes"]:
                d.ledger.record_trials(market, TRACK, hid, fl.list_hash, 1, window="selection",
                                       note=f"stage={stage} mode={mode} eval={window_label} read={token.id} "
                                            f"list={fl.list_id} cost_mults={fl.constants['cost_mults']}")
        snapshot = str(ws.panel.snapshot_id)
        rep = {
            "stage": stage, "market": market, "list": fl.list_id, "spec": f"{fl.spec_name}/{fl.spec_version}",
            "list_hash": fl.list_hash, "components": fl.components, "parameters": fl.constants,
            "data_grade": grade, "snapshot_id": snapshot, "code_commit": code["code_commit"],
            "code_dirty_lab": bool(code.get("code_dirty_lab")), "read_id": token.id, "window": ws.window,
            "include_selection": ws.include_selection, "eval_start": str(ws.eval_start),
            "eval_end": str(ws.eval_end), "warmup_start": str(ws.warmup_start), "K": fl.K,
            "K_total": fl.K + int(fl.constants["pass_rule"].get("K_prior", 0)),
            "t_threshold": fl.t_threshold, "hypothesis_ids_evaluated": list(hyp_ids), "passed_ids": passed_ids,
            "hypotheses": results, **info,
            "counts_tested": {"hypotheses": len(hyp_ids), "modes": len(fl.constants["modes"]),
                              "cost_levels": len(fl.constants["cost_mults"]),
                              "backtests": len(hyp_ids) * len(fl.constants["modes"])
                              * len(fl.constants["cost_mults"])},
            "report_paths": {k: str(v) for k, v in paths.items()},
        }
        if stage == "confirm":
            rep["prelim_read_id"] = pre[0]["id"]
            rep["confirm_bundle_rule"] = "ledger passed = every confirmed hypothesis passed (a failed bundle bans " \
                                         "all its clusters)"
        bundle_passed = bool(passed_ids) if stage == "prelim" else (set(passed_ids) == set(hyp_ids))
        d.ledger.record_result(token, _clean_json(rep), bundle_passed, code_commit=code["code_commit"],
                               snapshot_id=snapshot)
        state["closed"] = True
        rep["ledger_counts"] = d.ledger.counts(market)
        rep["ledger_passed"] = bundle_passed
        _write_reports(paths, rep, daily)
    except Refusal:
        if state["token"] is not None:
            _say(f"NOTE: read {state['token'].id} was charged before this refusal and stays recorded")
        raise
    except Exception as exc:
        tok = state["token"]
        if tok is None and isinstance(exc, L.LedgerError):
            raise  # e.g. BudgetExceeded / AlreadyRead / ClusterBanned from authorize_read: a refusal, nothing charged
        if tok is not None and state["closed"]:
            print(f"ERROR after the {tok.window} read {tok.id} was closed with its result: the ledger holds the full "
                  "result; re-running this stage writes the missing report files from it without a new read "
                  "(the daily series file cannot be regenerated).", file=sys.stderr)
        elif tok is not None:
            print(f"ERROR after the {tok.window} read {tok.id} was charged: the read stays recorded (unclosed) and "
                  "this list cannot be re-run for this stage.", file=sys.stderr)
        else:
            print("ERROR before any read was charged.", file=sys.stderr)
        traceback.print_exc()
        return EXIT_ERROR
    _say(f"stage {stage} done: K={fl.K}, threshold t>={fl.t_threshold:.2f}, passed {passed_ids or 'none'}")
    _say(f"report: {paths['md']}")
    _say(f"json:   {paths['json']}")
    return EXIT_OK


def cmd_status(d: Deps, market: str, list_id: str) -> int:
    """Ledger counts and the state of the list (frozen? hash still matches? stages run?)."""
    c = d.ledger.counts(market)
    _say(f"market {market}: windows frozen={c['windows_frozen']} hash={c['windows_hash'][:12]} "
         f"data grade={c['data_grade']} quarter={c['quarter']}")
    _say(f"trials: rows={c['trials']['rows']} evals={c['trials']['total_evals']}")
    for w, r in c["reads"].items():
        _say(f"reads {w}: {r}")
    _say(f"remaining: {c['remaining']}")
    list_id, name, version = parse_list_id(market, list_id)
    reg = d.ledger.get_spec(name, version)
    if reg is None:
        _say(f"list {list_id}: not frozen")
        return EXIT_OK
    _say(f"list {list_id}: frozen {reg['ts']} hash {reg['sha256']}")
    try:
        verified_list(d, market, list_id)
        _say("list hash: current files match the frozen list")
    except Refusal as exc:
        _say(f"list hash: MISMATCH -- {exc}")
    for stage in STAGES:
        rows = _stage_reads(d, market, reg["sha256"], stage)
        if not rows:
            _say(f"stage {stage}: not run")
        for r in rows:
            _say(f"stage {stage}: read {r['id']} ts={r['ts']} closed={r['closed_ts']} passed={r['passed']} "
                 f"passed_ids={(r['result'] or {}).get('passed_ids')}")
    return EXIT_OK


def run_command(argv: Sequence[str] | None = None, deps: Deps | None = None) -> int:
    """Parse ``argv`` and run; ``deps`` is a test seam (the CLI never sets it)."""
    ap = argparse.ArgumentParser(prog="python -m lab.track_a", description="Track A pre-registered list runner")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("freeze", "run", "status"):
        p = sub.add_parser(name)
        p.add_argument("--market", required=True)
        p.add_argument("--list", required=True, dest="list_id")
        if name == "freeze":
            p.add_argument("--freeze-windows", action="store_true")
        if name == "run":
            p.add_argument("--stage", required=True, choices=STAGES)
    args = ap.parse_args(argv)
    try:
        if deps is None:
            m = _LIST_RE.match(args.list_id or "")
            extra = LIST_VERSIONS.get(m.group(2)) if m else None
            if extra:
                import importlib
                mod = importlib.import_module(extra["signals"])
                from lab import signals as _s0
                deps = Deps(registry=mod.REGISTRY, compute_fn=mod.compute, fingerprint_fn=mod.registry_fingerprint,
                            rebalance=_s0.REBALANCE)
        d = (deps or Deps()).resolved()
        if args.command == "freeze":
            return cmd_freeze(d, args.market, args.list_id, args.freeze_windows)
        if args.command == "run":
            return cmd_run(d, args.market, args.list_id, args.stage)
        return cmd_status(d, args.market, args.list_id)
    except Refusal as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return exc.exit_code
    except L.LedgerError as exc:
        print(f"REFUSED by the ledger ({type(exc).__name__}): {exc}", file=sys.stderr)
        return EXIT_REFUSED


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    return run_command(argv)


if __name__ == "__main__":
    sys.exit(main())
