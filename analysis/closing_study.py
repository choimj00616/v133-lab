#!/usr/bin/env python3
"""Closing study (2026-11-22 .. 2026-12-15): kill test + GO / NO-GO for the mh research line.

Why this exists
---------------
The owner stops the research and the server on 2026-12-15.  No promotion verdict is possible by
then under any honest rule (the automated gate needs a holdout >= 121 days, the forward lane
365 / 730 days).  The remaining weeks answer a narrower question: *with the corrected panel
(PANEL_VERSION 4, delisted names, real spot prices) and the corrected backtest, does any
candidate survive simple, pre-registered kill rules on history?*  The output is a kill test and
a GO / NO-GO recommendation for continuing later with the forward lane - never a promotion.

Everything runs on a local PC against a LOCAL copy of Bybit public history (``mh.histfetch`` is
key-less).  The live server is not touched, nothing is written into the repository, no order
endpoint is used.  docs/CLOSING_STUDY.md is the long description (Korean).

Subcommands (all write only into the study directory outside the repo; dry unless --apply)
----------------------------------------------------------------------------------------------
``freeze``      validate the spec (docs/prereg/CLOSING_STUDY_SPEC.json), hash it, store the frozen
                copy in the state dir.  A second freeze with different content is refused.
``fetch-plan``  print the exact environment + ``python -B -m mh.histfetch`` lines (never runs them).
``build``       build the H2-SEALED panel of one lane (``panel.build(end_ms=H2_START_MS)``).
``explore``     SELECTION + H1 metrics, kill rules, for the candidates of one lane (H2 sealed).
``final``       on/after 2026-12-15 UTC only (no override): reads H2 exactly once per lane,
                stores the result append-only; a second call returns the stored result.
``report``      merge every lane's explore (+ final) output into the Korean closing report.

The H2 seal
-----------
H2 = 2026-11-16 00:00 UTC (``mhconfig.H2_START_MS``) onward.  Exploratory code only ever sees a
panel built with ``end_ms = H2_START_MS`` (raw data at/after H2 is never read into it), and every
exploratory entry point re-checks ``ts[-1] + EXEC_MS <= H2_START_MS`` (the boundary of
``validate.h2_index``) and that no per-column status time from H2 is present.  The only code path
that builds an unsealed panel is ``_final_panel``, reached only from ``final`` after the date check.
``final`` builds that panel in memory (nothing computed, nothing printed), checks that it covers
H2, then writes append-only claim files (state dir AND history dir) BEFORE any H2 return is
computed: a crash after the claim can never allow a second read, and a second study root on the
same history directory is refused too.

H2 is DESCRIPTIVE ONLY: 22-30 days cannot confirm anything; it never changes a kill label or the
GO / NO-GO decision (the report prints a flag when it contradicts the history result).
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
import types

import numpy as np

ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ANALYSIS_DIR)
SRC = os.path.join(REPO, "src")
SPEC_PATH = os.path.join(REPO, "docs", "prereg", "CLOSING_STUDY_SPEC.json")
DRAFT_PATH = os.path.join(REPO, "docs", "prereg", "FORWARD_LANE_SPEC_DRAFT.json")
REPORTS_DIR = os.path.join(REPO, "reports")
# committed reports the legacy-lineage candidates are taken from (file order = dedupe priority)
LEGACY_REPORTS = ("mh_latest.json", "mh_latest_v2.json", "mh_latest_1h.json", "mh_latest_v2_1h.json",
                  "mh_latest_1d.json", "mh_latest_v2_1d.json")
LEGACY_TOP_N = 2

DAY_MS = 86_400_000
HOUR_MS = 3_600_000
HOLDOUT_START_MS = 1784332800000        # 2026-07-18 00:00 UTC (== mhconfig.HOLDOUT_START_MS)
H2_START_MS = 1794787200000             # 2026-11-16 00:00 UTC (== mhconfig.H2_START_MS)
FINAL_NOT_BEFORE_MS = 1797292800000     # 2026-12-15 00:00 UTC
FINAL_MIN_H2_DAYS = 22                  # final refuses (before its claim) a panel with fewer H2 days
FINAL_MAX_DATA_LAG_MS = 2 * DAY_MS      # ... or whose last bar is older than this at the read
LANES = ("4h", "1h", "1d")              # every lane built from kline_60 (one download serves all)
# 1h lane: memory knob only (panel.build fails closed when the ever-in-universe columns do not fit
# CELL_BUDGET; raising it keeps MORE columns, never fewer, and changes no number)
CELL_BUDGET_1H = 60_000_000
HIST_FREEZE_MARK = "_closing_study_freeze.json"      # in the history dir: one spec per data dir
HIST_CLAIM_MARK = "_closing_study_h2_claim_{lane}.json"
STUDY_SPEC_VERSION = 1
SERVER_BASE = "/opt/v133_evo"
EXTERNAL_IDS = ("xs_funding_carry", "xs_momentum_2w")
BUNDLE_ID = "B1"
# optional data kinds a terminal can depend on (panel field -> histfetch kind)
PROBE_FIELDS = {"oi": "oi", "prem": "premium", "fund_last": "funding", "fund_sig": "funding",
                "fund": "funding", "spx": "spot"}
COVERAGE_FIELD = {"oi": "oi", "premium": "prem", "funding": "fund_last", "spot": "spx"}

STATEMENTS = {
    "no_promotion": "This study cannot promote anything. SURVIVES-HISTORY means 'not killed by the "
                    "pre-registered kill rules on history', never 'confirmed'.",
    "h2_descriptive": "The H2 read (2026-11-16 .. last complete UTC day at the final read, 22-30 days) is "
                      "DESCRIPTIVE ONLY: 22-30 days cannot confirm anything (a true annual Sharpe of 3 "
                      "gives an expected t of about 0.85 over 29 days). Sign and t are reported, with a "
                      "printed 'H2 CONTRADICTS' flag when every surviving supporting candidate has "
                      "H2 t <= -2; H2 changes no label and no recommendation, and promotes nothing.",
    "legacy_in_sample": "Selection-window numbers of legacy-lineage candidates are IN-SAMPLE: they were "
                        "found by a >1,000,000-trial search on that window, so even a candidate with no "
                        "edge can easily show a selection Sharpe above 1. For them SURVIVES-HISTORY means "
                        "only 'not broken by the bug fixes', never evidence. Their H1 window (the old "
                        "holdout, re-read 400+ times) is burned.",
    "go_basis": "The GO / NO-GO decision rests only on B1 and the externally motivated components "
                "xs_funding_carry and xs_momentum_2w. B1's selection numbers are partly in-sample too "
                "(components funding_rank_lineage and size_illiq_1d_lineage are simplified search outputs).",
    "h1_external": "For the externally motivated components (xs_funding_carry, xs_momentum_2w) H1 is "
                   "still informative: they were taken from published work, not from the search output.",
}


class StudyError(RuntimeError):
    """Refused (nothing read, nothing written)."""


class H2SealError(StudyError):
    """An exploratory path would see data at/after H2_START_MS, or final was called too early."""


class IntegrityError(StudyError):
    """Frozen state inconsistent: fail closed."""


# ================================================================== paths / environment
def _norm(p):
    return os.path.normcase(os.path.realpath(os.path.abspath(p)))


def inside(path, base):
    a, b = _norm(path), _norm(base)
    try:
        return os.path.commonpath([a, b]) == b
    except ValueError:                                   # different drives on Windows
        return False


def default_root():
    return os.environ.get("CLOSING_STUDY_ROOT") or os.path.join(os.path.dirname(REPO), "closing_study")


def resolve_paths(root=None):
    """All study paths.  Root: --root, else $CLOSING_STUDY_ROOT, else <repo>/../closing_study.
    The history base (EVO_BASE) may be moved with $CLOSING_STUDY_EVO_BASE.  Every path must be
    outside the repository and must not be the server's /opt/v133_evo."""
    root = os.path.abspath(root or default_root())
    evo = os.path.abspath(os.environ.get("CLOSING_STUDY_EVO_BASE") or os.path.join(root, "evo_base"))
    p = {"root": root, "evo_base": evo, "hist": os.path.join(evo, "data", "hist"),
         "evo_state": os.path.join(evo, "state"), "evo_db": os.path.join(evo, "db", "mh.sqlite"),
         "cache": os.path.join(root, "cache"), "state": os.path.join(root, "state"),
         "out": os.path.join(root, "out")}
    for k, v in p.items():
        check_outside_repo(v, k)
    return p


def check_outside_repo(path, what="path"):
    if inside(path, REPO):
        raise StudyError(f"{what} {path} is inside the repository {REPO}: refused (the study never "
                         "writes into the repo)")
    if _norm(path).replace("\\", "/").startswith(_norm(SERVER_BASE).replace("\\", "/")):
        raise StudyError(f"{what} {path} is the server base {SERVER_BASE}: refused")
    return path


def study_env(paths, lane):
    """Environment the mh modules must see.  src/config.py and mhconfig read these at IMPORT time:
    config.BASE = $EVO_BASE (default /opt/v133_evo) -> mhconfig.BASE, HIST_DIR = BASE/data/hist,
    LOG_DIR = BASE/logs, REPORT_DIR = BASE/reports; MH_STATE_DIR (default BASE/state); MH_DB
    (default BASE/db/mh.sqlite); MH_PANEL (default HIST_DIR/panel_<lane>.npz); MH_TF; MH_TERMS.
    panel.SPOT_META / histfetch.SPOT_META = HIST_DIR/spot_meta.parquet."""
    env = {"EVO_BASE": paths["evo_base"], "MH_STATE_DIR": paths["evo_state"], "MH_DB": paths["evo_db"],
           "MH_PANEL": os.path.join(paths["cache"], f"_mh_default_panel_{lane}_unused.npz"),
           "MH_TF": lane, "MH_TERMS": "V1", "PYTHONDONTWRITEBYTECODE": "1"}
    if lane == "1h":
        cur = int(os.environ.get("MH_CELL_BUDGET") or 0)
        env["MH_CELL_BUDGET"] = str(max(cur, CELL_BUDGET_1H))
    return env


def hist_marks(paths, lane=None):
    """Marker files in the HISTORY dir (not the study root): a second study root on the same data
    cannot freeze another spec or read H2 again."""
    f = os.path.join(paths["hist"], HIST_FREEZE_MARK)
    return f if lane is None else (f, os.path.join(paths["hist"], HIST_CLAIM_MARK.format(lane=lane)))


_MH = {}


def setup(paths, lane="4h"):
    """Set the environment, then import the mh modules (once per process; one process = one lane).
    -> namespace with C, B, V, G, F, PN, FL."""
    if lane not in LANES:
        raise StudyError(f"lane {lane!r} not in {LANES}")
    env = study_env(paths, lane)
    if _MH:
        M = _MH["ns"]
        if M.C.LANE != lane or _norm(M.C.BASE) != _norm(paths["evo_base"]):
            raise StudyError(f"mh already imported for lane {M.C.LANE} / base {M.C.BASE}; one process = "
                             f"one lane (asked {lane} / {paths['evo_base']})")
        return M
    if "mh.mhconfig" in sys.modules or "config" in sys.modules:
        # imported by someone else before setup(): only acceptable if it already points at the study
        C0 = sys.modules.get("mh.mhconfig")
        if C0 is None or C0.LANE != lane or _norm(C0.BASE) != _norm(paths["evo_base"]):
            raise StudyError("mh / config were imported before closing_study.setup() with another lane or "
                             "base: start a fresh process (mhconfig reads its paths at import time)")
    os.environ.update(env)
    sys.dont_write_bytecode = True
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    from mh import mhconfig as C
    from mh import backtest as B
    from mh import feats as F
    from mh import forward_lane as FL
    from mh import genome as G
    from mh import panel as PN
    from mh import validate as V
    M = types.SimpleNamespace(C=C, B=B, F=F, FL=FL, G=G, PN=PN, V=V)
    for what, v in (("HIST_DIR", C.HIST_DIR), ("STATE_DIR", C.STATE_DIR), ("LOG_DIR", C.LOG_DIR),
                    ("DB_PATH", C.DB_PATH), ("PANEL_CACHE", C.PANEL_CACHE), ("BASE", C.BASE),
                    ("REPORT_DIR", C.REPORT_DIR), ("panel.SPOT_META", PN.SPOT_META)):
        check_outside_repo(v, f"mhconfig.{what}")
    if _norm(C.HIST_DIR) != _norm(paths["hist"]):
        raise StudyError(f"mhconfig.HIST_DIR {C.HIST_DIR} != study history dir {paths['hist']}")
    if C.LANE != lane or C.TERMS_VERSION != "V1":
        raise StudyError(f"mh imported with lane {C.LANE} / terms {C.TERMS_VERSION}")
    if int(C.H2_START_MS) != H2_START_MS or int(C.HOLDOUT_START_MS) != HOLDOUT_START_MS:
        raise StudyError("mhconfig H2 / holdout constants differ from the study's frozen windows")
    if int(PN.PANEL_VERSION) != 4:
        raise StudyError(f"PANEL_VERSION {PN.PANEL_VERSION} != 4 (the study is pre-registered on 4)")
    _MH["ns"] = M
    return M


def rank_cost_only(M):
    """Install an explicit 'no L2 fill floor' state: otherwise ``liq_extra`` would read / write
    STATE_DIR/mh_fill_floor.json and explore / final could run on different cost bases.  The
    rank-based liquidity add-on (6.5 bps + 1.5 bps per doubling of rank beyond 10) stays on."""
    M.B.set_fill_state({"usable": False, "own": {}, "table": None, "edges": [],
                        "stamp": "closing_study_rank_cost_only"})


# ================================================================== canonical json / files
def canonical_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha256_hex(b):
    return hashlib.sha256(b).hexdigest()


def file_sha256_lf(path):
    with open(path, "rb") as f:
        return sha256_hex(f.read().replace(b"\r\n", b"\n"))


def _atomic_write(path, data):
    check_outside_repo(path, "output")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _write_once(path, data):
    """Create ``path`` exclusively (O_EXCL): never overwrites."""
    check_outside_repo(path, "output")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _jdump(obj):
    return json.dumps(obj, indent=1, ensure_ascii=False, default=_jdefault).encode("utf-8")


def _jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _clean(x):
    """JSON-safe: NaN/inf -> None, numpy -> python."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ================================================================== spec (draft generation)
def _genome_obj(g):
    return json.loads(g) if isinstance(g, str) else copy.deepcopy(g)


def _terms(t, acc=None):
    acc = set() if acc is None else acc
    if isinstance(t, list) and t:
        if t[0] == "f":
            acc.add(t[1])
        else:
            for c in t[1:]:
                if isinstance(c, list):
                    _terms(c, acc)
    return acc


def legacy_candidates(reports_dir=REPORTS_DIR, top_n=LEGACY_TOP_N):
    """Deterministic legacy-lineage selection: in each report of LEGACY_REPORTS (that order),
    every record with status 'promoted', then the top ``top_n`` of ``elites`` by fitness
    (descending, ties by key); deduplicated by genome key (first occurrence wins, later sources
    are listed).  -> list of candidate dicts (genomes parsed, by value)."""
    out, by_key = [], {}
    for fn in LEGACY_REPORTS:
        path = os.path.join(reports_dir, fn)
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        lane = d.get("lane")
        recs = [(e, "promoted") for e in d.get("promoted") or [] if e.get("status") == "promoted"]
        el = sorted(d.get("elites") or [], key=lambda e: (-float(e.get("fitness") or -1e9), str(e.get("key"))))
        recs += [(e, f"elite_top{i + 1}") for i, e in enumerate(el[:top_n])]
        for e, why in recs:
            k = str(e["key"])
            src = {"file": f"reports/{fn}", "why": why, "id": e.get("id"), "fitness": e.get("fitness"),
                   "status": e.get("status")}
            if k in by_key:
                by_key[k]["sources"].append(src)
                continue
            g = _genome_obj(e["genome"])
            c = {"id": f"legacy_{lane}_{k[:8]}", "group": "legacy", "lane": lane or e.get("lane"),
                 "key": k, "genome": g, "sources": [src], "h1": "burned",
                 "reported_in_sample": {"sr": e.get("sr"), "fitness": e.get("fitness"),
                                        "pos_folds": e.get("pos_folds"), "ho_sr": e.get("ho_sr")}}
            by_key[k] = c
            out.append(c)
    return out


def b1_from_draft(path=DRAFT_PATH):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    hyp = [h for h in d["hypotheses"] if h["id"] == BUNDLE_ID]
    if len(hyp) != 1:
        raise StudyError(f"draft {path} has no single hypothesis {BUNDLE_ID}")
    return hyp[0]


def genomes_hash(comps):
    return sha256_hex(canonical_bytes([{"id": c["id"], "weight": c["weight"], "genome": c["genome"]}
                                       for c in comps]))


def report_hashes():
    return {f"reports/{fn}": file_sha256_lf(os.path.join(REPORTS_DIR, fn)) for fn in LEGACY_REPORTS}


def b1_candidates(b1):
    comps = b1["components"]
    out = [{"id": BUNDLE_ID, "group": "bundle", "lane": b1["lane"], "combine": "equal_weight",
            "components": [c["id"] for c in comps], "weights": {c["id"]: c["weight"] for c in comps},
            "h1": "partly_informative (components a, b informative; c, d lineage-derived)"}]
    for c in comps:
        ext = c["id"] in EXTERNAL_IDS
        out.append({"id": c["id"], "group": "external" if ext else "lineage_component", "lane": b1["lane"],
                    "genome": copy.deepcopy(c["genome"]), "weight": c["weight"],
                    "source": "docs/prereg/FORWARD_LANE_SPEC_DRAFT.json",
                    "h1": "informative" if ext else "burned (lineage selected with holdout reads)"})
    return out


def kill_rules_default():
    return {
        "unit": "UTC-day net returns (all lanes), annualised with 365 days",
        "min_selection_days": 365,
        "selection_sharpe_min": 1.0,
        "n_folds": 6, "min_positive_folds": 4, "fold_definition": "mh.validate.folds(score_start, sel_end, 6); "
        "fold SR = mh.backtest.metrics sr (lane unit), positive if > 0",
        "stress_kill_mult": 1.5, "stress_kill_if_sharpe_at_or_below": 0.0,
        "btc_corr_max_abs": 0.30,
        "illiquid_rank_min": 50, "illiquid_share_max": 0.5,
        "illiquid_definition": "share of pre-cost P&L (price + funding) of the SELECTION window earned on names "
                               "whose point-in-time liq_rank at the decision bar is >= 50 (0-based, i.e. "
                               "outside the top 50); applies only when the total pre-cost P&L is > 0",
        "h1_t_kill": -1.0, "h1_rule_groups": ["bundle", "external"],
        "h1_rule": "bundle B1 and the external components are also killed if their H1 HAC t (min rule) < -1.0",
        "min_field_coverage": 0.5,
        "labels": ["SURVIVES-HISTORY", "KILLED", "NOT-EVALUATED"],
        "reasons": {
            "K1": "selection net Sharpe < 1.0 (brief value). A true Sharpe 1.0 has 37 % power in the 2-year "
                  "forward lane; pure noise over ~5 selection years exceeds 1.0 with ~1 %. Weakness: a "
                  "search output (legacy lineage) can exceed it with no edge, hence the GO basis.",
            "K2": "fewer than 4 of 6 folds with SR > 0: validate.folds + backtest.metrics, = gate MIN_POS_FOLDS",
            "K3": "net Sharpe at cost x1.5 <= 0 (brief: 'turns negative'; exactly 0 is also no edge, so <= 0, "
                  "marginally stricter). No L2 fill floor exists locally, so this is the cost margin.",
            "K4": "|BTC daily corr| > 0.30 = mhconfig.PROMOTE_MAX_BTC_CORR = forward-lane btc_corr_max; "
                  "undefined correlation (< 20 days, zero variance) also kills",
            "K5": "more than half of the pre-cost P&L from names outside the top 50 (brief: 'gross'). Price + "
                  "funding is used because for funding books the funding IS the gross edge; the price-only "
                  "share is reported beside it",
            "K6": "added (stricter only): H1 is informative for B1 / a / b; a true Sharpe 1.0 is wrongly killed "
                  "by it with ~6 % (121 days), 1.83 with ~2 %",
            "NOT-EVALUATED": "fewer than 365 complete selection days, field coverage < 50 %, or the genome does "
                             "not load: a data problem, not a kill; fix and re-run explore",
        },
    }


def build_draft_spec():
    b1 = b1_from_draft()
    legacy = legacy_candidates()
    cands = b1_candidates(b1) + legacy
    return {
        "study": "closing_study", "spec_version": STUDY_SPEC_VERSION, "draft": True,
        "created_utc": "2026-11-22T00:00:00Z", "owner_review": None, "frozen_utc": None,
        "DRAFT_NOTICE": "DRAFT - NOT FROZEN. Proposed by an AI agent (Claude) on 2026-11-22 for review by "
                        "the coordinator / owner. Freeze with `python -B analysis/closing_study.py freeze "
                        "--owner NAME --owner-date YYYY-MM-DD --apply` (or fill owner_review {name, date} "
                        "here). After the freeze the frozen "
                        "copy in the study state dir is the authority; editing this file then makes a "
                        "second freeze fail (no edits after results).",
        "statements": STATEMENTS,
        "sources": {
            "forward_lane_draft": {"path": "docs/prereg/FORWARD_LANE_SPEC_DRAFT.json",
                                   "sha256_lf_at_draft": file_sha256_lf(DRAFT_PATH),
                                   "b1_genomes_sha256": genomes_hash(b1["components"])},
            "legacy_reports_sha256_lf": report_hashes(),
        },
        "legacy_selection_rule": {
            "files": [f"reports/{f}" for f in LEGACY_REPORTS], "top_n_elites_per_file": LEGACY_TOP_N,
            "rule": "per file: every record with status 'promoted' + the top N elites by fitness (desc, ties "
                    "by key); dedupe by genome key, first file wins; evaluated only on their own lane, only "
                    "if every terminal is a V1 terminal and the current code loads them (node / depth caps "
                    "do not apply to archived genomes)"},
        "windows": {
            "selection": {"start": "first scorable bar + warm-up (mh.validate.regions)",
                          "end_ms_exclusive": HOLDOUT_START_MS, "end_utc_exclusive": "2026-07-18T00:00:00Z"},
            "h1": {"start_ms": HOLDOUT_START_MS, "end_ms_exclusive": H2_START_MS,
                   "rule": "bars with ts in [2026-07-18, ...) and ts + EXEC_MS <= H2_START_MS "
                           "(mh.validate.h2_index); old holdout, re-read 400+ times"},
            "h2": {"start_ms": H2_START_MS, "start_utc": "2026-11-16T00:00:00Z",
                   "end": "last complete UTC day available at the final read",
                   "final_not_before_ms": FINAL_NOT_BEFORE_MS, "final_not_before_utc": "2026-12-15T00:00:00Z",
                   "read": "exactly once per lane, by the `final` subcommand; no override flag exists"},
            "day_rule": "UTC day of a bar = floor((ts + EXEC_MS - 1) / day) (mh.forward_lane.bar_day); "
                        "only complete days (all bars of the lane present) are used",
        },
        "data": {"panel_version": 4, "terms": "V1", "lanes": sorted({c["lane"] for c in cands}),
                 "source": "local mh.histfetch download (public Bybit endpoints, key-less): pass 1 kline + "
                           "funding for every crypto perp incl. the closed ones Bybit still lists; pass 2 "
                           "premium + oi (only the legacy 1h / 1d genomes need them); no spot klines "
                           "(no candidate is a carry book)",
                 "fill_floor": "not applied (L2 data exists only on the server); rank-based liquidity add-on applied"},
        "metrics": ["net annual Sharpe (daily) + 95% CI from the widest of iid / Newey-West / AR(1)-prewhitened "
                    "standard errors (mh.forward_lane.tstats) plus the Lo (2002) SR^2/2n term",
                    "net / gross / funding / cost / delisting annual return", "cost share, funding share",
                    "turnover and drift turnover per year", "max drawdown (compounded daily)",
                    "BTC daily return correlation", "names held (mean)",
                    "illiquid share (rank >= 50, 0-based): pre-cost (price + funding) and price-only",
                    "liquidity add-on share of cost", "cost stress x1.5 and x2 (whole cost series scaled)",
                    "bundle: component daily-net correlation matrix (selection, H1)",
                    "one-sided p of 'Sharpe > 0' on the selection window: Student t df max(30, n/4) of the min-t"],
        "cost": {"stress_mults": [1.5, 2.0],
                 "method": "net_m = net + (m - 1) * cost for m >= 1 (weights never depend on cost, so this is "
                           "exact); scales the base 6.5 bps, the liquidity add-on and drift cost alike - "
                           "stricter than raising only the base cost"},
        "kill_rules": kill_rules_default(),
        "multiplicity": {"m": len(cands), "alpha": 0.05,
                         "method": "Holm step-down, alpha 0.05, one-sided H0: Sharpe <= 0 on "
                         "the selection window; m = every candidate listed here (evaluable or not, missing "
                         "p = 1); p from Student t df max(30, n/4) of the min(iid, NW, prewhitened NW) t",
                         "note": STATEMENTS["legacy_in_sample"]},
        "go_rule": {"supporting": [BUNDLE_ID] + list(EXTERNAL_IDS),
                    "GO": "at least one of B1, xs_funding_carry, xs_momentum_2w is SURVIVES-HISTORY",
                    "NO-GO": "all three were evaluated and none survives",
                    "UNDETERMINED": "otherwise (a supporting candidate could not be evaluated: fix the data, re-run explore)",
                    "legacy": "legacy-lineage and lineage-component survivals never count for GO (in-sample)",
                    "meaning": "GO = worth continuing later with the forward lane (365/730-day post-freeze test); "
                               "it is not a promotion and starts nothing"},
        "h2_rule": {"descriptive_only": True, "contradiction_t": -2.0,
                    "min_days": FINAL_MIN_H2_DAYS, "max_data_lag_days": FINAL_MAX_DATA_LAG_MS // DAY_MS,
                    "rule": "after final: days, mean, Sharpe, HAC t, sign, cumulative return and BTC correlation "
                            "of every candidate are reported. If the history result is GO and EVERY surviving "
                            "supporting candidate has H2 HAC t <= -2.0, the report prints the flag "
                            "'H2 CONTRADICTS' next to the (unchanged) recommendation. H2 never changes a kill "
                            "label or the GO / NO-GO / UNDETERMINED decision. final refuses, before its claim, "
                            "a panel with fewer than min_days complete H2 days or whose last bar is more than "
                            "max_data_lag_days old (refresh the history first)."},
        "candidates": cands,
    }


# ================================================================== spec validation / freeze
def validate_spec(spec, M=None, check_sources=True):
    """-> None or raise StudyError listing every problem."""
    errs = []
    if not isinstance(spec, dict) or spec.get("study") != "closing_study":
        raise StudyError("not a closing-study spec")
    if spec.get("spec_version") != STUDY_SPEC_VERSION:
        errs.append(f"spec_version must be {STUDY_SPEC_VERSION}")
    w = spec.get("windows") or {}
    if (w.get("selection") or {}).get("end_ms_exclusive") != HOLDOUT_START_MS:
        errs.append("selection window must end at HOLDOUT_START_MS")
    if (w.get("h2") or {}).get("start_ms") != H2_START_MS:
        errs.append("H2 must start at H2_START_MS")
    if (w.get("h2") or {}).get("final_not_before_ms") != FINAL_NOT_BEFORE_MS:
        errs.append("final_not_before_ms must be 2026-12-15 00:00 UTC")
    kr = spec.get("kill_rules") or {}
    ref = kill_rules_default()
    for k in ("selection_sharpe_min", "min_positive_folds", "n_folds", "stress_kill_mult", "btc_corr_max_abs",
              "illiquid_rank_min", "illiquid_share_max", "min_selection_days", "h1_t_kill", "min_field_coverage",
              "stress_kill_if_sharpe_at_or_below"):
        if not isinstance(kr.get(k), (int, float)) or isinstance(kr.get(k), bool):
            errs.append(f"kill_rules.{k} missing / not a number")
    if errs:
        raise StudyError("closing spec rejected:\n  - " + "\n  - ".join(errs))
    if not set(ref["h1_rule_groups"]) <= set(kr.get("h1_rule_groups") or []):
        errs.append("h1_rule_groups must include bundle and external")
    # rules may only be at least as strict as the proposed defaults
    if kr.get("selection_sharpe_min", 0) < ref["selection_sharpe_min"]:
        errs.append("selection_sharpe_min below 1.0")
    if kr.get("min_positive_folds", 0) < ref["min_positive_folds"] or kr.get("n_folds") != 6:
        errs.append("folds rule weaker than 4 of 6")
    if kr.get("stress_kill_mult", 0) < 1.5:
        errs.append("stress_kill_mult below 1.5")
    if kr.get("btc_corr_max_abs", 1) > 0.30 or kr.get("illiquid_share_max", 1) > 0.5:
        errs.append("BTC / illiquid bound weaker than 0.30 / 0.5")
    if kr.get("min_selection_days", 0) < ref["min_selection_days"] or kr.get("min_field_coverage", 0) < 0.5:
        errs.append("evaluability bounds weaker than 365 days / 50 % coverage")
    if kr.get("h1_t_kill", -99) < ref["h1_t_kill"] or kr.get("stress_kill_if_sharpe_at_or_below", -1) < 0.0:
        errs.append("H1 / stress kill bound weaker than t -1.0 / Sharpe 0")
    if kr.get("illiquid_rank_min", 999) > 50:
        errs.append("illiquid rank bound weaker than 50")
    sm = (spec.get("cost") or {}).get("stress_mults") or []
    for m in sm:
        if not isinstance(m, (int, float)) or m < 1.0:
            errs.append("a cost stress multiplier below 1 (costs may never be scaled down)")
    if not {1.5, 2.0} <= {float(m) for m in sm if isinstance(m, (int, float))}:
        errs.append("cost stress must include x1.5 and x2")
    mu = spec.get("multiplicity") or {}
    if not isinstance(mu.get("alpha"), (int, float)) or not 0 < float(mu["alpha"]) <= 0.05:
        errs.append("multiplicity.alpha must be in (0, 0.05]")
    if (spec.get("go_rule") or {}).get("supporting") != [BUNDLE_ID] + list(EXTERNAL_IDS):
        errs.append("go_rule.supporting must be exactly B1, xs_funding_carry, xs_momentum_2w")
    hr = spec.get("h2_rule") or {}
    if hr.get("descriptive_only") is not True or "changes_decision" in hr:
        errs.append("h2_rule must be descriptive only (no decision lever)")
    if not isinstance(hr.get("min_days"), int) or hr["min_days"] < FINAL_MIN_H2_DAYS:
        errs.append(f"h2_rule.min_days must be an int >= {FINAL_MIN_H2_DAYS}")
    cands = spec.get("candidates")
    if not isinstance(cands, list) or not cands:
        errs.append("candidates missing")
        cands = []
    ids = [c.get("id") for c in cands]
    if len(set(ids)) != len(ids):
        errs.append("candidate ids not unique")
    if (spec.get("multiplicity") or {}).get("m") != len(cands):
        errs.append("multiplicity.m must equal the number of candidates")
    for c in cands:
        if c.get("lane") not in LANES:
            errs.append(f"{c.get('id')}: lane {c.get('lane')} not in {LANES}")
        if c.get("group") not in ("bundle", "external", "lineage_component", "legacy"):
            errs.append(f"{c.get('id')}: unknown group")
        if c.get("group") != "bundle" and not isinstance(c.get("genome"), dict):
            errs.append(f"{c.get('id')}: genome must be embedded by value")
    by = {c.get("id"): c for c in cands}
    if BUNDLE_ID not in by or any(e not in by for e in EXTERNAL_IDS):
        errs.append("B1 and the external components must be candidates")
    if check_sources and not errs:
        b1 = b1_from_draft()
        comps = [by[i] for i in by[BUNDLE_ID]["components"]]
        cur = genomes_hash([{"id": c["id"], "weight": c["weight"], "genome": c["genome"]} for c in comps])
        if cur != genomes_hash(b1["components"]):
            errs.append("B1 components differ from docs/prereg/FORWARD_LANE_SPEC_DRAFT.json as it is now "
                        "(regenerate the closing spec before freezing)")
        if cur != spec["sources"]["forward_lane_draft"]["b1_genomes_sha256"]:
            errs.append("recorded b1_genomes_sha256 does not match the embedded B1 genomes")
        leg = [c for c in cands if c["group"] == "legacy"]
        if canonical_bytes(leg) != canonical_bytes(legacy_candidates()):
            errs.append("legacy candidates differ from the deterministic selection rule on the committed reports")
        if spec["sources"]["legacy_reports_sha256_lf"] != report_hashes():
            errs.append("committed report hashes changed since the spec was drafted")
        if M is not None:
            sub = {"spec_version": 1, "alpha": 0.05, "test": M.FL.TEST_RULE, "looks": M.FL.DEFAULT_LOOKS,
                   "hypotheses": [b1]}
            try:
                M.FL.validate_spec(sub)
            except Exception as e:  # noqa: BLE001
                errs.append(f"B1 does not validate as a forward-lane hypothesis: {e}")
            for c in leg:
                e2 = []
                M.FL._check_tree(c["genome"].get("expr"), e2, c["id"])
                bad = sorted(_terms(c["genome"].get("expr")) - set(M.F.TERMINALS))
                if e2 and not bad:
                    errs.extend(e2)
    if errs:
        raise StudyError("closing spec rejected:\n  - " + "\n  - ".join(errs))


def frozen_paths(paths):
    return (os.path.join(paths["state"], "closing_spec_frozen.json"),
            os.path.join(paths["state"], "closing_spec_frozen.sha256"))


def freeze(paths, spec_path=SPEC_PATH, apply=False, M=None, now_ms=None, owner=None, owner_date=None):
    """Validate + hash + store.  Same content twice = idempotent; different content = refused.
    The reviewer record comes from the spec file's ``owner_review`` or from ``owner`` /
    ``owner_date`` (CLI --owner / --owner-date, so the repo file never has to be edited); when both
    are given they must agree.  A marker in the history dir binds that data dir to this spec."""
    with open(spec_path, "rb") as f:
        raw = json.loads(f.read().decode("utf-8"))
    validate_spec(raw, M=M)
    rv = raw.get("owner_review")
    if owner is not None or owner_date is not None:
        arg = {"name": str(owner or "").strip(), "date": str(owner_date or "").strip()}
        if isinstance(rv, dict) and (str(rv.get("name", "")).strip(), str(rv.get("date", "")).strip()) != \
                (arg["name"], arg["date"]):
            raise StudyError("owner_review in the spec file differs from --owner / --owner-date")
        rv = arg
    if not isinstance(rv, dict) or not str(rv.get("name", "")).strip() or not str(rv.get("date", "")).strip():
        raise StudyError("owner_review {name, date} must be given (spec file or --owner NAME --owner-date "
                         "YYYY-MM-DD) before the freeze")
    raw["owner_review"] = {"name": str(rv["name"]).strip(), "date": str(rv["date"]).strip()}
    fr = copy.deepcopy(raw)
    fr.pop("DRAFT_NOTICE", None)
    fr["draft"] = False
    # the frozen timestamp is not part of the hashed body (a re-freeze of the same content is the
    # same freeze); it is stored beside it
    fr["frozen_utc"] = None
    body = canonical_bytes(fr)
    h = sha256_hex(body)
    jp, hp = frozen_paths(paths)
    hm = hist_marks(paths)
    h_hist = _read_mark(hm)
    if h_hist is not None and h_hist != h:
        raise IntegrityError(f"the history dir {paths['hist']} is bound to another frozen spec ({h_hist[:16]}); "
                             f"this one is {h[:16]}: refused (one spec per data dir, no edits after results)")
    if os.path.exists(jp) or os.path.exists(hp):
        spec, h0 = load_frozen(paths)
        if h0 != h:
            raise IntegrityError(f"a different spec is already frozen ({h0[:16]}); this one is {h[:16]}: refused "
                                 "(no edits after the freeze)")
        if apply and h_hist is None:
            _write_once(hm, _jdump({"spec_hash": h, "state_dir": paths["state"]}))
        return {"spec_hash": h, "already_frozen": True, "apply": bool(apply)}
    res = {"spec_hash": h, "already_frozen": False, "apply": bool(apply), "candidates": len(fr["candidates"]),
           "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime((now_ms or time.time() * 1000) / 1000))}
    if apply:
        _write_once(jp, body)
        _write_once(hp, (h + "  closing_spec_frozen.json\n").encode("ascii"))
        _write_once(os.path.join(paths["state"], "closing_spec_frozen.meta.json"),
                    _jdump({"spec_hash": h, "frozen_utc": res["frozen_utc"],
                            "source_file": os.path.relpath(spec_path, REPO) if inside(spec_path, REPO) else spec_path,
                            "draft_sha256_lf_at_freeze": file_sha256_lf(DRAFT_PATH)}))
        if h_hist is None:
            _write_once(hm, _jdump({"spec_hash": h, "state_dir": paths["state"], "frozen_utc": res["frozen_utc"]}))
    return res


def code_hashes(M):
    """sha256 (LF-normalised) of the code the numbers depend on: forward_lane's list of mh files plus
    validate.py and this file.  Recorded in every explore / final output (audit trail; the code is
    not frozen - same limitation as forward-lane R2)."""
    out = {f"mh/{k}": v for k, v in M.FL.code_hashes().items()}
    out["mh/validate.py"] = file_sha256_lf(os.path.join(SRC, "mh", "validate.py"))
    out["analysis/closing_study.py"] = file_sha256_lf(os.path.abspath(__file__))
    return out


def _read_mark(path):
    """spec_hash recorded in a marker file, None when absent; unreadable = fail closed."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return str(json.load(f)["spec_hash"])
    except Exception as e:  # noqa: BLE001
        raise IntegrityError(f"marker {path} unreadable ({e}): fail closed")


def check_hist_mark(paths, h):
    """explore / final: the history dir must be bound to the loaded frozen spec."""
    h_hist = _read_mark(hist_marks(paths))
    if h_hist is None:
        raise StudyError(f"history dir {paths['hist']} carries no freeze marker: run `freeze --apply` with this "
                         "root (it binds the data dir to the spec)")
    if h_hist != h:
        raise IntegrityError(f"history dir {paths['hist']} is bound to spec {h_hist[:16]}, not {h[:16]}: fail closed")


def load_frozen(paths):
    jp, hp = frozen_paths(paths)
    if not os.path.exists(jp) or not os.path.exists(hp):
        raise StudyError(f"no frozen closing spec in {paths['state']}: run `freeze --apply` first "
                         "(the rules must be fixed before any result is computed)")
    with open(jp, "rb") as f:
        body = f.read()
    with open(hp, encoding="utf-8") as f:
        words = f.read().split()
    h = sha256_hex(body)
    if not words or words[0] != h:
        raise IntegrityError(f"frozen spec {jp} does not match its .sha256: fail closed")
    spec = json.loads(body.decode("utf-8"))
    if canonical_bytes(spec) != body:
        raise IntegrityError("frozen spec is not in canonical form: fail closed")
    return spec, h


# ================================================================== panels and the H2 seal
def assert_sealed(M, p):
    """Every exploratory entry point: no bar whose execution (ts + EXEC_MS) is after H2."""
    if p is None:
        raise H2SealError("no panel")
    if p.T and int(np.max(np.asarray(p.ts, np.int64))) + int(M.C.EXEC_MS) > H2_START_MS:
        raise H2SealError("panel contains bars at/after H2 (ts + EXEC_MS > H2_START_MS): exploratory "
                          "code refuses it")
    gm = np.asarray(getattr(p, "gone_ms", np.zeros(p.N)), np.int64)
    if np.any(gm >= H2_START_MS):
        raise H2SealError("panel carries status-history information from H2 (gone_ms >= H2)")
    ls = np.asarray(getattr(p, "last_src_ms", np.zeros(p.N)), np.int64)
    if np.any(ls > H2_START_MS):
        raise H2SealError("panel carries last-source times inside H2")
    tol = int(round(float(getattr(M.C, "GONE_TOL_DAYS", 7.0)) * DAY_MS))
    dl = np.asarray(getattr(p, "delisted", np.zeros(p.N, bool)), bool)
    if np.any(dl & ~((ls > 0) & (ls < H2_START_MS - tol))):
        raise H2SealError("panel carries a 'delisted' status of a name still trading at the seal (H2 information)")
    return p


def seal_panel(M, p):
    """Rows up to ``validate.h2_index`` only; status-history times from H2 dropped (gone_ms set to 0
    when >= H2: backtest.gone_plan ignores a gone_ms after the panel end anyway), last_src_ms
    clipped to H2.  Used for an already-built panel; ``build`` seals at build time instead."""
    M.V.set_epoch(None)
    cut = int(M.V.h2_index(p))
    q = p.slice(0, cut) if cut < p.T else p.slice(0, p.T)
    q.gone_ms = np.where(np.asarray(q.gone_ms, np.int64) >= H2_START_MS, 0, q.gone_ms).astype(np.int64)
    q.last_src_ms = np.minimum(np.asarray(q.last_src_ms, np.int64), H2_START_MS).astype(np.int64)
    # The status flag 'delisted' comes from today's listing (after H2).  backtest does not read it,
    # but it would still tell a reader of the explore output which names die inside H2.  Keep it only
    # for names whose real bars stopped more than GONE_TOL_DAYS before the seal (known before H2).
    tol = int(round(float(getattr(M.C, "GONE_TOL_DAYS", 7.0)) * DAY_MS))
    ls = np.asarray(q.last_src_ms, np.int64)
    q.delisted = np.asarray(q.delisted, bool) & (ls > 0) & (ls < H2_START_MS - tol)
    q.info = dict(q.info or {}, closing_study_sealed_ms=H2_START_MS, delisted_cols=int(q.delisted.sum()))
    return assert_sealed(M, q)


def sealed_cache_path(paths, lane):
    return os.path.join(paths["cache"], f"panel_{lane}_v4_sealed_h2.npz")


def build_sealed(M, paths, apply=False, verbose=True):
    """Build the lane panel from the local history with raw data cut at H2 (``end_ms``)."""
    lane = M.C.LANE
    out = sealed_cache_path(paths, lane)
    inst = os.path.join(M.C.HIST_DIR, "instruments.parquet")
    plan = {"lane": lane, "hist_dir": M.C.HIST_DIR, "cache": out, "end_ms": H2_START_MS,
            "instruments_present": os.path.exists(inst), "apply": bool(apply)}
    if not apply:
        return plan
    if not os.path.exists(inst):
        raise StudyError(f"{inst} missing: download the history first (fetch-plan)")
    p = M.PN.build(start_ms=None, end_ms=H2_START_MS, verbose=verbose)
    q = seal_panel(M, p)
    check_outside_repo(out, "panel cache")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    M.PN.save(q, out)
    meta = panel_fingerprint(M, q)
    meta.update({"file_sha256": file_sha256_bin(out), "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    _atomic_write(out + ".meta.json", _jdump(meta))
    plan.update(meta)
    return plan


def file_sha256_bin(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_sealed(M, paths):
    path = sealed_cache_path(paths, M.C.LANE)
    p = M.PN.load(path, version=M.PN.PANEL_VERSION)
    if p is None:
        raise StudyError(f"no sealed PANEL_VERSION 4 panel at {path}: run `build --lane {M.C.LANE} --apply`")
    if int((p.info or {}).get("closing_study_sealed_ms", 0)) != H2_START_MS:
        raise H2SealError(f"{path} is not a closing-study sealed panel")
    return assert_sealed(M, p)


def panel_fingerprint(M, p):
    ts = np.asarray(p.ts, np.int64)
    return {"lane": M.C.LANE, "T": int(p.T), "N": int(p.N), "panel_version": int(getattr(p, "version", 0)),
            "first_bar_utc": _utc(ts[0]) if p.T else None, "last_bar_utc": _utc(ts[-1]) if p.T else None,
            "delisted_cols": int(np.sum(np.asarray(getattr(p, "delisted", np.zeros(p.N)), bool))),
            "gone_cols": int(np.sum((np.asarray(p.last_src_ms, np.int64) > 0) & (
                np.asarray(p.last_src_ms, np.int64) < (int(ts[-1]) if p.T else 0) - 7 * DAY_MS))),
            "spot_cols": int(np.sum(np.asarray(p.spot_first_ms) > 0)),
            "info": {k: v for k, v in (p.info or {}).items() if isinstance(v, (int, float, str, bool))}}


def _utc(ms):
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(int(ms) / 1000))


def _final_panel(M, now_ms):
    """The ONLY unsealed build.  Called from ``final`` after the date check and the claim."""
    if int(now_ms) < FINAL_NOT_BEFORE_MS:
        raise H2SealError("unsealed panel before 2026-12-15 UTC: refused")
    end = (int(now_ms) // HOUR_MS) * HOUR_MS
    return M.PN.build(start_ms=None, end_ms=end, verbose=True)


# ================================================================== series and windows
def windows(M, p):
    """-> dict(selection=(lo, hi), h1=(lo, hi), folds=[...]) bar indices on a sealed panel."""
    M.V.set_epoch(None)
    s0, sel_end, _ = M.V.regions(p)
    ho = int(np.searchsorted(np.asarray(p.ts, np.int64), HOLDOUT_START_MS, side="left"))
    if sel_end != ho:
        raise StudyError(f"validate.regions sel_end {sel_end} != index of HOLDOUT_START_MS {ho} (panel too "
                         "short for the pre-registered windows)")
    cut = int(M.V.h2_index(p))
    return {"selection": (int(s0), int(sel_end)), "h1": (int(sel_end), cut),
            "folds": M.V.folds(int(s0), int(sel_end))}


def candidate_series(M, g, p):
    """Per-bar series of one genome on panel ``p`` exactly as ``backtest.run`` books them, plus a
    per-name decomposition of the pre-cost P&L (for the illiquid share) and the number of names
    held.  Nothing about costs is re-implemented: net / cost / gross / fund come from B.run."""
    B = M.B
    s, w = B.run(g, p, ml_start=0)
    T = p.T
    out = {k: np.asarray(s[k], np.float64) for k in ("net", "gross", "fund", "cost", "turn", "expo",
                                                      "delist", "drift") if k in s}
    for k in ("delist", "drift"):
        out.setdefault(k, np.zeros(T))
    out["sig_all"] = np.full(T, np.nan)
    out["sig_illiq"] = np.full(T, np.nan)
    out["gross_check"] = np.full(T, np.nan)
    out["gross_illiq"] = np.full(T, np.nan)
    out["names"] = np.zeros(T)
    out["flat_cost"] = -B.PERP * (out["turn"] + out["drift"]) if g["kind"] != "carry" else np.full(T, np.nan)
    if g["kind"] != "carry" and T > 1:
        wh, _loss = B.apply_gone(w, p)                   # the weights pnl() actually holds
        xr = B._clean(p, "xret")
        fd = B._clean(p, "fund")
        rk = np.asarray(p.liq_rank)
        g_n = wh[:-1].astype(np.float64) * xr[1:]
        f_n = -wh[:-1].astype(np.float64) * fd[1:]
        il = rk[:-1] >= 50
        out["gross_check"][1:] = g_n.sum(1)
        out["gross_illiq"][1:] = np.where(il, g_n, 0.0).sum(1)
        out["sig_all"][1:] = (g_n + f_n).sum(1)
        out["sig_illiq"][1:] = np.where(il, g_n + f_n, 0.0).sum(1)
        out["names"][1:] = (np.abs(wh[:-1]) > 1e-9).sum(1)
        out["_w"] = wh
    else:
        out["names"][1:] = (np.abs(w[:-1]) > 1e-9).sum(1)
    return out


def combine(series, weights):
    """Bundle per-bar series = sum_i weight_i * component_i (the forward lane's combination)."""
    keys = ("net", "gross", "fund", "cost", "turn", "expo", "delist", "drift", "sig_all", "sig_illiq",
            "gross_check", "gross_illiq", "flat_cost")
    out = {k: sum(float(weights[c]) * series[c][k] for c in weights) for k in keys}
    if all("_w" in series[c] for c in weights):
        wb = sum(float(weights[c]) * series[c]["_w"] for c in weights)
        out["names"] = np.zeros(len(out["net"]))
        out["names"][1:] = (np.abs(wb[:-1]) > 1e-9).sum(1)
    else:
        out["names"] = np.full(len(out["net"]), np.nan)
    return out


DAY_KEYS = ("net", "gross", "fund", "cost", "turn", "delist", "drift", "sig_all", "sig_illiq", "flat_cost",
            "gross_check", "gross_illiq", "names", "btc")


def daily(M, ser, ts, lo, hi, btc_bar=None, bars_per_day=None):
    """Aggregate bars [lo, hi) to complete UTC days (FL.bar_day).  -> dict of arrays + 'day'."""
    bpd = int(M.C.BARS_PER_DAY if bars_per_day is None else bars_per_day)
    ts = np.asarray(ts, np.int64)[lo:hi]
    if not len(ts):
        return {k: np.zeros(0) for k in DAY_KEYS + ("day",)}
    d = M.FL.bar_day(ts)
    uniq, inv, cnt = np.unique(d, return_inverse=True, return_counts=True)
    keep = cnt == bpd
    out = {"day": uniq[keep]}
    src = dict(ser)
    if btc_bar is not None:
        src["btc"] = btc_bar
    for k in DAY_KEYS:
        if k not in src:
            continue
        x = np.asarray(src[k], np.float64)[lo:hi]
        if k == "names":
            v = np.bincount(inv, weights=np.nan_to_num(x), minlength=len(uniq)) / np.maximum(cnt, 1)
        else:
            v = np.bincount(inv, weights=np.nan_to_num(x), minlength=len(uniq))
            if np.isnan(x).all():
                v = np.full(len(uniq), np.nan)
        out[k] = v[keep]
    return out


# ================================================================== statistics (pure)
def hac(M, x):
    """t (min of iid / NW / prewhitened NW, forward_lane.tstats) and the WIDEST standard error of
    the mean.  The three variance estimates are computed on demeaned data, so se_k = 1 / t_k(x - m + 1)
    exactly (the shifted series has mean 1 and the same variances)."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if n < 3:
        return {"t": 0.0, "se": float("nan"), "t_iid": 0.0, "t_nw": 0.0, "t_pw": 0.0, "n": n}
    st = M.FL.tstats(x[None, :])
    m = float(x.mean())
    sh = M.FL.tstats((x - m + 1.0)[None, :])
    t1 = float(sh["t"][0])
    se = (1.0 / t1) if t1 > 0 else 0.0
    return {"t": float(st["t"][0]), "t_iid": float(st["t_iid"][0]), "t_nw": float(st["t_nw"][0]),
            "t_pw": float(st["t_pw"][0]), "se": se, "n": n, "lag": int(st["lag"]), "rho": float(st["rho"][0])}


def p_one_sided(t, n):
    from scipy.stats import t as tdist
    return float(tdist.sf(float(t), max(30, int(n) // 4)))


def sharpe(x):
    x = np.asarray(x, np.float64)
    if len(x) < 2:
        return 0.0
    sd = float(x.std(ddof=1))
    return float(x.mean() / sd * math.sqrt(365.0)) if sd > 1e-15 else 0.0


def max_drawdown(x):
    x = np.asarray(x, np.float64)
    if not len(x):
        return 0.0
    eq = np.cumprod(1.0 + np.maximum(x, -0.999999))
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float(np.max(1.0 - eq / pk))


def corr(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) < 20 or len(a) != len(b) or a.std() <= 0 or b.std() <= 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _ratio(a, b):
    """sum(a) / sum(b) when sum(b) > 0 (NaN-only / missing -> None)."""
    if a is None or b is None:
        return None
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if not len(b) or np.isnan(b).all():
        return None
    sb = float(np.nansum(b))
    return float(np.nansum(a)) / sb if sb > 0 else None


def window_metrics(M, dd, stress_mults=(1.5, 2.0)):
    """All window metrics from a daily dict (pure: arrays in, numbers out)."""
    x = np.asarray(dd.get("net", np.zeros(0)), np.float64)
    n = len(x)
    out = {"n_days": int(n)}
    if n < 3:
        out.update({"sr_ann": 0.0, "t": 0.0, "p_one_sided": 1.0})
        return out
    h = hac(M, x)
    sd = float(x.std(ddof=1))
    sr_d = float(x.mean()) / sd if sd > 1e-15 else 0.0
    se_sr = math.sqrt((h["se"] / sd) ** 2 + sr_d * sr_d / (2.0 * n)) if sd > 1e-15 else float("nan")
    ann = 365.0
    pre = float(np.nansum(dd.get("gross", 0)) + np.nansum(dd.get("fund", 0)))
    cost = float(np.nansum(dd.get("cost", 0)))
    sig_all = dd.get("sig_all")
    sa = float(np.nansum(sig_all)) if sig_all is not None and not np.isnan(sig_all).all() else None
    si = float(np.nansum(dd.get("sig_illiq"))) if sa is not None else None
    flat = dd.get("flat_cost")
    fl = None if flat is None or np.isnan(flat).all() else float(np.nansum(flat))
    out.update({
        "sr_ann": sr_d * math.sqrt(ann),
        "sr_ci95": [(sr_d - 1.96 * se_sr) * math.sqrt(ann), (sr_d + 1.96 * se_sr) * math.sqrt(ann)],
        "t": h["t"], "t_iid": h["t_iid"], "t_nw": h["t_nw"], "t_pw": h["t_pw"], "hac_lag": h.get("lag"),
        "rho_bc": h.get("rho"), "p_one_sided": p_one_sided(h["t"], n),
        "mean_day": float(x.mean()), "sd_day": sd,
        "ann_net": float(x.mean()) * ann, "cum_net": float(np.expm1(np.log1p(np.maximum(x, -0.999999)).sum())),
        "ann_gross": float(np.nanmean(dd["gross"])) * ann if "gross" in dd else None,
        "ann_fund": float(np.nanmean(dd["fund"])) * ann if "fund" in dd else None,
        "ann_cost": float(np.nanmean(dd["cost"])) * ann if "cost" in dd else None,
        "ann_delist": float(np.nanmean(dd["delist"])) * ann if "delist" in dd else None,
        "cost_share": (-cost / pre) if pre > 0 else None,
        "fund_share": (float(np.nansum(dd.get("fund", 0))) / pre) if pre > 0 else None,
        "pre_cost_pnl": pre,
        "turnover_ann": float(np.nanmean(dd["turn"])) * ann if "turn" in dd else None,
        "drift_turnover_ann": float(np.nanmean(dd["drift"])) * ann if "drift" in dd else None,
        "mdd": max_drawdown(x),
        "btc_corr": corr(x, dd["btc"]) if "btc" in dd else None,
        "names_mean": float(np.nanmean(dd["names"])) if "names" in dd and len(dd["names"]) else None,
        "illiquid_share": (si / sa) if (sa is not None and sa > 0) else None,
        "illiquid_share_price_only": _ratio(dd.get("gross_illiq"), dd.get("gross_check")),
        "liq_addon_cost_share": ((-cost - (-fl)) / -cost) if (fl is not None and cost < 0) else None,
        "stress": {},
    })
    for mlt in stress_mults:
        if mlt < 1.0:
            raise StudyError("cost stress below 1x is not allowed")
        xs = x + (float(mlt) - 1.0) * np.asarray(dd.get("cost", np.zeros(n)), np.float64)
        out["stress"][str(mlt)] = {"sr_ann": sharpe(xs), "ann_net": float(xs.mean()) * ann}
    return out


def kill_decision(rules, sel, pos_folds, n_folds, group, h1=None, evaluable=True, why_not=None):
    """Pure: -> (label, reasons).  sel / h1 are window_metrics dicts."""
    if not evaluable:
        return "NOT-EVALUATED", [why_not or "not evaluable"]
    if sel is None or sel.get("n_days", 0) < rules["min_selection_days"]:
        return "NOT-EVALUATED", [f"selection window has {0 if sel is None else sel.get('n_days')} complete days "
                                 f"< {rules['min_selection_days']}"]
    r = []
    if sel["sr_ann"] < rules["selection_sharpe_min"]:
        r.append(f"K1 selection net Sharpe {sel['sr_ann']:.2f} < {rules['selection_sharpe_min']}")
    if n_folds != rules["n_folds"] or pos_folds < rules["min_positive_folds"]:
        r.append(f"K2 {pos_folds} of {n_folds} folds positive < {rules['min_positive_folds']}")
    st = (sel.get("stress") or {}).get(str(float(rules["stress_kill_mult"])))
    if st is None or st["sr_ann"] <= rules.get("stress_kill_if_sharpe_at_or_below", 0.0):
        r.append(f"K3 net Sharpe at cost x{rules['stress_kill_mult']} = "
                 f"{'n/a' if st is None else format(st['sr_ann'], '.2f')} <= 0")
    bc = sel.get("btc_corr")
    if bc is None or not np.isfinite(bc) or abs(bc) > rules["btc_corr_max_abs"]:
        r.append(f"K4 |BTC corr| {'n/a' if bc is None else format(bc, '+.2f')} > {rules['btc_corr_max_abs']}")
    il = sel.get("illiquid_share")
    if il is not None and il > rules["illiquid_share_max"]:
        r.append(f"K5 {il:.0%} of pre-cost P&L from liq rank >= {rules['illiquid_rank_min']} "
                 f"> {rules['illiquid_share_max']:.0%}")
    if group in rules.get("h1_rule_groups", ()) and h1 is not None and h1.get("n_days", 0) >= 3 \
            and h1.get("t", 0.0) < rules["h1_t_kill"]:
        r.append(f"K6 H1 HAC t {h1['t']:.2f} < {rules['h1_t_kill']}")
    return ("KILLED" if r else "SURVIVES-HISTORY"), r


def holm(pvals, alpha=0.05):
    """Holm step-down.  pvals: {id: p or None} (None = 1).  -> {id: bool rejected}."""
    items = sorted(((1.0 if p is None else float(p)), k) for k, p in pvals.items())
    m = len(items)
    out = {k: False for k in pvals}
    for i, (p, k) in enumerate(items):
        if p <= alpha / (m - i):
            out[k] = True
        else:
            break
    return out


def go_decision(spec, labels, h2=None):
    """GO / NO-GO / UNDETERMINED from the kill labels (+ the H2 mirror rule).  -> (decision, why)."""
    sup = spec["go_rule"]["supporting"]
    lab = {k: labels.get(k, "NOT-EVALUATED") for k in sup}
    surv = [k for k in sup if lab[k] == "SURVIVES-HISTORY"]
    if surv:
        dec, why = "GO", f"surviving: {', '.join(surv)}"
    elif all(lab[k] == "KILLED" for k in sup):
        dec, why = "NO-GO", "B1, xs_funding_carry and xs_momentum_2w were all evaluated and killed"
    else:
        return "UNDETERMINED", "not evaluated: " + ", ".join(k for k in sup if lab[k] == "NOT-EVALUATED")
    if dec == "GO" and h2:
        hr = spec["h2_rule"]
        thr = float(hr["contradiction_t"])
        ts_ = {k: (h2.get(k) or {}).get("t") for k in surv}
        if all(v is not None and v <= thr for v in ts_.values()):
            return "GO", f"{why}; H2 CONTRADICTS (descriptive flag, decision unchanged): H2 t {ts_} <= {thr}"
        why += f"; H2 t of survivors {ts_} (descriptive)"
    return dec, why


# ================================================================== terminal -> data kind probe
_PROBE = {}


def _probe_panel(M, seed=0):
    C, PN = M.C, M.PN
    rng = np.random.default_rng(seed)
    T, N = C.bars_days(400), 14
    r = rng.normal(0, 0.01, (T, N))
    close = np.exp(np.cumsum(r, 0)).astype(np.float32)
    xret = np.full((T, N), np.nan, np.float32)
    xret[1:] = close[1:] / close[:-1] - 1
    a = {"close": close, "high": close * 1.01, "low": close * 0.99,
         "turnover": rng.uniform(1e6, 1e7, (T, N)).astype(np.float32),
         "rv": np.full((T, N), 1e-4, np.float32), "xpx": close.copy(), "xret": xret,
         "fund": rng.normal(1e-4, 1e-4, (T, N)).astype(np.float32),
         "fund_last": rng.normal(1e-4, 1e-4, (T, N)).astype(np.float32),
         "fund_sig": rng.normal(1e-4, 1e-4, (T, N)).astype(np.float32),
         "oi": np.exp(rng.normal(14, 0.3, (T, N))).astype(np.float32),
         "prem": rng.normal(0, 1e-3, (T, N)).astype(np.float32),
         "spx": close * np.float32(1.0005)}
    ts = (np.arange(T, dtype=np.int64) + 1) * C.BAR_MS + 1_700_000_000_000 // C.BAR_MS * C.BAR_MS
    rank = np.tile(np.arange(N, dtype=np.int32), (T, 1))
    age = np.tile(np.arange(T, dtype=np.int32)[:, None] + 10_000, (1, N))
    syms = ["BTCUSDT"] + [f"P{i:02d}USDT" for i in range(1, N)]
    return PN.Panel(ts, syms, a, rank, age, spot_first_ms=np.full(N, int(ts[0]) - 400 * DAY_MS, np.int64))


def terminal_kinds(M, name):
    """histfetch kinds a terminal depends on (always 'kline'), found by perturbing each optional
    field of a synthetic panel and checking whether the terminal changes."""
    if name in _PROBE:
        return _PROBE[name]
    kinds = {"kline"}
    base = np.asarray(M.F.TERMINALS[name][0](_probe_panel(M)), np.float64)
    for fld, kind in PROBE_FIELDS.items():
        q = _probe_panel(M)
        q.a[fld] = (np.asarray(q.a[fld]) * np.float32(1.7) + np.float32(3e-4)).astype(np.float32)
        q._cache.clear()
        v = np.asarray(M.F.TERMINALS[name][0](q), np.float64)
        if not np.array_equal(np.isnan(base), np.isnan(v)) or not np.allclose(
                np.nan_to_num(base), np.nan_to_num(v), rtol=0, atol=0):
            kinds.add(kind)
    _PROBE[name] = sorted(kinds)
    return _PROBE[name]


def genome_kinds(M, g):
    out = set()
    for t in _terms(g.get("expr")):
        if t in M.F.TERMINALS:
            out |= set(terminal_kinds(M, t))
    return sorted(out)


def expressible(M, c):
    """(ok, reason).  V1 terminals only, tree loads in the current code."""
    g = c["genome"]
    bad = sorted(_terms(g.get("expr")) - set(M.F.TERMINALS))
    if bad:
        return False, f"not expressible on a V1 panel: terminals {bad}"
    if g.get("kind") not in ("gp", "carry"):
        return False, f"genome kind {g.get('kind')} not evaluated"
    errs = []
    M.FL._check_tree(g.get("expr"), errs, c["id"])
    if errs:
        return False, "; ".join(errs)
    return True, None


def field_coverage(M, p, kinds, lo, hi, univ):
    """Share of in-universe cells with finite data for each optional kind on [lo, hi)."""
    U = p.universe(int(univ))[lo:hi]
    out = {}
    for k in kinds:
        f = COVERAGE_FIELD.get(k)
        if f is None or f not in p.a:
            continue
        v = np.isfinite(np.asarray(p.a[f])[lo:hi])
        out[k] = float((v & U).sum() / max(1, U.sum()))
    return out


# ================================================================== explore
def _fold_pos(M, ser, folds):
    srs = [float(M.B.metrics(ser, a, b)["sr"]) for a, b in folds]
    return int(sum(1 for s in srs if s > 0)), srs


def evaluate_lane(M, spec, p, phase="explore"):
    """Candidates of the current lane on a SEALED panel: selection + H1 metrics and kill labels."""
    assert_sealed(M, p)
    rank_cost_only(M)
    rules = spec["kill_rules"]
    mults = tuple(spec["cost"]["stress_mults"])
    lane = M.C.LANE
    wins = windows(M, p)
    ts = np.asarray(p.ts, np.int64)
    btc_bar = np.nan_to_num(np.asarray(p.a["xret"], np.float64)[:, p.btc])
    cands = [c for c in spec["candidates"] if c["lane"] == lane]
    series, res = {}, {}
    for c in cands:
        if c["group"] == "bundle":
            continue
        ok, why = expressible(M, c)
        entry = {"id": c["id"], "group": c["group"], "lane": lane, "h1_status": c.get("h1")}
        if ok:
            kinds = genome_kinds(M, c["genome"])
            univ = (c["genome"].get("book") or c["genome"].get("carry") or {}).get("univ", M.C.UNIVERSE_TOP)
            # funding is always checked: every perp book's P&L carries funding, a missing funding file
            # would book zero funding silently even when the signal does not use it
            cov = field_coverage(M, p, sorted((set(kinds) - {"kline"}) | {"funding"}), *wins["selection"], univ)
            entry["data_kinds"], entry["field_coverage"] = kinds, cov
            low = {k: v for k, v in cov.items() if v < rules["min_field_coverage"]}
            if low:
                ok, why = False, f"missing data: coverage {low} < {rules['min_field_coverage']}"
        if ok:
            try:
                series[c["id"]] = candidate_series(M, c["genome"], p)
            except Exception as e:  # noqa: BLE001
                ok, why = False, f"does not evaluate: {e}"[:300]
        entry["evaluable"], entry["why_not"] = ok, why
        res[c["id"]] = entry
    for c in cands:
        if c["group"] != "bundle":
            continue
        entry = {"id": c["id"], "group": "bundle", "lane": lane, "h1_status": c.get("h1"),
                 "components": c["components"]}
        miss = [k for k in c["components"] if k not in series]
        if miss:
            entry.update(evaluable=False, why_not=f"components not evaluable: {miss}")
        else:
            series[c["id"]] = combine(series, c["weights"])
            entry.update(evaluable=True, why_not=None)
        res[c["id"]] = entry
    for cid, entry in res.items():
        if not entry["evaluable"]:
            entry["label"], entry["reasons"] = kill_decision(rules, None, 0, 0, entry["group"], evaluable=False,
                                                             why_not=entry["why_not"])
            continue
        ser = series[cid]
        per = {}
        for wn in ("selection", "h1"):
            lo, hi = wins[wn]
            dd = daily(M, ser, ts, lo, hi, btc_bar)
            per[wn] = window_metrics(M, dd, mults)
            per[wn]["first_day"] = M.FL.day_str(dd["day"][0]) if len(dd["day"]) else None
            per[wn]["last_day"] = M.FL.day_str(dd["day"][-1]) if len(dd["day"]) else None
        pos, fsr = _fold_pos(M, ser, wins["folds"])
        gc = np.nansum(np.abs(np.nan_to_num(ser["gross_check"]) - ser["gross"]))
        entry.update({"selection": per["selection"], "h1": per["h1"], "folds_sr": fsr, "pos_folds": pos,
                      "n_folds": len(wins["folds"]), "gross_decomposition_err": float(gc)})
        entry["label"], entry["reasons"] = kill_decision(rules, per["selection"], pos, len(wins["folds"]),
                                                         entry["group"], h1=per["h1"])
    # bundle component correlation matrix
    corr_m = {}
    for c in cands:
        if c["group"] == "bundle" and res[c["id"]]["evaluable"]:
            for wn in ("selection", "h1"):
                lo, hi = wins[wn]
                mats = {k: daily(M, series[k], ts, lo, hi)["net"] for k in c["components"]}
                corr_m[wn] = {a: {b: corr(mats[a], mats[b]) for b in c["components"]} for a in c["components"]}
            res[c["id"]]["component_corr"] = corr_m
    return {"phase": phase, "lane": lane, "windows": {k: (list(v) if k != "folds" else [list(f) for f in v])
                                                      for k, v in wins.items()},
            "window_utc": {"selection": [_utc(ts[wins["selection"][0]]), _utc(ts[wins["selection"][1] - 1])],
                           "h1": [_utc(ts[wins["h1"][0]]), _utc(ts[wins["h1"][1] - 1])]},
            "candidates": res}


def explore(paths, lane, apply=False, panel=None, M=None):
    M = M or setup(paths, lane)
    spec, h = load_frozen(paths)
    check_hist_mark(paths, h)
    p = panel if panel is not None else load_sealed(M, paths)
    assert_sealed(M, p)
    out = evaluate_lane(M, spec, p)
    pmeta = None
    mp = sealed_cache_path(paths, lane) + ".meta.json"
    if panel is None and os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            pmeta = {k: v for k, v in json.load(f).items() if k in ("file_sha256", "built_utc")}
    out.update({"spec_hash": h, "h2_sealed": True, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "panel": panel_fingerprint(M, p), "panel_file": pmeta, "statements": STATEMENTS,
                "code_sha256": code_hashes(M),
                "fill_floor": "rank cost only (no L2 floor)"})
    out = _clean(out)
    if apply:
        _atomic_write(os.path.join(paths["out"], f"explore_{lane}.json"), _jdump(out))
        _atomic_write(os.path.join(paths["out"], f"explore_{lane}.md"), explore_md(out).encode("utf-8"))
    return out


def _f(v, fmt="{:+.2f}"):
    return "-" if v is None else fmt.format(v)


def explore_md(out):
    L = [f"# Closing study - explore, lane {out['lane']} (H2 sealed)", "",
         f"- spec `{out['spec_hash']}`; panel {out['panel']['first_bar_utc']} .. {out['panel']['last_bar_utc']} "
         f"(T {out['panel']['T']}, N {out['panel']['N']}, delisted columns {out['panel']['delisted_cols']})",
         f"- selection {out['window_utc']['selection']}, H1 {out['window_utc']['h1']}", ""]
    L += [f"> {v}" for v in out["statements"].values()]
    L += ["", "| id | group | label | sel SR [95% CI] | sel t | folds+ | x1.5 SR | BTC corr | illiq | H1 SR | H1 t | reasons |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cid, e in out["candidates"].items():
        s, h1 = e.get("selection") or {}, e.get("h1") or {}
        ci = s.get("sr_ci95") or [None, None]
        L.append(f"| {cid} | {e['group']} | {e['label']} | {_f(s.get('sr_ann'))} [{_f(ci[0])}, {_f(ci[1])}] | "
                 f"{_f(s.get('t'))} | {e.get('pos_folds', '-')}/{e.get('n_folds', '-')} | "
                 f"{_f((s.get('stress') or {}).get('1.5', {}).get('sr_ann'))} | {_f(s.get('btc_corr'))} | "
                 f"{_f(s.get('illiquid_share'), '{:.0%}')} | {_f(h1.get('sr_ann'))} | {_f(h1.get('t'))} | "
                 f"{'; '.join(e.get('reasons') or [])} |")
    return "\n".join(L) + "\n"


# ================================================================== final (H2, once)
def final_paths(paths, lane):
    d = paths["state"]
    return (os.path.join(d, f"final_{lane}.claim"), os.path.join(d, f"final_{lane}.json"),
            os.path.join(d, f"final_{lane}.sha256"))


def load_final(paths, lane):
    """Stored H2 result of a lane (sha-checked) or None."""
    _claim, resp, shap = final_paths(paths, lane)
    if not os.path.exists(resp):
        return None
    with open(resp, "rb") as f:
        body = f.read()
    hh = ""
    if os.path.exists(shap):
        with open(shap, encoding="utf-8") as f:
            hh = (f.read().split() or [""])[0]
    if sha256_hex(body) != hh:
        raise IntegrityError(f"{resp} does not match its sha256: fail closed")
    return json.loads(body.decode("utf-8"))


def funding_fresh_share(M, symbols, end_ms, margin_ms=12 * HOUR_MS):
    """Share of ``symbols`` whose funding parquet has a settlement at/after ``end_ms - margin``
    (8 h is the longest Bybit interval).  Reads only the ts column of the raw files."""
    import pandas as pd
    ok = 0
    for s in symbols:
        fp = os.path.join(M.C.HIST_DIR, "funding", f"{s}.parquet")
        try:
            t = pd.read_parquet(fp, columns=["ts"])["ts"]
            ok += bool(len(t)) and int(t.max()) >= int(end_ms) - int(margin_ms)
        except Exception:  # noqa: BLE001
            pass
    return ok / max(1, len(symbols))


def final_precheck(M, p, now_ms, univ=None, check_files=True):
    """Coverage of the unsealed panel, checked BEFORE the claim and before any return is computed
    (only timestamps and data presence are looked at).  -> dict, raises StudyError when H2 is not
    covered well enough (refresh the history first: the one read must not be spent on stale data).
    ``check_files``: also check that the raw funding files of the universe names reach the panel end
    (a stale funding refresh would book zero funding across H2)."""
    ts = np.asarray(p.ts, np.int64)
    if not p.T:
        raise StudyError("final: empty panel")
    M.V.set_epoch(None)
    cut = int(M.V.h2_index(p))
    d = M.FL.bar_day(ts[cut:])
    uniq, cnt = np.unique(d, return_counts=True)
    days = int(((cnt == int(M.C.BARS_PER_DAY)) & (uniq >= H2_START_MS // DAY_MS)).sum())
    lag = int(now_ms) - (int(ts[-1]) + int(M.C.EXEC_MS))
    # names inside the universe just before the seal that still have real bars at the panel end:
    # a stale per-symbol download would book fake delisting losses inside H2
    u = int(univ or M.C.UNIVERSE_TOP)
    k = max(0, cut - 1)
    inu = np.asarray(p.liq_rank[k]) < u
    ls = np.asarray(p.last_src_ms, np.int64)
    ok = (ls >= int(ts[-1]) - 2 * DAY_MS) | ((ls <= 0) & np.isfinite(np.asarray(p.a["xpx"])[-1]))
    fresh = float(np.mean(ok[inu])) if inu.any() else 0.0
    out = {"h2_complete_days": days, "data_lag_h": round(lag / HOUR_MS, 1), "fresh_share_univ": round(fresh, 4),
           "last_bar_utc": _utc(ts[-1])}
    errs = []
    if check_files:
        names = [s for s, m in zip(p.symbols, inu) if m]
        ff = funding_fresh_share(M, names, int(ts[-1]))
        out["funding_fresh_share_univ"] = round(ff, 4)
        if ff < 0.9:
            errs.append(f"only {ff:.0%} of the universe names have funding settlements up to the panel end "
                        "(funding refresh incomplete?)")
    if days < FINAL_MIN_H2_DAYS:
        errs.append(f"only {days} complete H2 days (< {FINAL_MIN_H2_DAYS})")
    if lag > FINAL_MAX_DATA_LAG_MS:
        errs.append(f"last bar {_utc(ts[-1])} UTC is {lag / DAY_MS:.1f} days old (> {FINAL_MAX_DATA_LAG_MS // DAY_MS})")
    if fresh < 0.9:
        errs.append(f"only {fresh:.0%} of the names in the universe at the seal have bars at the panel end "
                    "(incomplete refresh?)")
    if errs:
        raise StudyError("final refused BEFORE the claim (nothing spent): " + "; ".join(errs) +
                         ". Re-run the history refresh (fetch-plan, last block), then final again.")
    return out


def final(paths, lane, apply=False, now_ms=None, panel=None, M=None):
    """H2 read: refused before 2026-12-15 00:00 UTC (no override).  Exactly once per lane.

    Order: stored result? -> return it.  Claim in the state dir or in the history dir without a
    result? -> fail closed (the one read is spent; never re-read).  Date check.  Frozen spec + data
    binding.  Dry run stops here.  Build the unsealed panel in memory and check its H2 coverage
    (``final_precheck``: no return is computed, nothing is printed; a refusal spends nothing).  Then
    write the append-only claims (state dir + history dir), compute, store result + sha256.
    ``now_ms`` / ``panel`` are test hooks of the Python API only (no CLI flag, no env route)."""
    claim, resp, shap = final_paths(paths, lane)
    stored = load_final(paths, lane)
    if stored is not None:
        stored["stored"] = True
        return stored
    hclaim = hist_marks(paths, lane)[1]
    for c in (claim, hclaim):
        if os.path.exists(c):
            raise IntegrityError(f"H2 of lane {lane} was claimed ({c}) but no result is stored under this root: "
                                 "the one read has been spent; fail closed (investigate, never re-read)")
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    if now < FINAL_NOT_BEFORE_MS:
        raise H2SealError(f"final refused: {_utc(now)} UTC is before 2026-12-15 00:00 UTC (there is no override)")
    spec, h = load_frozen(paths)
    check_hist_mark(paths, h)
    if not apply:
        return {"dry_run": True, "lane": lane, "spec_hash": h,
                "note": "would build the H2 panel, check its coverage and read H2 once; re-run with --apply "
                        "(evaluating == recording)"}
    M = M or setup(paths, lane)
    wall = int(time.time() * 1000)
    hooks = {"now_ms_injected": now_ms is not None, "panel_injected": panel is not None,
             "wall_clock_utc": _utc(wall)}
    p = panel if panel is not None else _final_panel(M, now)
    pre = final_precheck(M, p, now, check_files=panel is None)
    cands = [c for c in spec["candidates"] if c["lane"] == lane]
    rank_cost_only(M)
    # dry run on the SEALED part of the same panel (pre-H2 rows only, nothing about H2 is computed):
    # a memory or code failure must refuse here, before the claim, not spend the read afterwards
    # A candidate that fails for a deterministic (non-memory) reason is NOT a refusal: explore marks it
    # 'does not evaluate' too, and the post-claim loop stores it as not evaluable - refusing would
    # block the H2 read of the whole lane forever.
    dry_err = {}
    try:
        sp = seal_panel(M, p)
        for c in cands:
            if c["group"] != "bundle" and expressible(M, c)[0]:
                try:
                    candidate_series(M, c["genome"], sp)
                except MemoryError:
                    raise
                except Exception as e:  # noqa: BLE001
                    dry_err[c["id"]] = f"{type(e).__name__}: {str(e)[:200]}"
        del sp
    except MemoryError as e:
        raise StudyError(f"final refused BEFORE the claim (nothing spent): out of memory in the dry run ({e}); "
                         "close other programs and retry")
    except StudyError as e:
        raise StudyError(f"final refused BEFORE the claim (nothing spent): {e}")
    pre["dry_run_errors"] = dry_err
    body_c = _jdump({"lane": lane, "spec_hash": h, "claimed_utc": _utc(now), "now_ms": now, "precheck": pre,
                     "test_hooks": hooks, "state_dir": paths["state"]})
    _write_once(claim, body_c)
    _write_once(hclaim, body_c)
    M.V.set_epoch(None)
    cut = int(M.V.h2_index(p))
    ts = np.asarray(p.ts, np.int64)
    btc_bar = np.nan_to_num(np.asarray(p.a["xret"], np.float64)[:, p.btc])
    h2day = H2_START_MS // DAY_MS
    mults = tuple(spec["cost"]["stress_mults"])
    res, series = {}, {}
    for c in cands:
        if c["group"] == "bundle":
            continue
        ok, why = expressible(M, c)
        if ok:
            try:
                series[c["id"]] = candidate_series(M, c["genome"], p)
            except Exception as e:  # noqa: BLE001
                ok, why = False, str(e)[:300]
        res[c["id"]] = {"evaluable": ok, "why_not": why}
    for c in cands:
        if c["group"] == "bundle":
            ok = all(k in series for k in c["components"])
            if ok:
                series[c["id"]] = combine(series, c["weights"])
            res[c["id"]] = {"evaluable": ok, "why_not": None if ok else "component missing"}
    for cid, e in res.items():
        if not e["evaluable"]:
            continue
        dd = daily(M, series[cid], ts, cut, p.T, btc_bar)
        sel = dd["day"] >= h2day
        dd = {k: (v[sel] if hasattr(v, "__len__") and len(v) == len(sel) else v) for k, v in dd.items()}
        x = np.asarray(dd["net"], np.float64)
        wm = window_metrics(M, dd, mults)
        e.update(wm)
        e.update({"first_day": M.FL.day_str(dd["day"][0]) if len(x) else None,
                  "last_day": M.FL.day_str(dd["day"][-1]) if len(x) else None,
                  "sign": int(np.sign(x.mean())) if len(x) else 0,
                  "expected_t_if_true_sr3": 3.0 * math.sqrt(max(len(x), 0) / 365.0)})
    out = _clean({"phase": "final", "lane": lane, "spec_hash": h, "read_utc": _utc(now),
                  "h2_bars": [int(cut), int(p.T)], "panel": panel_fingerprint(M, p), "precheck": pre,
                  "test_hooks": hooks, "code_sha256": code_hashes(M),
                  "statements": STATEMENTS, "descriptive_only": True, "candidates": res})
    body = _jdump(out)
    _write_once(resp, body)
    _write_once(shap, (sha256_hex(body) + f"  final_{lane}.json\n").encode("ascii"))
    out["stored"] = False
    return out


# ================================================================== report (Korean)
def collect(paths):
    ex, fi = {}, {}
    for lane in LANES:
        pe = os.path.join(paths["out"], f"explore_{lane}.json")
        if os.path.exists(pe):
            with open(pe, encoding="utf-8") as f:
                ex[lane] = json.load(f)
        f = load_final(paths, lane)
        if f is not None:
            fi[lane] = f
    return ex, fi


def assemble(spec, h, ex, fi):
    cand = {}
    for lane, e in ex.items():
        if e.get("spec_hash") != h:
            raise IntegrityError(f"explore_{lane}.json was made under spec {str(e.get('spec_hash'))[:16]}, not {h[:16]}")
        cand.update(e["candidates"])
    h2 = {}
    for lane, f in fi.items():
        if f.get("spec_hash") != h:
            raise IntegrityError(f"final_{lane}.json was made under another spec")
        h2.update(f["candidates"])
    pv = {c["id"]: ((cand.get(c["id"]) or {}).get("selection") or {}).get("p_one_sided") for c in spec["candidates"]}
    rej = holm(pv, float(spec["multiplicity"]["alpha"]))
    labels = {c["id"]: (cand.get(c["id"]) or {}).get("label", "NOT-EVALUATED") for c in spec["candidates"]}
    dec, why = go_decision(spec, labels, h2 if fi else None)
    need = sorted({c["lane"] for c in spec["candidates"]})
    return {"spec_hash": h, "m": len(spec["candidates"]), "labels": labels, "holm_sharpe_gt_0": rej, "p": pv,
            "n_holm_rejected": int(sum(bool(v) for v in rej.values())),
            "decision": dec, "why": why, "h2_contradicts": "H2 CONTRADICTS" in why,
            "lanes_needed": need, "lanes_explored": sorted(ex), "lanes_final": sorted(fi),
            "lanes_missing_explore": [x for x in need if x not in ex],
            "lanes_missing_final": [x for x in need if x not in fi],
            "final_test_hooks": {lane: f.get("test_hooks") for lane, f in fi.items()
                                 if any((f.get("test_hooks") or {}).get(k) for k in ("now_ms_injected", "panel_injected"))},
            "code_changed_between_runs": _code_drift(list(ex.values()) + list(fi.values())),
            "candidates": cand, "h2": h2}


def _code_drift(outputs):
    """Files whose recorded sha256 differs between the explore / final outputs."""
    seen = {}
    for o in outputs:
        for k, v in (o.get("code_sha256") or {}).items():
            seen.setdefault(k, set()).add(v)
    return sorted(k for k, v in seen.items() if len(v) > 1)


def report_md(spec, a):
    G = {"bundle": "묶음", "external": "외부 근거 구성요소", "lineage_component": "계열 파생 구성요소",
         "legacy": "옛 계열(탐색 산출)"}
    miss_e, miss_f = a.get("lanes_missing_explore") or [], a.get("lanes_missing_final") or []
    L = ["# 종료 연구(closing study) 결과 보고서", "",
         f"- 동결 명세 sha256 `{a['spec_hash']}`, 후보 {a['m']}개(Holm 다중성 m = {a['m']}, "
         f"선택 구간 'Sharpe > 0' 기각 {a.get('n_holm_rejected', 0)}개)",
         f"- explore 레인: {', '.join(a['lanes_explored']) or '없음'}"
         + (f" (**미실행: {', '.join(miss_e)}**)" if miss_e else "")
         + f" / final(H2) 레인: {', '.join(a['lanes_final']) or '아직 없음'}"
         + (f" (미실행: {', '.join(miss_f)})" if miss_f else ""),
         ]
    if a.get("final_test_hooks"):
        L += ["", f"> **경고: final 결과가 시험용 훅(주입된 시계 또는 패널)으로 만들어졌다 — 레인 "
                  f"{', '.join(sorted(a['final_test_hooks']))}. 이 H2 값은 정식 판독이 아니다.** "
                  f"{json.dumps(a['final_test_hooks'], ensure_ascii=False)}"]
    if a.get("code_changed_between_runs"):
        L += ["", f"> 주의: explore/final 출력들 사이에 코드 해시가 다르다: {', '.join(a['code_changed_between_runs'])}"]
    L += ["", f"## 권고: **{a['decision']}**" + (" — H2 CONTRADICTS (기술용 표시, 권고는 바뀌지 않음)"
                                              if a.get("h2_contradicts") else ""), "", f"근거: {a['why']}", "",
         "- GO의 뜻: 나중에 전진 레인(동결 후 365/730일 판정)으로 이어 갈 가치가 있다는 것뿐이다. 승격이 아니며 아무것도 시작하지 않는다.",
         "- NO-GO의 뜻: 고친 패널·비용으로 다시 잰 역사에서 외부 근거 후보와 묶음이 모두 사전등록 탈락 규칙에 걸렸다.",
         "- UNDETERMINED의 뜻: B1·a·b 가운데 평가하지 못한 것이 있다(데이터 문제). 데이터를 고치고 explore를 다시 돌린다(H2는 봉인돼 있어 몇 번이든 된다).",
         "- 권고의 근거는 B1, xs_funding_carry, xs_momentum_2w뿐이다. 옛 계열과 계열 파생 구성요소(c, d)의 생존은 GO에 들어가지 않는다. "
         "B1의 선택 구간 수치도 c, d를 통해 일부 표본 내다.",
         "", "## 이 결과가 말할 수 없는 것", "",
         "- 이 연구는 아무것도 승격하지 않는다. SURVIVES-HISTORY는 '역사 구간에서 탈락 규칙에 걸리지 않았다'이며 '확인됨'이 아니다.",
         "- H2(2026-11-16~) 판독은 기술(記述)용이다. 22~30일로는 아무것도 확인할 수 없다(참 연 Sharpe 3이어도 29일 기대 t ≈ 0.85). "
         "H2는 탈락 표시도 권고도 바꾸지 않는다. 살아남은 지지 후보 모두의 H2 t가 −2 이하이면 'H2 CONTRADICTS' 표시만 붙인다.",
         "- 옛 계열 후보의 선택 구간 수치는 표본 내다(100만 회 넘는 탐색이 그 구간에서 찾았다). 엣지가 없어도 선택 구간 Sharpe 1을 쉽게 넘는다. "
         "그래서 이들의 SURVIVES-HISTORY는 '버그 수정으로 무너지지 않았다'일 뿐 증거가 아니다. "
         "이들의 H1(옛 홀드아웃, 400회 넘게 재열람)은 소진됐다.",
         "- 외부 근거 구성요소(xs_funding_carry, xs_momentum_2w)에게 H1은 여전히 정보가 있다(탐색 산출이 아니라 문헌에서 왔다).",
         "- L2 체결 모델 하한은 적용하지 않았다(L2 데이터는 서버에만 있다). 순위 기반 유동성 가산 비용은 적용했다.",
         "", "## 후보별 결과 (선택 구간 = 패널 시작~2026-07-17, H1 = 2026-07-18~11-15)", "",
         "| 후보 | 구분 | 레인 | 판정 | 선택 SR [95% CI] | t | Holm SR>0 | 폴드+ | 비용×1.5 SR | ×2 SR | BTC 상관 | 비유동 몫 | 비용 몫 | H1 SR | H1 t | H2 t(기술) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in spec["candidates"]:
        e = a["candidates"].get(c["id"]) or {}
        s, h1 = e.get("selection") or {}, e.get("h1") or {}
        ci = s.get("sr_ci95") or [None, None]
        st = s.get("stress") or {}
        h2 = a["h2"].get(c["id"]) or {}
        L.append(f"| {c['id']} | {G[c['group']]} | {c['lane']} | {a['labels'][c['id']]} | {_f(s.get('sr_ann'))} "
                 f"[{_f(ci[0])}, {_f(ci[1])}] | {_f(s.get('t'))} | {'예' if a['holm_sharpe_gt_0'].get(c['id']) else '아니오'} | "
                 f"{e.get('pos_folds', '-')}/{e.get('n_folds', '-')} | {_f(st.get('1.5', {}).get('sr_ann'))} | "
                 f"{_f(st.get('2.0', {}).get('sr_ann'))} | {_f(s.get('btc_corr'))} | {_f(s.get('illiquid_share'), '{:.0%}')} | "
                 f"{_f(s.get('cost_share'), '{:.0%}')} | {_f(h1.get('sr_ann'))} | {_f(h1.get('t'))} | {_f(h2.get('t'))} |")
    L += ["", "### 선택 구간 상세 지표 (연 환산, 일 순수익 기준)", "",
          "| 후보 | 순 수익 | 그로스(가격) | 펀딩 | 비용 | 상폐 손실 | 비용 몫 | 펀딩 몫 | 회전/년 | 드리프트 회전/년 | "
          "최대 낙폭 | 평균 보유 종목 | 비유동 몫(가격만) | 유동성 가산 비용 몫 | 일수 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    pc = "{:+.1%}"
    for c in spec["candidates"]:
        s = (a["candidates"].get(c["id"]) or {}).get("selection") or {}
        if not s:
            continue
        L.append(f"| {c['id']} | {_f(s.get('ann_net'), pc)} | {_f(s.get('ann_gross'), pc)} | {_f(s.get('ann_fund'), pc)} | "
                 f"{_f(s.get('ann_cost'), pc)} | {_f(s.get('ann_delist'), pc)} | {_f(s.get('cost_share'), '{:.0%}')} | "
                 f"{_f(s.get('fund_share'), '{:.0%}')} | {_f(s.get('turnover_ann'), '{:.1f}')} | "
                 f"{_f(s.get('drift_turnover_ann'), '{:.1f}')} | {_f(s.get('mdd'), '{:.1%}')} | "
                 f"{_f(s.get('names_mean'), '{:.1f}')} | {_f(s.get('illiquid_share_price_only'), '{:.0%}')} | "
                 f"{_f(s.get('liq_addon_cost_share'), '{:.0%}')} | {s.get('n_days', '-')} |")
    L += ["", "## 탈락·미평가 사유", ""]
    for c in spec["candidates"]:
        e = a["candidates"].get(c["id"]) or {}
        rs = e.get("reasons") or (["explore 결과 없음(그 레인을 아직 돌리지 않았다)"] if not e else [])
        if rs:
            L.append(f"- `{c['id']}` ({a['labels'][c['id']]}): " + "; ".join(rs))
    b = a["candidates"].get(BUNDLE_ID) or {}
    if b.get("component_corr"):
        L += ["", "## B1 구성요소 일 순수익 상관", ""]
        for wn, mtx in b["component_corr"].items():
            ks = list(mtx)
            L += [f"{wn}:", "", "| | " + " | ".join(ks) + " |", "|---|" + "---|" * len(ks)]
            L += [f"| {k} | " + " | ".join(_f(mtx[k][j]) for j in ks) + " |" for k in ks]
            L.append("")
    if a["h2"]:
        L += ["", "## H2 (2026-11-16~, 기술용 — 확인이 아님)", "",
              "| 후보 | 레인 | 일수 | 첫날~끝날 | 일평균 | 연 SR | HAC t | 부호 | 누적 | BTC 상관 | 참 SR 3일 때 기대 t |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in spec["candidates"]:
            e2 = a["h2"].get(c["id"])
            if not e2:
                continue
            if not e2.get("evaluable", True):
                L.append(f"| {c['id']} | {c['lane']} | 평가 불가: {e2.get('why_not')} | | | | | | | | |")
                continue
            L.append(f"| {c['id']} | {c['lane']} | {e2.get('n_days', 0)} | {e2.get('first_day')}~{e2.get('last_day')} | "
                     f"{_f(e2.get('mean_day'), '{:+.5f}')} | {_f(e2.get('sr_ann'))} | {_f(e2.get('t'))} | {e2.get('sign', 0):+d} | "
                     f"{_f(e2.get('cum_net'), '{:+.2%}')} | {_f(e2.get('btc_corr'))} | {_f(e2.get('expected_t_if_true_sr3'))} |")
    L += ["", "## 한계", "",
          "- 데이터는 로컬에서 새로 받은 Bybit 공개 이력이다. 폐지 종목은 Bybit가 `status=Closed` 등으로 아직 돌려주는 것만 들어온다(공개 API 응답은 코드상 미검증). "
          "OI·프리미엄은 2차 받기에서 상위 250(오늘 + 월별 PIT 합집합)만 받는다(옛 1h·1d 계열만 쓴다).",
          "- 비용 스트레스는 비용 시계열 전체(기본 6.5 bps + 유동성 가산 + 드리프트)를 배율로 키운 것이다. 가중치가 비용과 무관하므로 정확하다.",
          "- 선택 구간 Holm 보정은 옛 계열 후보에게는 의미가 없다(표본 내). 표에 함께 적었을 뿐이다.",
          "- 상폐 손실(DELIST_LOSS 0.5)은 측정값이 아니라 가정이다.", ""]
    return "\n".join(L) + "\n"


def report(paths, apply=False):
    spec, h = load_frozen(paths)
    ex, fi = collect(paths)
    a = assemble(spec, h, ex, fi)
    a["final_sha256"] = {}
    for lane in fi:
        with open(final_paths(paths, lane)[2], encoding="utf-8") as f:
            a["final_sha256"][lane] = (f.read().split() or [""])[0]
    md = report_md(spec, a)
    if a["final_sha256"]:
        md += "\n" + "\n".join(f"- final_{k}.json sha256 `{v}`" for k, v in sorted(a["final_sha256"].items())) + "\n"
    if apply:
        _atomic_write(os.path.join(paths["out"], "CLOSING_REPORT.md"), md.encode("utf-8"))
        _atomic_write(os.path.join(paths["out"], "CLOSING_REPORT.json"), _jdump(_clean(a)))
    return a, md


# ================================================================== fetch plan
FETCH_RATE = 8.0          # requests / s for the whole process (histfetch default 18; Bybit's public
FETCH_WORKERS = 4         # IP budget is far higher) - conservative for an unattended home-PC run


def fetch_plan(paths, spec=None, M=None, rate=FETCH_RATE, workers=FETCH_WORKERS):
    """The exact commands (never executed).  Kinds are derived from the candidates' terminals:
    pass 1 (kline + funding, every crypto perp incl. closed ones) is needed by every candidate and
    by the liquidity ranks; pass 2 (premium + oi) only by the candidates that list them."""
    M = M or setup(paths, "4h")
    if spec is None:
        try:
            spec, _h = load_frozen(paths)
        except StudyError:
            with open(SPEC_PATH, encoding="utf-8") as f:
                spec = json.load(f)
    need = {"kline"}
    per = {}
    for c in spec["candidates"]:
        if c["group"] == "bundle":
            continue
        ok, why = expressible(M, c)
        per[c["id"]] = genome_kinds(M, c["genome"]) if ok else f"not expressible ({why})"
        if ok:
            need |= set(per[c["id"]])
    a_kinds = ["kline", "funding"]                      # always: ranks + funding P&L of every held name
    b_kinds = [k for k in ("premium", "oi") if k in need]
    spot_needed = "spot" in need
    if spot_needed:
        b_kinds.append("spot")
    b_users = sorted(k for k, v in per.items() if isinstance(v, list) and set(v) & set(b_kinds))
    env = study_env(paths, "4h")
    env = {k: v for k, v in env.items() if k in ("EVO_BASE", "MH_STATE_DIR", "MH_DB", "MH_TERMS",
                                                  "PYTHONDONTWRITEBYTECODE")}
    env.update({"PYTHONPATH": SRC, "MH_RL_PER_SEC": f"{float(rate):g}"})
    ps = "; ".join(f'$env:{k}="{v}"' for k, v in env.items())
    cmd = "set " + " && set ".join(f'"{k}={v}"' for k, v in env.items())
    p1 = f"python -B -m mh.histfetch --kinds {','.join(a_kinds)} --workers {workers}"
    p2 = (f"python -B -m mh.histfetch --kinds {','.join(b_kinds)} --workers {workers} --no-refresh"
          if b_kinds else None)
    lines = [f'New-Item -ItemType Directory -Force "{paths["root"]}" | Out-Null; Set-Location "{paths["root"]}"',
             "# pass 1 (required by every candidate):", p1]
    if p2:
        lines += [f"# pass 2 (only for {', '.join(b_users)}; run AFTER pass 1 so the PIT top-250 union "
                  "including closed names can be ranked from the klines on disk):", p2]
    lines += ["# on/after 2026-12-15, right before `final` (incremental: extends every series through H2; "
              "refreshes the listing so closures are recorded):", p1]
    if p2:
        lines.append(p2)
    return {"powershell_env": ps, "cmd_env": cmd, "commands": lines, "kinds_needed": sorted(need),
            "kinds_per_candidate": per, "pass2_users": b_users, "rate_per_sec": float(rate), "workers": workers,
            "spot_needed": spot_needed,
            "notes": [
                "Run from the study root (not from the repo): PYTHONPATH points at the repo's src, "
                "PYTHONDONTWRITEBYTECODE/-B keep __pycache__ out of the repo, every file goes under EVO_BASE.",
                "Do NOT use --pit-union, --symbols or --intervals: on a fresh dir pit_union sees no klines (no "
                "live symbol at all), and --symbols / --intervals drop every closed symbol.",
                "Spot klines are not needed (no candidate is a carry book); spot_meta.parquet is still refreshed "
                "by every run without --no-refresh (~ one request per mapped spot pair).",
                "The request limiter is global per process (MH_RL_PER_SEC); workers only overlap latency. Never "
                "run two histfetch processes at once on the same EVO_BASE.",
                "Raw H2 bars are on disk from the first fetch (histfetch has no end bound); the seal is the panel "
                "build (end_ms = H2_START_MS) plus the per-entry-point checks.",
                "histfetch log: EVO_BASE/logs/histfetch.log, status: MH_STATE_DIR/histfetch_status.json "
                "(state 'partial' = some jobs failed: re-run the same command, it resumes)."]}


# ================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -B analysis/closing_study.py", description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None, help="study root (default $CLOSING_STUDY_ROOT or <repo>/../closing_study)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--spec", default=SPEC_PATH)
    f.add_argument("--owner", default=None, help="reviewer name (instead of editing owner_review in the spec file)")
    f.add_argument("--owner-date", default=None, help="review date YYYY-MM-DD")
    f.add_argument("--apply", action="store_true")
    fp = sub.add_parser("fetch-plan")
    fp.add_argument("--rate", type=float, default=FETCH_RATE)
    fp.add_argument("--workers", type=int, default=FETCH_WORKERS)
    for name in ("build", "explore", "final"):
        s = sub.add_parser(name)
        s.add_argument("--lane", default="4h", choices=LANES)
        s.add_argument("--apply", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--apply", action="store_true")
    sub.add_parser("draft-spec", help="print the draft spec generated from the current repo files (stdout only)")
    a = ap.parse_args(argv)
    try:
        paths = resolve_paths(a.root)
        if a.cmd == "draft-spec":
            sys.stdout.write(json.dumps(build_draft_spec(), indent=1, ensure_ascii=False) + "\n")
        elif a.cmd == "freeze":
            M = setup(paths, "4h")
            res = freeze(paths, a.spec, apply=a.apply, M=M, owner=a.owner, owner_date=a.owner_date)
            print(json.dumps(res, indent=1))
            print(("FROZEN" if a.apply else "DRY RUN (nothing written)") + f" - sha256 {res['spec_hash']}")
        elif a.cmd == "fetch-plan":
            res = fetch_plan(paths, rate=a.rate, workers=a.workers)
            print("# PowerShell:\n" + res["powershell_env"] + "\n# cmd.exe:\n" + res["cmd_env"] + "\n")
            print("\n".join(res["commands"]))
            print("\n# kinds needed: " + ", ".join(res["kinds_needed"]))
            for k, v in res["kinds_per_candidate"].items():
                print(f"#   {k}: {v}")
            for n in res["notes"]:
                print("# NOTE: " + n)
        elif a.cmd == "build":
            M = setup(paths, a.lane)
            print(json.dumps(build_sealed(M, paths, apply=a.apply), indent=1, default=str))
        elif a.cmd == "explore":
            out = explore(paths, a.lane, apply=a.apply)
            print(explore_md(out))
            if not a.apply:
                print("DRY RUN: nothing written (add --apply to write out/explore_%s.json/.md)" % a.lane)
        elif a.cmd == "final":
            res = final(paths, a.lane, apply=a.apply)
            if res.get("dry_run"):
                print(json.dumps(res, indent=1))
            else:
                print(f"final {a.lane}: {'STORED result (read earlier)' if res.get('stored') else 'H2 read once, stored'}"
                      f" - read {res.get('read_utc')} UTC, spec {str(res.get('spec_hash'))[:16]}; DESCRIPTIVE ONLY")
                for cid, e in (res.get("candidates") or {}).items():
                    print(f"  {cid}: " + (f"{e.get('n_days')} days, SR {_f(e.get('sr_ann'))}, t {_f(e.get('t'))}"
                                         if e.get("evaluable") else f"not evaluable ({e.get('why_not')})"))
                print("  " + STATEMENTS["h2_descriptive"])
        elif a.cmd == "report":
            _a, md = report(paths, apply=a.apply)
            print(md)
    except StudyError as ex:
        print(f"closing_study {a.cmd}: REFUSED - {ex}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
