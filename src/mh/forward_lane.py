"""Forward-only confirmation lane: K <= 3 hypotheses frozen in a hashed spec BEFORE their test
data exists, judged ONLY on post-freeze daily net returns with an analytic family-wise bound.

Why this lane exists (grounds; docs/FORWARD_LANE.md has the long version)
---------------------------------------------------------------------------
* The promotion gate (``mh.validate``) judges genomes found by an automated search of more than
  1,000,000 trials.  At that trial count a strategy needs a true annual Sharpe of roughly 3.1-3.4
  to pass the selection-window deflated-Sharpe test alone with 80 % probability, and about 3.2 to
  pass the 121-day holdout alone (coordinator's power computation, 2026-11-22).  Realistic
  market-neutral edges are far smaller, so that gate will essentially never open.
* Shrinking the "trial count" by hand for a hand-picked hypothesis is not defensible: every such
  hypothesis was chosen after reading results from the already-mined 2021-2026 window, and the
  null calibration only measures the automated search.
* The only statistically clean route: fix a very small number K of hypotheses in a hashed file
  before any of their test data exists, and judge them only on data after the freeze, with a
  union (Bonferroni) bound over K hypotheses x looks.  This is the implementation of the
  "frozen spec + cumulative post-freeze evidence" clock of docs/PROMOTION_TO_LIVE_DESIGN.md
  (section 0.2 / 1.1).  It is NOT a second way through the existing gate: nothing here reads,
  writes or promotes anything in ``mh.sqlite``.

What it does
------------
``freeze``  validate a spec file, stamp ``freeze_ms`` and the version markers, store it (sqlite
            row = authority, JSON copy + sha256 in the state dir), print the hash for off-box
            recording.  Dry run by default.
``run``     rebuild the panel exactly like ``mh.paper`` (same ``backtest.run`` / ``cost_matrix`` /
            fill floor / ``paper.plan_genome`` entry cost), keep only bars whose return interval
            starts after the freeze, aggregate to UTC days and append them (never rewrite;
            differences on recomputation go to ``restated``).
``judge``   evaluate every look that has become due, once, on its fixed day window; a PASS means
            "eligible for stage 3->4 review by the human owner" and triggers nothing.
``status``  hash, days elapsed, running t (NOT a verdict), next look date.
``close``   irreversibly close the open hypotheses of the active spec (needed before a new freeze,
            e.g. after a marker mismatch).
``power``   print the power table of the frozen procedure.

There is deliberately no code path by which a genome from the evolutionary search DB enters this
lane; the only input is the spec file.  No order endpoint, no keys: paper accounting only.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sqlite3
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import backtest as B  # noqa: E402
from mh import feats as F  # noqa: E402
from mh import genome as G  # noqa: E402
from mh import mhconfig as C  # noqa: E402
from mh import panel as PN  # noqa: E402

DAY_MS = 86_400_000
SPEC_VERSION = 1
MAX_K = 3
MAX_COMPONENTS = 6
MAX_NODES = 12
MIN_REBAL_HOURS = 24.0
MAX_ALPHA = 0.05
DEFAULT_LOOKS = [{"days": 365, "alpha_share": 0.1}, {"days": 730, "alpha_share": 0.9}]
BUNDLE = "__bundle__"
# The test statistic is part of the hashed spec: a spec that names another rule is refused, so
# the judging rule cannot be changed after the freeze without a new spec (R11).
TEST_RULE = {
    "id": "fwd_t_v1",
    "statistic": "min(t_iid, t_nw_bartlett, t_nw_ar1_prewhitened_biascorrected)",
    "hac_lag": "max(5, ceil(4*(n/100)^(2/9)))",
    "critical": "student_t(df=max(30, floor(n/4))).ppf(1 - alpha*alpha_share*size_margin/K)",
    "size_margin": 0.9,
    "cum_return": "compounded > 0",
    "btc_corr_max": 0.30,
    "coverage_min": 0.95,
    "grace_days": 3,
    "unit": "UTC-day net return of the bundle",
}
RESTATE_TOL = 1e-6           # daily return units (0.01 bp)
GAP_GIVEUP_DAYS = 3          # a day with non-real bars is recorded (as 'gap') only after this
COST_FLOOR_BPS = 6.5         # mhconfig guard: per-side perp cost may never drop below this
CODE_FILES = ("backtest.py", "feats.py", "genome.py", "panel.py", "paper.py", "mhconfig.py",
              "fillmodel.py", "forward_lane.py")
assert abs(C.PROMOTE_MAX_BTC_CORR - TEST_RULE["btc_corr_max"]) < 1e-12, "same BTC bound as the gate"


class SpecError(ValueError):
    """The spec file is not acceptable (nothing frozen, nothing written)."""


class IntegrityError(RuntimeError):
    """Frozen state is inconsistent (hash mismatch, missing copy, edited file): fail closed."""


class MarkerMismatch(RuntimeError):
    """Panel / cost / lane markers differ from the frozen spec: the evidence clock would restart."""


# ------------------------------------------------------------------ paths
def state_dir():
    return os.environ.get("MH_FORWARD_STATE_DIR") or os.path.join(C.STATE_DIR, "forward_lane")


def db_path():
    """Own sqlite file beside mh.sqlite (so ops/backup.sh's db/*.sqlite loop backs it up)."""
    return os.environ.get("MH_FORWARD_DB") or os.path.join(
        os.path.dirname(os.path.abspath(C.DB_PATH)), "mh_forward.sqlite")


def report_dir():
    """Reports live under the state dir, never in the repo's reports/ folder."""
    return os.environ.get("MH_FORWARD_REPORT_DIR") or os.path.join(state_dir(), "reports")


def frozen_paths():
    d = state_dir()
    return os.path.join(d, "frozen_spec.json"), os.path.join(d, "frozen_spec.sha256")


# ------------------------------------------------------------------ canonical form / markers
def canonical_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha256_hex(b):
    return hashlib.sha256(b).hexdigest()


def spec_hash(spec):
    return sha256_hex(canonical_bytes(spec))


def cost_marker():
    """Every cost constant the backtest actually uses (read from ``mh.backtest``, not mhconfig).
    mhconfig has no single cost-version constant, so this dict and its hash are the marker."""
    return {
        "perp_side": float(B.PERP), "spot_side": float(B.SPOT),
        "liq_cost_free_rank": int(B.LIQ_COST_FREE_RANK), "liq_cost_slope_bps": float(B.LIQ_COST_SLOPE_BPS),
        "book_usd": float(B.MH_BOOK_USD), "max_participation": float(B.MAX_PARTICIPATION),
        "delist_loss": float(B.DELIST_LOSS), "gone_tol_days": float(B.GONE_TOL_DAYS),
        "max_gross": float(B.MH_MAX_GROSS), "min_order_usd": float(B.MH_MIN_ORDER_USD),
        "fill_notional_usd": float(B.MH_FILL_NOTIONAL_USD), "min_names": int(B.MIN_NAMES),
        "exec_ms": int(C.EXEC_MS),
    }


def markers():
    cost = cost_marker()
    return {"lane": C.LANE, "bar_ms": int(C.BAR_MS), "exec_ms": int(C.EXEC_MS),
            "terms_version": C.TERMS_VERSION, "panel_version": int(getattr(PN, "PANEL_VERSION", 1)),
            "universe_top": int(C.UNIVERSE_TOP), "cost": cost,
            "cost_version": sha256_hex(canonical_bytes(cost))[:16]}


def code_hashes():
    """sha256 of the code the numbers depend on (CRLF normalised).  Recorded at freeze and on every
    run; a change is reported as code drift (audit trail) - the owner decides whether the change
    restarts the clock.  Marker changes (cost / panel / lane) fail closed instead."""
    d = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for f in CODE_FILES:
        try:
            with open(os.path.join(d, f), "rb") as fh:
                out[f] = sha256_hex(fh.read().replace(b"\r\n", b"\n"))
        except OSError:
            out[f] = None
    return out


def check_cost_floor():
    if B.PERP * 1e4 < COST_FLOOR_BPS - 1e-9 or B.SPOT * 1e4 < 11.0 - 1e-9:
        raise MarkerMismatch("cost guard: per-side cost below the 6.5 / 11 bps floor - refusing")


# ------------------------------------------------------------------ spec validation
def _check_tree(t, errs, where):
    if not isinstance(t, list) or not t:
        errs.append(f"{where}: node is not a non-empty list: {t!r}")
        return
    op = t[0]
    if op == "f":
        if len(t) != 2 or t[1] not in F.TERMINALS:
            errs.append(f"{where}: unknown terminal {t[1:]!r}")
        return
    if op in F.UNARY:
        if len(t) != 2:
            errs.append(f"{where}: unary {op} needs 1 child")
            return
        _check_tree(t[1], errs, where)
    elif op in F.TSOPS:
        if len(t) != 3 or not isinstance(t[1], int) or isinstance(t[1], bool) or t[1] < 1:
            errs.append(f"{where}: {op} needs an integer window >= 1 and 1 child")
            return
        _check_tree(t[2], errs, where)
    elif op == "lin":
        if len(t) != 4 or not isinstance(t[1], (int, float)) or not 0.0 <= float(t[1]) <= 1.0:
            errs.append(f"{where}: lin needs a weight in [0, 1] and 2 children")
            return
        _check_tree(t[2], errs, where)
        _check_tree(t[3], errs, where)
    elif op in F.BINARY:
        if len(t) != 3:
            errs.append(f"{where}: binary {op} needs 2 children")
            return
        _check_tree(t[1], errs, where)
        _check_tree(t[2], errs, where)
    else:
        errs.append(f"{where}: unknown operator {op!r}")


def _check_genome(g, errs, where):
    if not isinstance(g, dict) or g.get("kind") not in ("gp", "carry"):
        errs.append(f"{where}: genome kind must be 'gp' or 'carry' (ml is not allowed here)")
        return
    n0 = len(errs)
    _check_tree(g.get("expr"), errs, where)
    if len(errs) == n0:
        n = G.nodes(g["expr"])
        if n > MAX_NODES:
            errs.append(f"{where}: {n} nodes > {MAX_NODES}")
    if g["kind"] == "gp":
        allowed = set(G.BOOK_SPACE) | {"phase"}
        extra = set(g) - {"kind", "expr", "book"}
        if extra:
            errs.append(f"{where}: unexpected genome keys {sorted(extra)}")
        b = g.get("book")
        if not isinstance(b, dict) or set(b) != allowed:
            errs.append(f"{where}: book keys must be exactly {sorted(allowed)}")
            return
        for k, space in G.BOOK_SPACE.items():
            if b[k] not in space:
                errs.append(f"{where}: book {k}={b[k]!r} not in {space}")
        rebal = b["rebal"]
        univ = b["univ"]
        if not isinstance(rebal, int) or not isinstance(b["phase"], int) or not 0 <= b["phase"] < max(1, rebal):
            errs.append(f"{where}: phase must be an int in [0, rebal)")
    else:
        extra = set(g) - {"kind", "expr", "carry"}
        if extra:
            errs.append(f"{where}: unexpected genome keys {sorted(extra)}")
        c = g.get("carry")
        need = {"k", "min_apr", "hold", "univ", "rebal", "phase"}
        if not isinstance(c, dict) or set(c) != need:
            errs.append(f"{where}: carry keys must be exactly {sorted(need)}")
            return
        rebal, univ = c["rebal"], c["univ"]
    if not isinstance(rebal, int) or rebal * C.BAR_HOURS < MIN_REBAL_HOURS - 1e-9:
        errs.append(f"{where}: rebalance {rebal!r} bars = {rebal * C.BAR_HOURS if isinstance(rebal, int) else '?'} h "
                    f"< {MIN_REBAL_HOURS} h")
    if not isinstance(univ, int) or univ > C.UNIVERSE_TOP or univ < 10:
        errs.append(f"{where}: universe {univ!r} outside [10, lane universe {C.UNIVERSE_TOP}]")


def validate_spec(spec, panel=None, frozen=False):
    """-> None or raise SpecError listing every problem.  ``panel``: also run every genome through
    ``backtest.run`` on it.  ``frozen``: the spec must carry freeze_ms and markers."""
    errs = []
    if not isinstance(spec, dict):
        raise SpecError("spec is not a JSON object")
    if spec.get("spec_version") != SPEC_VERSION:
        errs.append(f"spec_version must be {SPEC_VERSION}")
    a = spec.get("alpha")
    if not isinstance(a, (int, float)) or not 0 < float(a) <= MAX_ALPHA:
        errs.append(f"alpha must be in (0, {MAX_ALPHA}]")
    if spec.get("test") != TEST_RULE:
        errs.append("test rule differs from the implemented TEST_RULE (refused: the code would judge "
                    "with a rule the spec does not name)")
    looks = spec.get("looks")
    if not isinstance(looks, list) or not looks:
        errs.append("looks must be a non-empty list")
    else:
        prev = 0
        for i, lk in enumerate(looks):
            if not isinstance(lk, dict) or set(lk) != {"days", "alpha_share"}:
                errs.append(f"look {i}: keys must be days, alpha_share")
                continue
            if not isinstance(lk["days"], int) or lk["days"] <= prev or lk["days"] < 90:
                errs.append(f"look {i}: days must be an int >= 90 and strictly increasing")
            else:
                prev = lk["days"]
            if not isinstance(lk["alpha_share"], (int, float)) or lk["alpha_share"] <= 0:
                errs.append(f"look {i}: alpha_share must be > 0")
        try:
            if abs(sum(float(lk["alpha_share"]) for lk in looks) - 1.0) > 1e-9:
                errs.append("alpha shares must sum to 1")
        except (TypeError, KeyError, ValueError):
            pass
    hyps = spec.get("hypotheses")
    if not isinstance(hyps, list) or not 1 <= len(hyps) <= MAX_K:
        errs.append(f"hypotheses must be a list of 1..{MAX_K}")
        hyps = hyps if isinstance(hyps, list) else []
    ids = [h.get("id") for h in hyps if isinstance(h, dict)]
    if len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i or i == BUNDLE for i in ids):
        errs.append("hypothesis ids must be unique non-empty strings")
    lanes = {h.get("lane") for h in hyps if isinstance(h, dict)}
    if len(lanes) > 1:
        errs.append(f"all hypotheses of one spec must use one lane (got {sorted(map(str, lanes))})")
    for h in hyps:
        if not isinstance(h, dict):
            errs.append("hypothesis is not an object")
            continue
        hid = h.get("id")
        if h.get("lane") not in ("4h", "1h", "1d"):
            errs.append(f"{hid}: lane must be 4h, 1h or 1d")
        if h.get("combine") != "equal_weight":
            errs.append(f"{hid}: combine must be 'equal_weight'")
        for k in ("description", "grounds"):
            if not isinstance(h.get(k), str) or not h.get(k).strip():
                errs.append(f"{hid}: {k} must be non-empty text")
        comps = h.get("components")
        if not isinstance(comps, list) or not 1 <= len(comps) <= MAX_COMPONENTS:
            errs.append(f"{hid}: components must be a list of 1..{MAX_COMPONENTS}")
            continue
        cids = [c.get("id") for c in comps if isinstance(c, dict)]
        if len(set(cids)) != len(cids) or any(not isinstance(i, str) or not i or i == BUNDLE for i in cids):
            errs.append(f"{hid}: component ids must be unique non-empty strings")
        ws = []
        for c in comps:
            if not isinstance(c, dict):
                errs.append(f"{hid}: component is not an object")
                continue
            where = f"{hid}/{c.get('id')}"
            w = c.get("weight")
            if not isinstance(w, (int, float)) or isinstance(w, bool) or w <= 0:
                errs.append(f"{where}: weight must be > 0")
            else:
                ws.append(float(w))
            if not isinstance(c.get("grounds"), str) or not c["grounds"].strip():
                errs.append(f"{where}: grounds must be non-empty text")
            _check_genome(c.get("genome"), errs, where)
        if ws:
            if abs(sum(ws) - 1.0) > 1e-9:
                errs.append(f"{hid}: weights must sum to 1 (got {sum(ws):.12g})")
            if max(ws) - min(ws) > 1e-9:
                errs.append(f"{hid}: equal_weight needs equal weights")
    if frozen:
        if not isinstance(spec.get("freeze_ms"), int) or spec.get("draft") is not False:
            errs.append("frozen spec must carry an integer freeze_ms and draft=false")
        if not isinstance(spec.get("markers"), dict):
            errs.append("frozen spec must carry markers")
    if not errs and panel is not None:
        for h in hyps:
            for c in h["components"]:
                where = f"{h['id']}/{c['id']}"
                try:
                    s, _w = B.run(c["genome"], panel, ml_start=0)
                    if not np.all(np.isfinite(s["net"])):
                        errs.append(f"{where}: non-finite net returns on the current panel")
                except Exception as e:  # noqa: BLE001
                    errs.append(f"{where}: does not evaluate on the current panel: {e}")
    if errs:
        raise SpecError("spec rejected:\n  - " + "\n  - ".join(errs))


def first_day(freeze_ms, bar_ms=None):
    """First evidence UTC day d0: every bar of day d0 and later has its return interval start
    (decision ts[t-1] + EXEC) after the freeze.  Day d holds the bars with ts in
    [d*DAY, (d+1)*DAY) on the 4h/1h/1d grids, so the first interval starts at d*DAY - BAR + EXEC."""
    bar_ms = int(C.BAR_MS if bar_ms is None else bar_ms)
    return int(-(-(int(freeze_ms) + bar_ms) // DAY_MS))


def spec_d0(spec):
    """d0 from the frozen spec's own bar length (independent of the running MH_TF)."""
    return first_day(spec["freeze_ms"], (spec.get("markers") or {}).get("bar_ms"))


def bar_day(ts):
    """UTC day of the bar whose pnl lands at ts (+ EXEC: the interval ends at ts + EXEC_MS)."""
    return (np.asarray(ts, np.int64) + int(C.EXEC_MS) - 1) // DAY_MS


def day_str(d):
    return time.strftime("%Y-%m-%d", time.gmtime(int(d) * 86400))


# ------------------------------------------------------------------ store
SCHEMA = """
CREATE TABLE IF NOT EXISTS spec (
  spec_hash TEXT PRIMARY KEY, generation INTEGER UNIQUE NOT NULL, canonical TEXT NOT NULL,
  freeze_ms INTEGER NOT NULL, d0 INTEGER NOT NULL, k INTEGER NOT NULL, alpha REAL NOT NULL,
  frozen_ts INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS daily (
  spec_hash TEXT NOT NULL, hyp_id TEXT NOT NULL, comp_id TEXT NOT NULL, day INTEGER NOT NULL,
  net REAL, gross REAL, fund REAL, cost REAL, other REAL, turn REAL, n_bars INTEGER,
  real_bars INTEGER, kind TEXT, btc_ret REAL, data_ts INTEGER, refresh_ts INTEGER,
  panel_version INTEGER, cost_version TEXT, run_ts INTEGER,
  PRIMARY KEY (spec_hash, hyp_id, comp_id, day));
CREATE TABLE IF NOT EXISTS restated (
  spec_hash TEXT, hyp_id TEXT, comp_id TEXT, day INTEGER, part TEXT, orig REAL, new REAL,
  diff REAL, run_ts INTEGER, data_ts INTEGER);
CREATE TABLE IF NOT EXISTS verdict (
  spec_hash TEXT NOT NULL, hyp_id TEXT NOT NULL, look_idx INTEGER NOT NULL, look_days INTEGER,
  eval_ts INTEGER, verdict TEXT NOT NULL, stats TEXT,
  PRIMARY KEY (spec_hash, hyp_id, look_idx));
CREATE TABLE IF NOT EXISTS closure (
  spec_hash TEXT NOT NULL, hyp_id TEXT NOT NULL, ts INTEGER, reason TEXT,
  PRIMARY KEY (spec_hash, hyp_id));
CREATE TABLE IF NOT EXISTS runs (
  run_ts INTEGER, spec_hash TEXT, cmd TEXT, ok INTEGER, detail TEXT);
"""
_APPEND_ONLY = ("spec", "daily", "restated", "verdict", "closure", "runs")


def connect(path=None):
    path = path or db_path()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    con = sqlite3.connect(path, timeout=60)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    for t in _APPEND_ONLY:
        for ev in ("UPDATE", "DELETE"):
            con.execute(f"CREATE TRIGGER IF NOT EXISTS {t}_no_{ev.lower()} BEFORE {ev} ON {t} "
                        f"BEGIN SELECT RAISE(ABORT, 'forward lane store is append-only'); END")
    con.commit()
    con.row_factory = sqlite3.Row
    return con


def _log_run(con, spec_h, cmd, ok, detail):
    con.execute("INSERT INTO runs VALUES (?,?,?,?,?)",
                (int(time.time()), spec_h, cmd, int(bool(ok)), json.dumps(detail, default=str)[:20000]))
    con.commit()


def active_spec(con):
    """-> (spec, hash, generation) of the newest frozen spec, or (None, None, 0).  The sqlite row is
    the authority; the JSON copy in the state dir must exist and match byte for byte, and its
    .sha256 file must name the same hash.  Any disagreement fails closed."""
    r = con.execute("SELECT * FROM spec ORDER BY generation DESC LIMIT 1").fetchone()
    jpath, hpath = frozen_paths()
    if r is None:
        if os.path.exists(jpath) or os.path.exists(hpath):
            raise IntegrityError(f"state copy {jpath} exists but the store {db_path()} has no frozen "
                                 "spec: fail closed (a frozen spec can not be re-created from a file)")
        return None, None, 0
    h = r["spec_hash"]
    body = r["canonical"].encode("utf-8")
    if sha256_hex(body) != h:
        raise IntegrityError(f"store row of spec {h[:16]} does not hash to its key: fail closed")
    if not os.path.exists(jpath) or not os.path.exists(hpath):
        raise IntegrityError(f"frozen spec copy missing in {state_dir()}: fail closed "
                             "(restore it with `python -m mh.forward_lane export-state --apply`)")
    with open(jpath, "rb") as f:
        fb = f.read()
    with open(hpath, encoding="utf-8", errors="replace") as f:
        words = f.read().split()
    fh = words[0] if words else ""
    if sha256_hex(fb) != h or fh != h:
        raise IntegrityError(f"frozen spec copy {jpath} was edited (hash {sha256_hex(fb)[:16]} / file "
                             f"{fh[:16]} vs store {h[:16]}): fail closed - no additions, no edits")
    spec = json.loads(body.decode("utf-8"))
    # hash checks only: status / judge / close must keep working when MH_TF or the genome code
    # differ; ``run`` re-validates the content against the live code (``revalidate``).
    return spec, h, int(r["generation"])


def revalidate(spec, h):
    try:
        validate_spec(spec, frozen=True)
    except SpecError as e:
        raise MarkerMismatch(f"frozen spec {h[:16]} no longer validates against the current code / lane "
                             f"(MH_TF={C.LANE}): nothing recorded.  {e}") from None


def hyp_status(con, h, spec):
    """{hyp_id: 'open' | 'passed' | 'closed'}"""
    out = {}
    n_looks = len(spec["looks"])
    for hy in spec["hypotheses"]:
        hid = hy["id"]
        vs = {int(r["look_idx"]): r["verdict"] for r in con.execute(
            "SELECT look_idx, verdict FROM verdict WHERE spec_hash=? AND hyp_id=?", (h, hid))}
        if any(v == "pass" for v in vs.values()):
            out[hid] = "passed"
        elif con.execute("SELECT 1 FROM closure WHERE spec_hash=? AND hyp_id=?", (h, hid)).fetchone():
            out[hid] = "closed"
        elif (n_looks - 1) in vs:
            out[hid] = "closed"
        else:
            out[hid] = "open"
    return out


def lifetime_alpha(con):
    """Union bound over every spec ever frozen in this lane (design 1.1: M is cumulative)."""
    rows = con.execute("SELECT generation, alpha, k FROM spec ORDER BY generation").fetchall()
    return float(sum(r["alpha"] for r in rows)), len(rows), int(sum(r["k"] for r in rows))


def _atomic_write(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


# ------------------------------------------------------------------ panel (same path as mh.paper)
def history_days(spec):
    from mh import paper as P  # lazy: keeps mh.db out of this module's import graph
    gs = [c["genome"] for h in spec["hypotheses"] for c in h["components"]]
    win, _need = P.required_history(gs)
    return int(win)


def panel_anchor_ms(spec):
    """Fixed panel start (freeze - history window): every run sees the same warm-up history, so a
    recomputed day only differs when its data changed."""
    a = int(spec["freeze_ms"]) - history_days(spec) * DAY_MS
    return a // int(C.BAR_MS) * int(C.BAR_MS)


def load_panel(spec, refresh=False):
    """Build the panel like ``mh.paper.run`` (refresh gate, PN.build, fill floor).  -> (panel, meta)."""
    from mh import paper as P
    if refresh:
        syms, fails, jobs = P.refresh()
        rts = int(time.time())
    else:
        rts, fails, jobs = P._sibling_refresh()
        if rts is None or time.time() - float(rts) > P.REFRESH_MAX_AGE_H * 3600:
            raise RuntimeError("no fresh public-data refresh (state/mh_paper_status_4h.json refresh_ts "
                               f"missing or older than {P.REFRESH_MAX_AGE_H} h): nothing recorded; "
                               "run with --refresh")
    p = PN.build(start_ms=panel_anchor_ms(spec), symbols=None, min_bars=60)
    reason = P.refresh_gate(fails, jobs, p.N)
    if reason:
        raise RuntimeError(f"refresh gate (H8): {reason} - nothing recorded")
    fstate, ferr = P.install_fill_state(p)
    meta = {"refresh_ts": int(rts) if rts else None, "refresh_fail": int(fails), "refresh_jobs": int(jobs),
            "fill_floor_usable": bool(fstate and fstate.get("usable")), "fill_floor_error": ferr}
    return p, meta


# ------------------------------------------------------------------ per-day component returns
def component_days(g, p, freeze_ms, now_ms, meta=None):
    """Daily net returns of one genome on bars whose return interval starts after the freeze.

    Uses exactly the forward-paper path: ``backtest.run`` (costs incl. liquidity add-on, drift,
    participation cap, min order, gross cap, delisting loss, funding) and ``paper.plan_genome``
    (entry cost of the standing book on the first counted bar, fake-tail guard).  Nothing is
    re-implemented here.  -> {day: dict}, btc {day: float}, info"""
    from mh import paper as P
    d0 = first_day(freeze_ms)
    s, w = B.run(g, p, ml_start=0)
    real = PN.real_rows(p.a["turnover"], p.a["xret"]) if p.T else np.zeros(0, bool)
    if len(real) != p.T:
        real = np.zeros(p.T, bool)                      # unknown -> treat as not real (no coverage)
    cm = B.cost_matrix(p, (B.PERP + B.SPOT) / 2) if g["kind"] == "carry" else B.cost_matrix(p)
    meta = dict(meta or {})
    pm = {"panel_version": int(getattr(p, "version", PN.PANEL_VERSION)), "panel_n": int(p.N),
          "panel_t": int(p.T), "refresh_ts": meta.get("refresh_ts"),
          "refresh_fail": int(meta.get("refresh_fail") or 0), "refresh_jobs": int(meta.get("refresh_jobs") or 0)}
    since = d0 * DAY_MS - 1
    pl = P.plan_genome(g, s, w, np.asarray(p.ts, np.int64), real, None, 0, since, int(now_ms),
                       p.symbols, pm, "forward", cm=cm)
    rows = pl["paper"]
    if rows:
        t_first = int(np.searchsorted(p.ts, rows[0][1]))
        if t_first < 1 or int(p.ts[t_first - 1]) + int(C.EXEC_MS) < int(freeze_ms):
            raise IntegrityError("first counted bar's return interval starts before the freeze")
    tix = {int(t): i for i, t in enumerate(np.asarray(p.ts, np.int64))}
    days = {}
    for (_k, ts, gross, fund, cost, net, turn, _expo) in rows:
        d = int(bar_day(ts))
        e = days.setdefault(d, {"net": 0.0, "gross": 0.0, "fund": 0.0, "cost": 0.0, "turn": 0.0,
                                "n_bars": 0, "real_bars": 0, "ts": []})
        e["net"] += float(net)
        e["gross"] += float(gross)
        e["fund"] += float(fund)
        e["cost"] += float(cost)
        e["turn"] += float(turn)
        e["n_bars"] += 1
        e["real_bars"] += int(bool(real[tix[int(ts)]]))
        e["ts"].append(int(ts))
    for e in days.values():
        e["other"] = e["net"] - e["gross"] - e["fund"] - e["cost"]       # delisting loss
    xb = np.nan_to_num(np.asarray(p.a["xret"], np.float64)[:, p.btc]) if p.T else np.zeros(0)
    btc = {}
    for t, ts in enumerate(np.asarray(p.ts, np.int64)):
        d = int(bar_day(ts))
        if d >= d0:
            btc[d] = btc.get(d, 0.0) + float(xb[t])
    info = {"n_rows": len(rows), "stalled_since": pl.get("stalled_since"),
            "held_names_last": int((np.abs(w[-1]) > 1e-9).sum()) if len(w) else 0}
    return days, btc, info


def day_complete(e):
    return e is not None and e["n_bars"] == int(C.BARS_PER_DAY)


def day_kind(e, d, now_ms):
    """'ok' (all bars real), 'gap' (non-real bars, recorded after GAP_GIVEUP_DAYS so losses are not
    erased; not counted as covered) or None (wait)."""
    if not day_complete(e):
        return None
    if e["real_bars"] == e["n_bars"]:
        return "ok"
    if int(now_ms) - (int(d) + 1) * DAY_MS > GAP_GIVEUP_DAYS * DAY_MS:
        return "gap"
    return None


def compute_run(spec, p, now_ms, meta=None):
    """Pure computation: -> {hyp_id: {comp_id|BUNDLE: {day: row}}}, btc, info"""
    freeze_ms = int(spec["freeze_ms"])
    d0 = first_day(freeze_ms)
    need = history_days(spec)
    if p.T and int(p.ts[0]) > d0 * DAY_MS - need * DAY_MS + 2 * DAY_MS:
        raise RuntimeError(f"panel starts {day_str(int(p.ts[0]) // DAY_MS)}, later than the {need} d of "
                           "history the books need before the first evidence day: fail closed")
    out, btc_all, info = {}, {}, {}
    for h in spec["hypotheses"]:
        comp = {}
        for c in h["components"]:
            days, btc, inf = component_days(c["genome"], p, freeze_ms, now_ms, meta)
            comp[c["id"]] = days
            btc_all.update(btc)
            info[f"{h['id']}/{c['id']}"] = inf
        recs = {cid: {} for cid in comp}
        recs[BUNDLE] = {}
        all_days = sorted(set().union(*[set(v) for v in comp.values()])) if comp else []
        for d in all_days:
            kinds = [day_kind(comp[cid].get(d), d, now_ms) for cid in comp]
            if any(k is None for k in kinds):
                continue                                   # wait: never lock in a partial day
            kind = "ok" if all(k == "ok" for k in kinds) else "gap"
            bundle = {k: 0.0 for k in ("net", "gross", "fund", "cost", "other", "turn")}
            for c in h["components"]:
                e = comp[c["id"]][d]
                recs[c["id"]][d] = dict(e, kind=kind)
                for k in bundle:
                    bundle[k] += float(c["weight"]) * float(e[k])
            bundle.update(n_bars=int(C.BARS_PER_DAY), kind=kind,
                          real_bars=min(comp[cid][d]["real_bars"] for cid in comp))
            recs[BUNDLE][d] = bundle
        out[h["id"]] = recs
    return out, btc_all, info


def run(apply=False, panel=None, now_ms=None, meta=None, refresh=False, con=None):
    """Record new post-freeze days of the active spec (append-only).  Dry run unless ``apply``."""
    own = con is None
    con = con or connect()
    try:
        spec, h, gen = active_spec(con)
        if spec is None:
            return {"note": "no frozen spec - nothing to track"}
        cur = markers()
        frz = spec["markers"]
        diff = sorted(k for k in set(cur) | set(frz) if cur.get(k) != frz.get(k))
        if diff:
            detail = {k: {"frozen": frz.get(k), "now": cur.get(k)} for k in diff}
            _log_run(con, h, "run", False, {"marker_mismatch": detail})
            raise MarkerMismatch(
                f"markers differ from the frozen spec {h[:16]}: {diff}.  The panel / cost / lane basis of "
                "the evidence changed, so the evidence clock would have to restart: nothing recorded.  "
                "Close this spec (`python -m mh.forward_lane close --reason ... --apply`) and freeze a new "
                f"one.  Detail: {json.dumps(detail, default=str)[:600]}")
        if spec["hypotheses"][0]["lane"] != C.LANE:
            raise MarkerMismatch(f"spec lane {spec['hypotheses'][0]['lane']} != MH_TF {C.LANE}")
        revalidate(spec, h)
        check_cost_floor()
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        if panel is None:
            panel, meta = load_panel(spec, refresh=refresh)
        meta = dict(meta or {})
        recs, btc, info = compute_run(spec, panel, now_ms, meta)
        drift = {f: v for f, v in code_hashes().items() if v != spec.get("code_sha256_at_freeze", {}).get(f)}
        data_ts = int(panel.ts[-1]) if panel.T else None
        run_ts = int(time.time())
        new_rows, restate = [], []
        for hid, comps in recs.items():
            stored = {(r["comp_id"], int(r["day"])): r for r in con.execute(
                "SELECT * FROM daily WHERE spec_hash=? AND hyp_id=?", (h, hid))}
            last_rs = {}                                   # latest restated value per (comp, day, part)
            for r in con.execute("SELECT comp_id, day, part, new FROM restated WHERE spec_hash=? AND hyp_id=? "
                                 "ORDER BY rowid", (h, hid)):
                last_rs[(r["comp_id"], int(r["day"]), r["part"])] = float(r["new"])
            for cid, days in comps.items():
                for d, e in sorted(days.items()):
                    old = stored.get((cid, d))
                    if old is None:
                        new_rows.append((h, hid, cid, int(d), e["net"], e["gross"], e["fund"], e["cost"],
                                         e["other"], e["turn"], int(e["n_bars"]), int(e["real_bars"]),
                                         e["kind"], float(btc.get(d, 0.0)), data_ts, meta.get("refresh_ts"),
                                         int(frz["panel_version"]), frz["cost_version"], run_ts))
                        continue
                    sig_o = float(old["net"]) - float(old["cost"])
                    sig_n = float(e["net"]) - float(e["cost"])
                    for part, o, n in (("signal", sig_o, sig_n), ("cost", float(old["cost"]), float(e["cost"]))):
                        prev_new = last_rs.get((cid, int(d), part))
                        if abs(n - o) > RESTATE_TOL and (prev_new is None or abs(n - prev_new) > RESTATE_TOL):
                            # a diagnostic is written once per distinct recomputed value, not every run
                            restate.append((h, hid, cid, int(d), part, o, n, n - o, run_ts, data_ts))
        res = {"spec_hash": h, "generation": gen, "new_rows": len(new_rows),
               "new_days": len({r[3] for r in new_rows if r[2] == BUNDLE}),
               "restated": len(restate), "restated_parts": sorted({r[4] for r in restate}),
               "code_drift": sorted(drift), "data_ts": data_ts, "apply": bool(apply),
               "info": info}
        if apply:
            con.execute("BEGIN IMMEDIATE")
            try:
                con.executemany("INSERT INTO daily VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", new_rows)
                con.executemany("INSERT INTO restated VALUES (?,?,?,?,?,?,?,?,?,?)", restate)
                con.execute("INSERT INTO runs VALUES (?,?,?,?,?)",
                            (run_ts, h, "run", 1, json.dumps({k: v for k, v in res.items() if k != "info"},
                                                             default=str)))
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
            _write_status(con)
        return res
    finally:
        if own:
            con.close()


# ------------------------------------------------------------------ statistics (vectorised)
def hac_lag(n):
    """Bartlett bandwidth: the Newey-West (1994) rate 4*(n/100)^(2/9), never below 5 days."""
    return max(5, int(math.ceil(4.0 * (float(n) / 100.0) ** (2.0 / 9.0))))


def _nw(d, L):
    n = d.shape[1]
    S = (d * d).sum(1) / n
    for j in range(1, min(L, n - 1) + 1):
        S = S + 2.0 * (1.0 - j / (L + 1.0)) * (d[:, j:] * d[:, :-j]).sum(1) / n
    return S


def tstats(X):
    """Row-wise t statistics of the mean of X (paths x days).  The binding t is the minimum of
      * t_iid  (sample sd, ddof 1),
      * t_nw   (Newey-West, Bartlett kernel, lag ``hac_lag(n)``),
      * t_pw   (AR(1)-prewhitened Newey-West, Andrews-Monahan 1992, rho bias-corrected by
                (1+3 rho)/n, lag ``hac_lag(n)`` on the residuals, recoloured by 1/(1-rho)^2),
    so dependence can only make the test stricter."""
    X = np.atleast_2d(np.asarray(X, np.float64))
    P_, n = X.shape
    if n < 3:
        z = np.zeros(P_)
        return {"t_iid": z, "t_nw": z, "t_pw": z, "t": z, "lag": 0, "n": n, "rho": z}
    L = hac_lag(n)
    m = X.mean(1)
    d = X - m[:, None]
    sd = X.std(1, ddof=1)
    S_nw = _nw(d, L)
    den = (d * d).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(den > 0, (d[:, 1:] * d[:, :-1]).sum(1) / np.where(den > 0, den, 1.0), 0.0)
    r = np.clip(r + (1.0 + 3.0 * r) / n, -0.97, 0.97)
    e = d[:, 1:] - r[:, None] * d[:, :-1]
    S_pw = _nw(e, L) / (1.0 - r) ** 2

    def _t(var):
        ok = var > 1e-300
        return np.where(ok, m / np.sqrt(np.where(ok, var, 1.0)), 0.0)
    t_iid, t_nw, t_pw = _t(sd * sd / n), _t(S_nw / n), _t(S_pw / n)
    t = np.minimum(np.minimum(t_iid, t_nw), t_pw)
    return {"t_iid": t_iid, "t_nw": t_nw, "t_pw": t_pw, "t": t, "lag": L, "n": n, "rho": r}


def crit_t(n, alpha_look):
    """Critical value for one look: Student t, df = max(30, floor(n/4)).  The df is the
    delta-method effective df of the prewhitened long-run-variance estimate under AR(1)
    dependence, nu ~ 2n / (2 + 4/(1-rho^2)), which is >= n/4 for |rho| <= ~0.58; it is stricter
    than the normal quantile (the HAC t has no exact df)."""
    from scipy.stats import t as tdist
    return float(tdist.ppf(1.0 - float(alpha_look), max(30, int(n) // 4)))


def alpha_look(alpha, share, K, margin=None):
    margin = TEST_RULE["size_margin"] if margin is None else margin
    return float(alpha) * float(share) * float(margin) / float(K)


def look_decision(X, btc, covered, D, alpha, share, K):
    """Vectorised pass rule of one look.  X, btc: (paths x n) recorded days of the look window
    (in day order), covered: (paths,) number of fully real days, D: look length in days.
    -> dict of arrays (pass + every ingredient)."""
    X = np.atleast_2d(np.asarray(X, np.float64))
    btc = np.atleast_2d(np.asarray(btc, np.float64))
    n = X.shape[1]
    st = tstats(X)
    al = alpha_look(alpha, share, K)
    c = crit_t(n, al) if n >= 3 else float("inf")
    with np.errstate(invalid="ignore"):
        cum = np.expm1(np.log1p(np.maximum(X, -0.999999)).sum(1))
    xm, bm = X - X.mean(1, keepdims=True), btc - btc.mean(1, keepdims=True)
    den = np.sqrt((xm * xm).sum(1) * (bm * bm).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(den > 0, (xm * bm).sum(1) / np.where(den > 0, den, 1.0), np.nan)
    cov = np.asarray(covered, np.float64) / float(D)
    corr_ok = np.isfinite(corr) & (np.abs(corr) <= TEST_RULE["btc_corr_max"]) & (n >= 20)
    cov_ok = cov >= TEST_RULE["coverage_min"] - 1e-12
    t_ok = st["t"] >= c
    cum_ok = cum > 0
    ok = cov_ok & t_ok & cum_ok & corr_ok
    return {"pass": ok, "t": st["t"], "t_iid": st["t_iid"], "t_nw": st["t_nw"], "t_pw": st["t_pw"],
            "lag": st["lag"], "n": n, "crit": c, "alpha_look": al, "cum": cum, "corr": corr,
            "coverage": cov, "cov_ok": cov_ok, "t_ok": t_ok, "cum_ok": cum_ok, "corr_ok": corr_ok,
            "rho": st["rho"]}


def procedure_paths(X, btc=None, looks=None, alpha=0.05, K=1):
    """The whole group-sequential procedure on simulated full-coverage paths (paths x days).
    Used by the tests and the power table - the same ``look_decision`` the judge uses."""
    looks = looks or DEFAULT_LOOKS
    X = np.atleast_2d(np.asarray(X, np.float64))
    if btc is None:
        btc = np.random.default_rng(0).standard_normal(X.shape)
    btc = np.atleast_2d(np.asarray(btc, np.float64))
    passed = np.zeros(X.shape[0], bool)
    per = []
    for lk in looks:
        D = int(lk["days"])
        r = look_decision(X[:, :D], btc[:, :D], np.full(X.shape[0], D), D, alpha, lk["alpha_share"], K)
        per.append(r["pass"] & ~passed)
        passed |= r["pass"]
    return {"any": passed, "per_look": per}


# ------------------------------------------------------------------ power
def _bvn_lower(a, b, rho):
    """P(Z1 < a, Z2 < b) for a standard bivariate normal (deterministic Simpson integral)."""
    from scipy.stats import norm
    lo = -12.0
    if a <= lo:
        return 0.0
    z = np.linspace(lo, a, 8001)
    f = norm.pdf(z) * norm.cdf((b - rho * z) / math.sqrt(1.0 - rho * rho))
    h = (a - lo) / 8000.0
    return float(h / 3.0 * (f[0] + f[-1] + 4.0 * f[1:-1:2].sum() + 2.0 * f[2:-1:2].sum()))


def power_of(sr, K=1, looks=None, alpha=0.05, rule="frozen"):
    """Normal-approximation power for a true annual SR (365-day year, iid daily returns, full
    coverage).  rule='frozen': the critical values this module uses (Student t df n/4, size
    margin); rule='nominal': plain normal quantiles z(1 - alpha*share/K) (the brief's numbers).
    -> (per-look single power list, overall power of the two-or-more-look procedure)."""
    from scipy.stats import norm
    looks = looks or DEFAULT_LOOKS
    cs, mus = [], []
    for lk in looks:
        D = int(lk["days"])
        if rule == "frozen":
            c = crit_t(D, alpha_look(alpha, lk["alpha_share"], K))
        else:
            c = float(norm.ppf(1.0 - alpha * lk["alpha_share"] / K))
        cs.append(c)
        mus.append(float(sr) * math.sqrt(D / 365.0))
    single = [float(norm.sf(c - mu)) for c, mu in zip(cs, mus)]
    if len(looks) == 1:
        return single, single[0]
    if len(looks) == 2:
        rho = math.sqrt(looks[0]["days"] / float(looks[1]["days"]))
        return single, 1.0 - _bvn_lower(cs[0] - mus[0], cs[1] - mus[1], rho)
    return single, max(single)                     # >2 looks: lower bound only


def sr_for_power(target=0.8, K=1, looks=None, alpha=0.05, rule="frozen", which="all"):
    lo, hi = 0.0, 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        single, overall = power_of(mid, K, looks, alpha, rule)
        v = overall if which == "all" else single[int(which)]
        lo, hi = (mid, hi) if v < target else (lo, mid)
    return 0.5 * (lo + hi)


def power_table(Ks=(1, 2, 3), srs=(1.0, 1.5, 2.0, 2.5, 3.0, 3.5), looks=None, alpha=0.05):
    """-> list of rows (dict).  Each row: K, rule, critical values, SR needed for 80 % power at each
    look alone and for the whole procedure, and the overall power at each SR in ``srs``."""
    from scipy.stats import norm
    looks = looks or DEFAULT_LOOKS
    rows = []
    for K in Ks:
        for rule in ("nominal", "frozen"):
            if rule == "frozen":
                crits = [crit_t(lk["days"], alpha_look(alpha, lk["alpha_share"], K)) for lk in looks]
            else:
                crits = [float(norm.ppf(1.0 - alpha * lk["alpha_share"] / K)) for lk in looks]
            rows.append({
                "K": K, "rule": rule, "crit": [round(c, 4) for c in crits],
                "sr80_look": [round(sr_for_power(0.8, K, looks, alpha, rule, which=i), 3) for i in range(len(looks))],
                "sr80_all": round(sr_for_power(0.8, K, looks, alpha, rule, "all"), 3),
                "power": {str(s): round(power_of(s, K, looks, alpha, rule)[1], 4) for s in srs}})
    return rows


def format_power_table(rows=None):
    rows = rows or power_table()
    srs = list(rows[0]["power"])
    head = "| K | rule | critical (look 1, look 2) | SR for 80 % at look 1 alone | at look 2 alone | whole procedure | " + \
        " | ".join(f"power @ SR {s}" for s in srs) + " |"
    sep = "|" + "---|" * (6 + len(srs))
    lines = [head, sep]
    for r in rows:
        lines.append(f"| {r['K']} | {r['rule']} | {', '.join(f'{c:.3f}' for c in r['crit'])} | "
                     f"{r['sr80_look'][0]:.2f} | {r['sr80_look'][-1]:.2f} | {r['sr80_all']:.2f} | " +
                     " | ".join(f"{r['power'][s]:.3f}" for s in srs) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ judge
def _window_rows(con, h, hid, d0, D):
    return [dict(r) for r in con.execute(
        "SELECT day, net, btc_ret, kind FROM daily WHERE spec_hash=? AND hyp_id=? AND comp_id=? "
        "AND day>=? AND day<? ORDER BY day", (h, hid, BUNDLE, int(d0), int(d0) + int(D)))]


def evaluate_window(rows, D, alpha, share, K):
    """Decision of one look from its stored day rows (fixed window [d0, d0+D))."""
    X = np.array([[float(r["net"]) for r in rows]]) if rows else np.zeros((1, 0))
    bt = np.array([[float(r["btc_ret"]) if r["btc_ret"] is not None else np.nan for r in rows]]) \
        if rows else np.zeros((1, 0))
    covered = sum(1 for r in rows if r["kind"] == "ok")
    if X.shape[1] < 3:
        return {"verdict": "fail_coverage", "n": int(X.shape[1]), "coverage": covered / float(D)}
    r = look_decision(X, np.nan_to_num(bt), [covered], D, alpha, share, K)
    v = "pass" if bool(r["pass"][0]) else ("fail_coverage" if not bool(r["cov_ok"][0]) else "fail")
    return {"verdict": v, "n": int(r["n"]), "coverage": float(r["coverage"][0]), "t": float(r["t"][0]),
            "t_iid": float(r["t_iid"][0]), "t_nw": float(r["t_nw"][0]), "t_pw": float(r["t_pw"][0]),
            "rho_bc": float(r["rho"][0]), "hac_lag": int(r["lag"]), "crit": float(r["crit"]),
            "alpha_look": float(r["alpha_look"]), "cum_ret": float(r["cum"][0]),
            "btc_corr": (None if not np.isfinite(r["corr"][0]) else float(r["corr"][0])),
            "mean_day": float(X.mean()), "sd_day": float(X.std(ddof=1)),
            "sr_ann": float(X.mean() / X.std(ddof=1) * math.sqrt(365.0)) if X.std(ddof=1) > 0 else 0.0,
            "checks": {"coverage": bool(r["cov_ok"][0]), "t": bool(r["t_ok"][0]),
                       "cum_ret": bool(r["cum_ok"][0]), "btc_corr": bool(r["corr_ok"][0])}}


def tracked_until(con, h):
    """Newest panel bar (ms) a successful ``run --apply`` of this spec has seen (0 = none)."""
    best = 0
    for r in con.execute("SELECT detail FROM runs WHERE spec_hash=? AND cmd='run' AND ok=1", (h,)):
        try:
            best = max(best, int(json.loads(r["detail"]).get("data_ts") or 0))
        except (ValueError, TypeError):
            continue
    return best


def judge(apply=False, now_ms=None, con=None, evaluator=None):
    """Evaluate every due look once (verdict rows are permanent); write a report."""
    evaluator = evaluator or evaluate_window
    own = con is None
    con = con or connect()
    try:
        spec, h, gen = active_spec(con)
        if spec is None:
            return {"note": "no frozen spec"}
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        today = now_ms // DAY_MS
        d0 = spec_d0(spec)
        K = len(spec["hypotheses"])
        status = hyp_status(con, h, spec)
        out = {"spec_hash": h, "generation": gen, "d0": day_str(d0), "today": day_str(today),
               "looks": [], "apply": bool(apply)}
        for hy in spec["hypotheses"]:
            hid = hy["id"]
            for i, lk in enumerate(spec["looks"]):
                D = int(lk["days"])
                stored = con.execute("SELECT * FROM verdict WHERE spec_hash=? AND hyp_id=? AND look_idx=?",
                                     (h, hid, i)).fetchone()
                if stored is not None:
                    out["looks"].append({"hyp": hid, "look": i, "days": D, "verdict": stored["verdict"],
                                         "stored": True, "stats": json.loads(stored["stats"] or "{}")})
                    if stored["verdict"] == "pass":
                        break
                    continue
                if status[hid] != "open":
                    break
                due = d0 + D + int(TEST_RULE["grace_days"])
                if today < due:
                    out["looks"].append({"hyp": hid, "look": i, "days": D, "verdict": None,
                                         "due": day_str(due)})
                    break
                need_ts = (d0 + D + GAP_GIVEUP_DAYS) * DAY_MS
                if tracked_until(con, h) < need_ts:
                    # the tracker has not yet seen data past the window (+ gap give-up): a verdict now
                    # would turn a backlog into a permanent coverage failure.  The window is fixed, so
                    # waiting adds no stopping lever.
                    out["looks"].append({"hyp": hid, "look": i, "days": D, "verdict": None,
                                         "due": day_str(due), "note": "due - tracking behind, not evaluated "
                                         f"(tracked until {day_str(tracked_until(con, h) // DAY_MS)})"})
                    break
                if not apply:
                    # evaluating == recording: a dry run never computes a verdict it does not store
                    out["looks"].append({"hyp": hid, "look": i, "days": D, "verdict": None,
                                         "due": day_str(due), "note": "due - dry run, not evaluated"})
                    break
                st = evaluator(_window_rows(con, h, hid, d0, D), D, spec["alpha"], lk["alpha_share"], K)
                st.update({"window": [day_str(d0), day_str(d0 + D - 1)], "K": K,
                           "meaning": ("PASS = eligible for stage 3->4 review by the human owner "
                                       "(docs/PROMOTION_TO_LIVE_DESIGN.md); triggers nothing")})
                if apply:
                    con.execute("INSERT OR IGNORE INTO verdict VALUES (?,?,?,?,?,?,?)",
                                (h, hid, i, D, int(time.time()), st["verdict"], json.dumps(st)))
                    con.commit()
                    row = con.execute("SELECT * FROM verdict WHERE spec_hash=? AND hyp_id=? AND look_idx=?",
                                      (h, hid, i)).fetchone()
                    st = json.loads(row["stats"])
                    st["verdict"] = row["verdict"]
                out["looks"].append({"hyp": hid, "look": i, "days": D, "verdict": st["verdict"],
                                     "stored": False, "stats": st})
                if st["verdict"] == "pass":
                    break
        out["status"] = hyp_status(con, h, spec)
        out["lifetime_alpha"], out["generations"], out["hypotheses_ever"] = lifetime_alpha(con)
        if apply:
            _write_report(out, spec)
            _write_status(con)
        return out
    finally:
        if own:
            con.close()


def _write_report(out, spec):
    d = report_dir()
    os.makedirs(d, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    js = json.dumps(out, indent=1, default=str).encode("utf-8")
    lines = [f"# Forward lane verdicts ({stamp} UTC)", "",
             f"- spec `{out['spec_hash']}` (generation {out['generation']}), first evidence day {out['d0']}",
             f"- lifetime family-wise bound over all frozen specs: {out['lifetime_alpha']:.3f} "
             f"({out['generations']} specs, {out['hypotheses_ever']} hypotheses)",
             "- PASS = eligible for stage 3->4 review by the human owner; it triggers nothing.", "",
             "| hypothesis | look | days | verdict | t | crit | coverage | cum ret | BTC corr |",
             "|---|---|---|---|---|---|---|---|---|"]
    for lk in out["looks"]:
        s = lk.get("stats") or {}
        lines.append(f"| {lk['hyp']} | {lk['look']} | {lk['days']} | {lk['verdict'] or 'due ' + lk.get('due', '')} | "
                     f"{s.get('t', float('nan')):.3f} | {s.get('crit', float('nan')):.3f} | "
                     f"{s.get('coverage', float('nan')):.3f} | {s.get('cum_ret', float('nan')):+.4f} | "
                     f"{s.get('btc_corr') if s.get('btc_corr') is not None else '-'} |")
    md = ("\n".join(lines) + "\n").encode("utf-8")
    for name, data in ((f"forward_judge_{stamp}.json", js), (f"forward_judge_{stamp}.md", md),
                       ("forward_judge_latest.json", js), ("forward_judge_latest.md", md)):
        _atomic_write(os.path.join(d, name), data)


# ------------------------------------------------------------------ status / close / freeze
def status(con=None, now_ms=None):
    own = con is None
    con = con or connect()
    try:
        spec, h, gen = active_spec(con)
        la, ng, nh = lifetime_alpha(con)
        if spec is None:
            return {"frozen": False, "lifetime_alpha": la}
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        today = now_ms // DAY_MS
        d0 = spec_d0(spec)
        st = hyp_status(con, h, spec)
        out = {"frozen": True, "spec_hash": h, "generation": gen, "freeze_utc": time.strftime(
            "%Y-%m-%d %H:%M", time.gmtime(spec["freeze_ms"] / 1000)), "first_evidence_day": day_str(d0),
            "days_elapsed": int(max(0, today - d0)), "lifetime_alpha": la, "generations": ng,
            "hypotheses_ever": nh, "hypotheses": {}}
        drift = sorted(f for f, v in code_hashes().items() if v != spec.get("code_sha256_at_freeze", {}).get(f))
        out["code_drift_since_freeze"] = drift
        for hy in spec["hypotheses"]:
            hid = hy["id"]
            rows = [dict(r) for r in con.execute(
                "SELECT day, net, kind FROM daily WHERE spec_hash=? AND hyp_id=? AND comp_id=? ORDER BY day",
                (h, hid, BUNDLE))]
            x = np.array([[r["net"] for r in rows]]) if rows else np.zeros((1, 0))
            t = float(tstats(x)["t"][0]) if x.shape[1] >= 3 else None
            nxt = None
            for i, lk in enumerate(spec["looks"]):
                if not con.execute("SELECT 1 FROM verdict WHERE spec_hash=? AND hyp_id=? AND look_idx=?",
                                   (h, hid, i)).fetchone():
                    nxt = {"look": i, "days": lk["days"],
                           "due_utc": day_str(d0 + lk["days"] + TEST_RULE["grace_days"])}
                    break
            out["hypotheses"][hid] = {
                "status": st[hid], "days_recorded": len(rows),
                "days_ok": sum(1 for r in rows if r["kind"] == "ok"),
                "running_t_NOT_A_VERDICT": t,
                "running_cum_ret_NOT_A_VERDICT": (float(np.expm1(np.log1p(x[0]).sum())) if rows else None),
                "next_look": nxt if st[hid] == "open" else None,
                "restated_rows": int(con.execute("SELECT COUNT(*) FROM restated WHERE spec_hash=? AND hyp_id=?",
                                                 (h, hid)).fetchone()[0])}
        return out
    finally:
        if own:
            con.close()


def _write_status(con):
    try:
        st = status(con)
        _atomic_write(os.path.join(state_dir(), "forward_status.json"),
                      json.dumps(st, indent=1, default=str).encode("utf-8"))
    except Exception:  # noqa: BLE001 - status file is a convenience; the store is the record
        pass


def close(reason, apply=False, con=None):
    """Irreversibly close every open hypothesis of the active spec (counts as not passed; its alpha
    stays spent).  The only way to free the lane for a new freeze before the final look."""
    if not reason or not str(reason).strip():
        raise SpecError("close needs a --reason")
    own = con is None
    con = con or connect()
    try:
        spec, h, _gen = active_spec(con)
        if spec is None:
            return {"note": "no frozen spec"}
        st = hyp_status(con, h, spec)
        todo = [k for k, v in st.items() if v == "open"]
        if apply and todo:
            con.executemany("INSERT INTO closure VALUES (?,?,?,?)",
                            [(h, k, int(time.time()), str(reason)[:2000]) for k in todo])
            con.commit()
            _log_run(con, h, "close", True, {"closed": todo, "reason": reason})
        return {"spec_hash": h, "closing": todo, "apply": bool(apply)}
    finally:
        if own:
            con.close()


def freeze(spec_path, apply=False, panel=None, now_ms=None, wall_ms=None, con=None):
    """Validate + stamp + store a spec.  -> dict(hash, frozen spec, ...).  Dry run unless apply."""
    with open(spec_path, "rb") as f:
        raw = json.loads(f.read().decode("utf-8"))
    validate_spec(raw)
    rv = raw.get("owner_review")
    if not isinstance(rv, dict) or not str(rv.get("name", "")).strip() or not str(rv.get("date", "")).strip():
        raise SpecError("owner_review {name, date} must be filled in by the human owner before a freeze")
    if raw.get("freeze_ms") is not None:
        raise SpecError("freeze_ms must be null in the input: the freeze stamps it")
    lane = raw["hypotheses"][0]["lane"]
    if lane != C.LANE:
        raise SpecError(f"spec lane {lane} != MH_TF {C.LANE}: run the freeze with MH_TF={lane}")
    if C.TERMS_VERSION != "V1":
        raise SpecError("the forward lane runs on V1 terminals only (MH_TERMS=V1)")
    check_cost_floor()
    own = con is None
    con = con or connect()
    try:
        prev, ph, pgen = active_spec(con)
        if prev is not None:
            st = hyp_status(con, ph, prev)
            if any(v == "open" for v in st.values()):
                raise SpecError(f"spec {ph[:16]} (generation {pgen}) is still open {st}: a second freeze is "
                                "refused until every hypothesis is passed or closed (no additions, no edits)")
        if panel is None:
            if not apply:
                print("dry run: building the current panel for the evaluation check ...", flush=True)
            from mh import paper as P
            win, _ = P.required_history([c["genome"] for h in raw["hypotheses"] for c in h["components"]])
            panel = PN.build(start_ms=int(time.time() * 1000) - win * DAY_MS, symbols=None, min_bars=60)
            P.install_fill_state(panel)
        validate_spec(raw, panel=panel)
        wall = int(time.time() * 1000) if wall_ms is None else int(wall_ms)
        fms = wall if now_ms is None else int(now_ms)
        if fms < wall - 3_600_000:
            raise SpecError("freeze_ms may not be back-dated (more than 1 h before the wall clock)")
        last_exec = int(panel.ts[-1]) + int(C.EXEC_MS) if panel.T else 0
        if fms < last_exec:
            raise SpecError(f"freeze_ms {fms} is before the panel's last execution price {last_exec}: data "
                            "inside the test window already exists - refused")
        frozen = copy.deepcopy(raw)
        frozen.pop("DRAFT_NOTICE", None)          # the frozen copy must not say "not frozen"
        frozen.update({"draft": False, "freeze_ms": int(fms),
                       "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(fms / 1000)),
                       "markers": markers(), "code_sha256_at_freeze": code_hashes()})
        frozen["panel_version"] = frozen["markers"]["panel_version"]
        frozen["cost_version"] = frozen["markers"]["cost_version"]
        validate_spec(frozen, frozen=True)
        body = canonical_bytes(frozen)
        h = sha256_hex(body)
        d0 = first_day(fms)
        res = {"spec_hash": h, "generation": pgen + 1, "freeze_ms": fms, "first_evidence_day": day_str(d0),
               "k": len(frozen["hypotheses"]), "apply": bool(apply), "markers": frozen["markers"],
               "lifetime_alpha_after": lifetime_alpha(con)[0] + float(frozen["alpha"])}
        if apply:
            con.execute("INSERT INTO spec VALUES (?,?,?,?,?,?,?,?)",
                        (h, pgen + 1, body.decode("utf-8"), int(fms), int(d0), len(frozen["hypotheses"]),
                         float(frozen["alpha"]), int(time.time())))
            con.commit()
            jpath, hpath = frozen_paths()
            _atomic_write(jpath, body)
            _atomic_write(hpath, (h + "  frozen_spec.json\n").encode("ascii"))
            _log_run(con, h, "freeze", True, {"generation": pgen + 1, "freeze_ms": fms})
            _write_status(con)
        return res
    finally:
        if own:
            con.close()


def export_state(apply=False, con=None):
    """Re-create a MISSING state copy from the store row (the store is the authority).  Never
    overwrites an existing, differing copy - that is evidence of an edit and stays fail closed."""
    own = con is None
    con = con or connect()
    try:
        r = con.execute("SELECT * FROM spec ORDER BY generation DESC LIMIT 1").fetchone()
        if r is None:
            return {"note": "no frozen spec"}
        jpath, hpath = frozen_paths()
        body = r["canonical"].encode("utf-8")
        for path, data in ((jpath, body), (hpath, (r["spec_hash"] + "  frozen_spec.json\n").encode("ascii"))):
            if os.path.exists(path):
                with open(path, "rb") as f:
                    if f.read() != data:
                        raise IntegrityError(f"{path} exists and differs from the store: not overwritten")
            elif apply:
                _atomic_write(path, data)
        return {"spec_hash": r["spec_hash"], "apply": bool(apply)}
    finally:
        if own:
            con.close()


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mh.forward_lane", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--spec", required=True)
    f.add_argument("--apply", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--apply", action="store_true")
    r.add_argument("--refresh", action="store_true", help="refresh public data itself (else rely on mh.paper 4h)")
    j = sub.add_parser("judge")
    j.add_argument("--apply", action="store_true")
    sub.add_parser("status")
    c = sub.add_parser("close")
    c.add_argument("--reason", required=True)
    c.add_argument("--apply", action="store_true")
    e = sub.add_parser("export-state")
    e.add_argument("--apply", action="store_true")
    sub.add_parser("power")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "freeze":
            res = freeze(a.spec, apply=a.apply)
            print(json.dumps(res, indent=1, default=str))
            print(("FROZEN" if a.apply else "DRY RUN (nothing written)") +
                  f" - record this sha256 off-box: {res['spec_hash']}")
        elif a.cmd == "run":
            print(json.dumps(run(apply=a.apply, refresh=a.refresh), indent=1, default=str))
        elif a.cmd == "judge":
            print(json.dumps(judge(apply=a.apply), indent=1, default=str))
        elif a.cmd == "status":
            print(json.dumps(status(), indent=1, default=str))
        elif a.cmd == "close":
            print(json.dumps(close(a.reason, apply=a.apply), indent=1, default=str))
        elif a.cmd == "export-state":
            print(json.dumps(export_state(apply=a.apply), indent=1, default=str))
        elif a.cmd == "power":
            print(format_power_table())
    except (SpecError, IntegrityError, MarkerMismatch) as ex:
        print(f"forward_lane {a.cmd}: FAIL CLOSED - {ex}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
