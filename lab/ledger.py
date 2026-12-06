"""Trial ledger, window definitions, read counter and sealed guard (SPEC section 6).

Why this module exists
----------------------
The predecessor system read one 121-day holdout 1,214 times, let gate results steer the search and withdrew
pre-registrations before their verdicts. This module makes those failures mechanical impossibilities:

* every evaluation on the selection window is counted (``record_trials``; the N for deflation);
* validation and sealed data are released only against a ``ReadToken`` from ``authorize_read``, and the read row
  (the charge) is committed to SQLite **before** any data leaves ``window_slice``. A crashed run still costs a read;
* budgets (per UTC calendar quarter and lifetime) are checked and charged in one ``BEGIN IMMEDIATE`` transaction,
  so they hold across connections and processes;
* a failed sealed bundle bans all of its declared clusters permanently;
* there is no reset, delete, override or force path. SQLite triggers abort ``DELETE`` on every ledger table,
  ``UPDATE`` of every immutable column and ``INSERT OR REPLACE`` over an existing row, so a caller holding the raw
  connection must deliberately disable or drop triggers to cheat. What is detected afterwards: a trigger/table/index
  that stays dropped or altered (schema digest -> ``LedgerTampered``) and deleted rows (``counts()['audit']['id_gaps']``,
  from ``sqlite_sequence``). Not detected: drop-cheat-recreate with identical trigger text, triggers disabled per
  connection (``SQLITE_DBCONFIG_ENABLE_TRIGGER``) followed by an ``UPDATE``, or edits of ``sqlite_sequence``.

Windows file and per-market hash
--------------------------------
``windows.json`` is ``{"frozen": <bool, note>, "note": <str, optional>, "markets": {market: {selection: [start, end],
validation: [start, end], sealed: [start, end], budgets: {validation_per_quarter, validation_lifetime,
sealed_lifetime}}}}``. Dates are ISO ``YYYY-MM-DD`` (inclusive); windows must satisfy
``selection.end < validation.start`` and ``validation.end < sealed.start``. **Markets are frozen one at a time.**
The hash of market ``m`` is ``sha256(json.dumps(markets[m], sort_keys=True, separators=(',', ':'),
ensure_ascii=True).encode('utf-8'))``; key order, whitespace, the ``frozen``/``note`` fields and every *other*
market therefore do not change it. ``freeze_windows(market)`` stores that market's hash and canonical text in the
ledger's ``meta`` table (keys ``windows_sha256:<m>``, ``windows_canonical:<m>``, ``windows_frozen_ts:<m>``),
one-way. After it, every call that names market ``m`` (directly, or through a token of ``m``) re-reads the file and
raises ``WindowsChanged`` if ``m``'s object differs, is missing, or the file no longer loads. Calls that name no
market (``register_spec``, ``get_spec``, ``sweep_unclosed()`` without a market) verify **every** frozen market.
Adding a market, or editing a market that is not frozen, is allowed -- but the whole file must still validate
(an invalid entry for any market makes the file unloadable, which is ``WindowsChanged`` for every frozen market:
fail closed). ``WindowsDef.sha256`` (over the whole ``markets`` object) is informational only and is not used for
freezing.

**Amended 2026-11-28:** a market may set ``"validation": null`` (judged by its selection window, pre-registered
lists and forward records only). Its validation budgets must be 0; ``authorize_read(m, 'validation')`` and every
validation slice raise ``NoValidationWindow``; ordering is checked between the windows that exist. Markets with a
validation window are validated exactly as before, so their per-market hash is unchanged.

Before market ``m`` is frozen: ``authorize_read(m, ...)`` raises ``WindowsNotFrozen``; ``record_trials`` and
selection slices of ``m`` are allowed (each trial row records ``m``'s hash and whether ``m`` was frozen).

Schema version 2 (2026-11-27) introduced per-market freezing, the ``specs`` registry and ``reads.released_range``.
A version-1 file is refused (``LedgerError``); there is no migration because no production ledger existed when the
version changed.

Frozen spec registry
--------------------
``register_spec(name, version, sha256, body)`` stores a pre-registered spec (for example a hashed hypothesis list)
in the insert-only ``specs`` table. Re-registering identical ``(sha256, body)`` is a no-op; anything else under the
same ``(name, version)`` raises ``SpecConflict``. ``get_spec`` returns the stored row. ``reads_for_spec`` lists the
charged reads of a spec hash (no nonce) so a runner can see whether a stage already ran.

Selection + validation slice
----------------------------
``window_slice(panel, m, 'validation', token, include_selection=True)`` releases the panel from its first row
through the validation end, with ``eval_start`` = selection start and ``eval_end`` = validation end (one counted
validation read for a pre-registered list evaluated over selection+validation). ``selection_panel(panel, m)``
returns the panel cut at the selection end with ``eval_start/eval_end`` = the selection window (no token). Every
slice is checked to end on or before the end of the window it names; the released range is stored with the read.

Timing and units
----------------
Timestamps are UTC ISO-8601 strings with microseconds. The quarterly validation budget uses the UTC calendar
quarter of the read timestamp (``YYYYQn``). The clock is injectable (``Ledger(now_fn=...)``) for tests.

Interfaces
----------
``Ledger`` takes optional explicit ``ledger_path``/``windows_path``/``data_grade``; the defaults come lazily from
``lab.labcfg`` (``ledger_path()``, ``WINDOWS_PATH``, ``read_data_grade()`` at call time). Module-level functions
of the same names use a default ``Ledger()`` built on each call (so ``LAB_DATA_DIR`` is honoured at call time) and
deliberately expose none of the testing seams (no path, grade or clock arguments).

``window_slice`` does not import ``lab.panel`` at import time: it accepts any object with a ``dates`` attribute and
uses the ``slicer`` given to ``Ledger`` or, lazily, ``lab.panel.slice_panel(panel, start, end)``. It returns a
``WindowSlice`` wrapper (``panel``, ``eval_start``, ``eval_end``, ``warmup_start``, ``eval_mask``) because ``Panel``
is a frozen dataclass owned by another module.

Append-only sweep
-----------------
``sweep_unclosed(max_age_hours)`` treats a sealed read that was authorized more than ``max_age_hours`` ago and never
closed as failed: it inserts ban rows (reason ``'unclosed'``) for that read's declared clusters. It only ever adds
rows; it never edits or removes a read or a ban, and a later ``record_result(..., passed=True)`` on that read does
not lift the ban. Independently of the sweep, a cluster declared by any still-unclosed sealed read cannot be used by
another sealed read (``ClusterBanned``), so "never close a failing bundle" does not free its clusters.

Known residuals (documented, not closable inside this module)
-------------------------------------------------------------
* Anyone holding a full ``Panel`` can slice it without the ledger; invariant 3 needs ``panel``/``backtest`` to build
  research panels that stop at the selection end and to accept validation/sealed data only from ``window_slice``.
* ``passed`` and ``result_dict`` are trusted from the caller.
* The constructor seams ``ledger_path`` (a fresh file has fresh budgets), ``data_grade`` and ``now_fn`` (choice of
  quarter; lifetime budgets still bind) are for tests. Every read row records the grade and windows hash used.
* The sealed slice's warm-up (at most ``MAX_WARMUP_DAYS``) overlaps the end of the validation window.
* Raw-SQL tampering beyond the triggers (see above) is detected only partly; SQLite cannot prevent it.
* ``market``, ``spec_hash`` and cluster ids are caller-chosen labels: the ledger cannot tie a panel to its market
  or a bundle to its real clusters, and a trivially changed spec gets a new ``spec_hash`` (it still costs a sealed
  read). Cluster ids should come from code (a canonical clusterer), not be typed by hand.
* ``record_trials`` is voluntary: selection evaluations are counted only if the research runner calls it.
* ``freeze_windows(market)`` is irreversible: freezing the real ledger against wrong windows strands that market.
* ``register_spec`` trusts the caller's ``sha256``/``body``; the ledger does not recompute what the hash covers.
* ``selection_panel`` and selection slices start at the panel's first row, which may precede the selection start
  by more than the usual warm-up; that history is older than every window and is not a counted read.
* The SQLite file can be deleted or restored from a copy (fresh/old budgets), and ``labcfg.write_data_grade('pit')``
  is callable by anyone; the grade used is recorded in every read row.
* The token nonce is readable from the file, but a rebuilt token can only finish a read that is already charged.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import logging
import math
import re
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

import numpy as np

log = logging.getLogger(__name__)

SCHEMA_VERSION: str = "2"
WINDOW_NAMES: tuple[str, ...] = ("selection", "validation", "sealed")
READ_WINDOWS: tuple[str, ...] = ("validation", "sealed")
BUDGET_KEYS: tuple[str, ...] = ("validation_per_quarter", "validation_lifetime", "sealed_lifetime")
MARKET_KEYS: frozenset[str] = frozenset(WINDOW_NAMES + ("budgets",))
TOP_LEVEL_KEYS: frozenset[str] = frozenset({"markets", "frozen", "note"})
DATA_GRADES: tuple[str, ...] = ("survivors_only", "pit")
#: Calendar days of history before ``eval_start`` included in a slice for indicator warm-up (default / maximum).
DEFAULT_WARMUP_DAYS: int = 400
MAX_WARMUP_DAYS: int = 800
#: Seconds a connection waits for another writer before failing (SQLite busy timeout).
DEFAULT_BUSY_TIMEOUT_S: float = 60.0

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MARKET_NAME = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_LEDGER_TABLES: tuple[str, ...] = ("meta", "trials", "reads", "sealed_failed_clusters", "specs")
#: Tables with AUTOINCREMENT ids (audited for id gaps).
_AUTOINC_TABLES: tuple[str, ...] = ("trials", "reads", "sealed_failed_clusters")
#: Maximum size of a registered spec body (characters).
MAX_SPEC_BODY: int = 4_000_000


def _meta_key_hash(market: str) -> str:
    return f"windows_sha256:{market}"


def _meta_key_canonical(market: str) -> str:
    return f"windows_canonical:{market}"


def _meta_key_ts(market: str) -> str:
    return f"windows_frozen_ts:{market}"


# ----------------------------------------------------------------------------------------------------- exceptions
class LedgerError(Exception):
    """Base class of every error raised by the ledger."""


class WindowsFileError(LedgerError, ValueError):
    """``windows.json`` is missing, unreadable or invalid (before freezing)."""


class WindowsNotFrozen(LedgerError):
    """Validation/sealed reads of a market are refused until ``freeze_windows(market)`` has been called."""


class WindowsChanged(LedgerError):
    """The hashed content of ``windows.json`` differs from the frozen hash (or the file is gone/invalid)."""


class BudgetExceeded(LedgerError):
    """The quarterly or lifetime validation budget, or the lifetime sealed budget, is spent."""


class AlreadyRead(LedgerError):
    """This ``spec_hash`` already requested the sealed window (whether or not that run finished)."""


class ClusterBanned(LedgerError):
    """A declared cluster failed a sealed read, or is held by a sealed read that is still open."""


class DataGradeError(LedgerError):
    """The sealed window needs point-in-time data (grade ``'pit'``)."""


class NoValidationWindow(LedgerError):
    """The market has no validation window (``"validation": null``); it is judged by selection + forward records."""


class TokenError(LedgerError):
    """A read token is unknown, forged, for another market/window, or already used for this step."""


class LedgerTampered(LedgerError):
    """The ledger's schema (tables, triggers, indexes) differs from the one it was created with."""


class SpecConflict(LedgerError):
    """A spec ``(name, version)`` is already registered with a different ``sha256`` or ``body``."""


# ------------------------------------------------------------------------------------------------- value objects
@dataclasses.dataclass(frozen=True)
class ReadToken:
    """Permission for one validation/sealed read, issued by ``authorize_read``.

    The authoritative state lives in the ``reads`` row with this ``id``; the token is only valid if every field,
    including the random ``nonce`` stored in that row, matches. It can release data once (``window_slice``) and be
    closed once (``record_result``), in that order.
    """

    id: int
    market: str
    window: str
    spec_hash: str
    issued_ts: str
    nonce: str = dataclasses.field(repr=False)


@dataclasses.dataclass(frozen=True)
class WindowsDef:
    """A validated windows file.

    ``markets`` (dict), ``canonical``/``sha256`` over the whole ``markets`` object (informational, not used for
    freezing), and per market ``market_canonical[m]`` / ``market_sha256[m]`` (what ``freeze_windows(m)`` stores).
    """

    markets: dict
    canonical: str
    sha256: str
    market_canonical: dict = dataclasses.field(default_factory=dict)
    market_sha256: dict = dataclasses.field(default_factory=dict)

    def market(self, market: str) -> dict:
        """Return the definition of ``market``; raises ``ValueError`` for an unknown market."""
        if market not in self.markets:
            raise ValueError(f"market {market!r} is not defined in the windows file (have {sorted(self.markets)})")
        return self.markets[market]


@dataclasses.dataclass(frozen=True)
class WindowSlice:
    """Panel returned by ``window_slice``.

    ``panel`` covers ``[warmup_start, eval_end]`` (dates inclusive, datetime64[D]); history before ``eval_start``
    exists only for indicator warm-up. Results for dates outside ``[eval_start, eval_end]`` must not be reported.
    If the panel is a dataclass declaring ``eval_start``/``eval_end`` fields (``lab.panel.Panel``), they are set on
    ``panel`` too, so ``run_backtest(ws.panel, ...)`` trims to the evaluation range.
    ``read_id`` is the ``reads`` row charged for this slice (``None`` for the selection window).
    ``include_selection`` is True for a validation slice whose evaluation range starts at the selection start
    (then ``warmup_start`` is the panel's first date).
    """

    panel: Any
    market: str
    window: str
    eval_start: np.datetime64
    eval_end: np.datetime64
    warmup_start: np.datetime64
    read_id: int | None
    include_selection: bool = False

    @property
    def eval_mask(self) -> np.ndarray:
        """Boolean (T,) mask over ``panel.dates``: True inside ``[eval_start, eval_end]``."""
        d = np.asarray(self.panel.dates).astype("datetime64[D]")
        return (d >= self.eval_start) & (d <= self.eval_end)


# ---------------------------------------------------------------------------------------------- windows (pure)
def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise WindowsFileError(f"duplicate key {k!r} in windows file")
        out[k] = v
    return out


def _parse_iso_date(value: Any, where: str) -> _dt.date:
    if not isinstance(value, str) or not _ISO_DATE.match(value):
        raise WindowsFileError(f"{where}: expected an ISO date 'YYYY-MM-DD', got {value!r}")
    try:
        return _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise WindowsFileError(f"{where}: invalid date {value!r}") from exc


def _validate_market(name: str, spec: Any) -> dict:
    if not isinstance(name, str) or not _MARKET_NAME.match(name):
        raise WindowsFileError(f"market name must match {_MARKET_NAME.pattern}, got {name!r}")
    if not isinstance(spec, dict) or set(spec) != MARKET_KEYS:
        got = sorted(spec) if isinstance(spec, dict) else type(spec).__name__
        raise WindowsFileError(f"market {name!r}: keys must be exactly {sorted(MARKET_KEYS)}, got {got}")
    bounds: dict[str, tuple[_dt.date, _dt.date]] = {}
    for w in WINDOW_NAMES:
        pair = spec[w]
        if w == "validation" and pair is None:
            continue                                      # market without a validation window (amended 2026-11-28)
        if not isinstance(pair, list) or len(pair) != 2:
            raise WindowsFileError(f"{name}.{w}: expected [start, end], got {pair!r}")
        start = _parse_iso_date(pair[0], f"{name}.{w}[0]")
        end = _parse_iso_date(pair[1], f"{name}.{w}[1]")
        if start > end:
            raise WindowsFileError(f"{name}.{w}: start {start} is after end {end}")
        bounds[w] = (start, end)
    order = [w for w in WINDOW_NAMES if w in bounds]
    for a, b in zip(order, order[1:]):
        if not bounds[a][1] < bounds[b][0]:
            raise WindowsFileError(f"{name}: windows must be ordered and non-overlapping ({a} ends "
                                   f"{bounds[a][1]}, {b} starts {bounds[b][0]})")
    budgets = spec["budgets"]
    if not isinstance(budgets, dict) or set(budgets) != set(BUDGET_KEYS):
        got = sorted(budgets) if isinstance(budgets, dict) else type(budgets).__name__
        raise WindowsFileError(f"{name}.budgets: keys must be exactly {sorted(BUDGET_KEYS)}, got {got}")
    for k in BUDGET_KEYS:
        v = budgets[k]
        if type(v) is not int or v < 0:
            raise WindowsFileError(f"{name}.budgets.{k}: expected a non-negative int, got {v!r}")
    if "validation" not in bounds and (budgets["validation_per_quarter"] or budgets["validation_lifetime"]):
        raise WindowsFileError(f"{name}: a market without a validation window must have validation budgets 0")
    return spec


def canonical_json(obj: Any) -> str:
    """Canonical JSON text used for every hash in this module (sorted keys, no whitespace, ASCII)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def parse_windows(obj: Any) -> WindowsDef:
    """Validate a decoded windows document and return its ``WindowsDef`` (per-market hashes; see module doc)."""
    if not isinstance(obj, dict):
        raise WindowsFileError("windows file must be a JSON object")
    extra = set(obj) - TOP_LEVEL_KEYS
    if extra or "markets" not in obj:
        raise WindowsFileError(f"top-level keys must be 'markets' plus optional 'frozen'/'note'; got {sorted(obj)}")
    if "frozen" in obj and type(obj["frozen"]) is not bool:
        raise WindowsFileError("'frozen' must be a bool (it is an informational note, not hashed)")
    if "note" in obj and not isinstance(obj["note"], str):
        raise WindowsFileError("'note' must be a string")
    markets = obj["markets"]
    if not isinstance(markets, dict) or not markets:
        raise WindowsFileError("'markets' must be a non-empty object")
    for name, spec in markets.items():
        _validate_market(name, spec)
    canonical = canonical_json(markets)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    m_canon = {name: canonical_json(spec) for name, spec in markets.items()}
    m_hash = {name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in m_canon.items()}
    return WindowsDef(markets=markets, canonical=canonical, sha256=digest, market_canonical=m_canon,
                      market_sha256=m_hash)


def load_windows(path: str | Path) -> WindowsDef:
    """Read, validate and hash a windows file. Raises ``WindowsFileError`` (missing, unreadable, invalid)."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise WindowsFileError(f"cannot read windows file {p}: {exc}") from exc
    try:
        obj = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise WindowsFileError(f"windows file {p} is not valid JSON: {exc}") from exc
    return parse_windows(obj)


def window_bounds(wd: WindowsDef, market: str, window: str) -> tuple[np.datetime64, np.datetime64]:
    """Return the inclusive ``(start, end)`` of ``window`` for ``market`` as datetime64[D]."""
    if window not in WINDOW_NAMES:
        raise ValueError(f"window must be one of {WINDOW_NAMES}, got {window!r}")
    pair = wd.market(market)[window]
    if pair is None:
        raise NoValidationWindow(f"market {market!r} has no {window} window")
    start, end = pair
    return np.datetime64(start, "D"), np.datetime64(end, "D")


def utc_quarter(ts: _dt.datetime) -> str:
    """Return the UTC calendar quarter of an aware datetime as ``'YYYYQn'``."""
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    u = ts.astimezone(_dt.timezone.utc)
    return f"{u.year}Q{(u.month - 1) // 3 + 1}"


# -------------------------------------------------------------------------------------------------- schema (SQL)
def _no_delete(table: str) -> str:
    return (f"CREATE TRIGGER {table}_no_delete BEFORE DELETE ON {table} "
            f"BEGIN SELECT RAISE(ABORT, 'lab.ledger: rows of {table} are permanent'); END")


def _no_update(table: str) -> str:
    return (f"CREATE TRIGGER {table}_no_update BEFORE UPDATE ON {table} "
            f"BEGIN SELECT RAISE(ABORT, 'lab.ledger: rows of {table} are immutable'); END")


def _no_replace(table: str, key: str) -> str:
    return (f"CREATE TRIGGER {table}_no_replace BEFORE INSERT ON {table} "
            f"WHEN EXISTS (SELECT 1 FROM {table} WHERE {key} = NEW.{key}) "
            f"BEGIN SELECT RAISE(ABORT, 'lab.ledger: {table} rows cannot be replaced'); END")


_READS_IMMUTABLE = ("id", "ts", "quarter", "market", '"window"', "spec_hash", "purpose", "clusters_json", "nonce",
                    "data_grade", "windows_hash")
_READS_CLOSE_FIELDS = ("passed", "result_json", "code_commit", "snapshot_id", "result_clusters_json")


def _changed(cols: Iterable[str]) -> str:
    return " OR ".join(f"NEW.{c} IS NOT OLD.{c}" for c in cols)


_SCHEMA: tuple[str, ...] = (
    "CREATE TABLE meta (key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)",
    """CREATE TABLE trials (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL, market TEXT NOT NULL, track TEXT NOT NULL, family TEXT NOT NULL,
        spec_hash TEXT NOT NULL, "window" TEXT NOT NULL CHECK ("window" = 'selection'),
        n_evals INTEGER NOT NULL CHECK (n_evals >= 1), note TEXT NOT NULL,
        windows_hash TEXT NOT NULL, windows_frozen INTEGER NOT NULL CHECK (windows_frozen IN (0, 1)))""",
    """CREATE TABLE reads (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL, quarter TEXT NOT NULL, market TEXT NOT NULL,
        "window" TEXT NOT NULL CHECK ("window" IN ('validation', 'sealed')),
        spec_hash TEXT NOT NULL, purpose TEXT NOT NULL, clusters_json TEXT NOT NULL, nonce TEXT NOT NULL,
        data_grade TEXT NOT NULL, windows_hash TEXT NOT NULL,
        released_ts TEXT, closed_ts TEXT, passed INTEGER CHECK (passed IS NULL OR passed IN (0, 1)),
        result_json TEXT, code_commit TEXT, snapshot_id TEXT, result_clusters_json TEXT, released_range TEXT)""",
    """CREATE TABLE sealed_failed_clusters (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        market TEXT NOT NULL, cluster_id TEXT NOT NULL, ts TEXT NOT NULL, bundle_hash TEXT NOT NULL,
        read_id INTEGER NOT NULL, reason TEXT NOT NULL CHECK (reason IN ('failed', 'unclosed')))""",
    """CREATE TABLE specs (
        name TEXT NOT NULL, version TEXT NOT NULL, sha256 TEXT NOT NULL, body TEXT NOT NULL, ts TEXT NOT NULL,
        PRIMARY KEY (name, version))""",
    'CREATE INDEX reads_by_quarter ON reads (market, "window", quarter)',
    'CREATE INDEX reads_by_spec ON reads (market, "window", spec_hash)',
    "CREATE INDEX trials_by_market ON trials (market, track, family)",
    "CREATE INDEX bans_by_cluster ON sealed_failed_clusters (market, cluster_id)",
    *(_no_delete(t) for t in _LEDGER_TABLES),
    _no_replace("meta", "key"),
    _no_replace("trials", "id"),
    _no_replace("reads", "id"),
    _no_replace("sealed_failed_clusters", "id"),
    ("CREATE TRIGGER specs_no_replace BEFORE INSERT ON specs "
     "WHEN EXISTS (SELECT 1 FROM specs WHERE name = NEW.name AND version = NEW.version) "
     "BEGIN SELECT RAISE(ABORT, 'lab.ledger: specs rows cannot be replaced'); END"),
    _no_update("meta"),
    _no_update("trials"),
    _no_update("sealed_failed_clusters"),
    _no_update("specs"),
    ("CREATE TRIGGER reads_insert_fresh BEFORE INSERT ON reads "
     "WHEN NEW.released_ts IS NOT NULL OR NEW.closed_ts IS NOT NULL OR NEW.passed IS NOT NULL "
     "OR NEW.result_json IS NOT NULL OR NEW.released_range IS NOT NULL "
     "BEGIN SELECT RAISE(ABORT, 'lab.ledger: a read row starts unreleased and open'); END"),
    (f"CREATE TRIGGER reads_immutable BEFORE UPDATE ON reads WHEN {_changed(_READS_IMMUTABLE)} "
     "BEGIN SELECT RAISE(ABORT, 'lab.ledger: immutable column of reads'); END"),
    ("CREATE TRIGGER reads_closed_final BEFORE UPDATE ON reads WHEN OLD.closed_ts IS NOT NULL "
     "BEGIN SELECT RAISE(ABORT, 'lab.ledger: a closed read is final'); END"),
    ("CREATE TRIGGER reads_release_once BEFORE UPDATE ON reads "
     "WHEN OLD.released_ts IS NOT NULL AND (NEW.released_ts IS NOT OLD.released_ts "
     "OR NEW.released_range IS NOT OLD.released_range) "
     "BEGIN SELECT RAISE(ABORT, 'lab.ledger: released_ts and released_range are set once'); END"),
    ("CREATE TRIGGER reads_range_with_release BEFORE UPDATE ON reads "
     "WHEN OLD.released_ts IS NULL AND ((NEW.released_range IS NOT NULL AND NEW.released_ts IS NULL) "
     "OR (NEW.released_ts IS NOT NULL AND NEW.released_range IS NULL)) "
     "BEGIN SELECT RAISE(ABORT, 'lab.ledger: released_range is written together with released_ts'); END"),
    (f"CREATE TRIGGER reads_close_fields BEFORE UPDATE ON reads "
     f"WHEN NEW.closed_ts IS NULL AND ({_changed(_READS_CLOSE_FIELDS)}) "
     "BEGIN SELECT RAISE(ABORT, 'lab.ledger: result fields are written only when closing'); END"),
    ("CREATE TRIGGER reads_close_after_release BEFORE UPDATE ON reads "
     "WHEN NEW.closed_ts IS NOT NULL AND NEW.released_ts IS NULL "
     "BEGIN SELECT RAISE(ABORT, 'lab.ledger: a read is closed only after its data was released'); END"),
)


def _schema_digest(con: sqlite3.Connection) -> str:
    rows = con.execute("SELECT type, name, tbl_name, sql FROM sqlite_master "
                       "WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name").fetchall()
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def _has_table(con: sqlite3.Connection, name: str) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone() is not None


def _meta_get(con: sqlite3.Connection, key: str) -> str | None:
    row = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return None if row is None else row[0]


def _schema_version(con: sqlite3.Connection) -> str | None:
    return _meta_get(con, "schema_version") if _has_table(con, "meta") else None


@contextmanager
def _immediate(con: sqlite3.Connection) -> Iterator[None]:
    """One write transaction taken with ``BEGIN IMMEDIATE`` (the write lock is held from the first statement)."""
    con.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    con.execute("COMMIT")


def _ensure_wal(con: sqlite3.Connection, timeout_s: float) -> None:
    """Switch the file to WAL once. SQLite's busy handler does not cover this pragma on a brand-new file, so a
    concurrent first open is retried here (bounded by ``timeout_s``)."""
    deadline = time.monotonic() + timeout_s
    while True:
        if str(con.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal":
            return
        try:
            mode = str(con.execute("PRAGMA journal_mode = WAL").fetchone()[0]).lower()
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(0.02)
            continue
        if mode != "wal":
            raise LedgerError(f"could not switch the ledger to WAL mode (got {mode!r})")
        return


def _ensure_schema(con: sqlite3.Connection) -> None:
    """Create the schema atomically on a new file, else verify it is unchanged (``LedgerTampered``)."""
    if _schema_version(con) is None:
        with _immediate(con):
            if _schema_version(con) is None:  # re-check under the write lock (another process may have won)
                present = [t for t in _LEDGER_TABLES if _has_table(con, t)]
                if present:
                    raise LedgerTampered(f"ledger tables {present} exist without a schema version row")
                for stmt in _SCHEMA:
                    con.execute(stmt)
                con.execute("INSERT INTO meta (key, value) VALUES ('schema_sha256', ?)", (_schema_digest(con),))
                con.execute("INSERT INTO meta (key, value) VALUES ('schema_version', ?)", (SCHEMA_VERSION,))
    version = _schema_version(con)
    if version != SCHEMA_VERSION:
        raise LedgerError(f"unsupported ledger schema version {version!r} (this code: {SCHEMA_VERSION})")
    if _meta_get(con, "schema_sha256") != _schema_digest(con):
        raise LedgerTampered("ledger schema (tables/triggers/indexes) differs from the one it was created with")


# ------------------------------------------------------------------------------------------------ small checks
def _check_text(value: Any, what: str, max_len: int = 512) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip() or len(value) > max_len:
        raise ValueError(f"{what} must be a non-empty string without surrounding whitespace, got {value!r}")
    return value


def _check_market(value: Any) -> str:
    if not isinstance(value, str) or not _MARKET_NAME.match(value):
        raise ValueError(f"market must match {_MARKET_NAME.pattern}, got {value!r}")
    return value


def _check_grade(value: Any) -> str:
    if not isinstance(value, str) or value not in DATA_GRADES:
        raise ValueError(f"data grade must be one of {DATA_GRADES}, got {value!r}")
    return value


def _normalize_clusters(clusters: Any) -> tuple[str, ...]:
    if isinstance(clusters, (str, bytes)) or not isinstance(clusters, Iterable):
        raise TypeError(f"clusters must be an iterable of cluster id strings, got {type(clusters).__name__}")
    out = set()
    for c in clusters:
        out.add(_check_text(c, "cluster id", max_len=256))
    return tuple(sorted(out))


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (_dt.date, _dt.datetime)):
        return o.isoformat()
    raise TypeError(f"result value of type {type(o).__name__} is not JSON serializable")


def _iso(ts: _dt.datetime) -> str:
    return ts.isoformat(timespec="microseconds")


def _default_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _as_day_array(dates: Any, what: str) -> np.ndarray:
    try:
        arr = np.asarray(dates)
    except Exception as exc:  # noqa: BLE001 - re-raised with context
        raise TypeError(f"{what}.dates is not an array") from exc
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.datetime64):
        raise TypeError(f"{what}.dates must be a 1-D datetime64 array, got dtype {arr.dtype} ndim {arr.ndim}")
    return arr.astype("datetime64[D]")


def _with_eval_range(panel: Any, eval_start: np.datetime64, eval_end: np.datetime64) -> Any:
    """Set ``eval_start``/``eval_end`` on a dataclass panel that declares those fields (``lab.panel.Panel`` does;
    ``run_backtest`` trims to them). Other objects are returned unchanged (the ``WindowSlice`` carries the range)."""
    if dataclasses.is_dataclass(panel) and not isinstance(panel, type):
        names = {f.name for f in dataclasses.fields(panel)}
        if {"eval_start", "eval_end"} <= names:
            return dataclasses.replace(panel, eval_start=eval_start, eval_end=eval_end)
    return panel


# ------------------------------------------------------------------------------------------------------- Ledger
class Ledger:
    """Trial ledger and window-read guard on one SQLite file.

    Parameters (all optional; defaults are read lazily from ``lab.labcfg``):
      ledger_path: SQLite file (default ``labcfg.ledger_path()``, evaluated at construction).
      windows_path: windows file (default ``labcfg.WINDOWS_PATH``).
      data_grade: ``'survivors_only'`` | ``'pit'``; default ``labcfg.read_data_grade()`` evaluated at every call.
      now_fn: returns the current time as an aware ``datetime`` (default: system UTC clock).
      slicer: ``slicer(panel, start, end) -> panel`` with inclusive datetime64[D] bounds (default: lazy
        ``lab.panel.slice_panel``).
      busy_timeout_s: seconds to wait for another writer.

    Every method opens its own connection, so one ``Ledger`` may be shared by threads and many ``Ledger`` objects
    (in any process) may point at the same file.
    """

    def __init__(self, ledger_path: str | Path | None = None, windows_path: str | Path | None = None,
                 data_grade: str | None = None, *, now_fn: Callable[[], _dt.datetime] | None = None,
                 slicer: Callable[[Any, np.datetime64, np.datetime64], Any] | None = None,
                 busy_timeout_s: float = DEFAULT_BUSY_TIMEOUT_S) -> None:
        if ledger_path is None or windows_path is None:
            from lab import labcfg  # lazy: only when a default is needed
            if ledger_path is None:
                ledger_path = labcfg.ledger_path()
            if windows_path is None:
                windows_path = labcfg.WINDOWS_PATH
        self._ledger_path = Path(ledger_path)
        self._windows_path = Path(windows_path)
        self._data_grade = None if data_grade is None else _check_grade(data_grade)
        self._now_fn = now_fn if now_fn is not None else _default_now
        self._slicer = slicer
        if not (isinstance(busy_timeout_s, (int, float)) and busy_timeout_s > 0):
            raise ValueError(f"busy_timeout_s must be > 0, got {busy_timeout_s!r}")
        self._busy_timeout_s = float(busy_timeout_s)

    @property
    def ledger_path(self) -> Path:
        """Path of the SQLite file."""
        return self._ledger_path

    @property
    def windows_path(self) -> Path:
        """Path of the windows file."""
        return self._windows_path

    # -------------------------------------------------------------------------------------------- internals
    def _connect(self) -> sqlite3.Connection:
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(self._ledger_path), timeout=self._busy_timeout_s, isolation_level=None)
        try:
            con.execute(f"PRAGMA busy_timeout = {int(self._busy_timeout_s * 1000)}")
            _ensure_wal(con, self._busy_timeout_s)
            _ensure_schema(con)
        except BaseException:
            con.close()
            raise
        return con

    def _now(self) -> _dt.datetime:
        t = self._now_fn()
        if not isinstance(t, _dt.datetime) or t.tzinfo is None or t.utcoffset() is None:
            raise ValueError(f"now_fn must return a timezone-aware datetime, got {t!r}")
        return t.astimezone(_dt.timezone.utc)

    def _grade(self) -> str:
        if self._data_grade is not None:
            return self._data_grade
        from lab import labcfg  # lazy, read at call time
        return _check_grade(labcfg.read_data_grade())

    @staticmethod
    def _frozen_markets(con: sqlite3.Connection) -> dict[str, str]:
        """``{market: frozen sha256}`` from ``meta``; each stored canonical text must hash to its stored hash."""
        out: dict[str, str] = {}
        prefix = _meta_key_hash("")
        for key, value in con.execute("SELECT key, value FROM meta WHERE substr(key, 1, ?) = ? ORDER BY key",
                                      (len(prefix), prefix)):
            m = key[len(prefix):]
            canon = _meta_get(con, _meta_key_canonical(m))
            if canon is None or hashlib.sha256(canon.encode("utf-8")).hexdigest() != value:
                raise LedgerTampered(f"frozen windows of market {m!r}: stored canonical text does not match the "
                                     "stored hash")
            out[m] = value
        return out

    def _windows(self, con: sqlite3.Connection, market: str | None, *,
                 require_frozen: bool) -> tuple[WindowsDef, bool, str]:
        """Load the windows file and check it against the frozen hash(es).

        ``market`` given: checks that market only and returns ``(windows, market frozen?, market hash)``; an
        unknown market raises ``ValueError`` (``WindowsChanged`` if it was frozen). ``market=None``: checks every
        frozen market and returns ``(windows, False, '')``.
        """
        frozen = self._frozen_markets(con)
        check = list(frozen) if market is None else [m for m in (market,) if m in frozen]
        try:
            wd = load_windows(self._windows_path)
        except WindowsFileError as exc:
            if check:
                raise WindowsChanged(f"windows file no longer loads after freezing {check}: {exc}") from exc
            raise
        for m in check:
            h = wd.market_sha256.get(m)
            if h is None:
                raise WindowsChanged(f"frozen market {m!r} is missing from the windows file ({self._windows_path})")
            if h != frozen[m]:
                raise WindowsChanged(f"windows of market {m!r}: hash {h[:12]} differs from frozen "
                                     f"{frozen[m][:12]} ({self._windows_path})")
        if market is None:
            return wd, False, ""
        wd.market(market)  # ValueError for an unknown (never frozen) market
        is_frozen = market in frozen
        if require_frozen and not is_frozen:
            raise WindowsNotFrozen(f"validation/sealed reads of market {market!r} need freeze_windows({market!r}) "
                                   "first")
        return wd, is_frozen, wd.market_sha256[market]

    def _slice_fn(self) -> Callable[[Any, np.datetime64, np.datetime64], Any]:
        if self._slicer is not None:
            return self._slicer
        from lab.panel import slice_panel  # lazy: panel is optional at import time
        return slice_panel

    @staticmethod
    def _token_row(con: sqlite3.Connection, token: ReadToken, *, step: str) -> sqlite3.Row:
        """Return the ``reads`` row of ``token`` after checking identity and state (``step`` release|close)."""
        if not isinstance(token, ReadToken):
            raise TokenError(f"expected a ReadToken, got {type(token).__name__}")
        con.row_factory = sqlite3.Row
        try:
            row = con.execute("SELECT * FROM reads WHERE id = ?", (token.id,)).fetchone()
        finally:
            con.row_factory = None
        if row is None:
            raise TokenError(f"no read row with id {token.id!r}")
        same = (row["market"] == token.market and row["window"] == token.window
                and row["spec_hash"] == token.spec_hash and row["ts"] == token.issued_ts
                and isinstance(token.nonce, str) and secrets.compare_digest(row["nonce"], token.nonce))
        if not same:
            raise TokenError(f"token does not match read row {token.id} (forged or altered)")
        if row["closed_ts"] is not None:
            raise TokenError(f"read {token.id} is already closed")
        if step == "release" and row["released_ts"] is not None:
            raise TokenError(f"read {token.id} already released its data")
        if step == "close" and row["released_ts"] is None:
            raise TokenError(f"read {token.id} has not released data yet; close it after window_slice")
        return row

    @staticmethod
    def _check_budget_position(con: sqlite3.Connection, row: sqlite3.Row, budgets: Mapping[str, int]) -> None:
        """Refuse release if the row is not within budget by id order (catches rows inserted by raw SQL)."""
        rid, market, window = row["id"], row["market"], row["window"]
        if window == "validation":
            n_life = con.execute('SELECT COUNT(*) FROM reads WHERE market = ? AND "window" = ? AND id <= ?',
                                 (market, window, rid)).fetchone()[0]
            n_q = con.execute('SELECT COUNT(*) FROM reads WHERE market = ? AND "window" = ? AND quarter = ? '
                              'AND id <= ?', (market, window, row["quarter"], rid)).fetchone()[0]
            if n_life > budgets["validation_lifetime"] or n_q > budgets["validation_per_quarter"]:
                raise BudgetExceeded(f"read {rid} lies outside the validation budget; refusing to release")
            return
        n_life = con.execute('SELECT COUNT(*) FROM reads WHERE market = ? AND "window" = ? AND id <= ?',
                             (market, window, rid)).fetchone()[0]
        if n_life > budgets["sealed_lifetime"]:
            raise BudgetExceeded(f"read {rid} lies outside the sealed budget; refusing to release")
        first = con.execute('SELECT MIN(id) FROM reads WHERE market = ? AND "window" = ? AND spec_hash = ?',
                            (market, window, row["spec_hash"])).fetchone()[0]
        if first != rid:
            raise AlreadyRead(f"spec_hash {row['spec_hash']!r} already requested the sealed window (read {first})")
        # Cluster bans are deliberately not re-checked here: a ban added after authorization (e.g. an extra
        # cluster named by another failed bundle) must not strand a read whose budget is already spent.

    @staticmethod
    def _insert_bans(con: sqlite3.Connection, row: sqlite3.Row, clusters: Iterable[str], reason: str,
                     ts: str) -> int:
        """Append ban rows for ``clusters`` of read ``row`` that this read has not banned yet; return the count."""
        n = 0
        for c in sorted(set(clusters)):
            seen = con.execute("SELECT 1 FROM sealed_failed_clusters WHERE market = ? AND cluster_id = ? "
                               "AND read_id = ?", (row["market"], c, row["id"])).fetchone()
            if seen is None:
                con.execute("INSERT INTO sealed_failed_clusters (market, cluster_id, ts, bundle_hash, read_id, "
                            "reason) VALUES (?, ?, ?, ?, ?, ?)",
                            (row["market"], c, ts, row["spec_hash"], row["id"], reason))
                n += 1
        return n

    # ------------------------------------------------------------------------------------------ public API
    def freeze_windows(self, market: str) -> str:
        """Freeze the windows of ``market`` (one-way) and return that market's sha256 hex.

        Idempotent for an unchanged market; raises ``WindowsChanged`` if the market is already frozen with another
        hash, ``ValueError`` for a market not in the file and ``WindowsFileError`` if the file is invalid.
        Other markets are not frozen by this call.
        """
        _check_market(market)
        with closing(self._connect()) as con:
            with _immediate(con):
                wd, frozen, mhash = self._windows(con, market, require_frozen=False)
                if frozen:
                    return mhash
                ts = _iso(self._now())
                con.execute("INSERT INTO meta (key, value) VALUES (?, ?)",
                            (_meta_key_canonical(market), wd.market_canonical[market]))
                con.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (_meta_key_ts(market), ts))
                con.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (_meta_key_hash(market), mhash))
        log.info("windows of market %s frozen: sha256=%s (%s)", market, mhash, self._windows_path)
        return mhash

    def record_trials(self, market: str, track: str, family: str, spec_hash: str, n_evals: int,
                      window: str = "selection", note: str = "") -> int:
        """Count ``n_evals`` (>= 1) evaluations of ``spec_hash`` on the selection window; return the row id.

        Allowed before ``freeze_windows(market)`` (the row records the market's windows hash and frozen flag).
        """
        _check_market(market)
        _check_text(track, "track")
        _check_text(family, "family")
        _check_text(spec_hash, "spec_hash")
        if window != "selection":
            raise ValueError(f"trials are recorded on the selection window only; got {window!r} "
                             "(validation/sealed use authorize_read)")
        if type(n_evals) is not int or n_evals < 1:
            raise ValueError(f"n_evals must be an int >= 1, got {n_evals!r}")
        if not isinstance(note, str):
            raise ValueError("note must be a string")
        with closing(self._connect()) as con:
            _, frozen, mhash = self._windows(con, market, require_frozen=False)
            with _immediate(con):
                cur = con.execute(
                    'INSERT INTO trials (ts, market, track, family, spec_hash, "window", n_evals, note, '
                    "windows_hash, windows_frozen) VALUES (?, ?, ?, ?, ?, 'selection', ?, ?, ?, ?)",
                    (_iso(self._now()), market, track, family, spec_hash, n_evals, note, mhash, int(frozen)))
                return int(cur.lastrowid)

    def authorize_read(self, market: str, window: str, spec_hash: str, purpose: str,
                       clusters: Iterable[str] = ()) -> ReadToken:
        """Charge one read of ``window`` ('validation' | 'sealed') and return its token.

        Check order: arguments (``ValueError``/``TypeError``), windows (``WindowsChanged``/``WindowsNotFrozen``),
        then for sealed ``DataGradeError`` -> ``AlreadyRead`` -> ``ClusterBanned`` -> ``BudgetExceeded``; for
        validation ``BudgetExceeded`` (lifetime, then current UTC quarter). The budget check and the insert are one
        ``BEGIN IMMEDIATE`` transaction; the row is committed before this returns, so the read is spent even if
        the caller crashes. A sealed read must declare at least one cluster.
        """
        _check_market(market)
        if window not in READ_WINDOWS:
            raise ValueError(f"window must be one of {READ_WINDOWS}, got {window!r}")
        _check_text(spec_hash, "spec_hash")
        _check_text(purpose, "purpose", max_len=2000)
        cl = _normalize_clusters(clusters)
        if window == "sealed" and not cl:
            raise ValueError("a sealed read must declare its clusters (otherwise a failure cannot ban them)")
        with closing(self._connect()) as con:
            wd, _, mhash = self._windows(con, market, require_frozen=True)
            budgets = wd.market(market)["budgets"]
            if window == "validation" and wd.market(market)["validation"] is None:
                raise NoValidationWindow(f"market {market!r} has no validation window; nothing was charged")
            grade = self._grade()
            if window == "sealed" and grade != "pit":
                raise DataGradeError(f"sealed window needs data grade 'pit', current grade is {grade!r}")
            with _immediate(con):
                now = self._now()
                quarter = utc_quarter(now)
                if window == "sealed":
                    prev = con.execute('SELECT id FROM reads WHERE market = ? AND "window" = \'sealed\' '
                                       "AND spec_hash = ? ORDER BY id LIMIT 1", (market, spec_hash)).fetchone()
                    if prev is not None:
                        raise AlreadyRead(f"spec_hash {spec_hash!r} already requested the sealed window "
                                          f"(read {prev[0]})")
                    marks = ",".join("?" * len(cl))
                    banned = con.execute(f"SELECT DISTINCT cluster_id FROM sealed_failed_clusters "
                                         f"WHERE market = ? AND cluster_id IN ({marks})", (market, *cl)).fetchall()
                    if banned:
                        raise ClusterBanned(f"clusters {sorted(b[0] for b in banned)} failed a sealed read")
                    open_rows = con.execute('SELECT id, clusters_json FROM reads WHERE market = ? AND '
                                            "\"window\" = 'sealed' AND closed_ts IS NULL", (market,)).fetchall()
                    held = sorted({c for rid, cj in open_rows for c in json.loads(cj) if c in cl})
                    if held:
                        raise ClusterBanned(f"clusters {held} are held by an unclosed sealed read")
                    n = con.execute('SELECT COUNT(*) FROM reads WHERE market = ? AND "window" = \'sealed\'',
                                    (market,)).fetchone()[0]
                    if n >= budgets["sealed_lifetime"]:
                        raise BudgetExceeded(f"sealed lifetime budget {budgets['sealed_lifetime']} spent ({n})")
                else:
                    n_life = con.execute('SELECT COUNT(*) FROM reads WHERE market = ? AND "window" = '
                                         "'validation'", (market,)).fetchone()[0]
                    if n_life >= budgets["validation_lifetime"]:
                        raise BudgetExceeded(f"validation lifetime budget {budgets['validation_lifetime']} "
                                             f"spent ({n_life})")
                    n_q = con.execute('SELECT COUNT(*) FROM reads WHERE market = ? AND "window" = '
                                      "'validation' AND quarter = ?", (market, quarter)).fetchone()[0]
                    if n_q >= budgets["validation_per_quarter"]:
                        raise BudgetExceeded(f"validation budget for {quarter} "
                                             f"({budgets['validation_per_quarter']}) spent ({n_q})")
                ts = _iso(now)
                nonce = secrets.token_hex(16)
                cur = con.execute(
                    'INSERT INTO reads (ts, quarter, market, "window", spec_hash, purpose, clusters_json, nonce, '
                    "data_grade, windows_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (ts, quarter, market, window, spec_hash, purpose, json.dumps(list(cl)), nonce, grade,
                     mhash))
                rid = int(cur.lastrowid)
        log.info("read %d authorized: market=%s window=%s spec=%s quarter=%s", rid, market, window, spec_hash,
                 quarter)
        return ReadToken(id=rid, market=market, window=window, spec_hash=spec_hash, issued_ts=ts, nonce=nonce)

    def _checked_slice(self, panel: Any, start: np.datetime64, end: np.datetime64, what: str,
                       eval_start: np.datetime64) -> Any:
        """Slice ``panel`` to ``[start, end]`` with the slicer and prove the result holds exactly the panel's dates
        in that range -- in particular no row after ``end``. Raises ``LedgerError`` (nothing is charged)."""
        src = _as_day_array(panel.dates, "panel")
        expected = src[(src >= start) & (src <= end)]
        if not np.any((expected >= eval_start) & (expected <= end)):
            raise LedgerError(f"panel has no dates inside the {what} window [{eval_start}, {end}]")
        sliced = self._slice_fn()(panel, start, end)
        d = _as_day_array(getattr(sliced, "dates", None), "sliced panel")
        if d.shape != expected.shape or not np.array_equal(d, expected):
            raise LedgerError(f"slicer output differs from the panel's dates in [{start}, {end}] "
                              "(inclusive bounds required)")
        if d.size == 0 or d.max() > end:  # implied by the equality above; kept as the explicit invariant
            raise LedgerError(f"slice would contain rows after {end}")
        return sliced

    def window_slice(self, panel: Any, market: str, window: str, token: ReadToken | None = None, *,
                     warmup_days: int = DEFAULT_WARMUP_DAYS, include_selection: bool = False) -> WindowSlice:
        """Return ``panel`` restricted to ``[eval_start - warmup_days, eval_end]`` of ``window`` (inclusive days).

        Selection needs no token (passing one is a ``ValueError``). Validation/sealed need a token from
        ``authorize_read`` for the same market and window that has not released data yet; it is marked released
        in the database (atomically, before the slice is returned, together with the released date range). The
        slicer's dates must equal the panel's dates inside ``[warmup_start, eval_end]`` exactly (inclusive
        bounds); a mismatch, or a panel with no date inside the evaluation window, raises ``LedgerError`` and does
        not consume the token. The slice never contains a row after ``eval_end``.

        ``include_selection=True`` (validation only; ``warmup_days`` must stay at its default): the slice starts at
        the panel's first row, ``eval_start`` is the selection window's start and ``eval_end`` the validation
        window's end. It still costs exactly one validation read.
        """
        _check_market(market)
        if window not in WINDOW_NAMES:
            raise ValueError(f"window must be one of {WINDOW_NAMES}, got {window!r}")
        if type(warmup_days) is not int or not 0 <= warmup_days <= MAX_WARMUP_DAYS:
            raise ValueError(f"warmup_days must be an int in [0, {MAX_WARMUP_DAYS}], got {warmup_days!r}")
        if type(include_selection) is not bool:
            raise ValueError(f"include_selection must be a bool, got {include_selection!r}")
        if include_selection and window != "validation":
            raise ValueError("include_selection is only defined for the validation window")
        if include_selection and warmup_days != DEFAULT_WARMUP_DAYS:
            raise ValueError("warmup_days is not used with include_selection (the slice starts at the first row)")
        if window == "selection" and token is not None:
            raise ValueError("the selection window needs no token")
        if window != "selection" and token is None:
            raise TokenError(f"the {window} window needs a token from authorize_read")
        if token is not None and not isinstance(token, ReadToken):
            raise TokenError(f"expected a ReadToken, got {type(token).__name__}")
        src = _as_day_array(getattr(panel, "dates", None), "panel")
        with closing(self._connect()) as con:
            wd, _, _ = self._windows(con, market, require_frozen=window != "selection")
            budgets = wd.market(market)["budgets"]
            if token is not None:
                if token.market != market or token.window != window:
                    raise TokenError(f"token is for {token.market}/{token.window}, not {market}/{window}")
                self._token_row(con, token, step="release")
            eval_start, eval_end = window_bounds(wd, market, window)
            if include_selection:
                eval_start = window_bounds(wd, market, "selection")[0]
                if src.size == 0:
                    raise LedgerError("panel has no rows")
                warmup_start = min(src[0], eval_start)
            else:
                warmup_start = eval_start - np.timedelta64(warmup_days, "D")
            sliced = self._checked_slice(panel, warmup_start, eval_end, window, eval_start)
            sliced = _with_eval_range(sliced, eval_start, eval_end)
            read_id = None
            if token is not None:
                rng = json.dumps({"warmup_start": str(warmup_start), "eval_start": str(eval_start),
                                  "eval_end": str(eval_end), "include_selection": include_selection},
                                 sort_keys=True)
                with _immediate(con):
                    row = self._token_row(con, token, step="release")
                    self._check_budget_position(con, row, budgets)
                    cur = con.execute("UPDATE reads SET released_ts = ?, released_range = ? WHERE id = ? "
                                      "AND nonce = ? AND released_ts IS NULL AND closed_ts IS NULL",
                                      (_iso(self._now()), rng, token.id, token.nonce))
                    if cur.rowcount != 1:
                        raise TokenError(f"read {token.id} could not be marked released")
                read_id = token.id
                log.info("read %d released: market=%s window=%s range=%s", token.id, market, window, rng)
        return WindowSlice(panel=sliced, market=market, window=window, eval_start=eval_start, eval_end=eval_end,
                           warmup_start=warmup_start, read_id=read_id, include_selection=include_selection)

    def selection_panel(self, panel: Any, market: str) -> Any:
        """Return ``panel`` cut at the end of ``market``'s selection window (all earlier history kept) with
        ``eval_start``/``eval_end`` set to the selection window. No token (selection is free, not counted).

        The panel must be a dataclass declaring ``eval_start``/``eval_end`` (``lab.panel.Panel``), otherwise
        ``TypeError`` (use ``window_slice(..., 'selection')``, whose wrapper carries the range). Never returns a
        row after the selection end (checked like ``window_slice``).
        """
        _check_market(market)
        src = _as_day_array(getattr(panel, "dates", None), "panel")
        names = {f.name for f in dataclasses.fields(panel)} if (dataclasses.is_dataclass(panel)
                                                                and not isinstance(panel, type)) else set()
        if not {"eval_start", "eval_end"} <= names:
            raise TypeError("selection_panel needs a dataclass panel declaring eval_start/eval_end")
        if src.size == 0:
            raise LedgerError("panel has no rows")
        with closing(self._connect()) as con:
            wd, _, _ = self._windows(con, market, require_frozen=False)
            eval_start, eval_end = window_bounds(wd, market, "selection")
            sliced = self._checked_slice(panel, min(src[0], eval_start), eval_end, "selection", eval_start)
        return _with_eval_range(sliced, eval_start, eval_end)

    def record_result(self, token: ReadToken, result_dict: Mapping[str, Any], passed: bool,
                      clusters: Iterable[str] = (), *, code_commit: str, snapshot_id: str) -> int:
        """Close a released read with its result; return the read id.

        Stores ``result_dict`` as JSON (numpy values converted), ``passed``, ``code_commit`` and ``snapshot_id``
        (both required, supplied by the caller; the library never shells out to git). For a sealed read with
        ``passed=False`` every cluster declared at ``authorize_read`` plus any extra ``clusters`` given here is
        banned. A token closes once; closing before ``window_slice`` released its data raises ``TokenError``.
        """
        if not isinstance(token, ReadToken):
            raise TokenError(f"expected a ReadToken, got {type(token).__name__}")
        if not isinstance(result_dict, Mapping):
            raise TypeError(f"result_dict must be a mapping, got {type(result_dict).__name__}")
        if not isinstance(passed, (bool, np.bool_)):
            raise TypeError(f"passed must be a bool, got {passed!r}")
        passed = bool(passed)
        _check_text(code_commit, "code_commit")
        _check_text(snapshot_id, "snapshot_id")
        extra = _normalize_clusters(clusters)
        result_json = json.dumps(dict(result_dict), sort_keys=True, default=_json_default)
        if not isinstance(token.market, str) or not _MARKET_NAME.match(token.market):
            raise TokenError(f"token market {token.market!r} is not a valid market name")
        with closing(self._connect()) as con:
            self._windows(con, token.market, require_frozen=True)
            with _immediate(con):
                row = self._token_row(con, token, step="close")
                ts = _iso(self._now())
                cur = con.execute(
                    "UPDATE reads SET closed_ts = ?, passed = ?, result_json = ?, code_commit = ?, snapshot_id = ?, "
                    "result_clusters_json = ? WHERE id = ? AND nonce = ? AND closed_ts IS NULL "
                    "AND released_ts IS NOT NULL",
                    (ts, int(passed), result_json, code_commit, snapshot_id, json.dumps(list(extra)), token.id,
                     token.nonce))
                if cur.rowcount != 1:
                    raise TokenError(f"read {token.id} could not be closed")
                n_bans = 0
                if row["window"] == "sealed" and not passed:
                    declared = json.loads(row["clusters_json"])
                    n_bans = self._insert_bans(con, row, [*declared, *extra], "failed", ts)
        log.info("read %d closed: passed=%s bans_added=%d", token.id, passed, n_bans)
        return token.id

    def sweep_unclosed(self, max_age_hours: float, market: str | None = None) -> int:
        """Ban the declared clusters of sealed reads older than ``max_age_hours`` that were never closed.

        Append-only: inserts ban rows (reason ``'unclosed'``) and never edits or removes anything; running it
        again adds nothing new. Returns the number of ban rows added.
        """
        if isinstance(max_age_hours, bool) or not isinstance(max_age_hours, (int, float)) \
                or not math.isfinite(max_age_hours) or max_age_hours <= 0:
            raise ValueError(f"max_age_hours must be a finite number > 0, got {max_age_hours!r}")
        if market is not None:
            _check_market(market)
        with closing(self._connect()) as con:
            self._windows(con, market, require_frozen=False)
            with _immediate(con):
                now = self._now()
                cutoff = now - _dt.timedelta(hours=float(max_age_hours))
                con.row_factory = sqlite3.Row
                try:
                    rows = con.execute('SELECT * FROM reads WHERE "window" = \'sealed\' AND closed_ts IS NULL '
                                       "ORDER BY id").fetchall()
                finally:
                    con.row_factory = None
                n = 0
                for row in rows:
                    if market is not None and row["market"] != market:
                        continue
                    if _dt.datetime.fromisoformat(row["ts"]) <= cutoff:
                        n += self._insert_bans(con, row, json.loads(row["clusters_json"]), "unclosed", _iso(now))
        if n:
            log.warning("sweep_unclosed: %d cluster bans added for unclosed sealed reads", n)
        return n

    def counts(self, market: str) -> dict:
        """Summary for reports: trials, reads by window, remaining budgets, bans, data grade, windows hash.

        Keys: ``market``, ``quarter`` (current UTC quarter), ``data_grade``, ``windows_hash`` (this market's hash),
        ``windows_frozen`` (this market),
        ``trials`` {rows, total_evals, by_track_family {track: {family: sum n_evals}}}, ``reads`` {validation|sealed:
        {total, this_quarter, closed, unclosed, released, passed, failed}}, ``remaining`` {validation_this_quarter,
        validation_lifetime, sealed_lifetime}, ``banned_clusters`` (distinct count), ``banned_cluster_ids``,
        ``audit`` {id_gaps per table: max id minus row count, 0 unless rows were removed by raw SQL}.
        """
        _check_market(market)
        with closing(self._connect()) as con:
            wd, frozen, mhash = self._windows(con, market, require_frozen=False)
            budgets = wd.market(market)["budgets"]
            quarter = utc_quarter(self._now())
            by_tf: dict[str, dict[str, int]] = {}
            total = 0
            n_rows = 0
            for track, family, s, k in con.execute(
                    "SELECT track, family, SUM(n_evals), COUNT(*) FROM trials WHERE market = ? "
                    "GROUP BY track, family ORDER BY track, family", (market,)):
                by_tf.setdefault(track, {})[family] = int(s)
                total += int(s)
                n_rows += int(k)
            reads: dict[str, dict[str, int]] = {}
            for w in READ_WINDOWS:
                r = con.execute(
                    "SELECT COUNT(*), COALESCE(SUM(quarter = ?), 0), COALESCE(SUM(closed_ts IS NOT NULL), 0), "
                    "COALESCE(SUM(released_ts IS NOT NULL), 0), COALESCE(SUM(passed = 1), 0), "
                    'COALESCE(SUM(passed = 0), 0) FROM reads WHERE market = ? AND "window" = ?',
                    (quarter, market, w)).fetchone()
                reads[w] = {"total": r[0], "this_quarter": r[1], "closed": r[2], "unclosed": r[0] - r[2],
                            "released": r[3], "passed": r[4], "failed": r[5]}
            banned = [b[0] for b in con.execute("SELECT DISTINCT cluster_id FROM sealed_failed_clusters "
                                                "WHERE market = ? ORDER BY cluster_id", (market,))]
            gaps = {}
            for t in _AUTOINC_TABLES:
                seq = con.execute("SELECT seq FROM sqlite_sequence WHERE name = ?", (t,)).fetchone()
                cnt = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                gaps[t] = (int(seq[0]) if seq is not None else 0) - int(cnt)
            if any(gaps.values()):
                log.warning("ledger id gaps %s: rows were removed or ids forged by raw SQL", gaps)
        v_life_left = max(0, budgets["validation_lifetime"] - reads["validation"]["total"])
        v_q_left = max(0, budgets["validation_per_quarter"] - reads["validation"]["this_quarter"])
        return {
            "market": market,
            "quarter": quarter,
            "data_grade": self._grade(),
            "windows_hash": mhash,
            "windows_frozen": frozen,
            "trials": {"rows": n_rows, "total_evals": total, "by_track_family": by_tf},
            "reads": reads,
            "remaining": {"validation_this_quarter": min(v_q_left, v_life_left),
                          "validation_lifetime": v_life_left,
                          "sealed_lifetime": max(0, budgets["sealed_lifetime"] - reads["sealed"]["total"])},
            "banned_clusters": len(banned),
            "banned_cluster_ids": banned,
            "audit": {"id_gaps": gaps},
        }

    def register_spec(self, name: str, version: str, sha256: str, body: str) -> None:
        """Freeze a spec: insert ``(name, version, sha256, body)`` into the insert-only ``specs`` table.

        Re-registering the identical ``sha256`` and ``body`` is a no-op; a different ``sha256`` or ``body`` under
        the same ``(name, version)`` raises ``SpecConflict`` (a changed spec needs a new version). ``sha256`` is a
        lowercase 64-hex digest supplied by the caller (the ledger does not know what it covers). Verifies every
        frozen market's windows first (``WindowsChanged``).
        """
        _check_text(name, "spec name", max_len=128)
        _check_text(version, "spec version", max_len=128)
        if not isinstance(sha256, str) or not _SHA256_HEX.match(sha256):
            raise ValueError(f"sha256 must be 64 lowercase hex characters, got {sha256!r}")
        if not isinstance(body, str) or not body or len(body) > MAX_SPEC_BODY:
            raise ValueError(f"body must be a non-empty string of at most {MAX_SPEC_BODY} characters")
        with closing(self._connect()) as con:
            self._windows(con, None, require_frozen=False)
            with _immediate(con):
                row = con.execute("SELECT sha256, body FROM specs WHERE name = ? AND version = ?",
                                  (name, version)).fetchone()
                if row is not None:
                    if row[0] == sha256 and row[1] == body:
                        return None
                    what = "sha256" if row[0] != sha256 else "body"
                    raise SpecConflict(f"spec {name}/{version} is already registered with a different {what} "
                                       f"(registered sha256 {row[0][:12]}, given {sha256[:12]})")
                con.execute("INSERT INTO specs (name, version, sha256, body, ts) VALUES (?, ?, ?, ?, ?)",
                            (name, version, sha256, body, _iso(self._now())))
        log.info("spec %s/%s registered: sha256=%s", name, version, sha256)
        return None

    # ---------------------------------------------------------------------------------- monitoring (no budget)
    # 2026-11-28 owner decision: a frozen forward list may be *watched* weekly before its judgment. A watch is not a
    # read: it never closes, never passes, never bans, and leaves the sealed budget untouched; the judgment is still
    # one sealed read. Both the grant and every watch are rows of the insert-only ``specs`` table (no schema change),
    # and a watch row is committed before any data is returned.
    MONITOR_MIN_GAP_DAYS = 6

    def grant_monitor(self, market: str, spec_hash: str, decision: str) -> None:
        """Record the owner's grant to watch ``spec_hash``'s sealed window (idempotent for the same text)."""
        _check_market(market)
        _check_text(decision, "decision", max_len=2000)
        body = json.dumps({"market": market, "spec_hash": spec_hash, "decision": decision}, sort_keys=True)
        self.register_spec(f"monitor_grant_{market}", spec_hash,
                           hashlib.sha256(body.encode("utf-8")).hexdigest(), body)

    def monitor_slice(self, panel: Any, market: str, spec_hash: str, purpose: str, *,
                      warmup_days: int = MAX_WARMUP_DAYS) -> WindowSlice:
        """Rows ``[sealed start - warmup_days, min(panel end, sealed end)]`` of ``panel`` for a granted watch.

        Refused (``LedgerError``) without a grant, within ``MONITOR_MIN_GAP_DAYS`` of the previous watch of the same
        spec, or when the panel has no row inside the sealed window. The watch row (``monitor_<market>`` /
        ``<spec_hash>@<ts>``, body: purpose, range, panel snapshot) is committed before the slice is returned.
        """
        _check_market(market)
        _check_text(purpose, "purpose", max_len=2000)
        if type(warmup_days) is not int or not 0 <= warmup_days <= MAX_WARMUP_DAYS:
            raise ValueError(f"warmup_days must be an int in [0, {MAX_WARMUP_DAYS}]")
        src = _as_day_array(getattr(panel, "dates", None), "panel")
        with closing(self._connect()) as con:
            wd, _, mhash = self._windows(con, market, require_frozen=True)
            if con.execute("SELECT 1 FROM specs WHERE name = ? AND version = ?",
                           (f"monitor_grant_{market}", spec_hash)).fetchone() is None:
                raise LedgerError(f"no monitor grant for {market}/{spec_hash[:12]}")
            s0, s1 = window_bounds(wd, market, "sealed")
            if src.size == 0 or src.max() < s0:
                raise LedgerError("panel has no row inside the sealed window")
            end = min(src.max(), s1)
            start = s0 - np.timedelta64(warmup_days, "D")
            sliced = self._checked_slice(panel, start, end, "sealed", s0)
            sliced = _with_eval_range(sliced, s0, end)
            now = self._now()
            with _immediate(con):
                prev = con.execute("SELECT ts FROM specs WHERE name = ? AND version LIKE ? ORDER BY ts DESC LIMIT 1",
                                   (f"monitor_{market}", f"{spec_hash}@%")).fetchone()
                if prev is not None and _dt.datetime.fromisoformat(prev[0]) > \
                        now - _dt.timedelta(days=self.MONITOR_MIN_GAP_DAYS):
                    raise LedgerError(f"previous watch {prev[0]} is less than {self.MONITOR_MIN_GAP_DAYS} days ago")
                ts = _iso(now)
                body = json.dumps({"market": market, "spec_hash": spec_hash, "purpose": purpose,
                                   "warmup_start": str(start), "eval_start": str(s0), "eval_end": str(end),
                                   "snapshot_id": str(getattr(panel, "snapshot_id", "")), "windows_hash": mhash},
                                  sort_keys=True)
                con.execute("INSERT INTO specs (name, version, sha256, body, ts) VALUES (?, ?, ?, ?, ?)",
                            (f"monitor_{market}", f"{spec_hash}@{ts}",
                             hashlib.sha256(body.encode("utf-8")).hexdigest(), body, ts))
        log.info("monitor watch: market=%s spec=%s range=%s..%s", market, spec_hash[:12], s0, end)
        return WindowSlice(panel=sliced, market=market, window="sealed", eval_start=s0, eval_end=end,
                           warmup_start=start, read_id=None, include_selection=False)

    def monitor_watches(self, market: str, spec_hash: str) -> list[dict]:
        """Every recorded watch of ``spec_hash`` (oldest first)."""
        _check_market(market)
        with closing(self._connect()) as con:
            self._windows(con, market, require_frozen=False)
            rows = con.execute("SELECT version, body, ts FROM specs WHERE name = ? AND version LIKE ? ORDER BY ts",
                               (f"monitor_{market}", f"{spec_hash}@%")).fetchall()
        return [{"version": v, "ts": t, **json.loads(b)} for v, b, t in rows]

    def get_spec(self, name: str, version: str) -> dict | None:
        """Return ``{name, version, sha256, body, ts}`` of a registered spec, or ``None``."""
        _check_text(name, "spec name", max_len=128)
        _check_text(version, "spec version", max_len=128)
        with closing(self._connect()) as con:
            self._windows(con, None, require_frozen=False)
            row = con.execute("SELECT name, version, sha256, body, ts FROM specs WHERE name = ? AND version = ?",
                              (name, version)).fetchone()
        if row is None:
            return None
        return dict(zip(("name", "version", "sha256", "body", "ts"), row))

    def reads_for_spec(self, market: str, spec_hash: str, window: str | None = None) -> list[dict]:
        """Read-only list of the reads charged for ``spec_hash`` in ``market`` (optionally one ``window``), in id
        order. Each dict: ``id, ts, quarter, window, spec_hash, purpose, clusters, data_grade, windows_hash,
        released_ts, released_range (dict|None), closed_ts, passed (bool|None), result (dict|None), code_commit,
        snapshot_id, result_clusters``. The nonce is not returned."""
        _check_market(market)
        _check_text(spec_hash, "spec_hash")
        if window is not None and window not in READ_WINDOWS:
            raise ValueError(f"window must be None or one of {READ_WINDOWS}, got {window!r}")
        with closing(self._connect()) as con:
            self._windows(con, market, require_frozen=False)
            con.row_factory = sqlite3.Row
            try:
                sql = "SELECT * FROM reads WHERE market = ? AND spec_hash = ?"
                params: tuple = (market, spec_hash)
                if window is not None:
                    sql += ' AND "window" = ?'
                    params += (window,)
                rows = con.execute(sql + " ORDER BY id", params).fetchall()
            finally:
                con.row_factory = None

        def _loads(v: str | None) -> Any:
            return None if v is None else json.loads(v)

        return [{"id": r["id"], "ts": r["ts"], "quarter": r["quarter"], "window": r["window"],
                 "spec_hash": r["spec_hash"], "purpose": r["purpose"], "clusters": json.loads(r["clusters_json"]),
                 "data_grade": r["data_grade"], "windows_hash": r["windows_hash"], "released_ts": r["released_ts"],
                 "released_range": _loads(r["released_range"]), "closed_ts": r["closed_ts"],
                 "passed": None if r["passed"] is None else bool(r["passed"]), "result": _loads(r["result_json"]),
                 "code_commit": r["code_commit"], "snapshot_id": r["snapshot_id"],
                 "result_clusters": _loads(r["result_clusters_json"])} for r in rows]


# ----------------------------------------------------------------------------- module-level API (labcfg defaults)
def freeze_windows(market: str) -> str:
    """``Ledger().freeze_windows(market)`` on the default ledger and windows file."""
    return Ledger().freeze_windows(market)


def record_trials(market: str, track: str, family: str, spec_hash: str, n_evals: int, window: str = "selection",
                  note: str = "") -> int:
    """``Ledger().record_trials(...)`` on the default ledger."""
    return Ledger().record_trials(market, track, family, spec_hash, n_evals, window=window, note=note)


def authorize_read(market: str, window: str, spec_hash: str, purpose: str, clusters: Iterable[str] = ()) -> ReadToken:
    """``Ledger().authorize_read(...)`` on the default ledger."""
    return Ledger().authorize_read(market, window, spec_hash, purpose, clusters)


def window_slice(panel: Any, market: str, window: str, token: ReadToken | None = None, *,
                 warmup_days: int = DEFAULT_WARMUP_DAYS, include_selection: bool = False) -> WindowSlice:
    """``Ledger().window_slice(...)`` on the default ledger (slicer: ``lab.panel.slice_panel``)."""
    return Ledger().window_slice(panel, market, window, token, warmup_days=warmup_days,
                                 include_selection=include_selection)


def selection_panel(panel: Any, market: str) -> Any:
    """``Ledger().selection_panel(panel, market)`` on the default ledger."""
    return Ledger().selection_panel(panel, market)


def register_spec(name: str, version: str, sha256: str, body: str) -> None:
    """``Ledger().register_spec(...)`` on the default ledger (insert-only)."""
    return Ledger().register_spec(name, version, sha256, body)


def get_spec(name: str, version: str) -> dict | None:
    """``Ledger().get_spec(...)`` on the default ledger."""
    return Ledger().get_spec(name, version)


def reads_for_spec(market: str, spec_hash: str, window: str | None = None) -> list[dict]:
    """``Ledger().reads_for_spec(...)`` on the default ledger (read-only)."""
    return Ledger().reads_for_spec(market, spec_hash, window)


def record_result(token: ReadToken, result_dict: Mapping[str, Any], passed: bool, clusters: Iterable[str] = (), *,
                  code_commit: str, snapshot_id: str) -> int:
    """``Ledger().record_result(...)`` on the default ledger."""
    return Ledger().record_result(token, result_dict, passed, clusters, code_commit=code_commit,
                                  snapshot_id=snapshot_id)


def sweep_unclosed(max_age_hours: float, market: str | None = None) -> int:
    """``Ledger().sweep_unclosed(...)`` on the default ledger (append-only)."""
    return Ledger().sweep_unclosed(max_age_hours, market)


def counts(market: str) -> dict:
    """``Ledger().counts(market)`` on the default ledger."""
    return Ledger().counts(market)
