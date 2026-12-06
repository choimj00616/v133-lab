#!/usr/bin/env python3
"""V133 indicator feeder (d159026) for the paper-trading arena.

Runs the user's V133 ``server/ind_local`` indicator modules on **public Bybit
market data** and publishes the resulting directional votes as
``state/v133_signals.json`` for the ``v133_ext`` strategy family of the arena
(``v133_bridge.py``).

zones/structure: prism, bb_multi, ult_cloud, ult_cluster, ult_ltzone, liner,
echo, key_levels, ult_beam, pandora, ob_walls
(data-type, group 3): liq, bubble, vp, delta, cvd  -- fed by ``feedrec.py``
(liquidations + taker flow of today) and ``flowbackfill.py`` (official trade
archive of the finished days); see ``g3_adapter.py`` for the wiring.

Safety: this process only reads public market data and writes one JSON file.
No API keys, no exchange account, no order path anywhere in this module.

Klines
------
A small persistent cache under ``data/v133_klines/<tf>/<SYMBOL>.parquet`` holds
closed native bars (1,5,15,60,240,D).  Every cycle only the bars that closed
since the last cycle are appended (a full page is re-fetched on gaps/startup),
so steady-state traffic is ~1 request per symbol per due timeframe.

Signals
-------
Every indicator extractor turns an indicator payload into timestamped votes
``{src, side, w, ttl, why}``; a vote stays alive for ``ttl`` seconds after its
bar/marker time and is pruned afterwards.  Each cycle the live votes of a
symbol are summed per source into ``votes`` and the net sign becomes the feed
entry (``side``/``conf``/``ttl_sec`` plus the per-source ``votes`` map so
strategies can subscribe to a subset of sources).
"""
import argparse
import json
import logging
import logging.handlers
import os
import signal
import sys
import threading
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import config

REPO_SERVER = os.environ.get("V133_REPO_SERVER", "/opt/v133/v133_repo/server")
if REPO_SERVER not in sys.path:
    sys.path.insert(0, REPO_SERVER)
# E15: the indicator code lives in the read-only V133 checkout.  The feeder was
# written against commit d159026; ``check_dependency()`` (called from main before
# anything is rebound) verifies the modules / functions it relies on and the
# checkout's commit.  A missing checkout fails here with a clear message instead
# of a bare ``ModuleNotFoundError``.
EXPECTED_REPO_COMMIT = os.environ.get("V133_REPO_COMMIT", "d159026")

try:
    import ind_local                                     # noqa: E402,F401
    import g3_adapter                                     # noqa: E402
    from ind_local import g1_common as C1                 # noqa: E402
    from ind_local import _common as C0                   # noqa: E402
    from ind_local.registry_g1 import REGISTRY as G1      # noqa: E402
    from ind_local.registry_g2 import REGISTRY as G2      # noqa: E402
    from ind_local.registry_g3 import REGISTRY as G3      # noqa: E402
except ImportError as _exc:                               # pragma: no cover - environment error
    raise ImportError(
        "v133_feeder: cannot import the V133 indicator modules (server/ind_local) from "
        "V133_REPO_SERVER=%s (expected commit %s). Is the read-only V133 checkout present? "
        "Original error: %r" % (REPO_SERVER, EXPECTED_REPO_COMMIT, _exc)) from _exc

log = logging.getLogger("v133_feeder")

# ------------------------------------------------------------------ settings
FEED_PATH = os.environ.get("V133_SIGNAL_FEED", os.path.join(config.STATE, "v133_signals.json"))
STATUS_PATH = os.path.join(config.STATE, "v133_feeder_status.json")
HISTORY_PATH = os.path.join(config.STATE, "v133_signal_history.jsonl")
HISTORY_KEEP_H = float(os.environ.get("V133_HISTORY_KEEP_H", "72"))
KLINE_DIR = os.environ.get("V133_KLINE_DIR", os.path.join(config.DATA, "v133_klines"))
UNIVERSE_PATH = os.path.join(config.STATE, "universe.json")

BYBIT = "https://api.bybit.com"
UA = {"User-Agent": "Mozilla/5.0 v133-evo-feeder"}
TF_MS = {"1": 60_000, "5": 300_000, "15": 900_000, "60": 3_600_000, "240": 14_400_000,
         "D": 86_400_000, "W": 604_800_000}
SRC = {"1": "1", "3": "1", "5": "5", "15": "15", "30": "15", "60": "60", "120": "60",
       "240": "240", "360": "60", "720": "240", "D": "D", "W": "D", "3D": "D"}
COLS = ["t", "o", "h", "l", "c", "v", "turnover"]

# bars kept per native timeframe
DEPTH = {"1": 3000, "5": 8000, "15": 8000, "60": 4000, "240": 2000, "D": 1500}
CYCLE_SEC = float(os.environ.get("V133_FEEDER_CYCLE", "60"))
REST_GAP = float(os.environ.get("V133_REST_GAP", "0.055"))     # seconds between REST calls (~18/s, Bybit allows 600/5s)
FETCH_WORKERS = int(os.environ.get("V133_FETCH_WORKERS", "8"))
IND_WORKERS = int(os.environ.get("V133_IND_WORKERS", "4"))
MAX_BAR_RETRY = 3        # how often an all-indicators-failed bar is retried
FLUSH_SEC = 600.0
WALLS_SEC = 600.0
MAX_TTL = 3600.0
MIN_TTL = 90.0
ENTRY_MIN_TTL = 75.0
MIN_NET = 0.45          # |net vote| needed before a feed entry is written
MAX_TTL_FEED = 900.0    # a feed entry never outlives this (arena re-enters only while it lives)
CONTEXT_W = 0.6         # slow context votes count this much in the net
CONTEXT_KINDS = {"echo", "ult_cloud", "key_levels"}
PRISM_SYMS = {"BTCUSDT", "ETHUSDT", "SOLUSDT"}
BTC_ONLY = {"BTCUSDT"}
LIQ_MIN_USD = 20_000.0   # a cascade smaller than this is noise even if it dwarfs the symbol's usual bar

# Vote timing version written into the feed doc and every history line (``vt``).
# vt missing / 1 (before 2026-11-21): vote t0 = wall-clock detection time, re-stamped
#   every cycle the marker was still inside the extractor window; signal ``ts`` =
#   cycle start.
# vt 2: vote t0 = close time of the marker's own bar (bubble: first-fill time,
#   ob_walls: detection time - it is a live book snapshot), expiry = t0 + ttl,
#   one vote per (source, resolution, marker bar); signal ``ts`` = publish time.
VOTE_TIME_VERSION = 2
# Monday 00:00 UTC alignment of weekly bars (epoch day 0 is a Thursday) - the
# same offset ``g1_common.resample`` uses to build "W" from daily bars.
W_OFFSET_MS = 4 * 86_400_000
# a fetched bar counts as closed only when bar end + grace <= exchange time (E8)
CLOSE_GRACE_MS = int(os.environ.get("V133_CLOSE_GRACE_MS", "2000"))
SKEW_WARN_MS = 2000
# flow indicators read feedrec's parquet files, which lag the wall clock (E5)
FLOW_INDS = {"liq", "bubble", "vp", "delta", "cvd"}
FLOW_SETTLE_MAX_SEC = float(os.environ.get("V133_FLOW_SETTLE_MAX", "180"))
FEEDREC_STATUS_PATH = os.path.join(config.STATE, "feedrec_status.json")
HISTORY_PRUNE_SEC = 3600.0
DEGRADED_STREAK = 5      # consecutive failures before an indicator is listed as degraded
ROUTINE_COUNTERS = {"votes_expired_on_arrival", "bar_not_in_store", "flow_settle_timeout"}

# (resolution, indicator id) schedule: an indicator is recomputed for a symbol
# only when a bar of that resolution has closed since the previous cycle.
#
# Group-3 (v3 data-type) indicators added 2026-11-14: liq / bubble / delta / cvd
# read the public liquidation + taker-flow recorders (feedrec.py), vp the volume
# profile of the same flow data.  They all support every resolution the site
# offers; the schedule keeps the cheap 5m cadence for all symbols and a slow 15m
# pass for the two structural ones (bubble clusters, value area).
SCHEDULE = {
    "5":  ["prism", "ult_beam", "bb_multi", "echo", "key_levels", "liner", "ult_cluster",
           "liq", "bubble", "vp", "delta", "cvd", "atropos", "alt_hexagon"],
    "15": ["prism", "bb_multi", "echo", "key_levels", "ult_cloud", "ult_cluster",
           "bubble", "vp"],
    "60": ["echo", "key_levels", "ult_cloud", "bb_multi"],
    "240": ["prism", "key_levels", "ult_cloud"],
    "D":  ["echo", "key_levels", "ult_cloud", "ult_ltzone"],
    "W":  ["ult_ltzone"],
    "1":  ["pandora", "panterra"],       # BTC only
}


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"), default=float)
    os.replace(tmp, path)


# ------------------------------------------------------------ dependency (E15)
# attributes g3_adapter rebinds / the feeder calls; assigning to a missing one
# would silently create a new attribute nobody reads, so check them first.
_DEP_ATTRS = {                    # superset of g3_adapter._bind's _require lists
    "_common": ("load_bars", "LM", "STORE_DIR", "to_full", "to_base"),
    "g1_common": ("resample", "decode_series", "SRC", "TF_MS"),
    "g3lib_common": ("CACHE", "LIQ_DIR", "FLOW_WS_DIR", "_alive", "spawn_worker"),
    "g3lib_flow": ("FLOW_DIR", "load_ws", "exact_cover", "archive_days_cached", "load_minutes"),
}


def repo_commit(repo_server=None):
    """Commit sha of the V133 checkout read from its .git files (no git binary); None if unknown."""
    root = os.path.dirname(os.path.abspath(repo_server or REPO_SERVER))
    git = os.path.join(root, ".git")
    try:
        if os.path.isfile(git):                       # worktree: "gitdir: <path>"
            with open(git, encoding="utf-8") as f:
                git = f.read().split(":", 1)[1].strip()
        with open(os.path.join(git, "HEAD"), encoding="utf-8") as f:
            head = f.read().strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(":", 1)[1].strip()
        p = os.path.join(git, *ref.split("/"))
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return f.read().strip()
        with open(os.path.join(git, "packed-refs"), encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(" ")
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0]
    except (OSError, IndexError):
        return None
    return None


def check_dependency(modules=None, commit=None):
    """-> {"ok", "problems", "warnings", "commit", "commit_ok"}.

    ``problems`` (missing helper modules / attributes the feeder and g3_adapter
    rebind or call) are fatal.  A registry that dropped an indicator (the
    registries swallow import errors) or a commit mismatch is a warning: the
    feeder still runs and the status file lists it."""
    import importlib
    problems = []
    for mod_name, attrs in _DEP_ATTRS.items():
        try:
            mod = importlib.import_module("ind_local." + mod_name)
        except Exception as exc:                                  # noqa: BLE001
            problems.append("ind_local.%s import failed: %r" % (mod_name, exc))
            continue
        for a in attrs:
            if not hasattr(mod, a):
                problems.append("ind_local.%s.%s missing" % (mod_name, a))
    warnings = []
    mods = MODULES if modules is None else modules
    need = sorted({i for inds in SCHEDULE.values() for i in inds} | {"ob_walls"})
    for ind in need:
        m = mods.get(ind)
        if m is None:
            warnings.append("indicator %s not in the registries (no votes from it)" % ind)
        elif not callable(getattr(m, "compute", None)) or not hasattr(m, "RES"):
            warnings.append("indicator %s lacks compute()/RES (no votes from it)" % ind)
    if commit is None:
        commit = repo_commit()
    commit_ok = bool(commit) and str(commit).startswith(EXPECTED_REPO_COMMIT)
    return {"ok": not problems, "problems": problems, "warnings": warnings, "commit": commit, "commit_ok": commit_ok,
            "expected_commit": EXPECTED_REPO_COMMIT, "repo": REPO_SERVER}


def assert_dependency():
    dep = check_dependency()
    if dep["problems"]:
        raise SystemExit("v133_feeder: V133 checkout %s is not usable: %s"
                         % (REPO_SERVER, "; ".join(dep["problems"])))
    for w in dep.get("warnings") or ():
        log.warning("v133_feeder: %s", w)
    if not dep["commit_ok"]:
        msg = ("v133_feeder: V133 checkout commit %s != expected %s (indicator behaviour may differ)"
               % (dep["commit"], EXPECTED_REPO_COMMIT))
        if os.environ.get("V133_REPO_STRICT") == "1":
            raise SystemExit(msg)
        log.warning("%s", msg)
    return dep


# --------------------------------------------------------------- clock (E8)
CLOCK = {"skew_ms": None, "samples": 0, "warned": False}
_CLOCK_LOCK = threading.Lock()


def note_server_time(srv_ms, t_req_ms, t_resp_ms):
    """Track exchange-minus-local clock offset from the REST responses' ``time`` field."""
    try:
        srv = float(srv_ms)
    except (TypeError, ValueError):
        return
    if srv <= 0:
        return
    skew = srv - (t_req_ms + t_resp_ms) / 2.0
    with _CLOCK_LOCK:
        old = CLOCK["skew_ms"]
        CLOCK["skew_ms"] = skew if old is None else 0.8 * old + 0.2 * skew
        CLOCK["samples"] += 1
        if abs(CLOCK["skew_ms"]) > SKEW_WARN_MS and CLOCK["samples"] >= 5 and not CLOCK["warned"]:
            CLOCK["warned"] = True
            log.warning("local clock differs from the exchange by %.0f ms", CLOCK["skew_ms"])


def safe_now_ms(local_ms=None):
    """The earlier of local time and estimated exchange time (a fast local clock must not close bars early)."""
    local_ms = int(time.time() * 1000) if local_ms is None else int(local_ms)
    sk = CLOCK.get("skew_ms")
    if sk is None:
        return local_ms
    return int(min(local_ms, local_ms + sk))


def period_start(res, ms):
    p = TF_MS[res]
    off = W_OFFSET_MS if res == "W" else 0
    return (int(ms) - off) // p * p + off


def last_closed_bar(res, now_ms):
    """Open time of the newest bar of ``res`` that has closed at ``now_ms`` (W: Monday weeks)."""
    return period_start(res, now_ms) - TF_MS[res]


# --------------------------------------------------------------- REST / klines
class Rate:
    def __init__(self, gap):
        self.gap, self.lock, self.last = gap, threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            dt = self.last + self.gap - time.time()
            if dt > 0:
                time.sleep(dt)
            self.last = time.time()


RATE = Rate(REST_GAP)


def rest(path, params, timeout=15, tries=3, meta=None):
    qs = "&".join("%s=%s" % (k, v) for k, v in params.items() if v is not None)
    url = "%s%s?%s" % (BYBIT, path, qs)
    for k in range(tries):
        RATE.wait()
        try:
            req = urllib.request.Request(url, headers=UA)
            t_req = time.time() * 1000.0
            d = json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode())
            t_resp = time.time() * 1000.0
            if d.get("time") is not None:
                note_server_time(d.get("time"), t_req, t_resp)
                if meta is not None:
                    meta["server_ms"] = float(d.get("time"))
            if d.get("retCode") == 0:
                return d.get("result")
            if d.get("retCode") in (10006, 10018, 10002):        # rate limited
                time.sleep(1.2 * (k + 1))
                continue
            log.warning("REST retCode %s on %s", d.get("retCode"), path)
            return None
        except Exception as exc:                                  # noqa: BLE001
            if k == tries - 1:
                log.warning("REST failed %s: %r", path, exc)
            time.sleep(0.6 * (k + 1))
    return None


def fetch_page(full, tf, limit=1000, end=None, meta=None):
    r = rest("/v5/market/kline", {"category": "linear", "symbol": full, "interval": tf,
                                  "limit": limit, "end": end}, meta=meta)
    rows = (r or {}).get("list") or []
    if not rows:
        return None
    a = np.array([[int(x[0])] + [float(v) for v in x[1:7]] for x in rows], dtype="float64")
    a = a[np.argsort(a[:, 0])]
    return a


def closed_rows(page, period, now_ms, server_ms=None):
    """Rows of a kline page whose bar has really closed (E8).

    The cut-off is the earlier of the local clock and the exchange time of this
    very response, minus ``CLOSE_GRACE_MS``: Bybit always returns the forming
    bar as the newest row, and a fast local clock must not let it through."""
    if page is None or not len(page):
        return page
    cut = safe_now_ms(now_ms)
    if server_ms:
        cut = min(cut, int(server_ms))
    cut -= CLOSE_GRACE_MS
    return page[page[:, 0] + period <= cut]


class KlineStore:
    """Closed native bars per (symbol, tf), persisted as parquet."""

    def __init__(self, depth=None):
        self.depth = dict(depth or DEPTH)
        self.bars = {}          # (full, tf) -> DataFrame
        self.lock = threading.Lock()
        self.dirty = set()
        os.makedirs(KLINE_DIR, exist_ok=True)

    # -- persistence
    def _path(self, full, tf):
        return os.path.join(KLINE_DIR, tf, "%s.parquet" % full)

    def load(self, full, tf):
        p = self._path(full, tf)
        if not os.path.exists(p):
            return None
        try:
            df = pd.read_parquet(p)
            if not len(df):
                return None
            df = df[COLS].astype({"t": "int64"})
            return df.reset_index(drop=True)
        except Exception as exc:                                  # noqa: BLE001
            log.warning("cache read failed %s %s: %r", full, tf, exc)
            return None

    def flush(self):
        items = list(self.dirty)
        self.dirty.clear()
        for full, tf in items:
            df = self.bars.get((full, tf))
            if df is None or not len(df):
                continue
            p = self._path(full, tf)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = p + ".tmp"
            try:
                df.to_parquet(tmp, index=False)
                os.replace(tmp, p)
            except Exception as exc:                              # noqa: BLE001
                log.warning("cache write failed %s %s: %r", full, tf, exc)

    # -- access
    def get(self, full, tf):
        return self.bars.get((full, tf))

    def _put(self, full, tf, df):
        self.bars[(full, tf)] = df
        self.dirty.add((full, tf))

    @staticmethod
    def _merge(old, new, depth):
        o = None if old is None or not len(old) else np.asarray(getattr(old, "values", old))
        n = None if new is None or not len(new) else np.asarray(getattr(new, "values", new))
        if o is None:
            df = n
        elif n is None:
            df = o
        else:
            df = np.concatenate([o, n], axis=0)
        if df is None or not len(df):
            return pd.DataFrame(columns=COLS).astype({"t": "int64"})
        t = df[:, 0].astype("int64")
        order = np.argsort(t, kind="stable")
        t = t[order]
        keep = np.ones(len(t), dtype=bool)
        keep[:-1] = t[:-1] != t[1:]                              # last write wins on duplicates
        df = df[order][keep]
        if len(df) > depth:
            df = df[-depth:]
        return pd.DataFrame(df, columns=COLS).astype({"t": "int64"}).reset_index(drop=True)

    def refresh(self, full, tf, now_ms):
        """Bring (symbol, tf) up to date; returns True when new bars arrived."""
        old = self.bars.get((full, tf))
        if old is None:
            old = self.load(full, tf)
            if old is not None:
                self.bars[(full, tf)] = old
        depth = self.depth.get(tf, 1000)
        period = TF_MS[tf]
        last_closed = last_closed_bar(tf, safe_now_ms(now_ms))

        if old is None or not len(old):
            rows, end, nbars = [], None, 0
            srv = None
            while nbars < depth:
                lim = min(1000, depth - nbars)
                meta = {}
                page = fetch_page(full, tf, lim, end, meta=meta)
                if srv is None:
                    srv = meta.get("server_ms")
                if page is None or not len(page):
                    break
                rows.append(page)
                nbars += len(page)
                end = int(page[0, 0]) - 1
                if len(page) < lim:
                    break
            if not rows:
                return False
            a = np.concatenate(rows[::-1], axis=0) if len(rows) > 1 else rows[0]
            a = closed_rows(a, period, now_ms, srv)
            if not len(a):
                return False
            self._put(full, tf, self._merge(None, a, depth))
            return True

        last = int(old.t.iloc[-1])
        if last >= last_closed:
            return False
        need = int((last_closed - last) // period)               # bars missing incl. the new one
        pages, end = [old.values], None
        want = min(1000, max(need + 2, 3))
        meta = {}
        page = fetch_page(full, tf, want, end, meta=meta)
        if page is None:
            return False
        page = closed_rows(page, period, now_ms, meta.get("server_ms"))
        if not len(page):
            return False
        got_oldest = int(page[0, 0])
        if got_oldest > last + period:          # (review fix 5: was "> last + 1.5 periods and need > 1000",
                                                 # which left a one-bar hole at exactly 1000 missing bars)
            # long outage: walk back to reconnect the series (bounded)
            for _ in range(8):
                page2 = fetch_page(full, tf, 1000, got_oldest - 1)
                if page2 is None or not len(page2):
                    break
                pages.append(closed_rows(page2, period, now_ms, meta.get("server_ms")))
                got2 = int(page2[0, 0])
                if got2 <= last + period:
                    break
                got_oldest = got2
            # (bug fix) the walked-back pages used to be collected and then dropped
            page = np.concatenate([p for p in pages[1:] if p is not None and len(p)] + [page], axis=0)
        merged = self._merge(old, page, depth)
        if len(merged) and int(merged.t.iloc[-1]) > last:
            self._put(full, tf, merged)
            return True
        return False


class Loader:
    """ind_local loader callable: (symbol, res-or-native-tf, end_ms) -> closed bars."""

    def __init__(self, store):
        self.store = store

    def __call__(self, full, res, end_ms=None):
        # E14: every resolution of SRC is served (3/30/120/360/720/3D used to come
        # back empty because only TF_MS keys were accepted); g1_common.resample
        # keeps complete buckets only and builds Monday-aligned weeks.
        src = SRC.get(res)
        if src is None:
            return pd.DataFrame(columns=COLS).astype({"t": "int64"})
        df = self.store.get(full, src)
        if df is None or not len(df):
            return pd.DataFrame(columns=COLS).astype({"t": "int64"})
        if src != res:
            df = C1.resample(df, res)
        if end_ms is not None:
            df = df[df.t <= end_ms]
        return df.reset_index(drop=True)


# --------------------------------------------------------------- extractors
# Each extractor: (payload, bars(DataFrame of the chart res), res) -> [vote]
# vote = {"src": str, "side": +1/-1, "w": 0..1, "ttl": seconds, "why": str}

def _tf_sec(res):
    return TF_MS.get(res, 900_000) / 1000.0


def _recent_markers(p, bars, res, nbars):
    """Markers whose bar time is within the last `nbars` closed bars."""
    if not len(bars):
        return []
    last = int(bars.t.iloc[-1]) // 1000
    lo = last - nbars * _tf_sec(res)
    # markers dated after the last closed bar are not events of that bar (e.g.
    # alt_hexagon adds a ``<side>_in`` copy at +1200 s); they used to win the
    # "newest marker" pick and keep one event alive for ~7 extra cycles.
    mk = [m for m in (p.get("markers") or []) if isinstance(m, dict)
          and lo <= float(m.get("time") or 0) <= last]
    mk.sort(key=lambda m: (m.get("time") or 0, m.get("plot") or ""))
    return mk


def _mk_ms(m):
    """Marker bar open time in ms (markers carry unix seconds of their bar)."""
    return int(float(m.get("time") or 0) * 1000)


def _zone_k(plot):
    if plot and plot[0] == "z" and plot[1:2].isdigit():
        try:
            k = int(plot[1])
            if plot[2:3].isdigit():
                k = int(plot[1:3])
            return k
        except ValueError:
            return 0
    return 0


def ex_prism(p, bars, res):
    out = []
    st = _tf_sec(res)
    mk = _recent_markers(p, bars, res, 3)
    if not mk:
        return out
    newest = max(float(m["time"]) for m in mk)
    for m in [m for m in mk if float(m["time"]) == newest]:
        plot = str(m.get("plot") or "")
        if plot == "spike":
            continue
        if "sup" in plot:
            side = 1
        elif "res" in plot:
            side = -1
        else:
            continue
        k = _zone_k(plot)
        w = 0.42 if plot.endswith("_near") else 0.55
        if 0 < k <= 4:
            w += 0.10
        out.append({"src": "prism", "tb": _mk_ms(m), "side": side, "w": round(min(0.75, w), 3),
                    "ttl": min(1800.0, 3.0 * st), "why": "%s@%s" % (plot, res)})
    return out


def ex_ult_beam(p, bars, res):
    out = []
    st = _tf_sec(res)
    mk = _recent_markers(p, bars, res, 3)
    if not mk:
        return out
    newest = max(float(m["time"]) for m in mk)
    for m in [m for m in mk if float(m["time"]) == newest]:
        plot = m.get("plot")
        side = 1 if plot == "blue" else -1 if plot == "yellow" else 0
        if side:
            out.append({"src": "ult_beam", "tb": _mk_ms(m), "side": side, "w": 0.55,
                        "ttl": min(1200.0, 2.5 * st), "why": "%s@%s" % (plot, res)})
    return out


def ex_pandora(p, bars, res):
    out = []
    st = _tf_sec(res)
    mk = _recent_markers(p, bars, res, 3)
    if not mk:
        return out
    newest = max(float(m["time"]) for m in mk)
    for m in [m for m in mk if float(m["time"]) == newest]:
        plot = m.get("plot")
        side = 1 if plot == "buy" else -1 if plot == "sell" else 0
        if side:
            out.append({"src": "pandora", "tb": _mk_ms(m), "side": side, "w": 0.6,
                        "ttl": min(900.0, 3.0 * st), "why": "%s@%s" % (plot, res)})
    return out


def ex_liner(p, bars, res):
    out = []
    st = _tf_sec(res)
    mk = _recent_markers(p, bars, res, 3)
    if not mk:
        return out
    newest = max(float(m["time"]) for m in mk)
    for m in [m for m in mk if float(m["time"]) == newest]:
        plot = str(m.get("plot") or "")
        tier = 1
        if len(plot) > 5 and plot[-1].isdigit():
            tier = int(plot[-1])
        if plot.startswith("hit_s"):
            side, w = 1, 0.52 - 0.04 * (tier - 1)
        elif plot.startswith("hit_r"):
            side, w = -1, 0.52 - 0.04 * (tier - 1)
        else:
            continue
        out.append({"src": "liner", "tb": _mk_ms(m), "side": side, "w": round(max(0.3, w), 3),
                    "ttl": min(900.0, 3.0 * st), "why": "%s@%s" % (plot, res)})
    return out


def ex_ult_cluster(p, bars, res):
    out = []
    st = _tf_sec(res)
    plot_side = {"fs": 1, "ss": 1, "fr": -1, "sr": -1}
    mk = _recent_markers(p, bars, res, 4)
    if not mk:
        return out
    newest = max(float(m["time"]) for m in mk)
    for m in [m for m in mk if float(m["time"]) == newest]:
        plot = str(m.get("plot") or "")
        side = plot_side.get(plot)
        if not side:
            continue
        w = 0.6 if plot in ("fs", "fr") else 0.46
        out.append({"src": "ult_cluster", "tb": _mk_ms(m), "side": side, "w": w,
                    "ttl": min(1200.0, 3.0 * st), "why": "%s@%s" % (plot, res)})
    return out


def ex_ult_ltzone(p, bars, res):
    out = []
    st = _tf_sec(res)
    mk = _recent_markers(p, bars, res, 4)
    if not mk:
        return out
    newest = max(float(m["time"]) for m in mk)
    for m in [m for m in mk if float(m["time"]) == newest]:
        plot = str(m.get("plot") or "")
        lane = int(m.get("lane") or 0)
        if not plot.startswith("z"):
            continue
        k = _zone_k(plot + "_")
        side = -1 if lane == 0 else 1          # lane 0 = zone from highs (resistance), 1 = from lows
        w = 0.48 + (0.04 if 0 < k <= 2 else 0.0)
        out.append({"src": "ult_ltzone", "tb": _mk_ms(m), "side": side, "w": round(w, 3),
                    "ttl": min(172800.0, 8.0 * st), "why": "%s/%s@%s" % (plot, "h" if lane == 0 else "l", res)})
    return out


def ex_echo(p, bars, res):
    out = []
    e = p.get("echo") or {}
    if e.get("state") != "ok":
        return out
    avg = e.get("avg") or []
    picks = e.get("picks") or []
    if not avg:
        return out
    x = float(avg[-1])                     # expected move (bps) at the echo horizon
    if abs(x) < 8.0:
        return out
    sim = float(picks[0].get("sim") or 0.0) if picks else 0.0
    up = int(e.get("up") or 0)
    n = max(1, len(picks))
    agree = max(up, n - up) / float(n)
    w = min(0.7, 0.18 + abs(x) / 150.0) * min(1.0, max(0.35, sim / 90.0)) * (0.7 + 0.3 * agree)
    out.append({"src": "echo", "side": 1 if x > 0 else -1, "w": round(min(0.72, max(0.2, w)), 3),
                "ttl": min(4.0 * _tf_sec(res), 6.0 * _tf_sec(res)), "why": "fwd%+.0fbps sim%.0f %d/%d@%s" % (x, sim, up, n, res)})
    return out


def _decode(p, ids):
    s = p.get("series") or {}
    if not s.get("v"):
        return {}
    try:
        _, vals, _ = C1.decode_series(s)
        return {k: vals.get(k) for k in ids if k in vals}
    except Exception:                                          # noqa: BLE001
        return {}


def _last_ok(seq):
    if not seq:
        return None
    for v in reversed(seq):
        if v is not None:
            return v
    return None


def ex_bb_multi(p, bars, res):
    out = []
    try:
        close = float(bars.c.iloc[-1])
        if len(bars) < 3:
            return out
        prev = float(bars.c.iloc[-2])
        d = _decode(p, ["b1m", "b1u", "b1l", "b3u", "b3l"])
        u1, l1, u3, l3 = (_last_ok(d.get(k)) for k in ("b1u", "b1l", "b3u", "b3l"))
        if None in (u1, l1, u3, l3) or (u1 - l1) <= 0:
            return out
        st = _tf_sec(res)
        if close >= u3:
            out.append({"src": "bb_multi", "side": -1, "w": 0.5, "ttl": min(1800.0, 2.5 * st),
                        "why": ">b3u@%s" % res})
        elif close <= l3:
            out.append({"src": "bb_multi", "side": 1, "w": 0.5, "ttl": min(1800.0, 2.5 * st),
                        "why": "<b3l@%s" % res})
        elif close > u1 and prev <= u1:
            out.append({"src": "bb_multi", "side": 1, "w": 0.4, "ttl": min(1200.0, 2.0 * st),
                        "why": "cross>b1u@%s" % res})
        elif close < l1 and prev >= l1:
            out.append({"src": "bb_multi", "side": -1, "w": 0.4, "ttl": min(1200.0, 2.0 * st),
                        "why": "cross<b1l@%s" % res})
    except Exception as exc:                                   # noqa: BLE001
        log.debug("bb_multi extract failed: %r", exc)
    return out


def ex_ult_cloud(p, bars, res):
    out = []
    try:
        close = float(bars.c.iloc[-1])
        d = _decode(p, ["c3h", "c3_h", "c3l", "c3_l", "c5h", "c5_h", "c5l", "c5_l"])
        c3h, c3l = _last_ok(d.get("c3_h")), _last_ok(d.get("c3_l"))
        c5h, c5l = _last_ok(d.get("c5_h")), _last_ok(d.get("c5_l"))
        st = _tf_sec(res)
        if c5h and c5l:
            if close > c5h:
                out.append({"src": "ult_cloud", "side": 1, "w": 0.5, "ttl": min(7200.0, 4.0 * st),
                            "why": ">c5@%s" % res})
            elif close < c5l:
                out.append({"src": "ult_cloud", "side": -1, "w": 0.5, "ttl": min(7200.0, 4.0 * st),
                            "why": "<c5@%s" % res})
        if not out and c3h and c3l:
            if close > c3h:
                out.append({"src": "ult_cloud", "side": 1, "w": 0.35, "ttl": min(3600.0, 3.0 * st),
                            "why": ">c3@%s" % res})
            elif close < c3l:
                out.append({"src": "ult_cloud", "side": -1, "w": 0.35, "ttl": min(3600.0, 3.0 * st),
                            "why": "<c3@%s" % res})
    except Exception as exc:                                   # noqa: BLE001
        log.debug("ult_cloud extract failed: %r", exc)
    return out


def ex_key_levels(p, bars, res):
    out = []
    try:
        close = float(bars.c.iloc[-1])
        st = _tf_sec(res)
        levels = {}
        for ln in (p.get("lines") or []):
            try:
                p1, p2 = float(ln.get("p1") or 0), float(ln.get("p2") or 0)
            except (TypeError, ValueError):
                continue
            if p1 <= 0 or abs(p1 - p2) > max(1e-9, p1 * 1e-6):
                continue
            levels[round(p1, 10)] = True
        if levels and close > 0:
            near = sorted(levels, key=lambda x: abs(x - close))[:2]
            for lv in near:
                dist_bps = (lv - close) / close * 1e4
                if abs(dist_bps) > 20.0:                       # only a level the price is actually at (0.20 %)
                    continue
                side = 1 if lv < close else -1                 # support below -> long, resistance above -> short
                w = 0.3 * max(0.4, 1.0 - abs(dist_bps) / 20.0)
                out.append({"src": "key_levels", "side": side, "w": round(w, 3),
                            "ttl": min(3600.0, 2.5 * st), "why": "lvl%.3g%+.0fbps@%s" % (lv, dist_bps, res)})
        for lb in (p.get("labels") or []):
            txt = str(lb.get("text") or "")
            if "깨짐" not in txt and "스윕" not in txt:
                continue
            if "고가" in txt:
                side = 1
            elif "저가" in txt:
                side = -1
            else:
                continue
            out.append({"src": "key_levels", "side": side, "w": 0.22,
                        "ttl": min(7200.0, 4.0 * st), "why": "%s@%s" % (txt.replace(" ", ""), res)})
    except Exception as exc:                                   # noqa: BLE001
        log.debug("key_levels extract failed: %r", exc)
    return out


def ex_ob_walls(p, bars, res):
    out = []
    try:
        ws = (p.get("wallsSite") or {}).get("walls") or []
        close = float(bars.c.iloc[-1]) if len(bars) else 0.0
        if not ws or close <= 0:
            return out
        for w in ws:
            try:
                price = float(w[1])
                usd = float(w[2])
            except (IndexError, TypeError, ValueError):
                continue
            if price <= 0 or abs(price / close - 1.0) > 0.01:
                continue
            side = 1 if price < close else -1
            strength = min(0.6, 0.2 + 0.12 * max(0.0, np.log10(max(usd, 1.0) / 1e5)))
            out.append({"src": "ob_walls", "side": side, "w": round(strength, 3), "ttl": 600.0,
                        "why": "wall%.0fk%+.1f%%" % (usd / 1000.0, (price / close - 1) * 100)})
    except Exception as exc:                                   # noqa: BLE001
        log.debug("ob_walls extract failed: %r", exc)
    return out


def ex_liq(p, bars, res):
    """Liquidation cascade (g3_liq) -> fade the forced side once it is 2x+ its usual bar."""
    out = []
    st = _tf_sec(res)
    d = _decode(p, ["long", "short"])
    lo, sh = d.get("long"), d.get("short")
    if not lo or not sh or len(lo) < 2:
        return out
    n = len(lo)
    tot = [abs(float(a or 0.0)) + abs(float(b or 0.0)) for a, b in zip(lo, sh)]
    hist = [x for x in tot[max(0, n - 290):max(0, n - 1)] if x > 0]
    base = float(np.median(hist)) if hist else 0.0
    cur_l = abs(float(lo[-1] or 0.0))
    cur_s = abs(float(sh[-1] or 0.0))
    cur = cur_l + cur_s
    if cur <= 0 or base <= 0:
        return out
    dom = 1 if cur_l >= cur_s else -1          # +1 = long positions were liquidated (forced sells)
    ratio = cur / base
    if ratio < 2.0 or cur < LIQ_MIN_USD:
        return out
    side = dom                                 # exhaustion: fade the cascade (forced sells -> buy the flush)
    w = 0.24 + 0.10 * float(np.log2(ratio))
    if cur > 50_000.0:
        w += min(0.12, 0.06 * float(np.log10(cur / 50_000.0)))   # size of the flush, not only its ratio
    w = min(0.68, w)
    out.append({"src": "liq", "side": side, "w": round(w, 3), "ttl": min(2.0 * st, 900.0),
                "why": "%s청산%.1fx$%.0fk@%s" % ("롱" if dom > 0 else "숏", ratio, cur / 1000.0, res)})
    return out


def ex_bubble(p, bars, res):
    """Big taker order cluster (g3_bubble) in the last bars -> follow the aggressor."""
    out = []
    st = _tf_sec(res)
    bb = (p.get("bubbles") or {}).get("list") or []
    if not bb or not len(bars):
        return out
    lo = int(bars.t.iloc[-1] // 1000) - 2 * st
    recent = [b for b in bb if b and float(b[0]) >= lo]
    if not recent:
        return out
    try:
        b = max(recent, key=lambda x: float(x[3]))
        usd = float(b[3])
        side = 1 if int(b[2]) > 0 else -1
    except (IndexError, TypeError, ValueError):
        return out
    w = min(0.60, 0.30 + 0.10 * float(np.log10(max(usd, 1.0) / 1e5)))
    te = int(float(b[0]) * 1000)                  # first fill of the cluster (unix s -> ms)
    out.append({"src": "bubble", "te": te, "tb": te // TF_MS.get(res, 300_000) * TF_MS.get(res, 300_000),
                "side": side, "w": round(w, 3), "ttl": min(2.0 * st, 900.0),
                "why": "cluster%.1fM%s@%s" % (usd / 1e6, "buy" if side > 0 else "sell", res)})
    return out


def ex_vp(p, bars, res):
    """Volume profile (g3_vp): acceptance outside the 70 % value area -> with the move."""
    out = []
    st = _tf_sec(res)
    vp = p.get("vp") or {}
    if not vp or not len(bars):
        return out
    try:
        vah, val = float(vp["vah"]), float(vp["val"])
    except (KeyError, TypeError, ValueError):
        return out
    close = float(bars.c.iloc[-1])
    if close <= 0 or vah <= val:
        return out
    if close > vah:
        dist = (close / vah - 1.0) * 1e4
        side, why = 1, ">VAH%+.0fbps" % dist
    elif close < val:
        dist = (val / close - 1.0) * 1e4
        side, why = -1, "<VAL%+.0fbps" % dist
    else:
        return out
    w = min(0.60, 0.34 + dist / 400.0)
    out.append({"src": "vp", "side": side, "w": round(w, 3), "ttl": min(2.0 * st, 1800.0),
                "why": "%s@%s%s" % (why, res, "~" if vp.get("approx") else "")})
    return out


def ex_delta(p, bars, res):
    """Taker delta of the last closed bar (g3_delta), normalised by that bar's turnover."""
    out = []
    st = _tf_sec(res)
    d = _decode(p, ["delta"])
    seq = d.get("delta")
    if not seq or not len(bars):
        return out
    v = seq[-1]
    if v is None:
        return out
    turn = float(bars.turnover.iloc[-1]) if len(bars) else 0.0
    if turn <= 0:
        return out
    norm = float(v) / turn
    if abs(norm) < 0.08:
        return out
    exact = True
    sign = ((p.get("series") or {}).get("c") or {}).get("sign")
    if sign and sign[-1] is not None and int(sign[-1]) >= 2:
        exact = False                       # candle-proxy bar, not the trade record
    w = min(0.60, 0.14 + 1.6 * abs(norm)) * (1.0 if exact else 0.55)
    out.append({"src": "delta", "side": 1 if v > 0 else -1, "w": round(w, 3),
                "ttl": min(2.0 * st, 900.0), "why": "delta%+.0f%%%s@%s" % (norm * 100, "" if exact else "~", res)})
    return out


def ex_cvd(p, bars, res):
    """Cumulative-delta vs price divergence over the last 6 bars (g3_cvd) -> absorption."""
    out = []
    st = _tf_sec(res)
    d = _decode(p, ["cvd"])
    cs = d.get("cvd")
    if not cs or len(cs) < 7 or not len(bars) or len(bars) < 7:
        return out
    a, b = cs[-6], cs[-1]
    if a is None or b is None:
        return out
    dc = float(b) - float(a)
    c0, c1 = float(bars.c.iloc[-6]), float(bars.c.iloc[-1])
    turn = float(bars.turnover.iloc[-6:].sum())
    if c0 <= 0 or turn <= 0:
        return out
    ret = (c1 / c0 - 1.0) * 1e4
    norm = dc / turn
    if abs(norm) < 0.04:
        return out
    if dc > 0 and ret < -5.0:
        side = 1                            # bought while price fell: absorption
    elif dc < 0 and ret > 5.0:
        side = -1
    else:
        return out
    w = min(0.55, 0.20 + 2.2 * abs(norm))
    out.append({"src": "cvd", "side": side, "w": round(w, 3), "ttl": min(2.0 * st, 1200.0),
                "why": "div%+.0f%%/%+.0fbps@%s" % (norm * 100, ret, res)})
    return out


def ex_panterra(p, bars, res):
    """Star gates (g2_panterra, BTC 1m only): blue star = buy gate, yellow star = sell gate."""
    out = []
    st = _tf_sec(res)
    mk = _recent_markers(p, bars, res, 3)
    if not mk:
        return out
    newest = max(float(m["time"]) for m in mk)
    for m in [m for m in mk if float(m["time"]) == newest]:
        plot = str(m.get("plot") or "")
        if plot.startswith("blue_star"):
            side, w = 1, 0.50 if plot == "blue_star" else 0.44
        elif plot.startswith("yellow_star"):
            side, w = -1, 0.50 if plot == "yellow_star" else 0.44
        else:
            continue
        out.append({"src": "panterra", "tb": _mk_ms(m), "side": side, "w": w, "ttl": min(600.0, 5.0 * st),
                    "why": "%s@%s" % (plot, res)})
    return out


def ex_atropos(p, bars, res):
    """Atropos star (g2_atropos): price hit a new 150-bar extreme -> star level long/short."""
    out = []
    st = _tf_sec(res)
    mk = _recent_markers(p, bars, res, 2)
    if not mk:
        return out
    newest = max(float(m["time"]) for m in mk)
    for m in [m for m in mk if float(m["time"]) == newest]:
        plot = str(m.get("plot") or "")
        side = 1 if plot == "long" else -1 if plot == "short" else 0
        if side:
            out.append({"src": "atropos", "tb": _mk_ms(m), "side": side, "w": 0.50, "ttl": min(900.0, 2.5 * st),
                        "why": "star_%s@%s" % (plot, res)})
    return out


def ex_alt_hexagon(p, bars, res):
    """ALT hexagon (g2_alt_hexagon): daily-VWAP deviation gate (buy at -3.5 %, sell at +4.5 %)."""
    out = []
    st = _tf_sec(res)
    mk = _recent_markers(p, bars, res, 2)
    if not mk:
        return out
    newest = max(float(m["time"]) for m in mk)
    for m in [m for m in mk if float(m["time"]) == newest]:
        plot = str(m.get("plot") or "")
        if plot in ("buy", "sell"):
            side, w = (1, 0.46) if plot == "buy" else (-1, 0.46)
        elif plot in ("buy_in", "sell_in"):
            side, w = (1, 0.30) if plot == "buy_in" else (-1, 0.30)
        else:
            continue
        out.append({"src": "alt_hexagon", "tb": _mk_ms(m), "side": side, "w": w, "ttl": min(1800.0, 3.0 * st),
                    "why": "%s@%s" % (plot, res)})
    return out


EXTRACTORS = {
    "prism": ex_prism, "ult_beam": ex_ult_beam, "pandora": ex_pandora, "liner": ex_liner,
    "ult_cluster": ex_ult_cluster, "ult_ltzone": ex_ult_ltzone, "echo": ex_echo,
    "bb_multi": ex_bb_multi, "ult_cloud": ex_ult_cloud, "key_levels": ex_key_levels,
    "ob_walls": ex_ob_walls,
    "liq": ex_liq, "bubble": ex_bubble, "vp": ex_vp, "delta": ex_delta, "cvd": ex_cvd,
    "panterra": ex_panterra, "atropos": ex_atropos, "alt_hexagon": ex_alt_hexagon,
}
MODULES = {}
for _R in (G1, G2, G3):
    for _k, _m in _R.items():
        MODULES.setdefault(_k, _m)

INPUTS = {
    # alts are off by default in the site UI; the feeder wants them for the full universe
    "ult_cluster": {"cl_other": True},
}


# ------------------------------------------------------------------ feeder
class Feeder:
    def __init__(self):
        self.store = KlineStore()
        self.loader = Loader(self.store)
        # point the V133 group-3 indicators at this server's data (see g3_adapter)
        g3_adapter.install(self.loader)
        self.events = {}                 # symbol -> [vote]; one vote per (src, res, tb)
        self.last_bar = {}               # (symbol, res) -> last computed bar ms
        self.failed_bar = {}             # (symbol, res) -> (bar ms, failed tries)
        self.last_walls = 0.0
        self.cycle_n = 0
        self.started = time.time()
        self.stats = {"events": {}, "errors": {}, "runs": 0, "signals": 0, "warm": {}}
        self.symbols = []
        self.stop = False
        self._ensure_state()

    def _ensure_state(self):
        """Defaults for the attributes added 2026-11-21 (tests build a Feeder with object.__new__)."""
        d = self.__dict__
        # (sym, res) -> {"bar": ms, "inds": {ind: {"why": "failed"|"settle", "left": n, "deadline": s}}}
        d.setdefault("redo", {})
        d.setdefault("mk_seen", {})          # (sym, ind, res) -> {"cb", "hist", "first": {(src, tb): first cb}}
        d.setdefault("ind_health", {})       # ind -> ok/fail counters, streak, last error (E16)
        d.setdefault("pair_fail", {})        # (ind, sym, res) -> consecutive failures
        d.setdefault("flow_state", {"read": 0.0, "through_ms": None})
        d.setdefault("last_history_prune", 0.0)
        d.setdefault("dependency", None)
        st = d.setdefault("stats", {})
        st.setdefault("events", {})
        st.setdefault("errors", {})
        return self

    def _err(self, key, n=1):
        e = self.stats["errors"]
        e[key] = e.get(key, 0) + n
        return e[key]

    # -- universe
    def universe(self):
        try:
            with open(UNIVERSE_PATH) as f:
                syms = json.load(f).get("symbols") or []
        except Exception:                                      # noqa: BLE001
            syms = []
        if not syms:
            syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]
        return [s for s in syms if s.endswith("USDT")][:64]

    # -- klines
    def refresh_klines(self, tfs, now_ms):
        jobs = []
        for sym in self.symbols:
            for tf in tfs:
                jobs.append((sym, tf))
        if not jobs:
            return 0
        got = [0]

        def work(job):
            sym, tf = job
            try:
                if self.store.refresh(sym, tf, now_ms):
                    got[0] += 1
            except Exception as exc:                            # noqa: BLE001
                log.warning("refresh %s %s failed: %r", sym, tf, exc)

        with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as ex:
            list(ex.map(work, jobs))
        return got[0]

    def tfs_for_cycle(self, now):
        return list(DEPTH.keys())

    # -- indicator runs
    def bar_ready(self, sym, res, bar_ms):
        """True when the kline store really holds the bar ``bar_ms`` of ``res`` (E8).

        ``due`` alone is wall-clock arithmetic: after a failed refresh the store
        still ends one bar earlier and the indicator would run on old bars while
        ``last_bar`` records the new bar as computed."""
        store = getattr(self, "store", None)
        if store is None:
            return True
        src = SRC.get(res, res)
        if src not in TF_MS or res not in TF_MS:
            return False
        df = store.get(sym, src)
        if df is None or not len(df):
            return False
        need = int(bar_ms) + TF_MS[res] - TF_MS[src]          # last native bar inside that bar
        return int(df.t.iloc[-1]) >= need

    def due(self, res, now):
        self._ensure_state()
        if res not in TF_MS:
            return []
        last_closed = last_closed_bar(res, safe_now_ms(int(now * 1000)))
        out = []
        for sym in self.symbols:
            key = (sym, res)
            if self.last_bar.get(key, 0) < last_closed:
                if self.bar_ready(sym, res, last_closed):
                    out.append((sym, last_closed))
                else:
                    self._err("bar_not_in_store")
        return out

    @staticmethod
    def stamp_votes(votes, ind, res, bar_ms, bars=None, now_ms=None):
        """Give every vote its event time (E1).

        ``tb`` = open time of the bar the event belongs to (marker bar; the last
        closed bar for state extractors), ``t0`` = that bar's close, i.e. the
        moment the event became knowable, ``exp`` = t0 + ttl.  bubble carries the
        cluster's first-fill time (``te``) and ob_walls is a live order-book
        snapshot, so its time stays the detection time."""
        period = TF_MS.get(res, 900_000)
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        last_t = int(bars.t.iloc[-1]) if bars is not None and len(bars) else int(bar_ms)
        for v in votes:
            if ind == "ob_walls":
                tb = t0 = now_ms
            elif v.get("te") is not None:
                # bubble: the bar of the cluster's first fill; anchoring at the fill
                # itself made early-in-bar clusters at 15m expire on arrival
                # (ttl 900 s = one bar).  The fill time stays in ``te``.
                tb = int(v.get("tb", int(v["te"]) // period * period))
                t0 = tb + period
            else:
                tb = int(v.get("tb", last_t))
                t0 = tb + period
            v["tb"], v["t0"] = tb, t0
            v["exp"] = t0 + float(v["ttl"]) * 1000.0
            v["res"] = res
            v["ind"] = ind
            v["cb"] = int(bar_ms)                     # bar whose computation produced it
            v["kind"] = "context" if v["src"] in CONTEXT_KINDS else "trigger"
        return votes

    def run_indicator(self, ind, sym, res, bar_ms):
        mod = MODULES.get(ind)
        if mod is None or res not in getattr(mod, "RES", []):
            return []
        if ind == "prism" and sym not in PRISM_SYMS:
            return []
        if ind in ("pandora", "panterra") and sym not in BTC_ONLY:
            return []
        ctx = {"loader": self.loader, "inputs": dict(INPUTS.get(ind, {}))}
        t0 = time.perf_counter()
        p = mod.compute(sym, res, None, ctx)
        dt = time.perf_counter() - t0
        ms = self.stats.setdefault("ms", {}).setdefault(ind, [])
        ms.append(round(dt * 1000, 1))
        if len(ms) > 400:                          # was unbounded (one float per run, forever)
            del ms[:200]
        if not isinstance(p, dict):
            return []
        note = p.get("notice")
        if note:
            bucket = self.stats["errors"].setdefault("notices", {})
            key = "%s: %s" % (ind, str(note)[:70])
            bucket[key] = bucket.get(key, 0) + 1
        bars = self.loader(sym, res, None)
        ex = EXTRACTORS.get(ind)
        if ex is None:
            return []
        votes = ex(p, bars, res)
        votes = self.stamp_votes(votes, ind, res, bar_ms, bars)
        return self.first_seen(votes, sym, ind, res, bar_ms)

    def first_seen(self, votes, sym, ind, res, cb, now_ms=None):
        """Review fix 4: a marker can be dated before the bar at which it first appears
        (prism / liner "near" markers sit at the closest-approach bar but are only
        emitted once a later bar closes).  Its t0 is then the close of the bar it
        first appeared at, never earlier than knowable and never in the future.

        Right after a start the feeder has no previous computation for the
        (symbol, indicator, resolution), so a marker is assumed knowable at its own
        bar: an old marker must not be re-stamped as fresh after a restart (E1)."""
        self._ensure_state()
        if ind == "ob_walls":
            return votes                        # (an empty run still records the bar: no history = no retro check)
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        period = TF_MS.get(res, 900_000)
        sk = (sym, ind, res)
        st = self.mk_seen.get(sk)
        if st is None:
            hist, known = False, {}
        elif st["cb"] < cb:
            hist, known = True, st["first"]
        else:                                   # recompute of the same bar
            hist, known = st["hist"], st["first"]
        first = {}
        for v in votes:
            k = (v["src"], v["tb"])
            f = known.get(k)
            if f is None:
                f = cb if hist else v["tb"]
            first[k] = f
            t0 = min(max(int(v["t0"]), int(f) + period), now_ms)
            if t0 != v["t0"]:
                v["exp"] = t0 + float(v["ttl"]) * 1000.0
                v["t0"] = t0
                v["seen"] = int(f)
        self.mk_seen[sk] = {"cb": cb, "hist": hist, "first": first}
        return votes

    def merge_votes(self, sym, votes, now_ms, replace=None):
        """Insert stamped votes keeping one per (src, res, tb); returns how many are new events.

        A marker that is still inside the extractor window on the next bars maps
        to the same key, so it replaces itself with the same t0/exp instead of
        being voted again (E1).  ``replace=(ind, res, cb)`` first removes what an
        earlier run of that indicator for that bar produced (re-computation)."""
        cur = self.events.get(sym) or []

        def key(v):
            return (v.get("src"), v.get("res"), v.get("tb"))

        before = {key(v) for v in cur}
        if replace is not None:
            r_ind, r_res, r_cb = replace
            cur = [v for v in cur if not (v.get("ind") == r_ind and v.get("res") == r_res
                                          and v.get("cb") == r_cb)]
        by = {}
        for v in votes:
            if float(v.get("exp", 0)) <= now_ms:        # already expired: never published as fresh
                self._err("votes_expired_on_arrival")
                continue
            k = key(v)
            o = by.get(k)
            if o is None or float(v["w"]) > float(o["w"]):
                by[k] = v
        cur = [v for v in cur if key(v) not in by]
        cur.extend(by.values())
        if cur:
            self.events[sym] = cur
        else:
            self.events.pop(sym, None)
        new = 0
        for k, v in by.items():
            if k not in before:
                new += 1
                self.stats["events"][v["src"]] = self.stats["events"].get(v["src"], 0) + 1
        return new

    # -- indicator health (E16)
    def _health(self, ind, sym, res, ok, exc=None):
        now_ms = int(time.time() * 1000)
        h = self.ind_health.setdefault(ind, {"ok": 0, "fail": 0, "streak": 0, "last_ok_ms": None,
                                              "last_err": None, "last_err_ms": None})
        pk = (ind, sym, res)
        if ok:
            h["ok"] += 1
            h["streak"] = 0
            h["last_ok_ms"] = now_ms
            self.pair_fail.pop(pk, None)
            return
        h["fail"] += 1
        h["streak"] += 1
        h["last_err"] = ("%s/%s %r" % (sym, res, exc))[:200]
        h["last_err_ms"] = now_ms
        n = self.pair_fail[pk] = self.pair_fail.get(pk, 0) + 1
        if n == DEGRADED_STREAK or (n > DEGRADED_STREAK and n % 100 == 0):
            log.warning("%s %s %s: %d consecutive failures, no votes from it (%r)", ind, sym, res, n, exc)

    def degraded(self):
        inds = sorted(k for k, h in self.ind_health.items() if h.get("streak", 0) >= DEGRADED_STREAK)
        pairs = {"%s %s/%s" % k: n for k, n in sorted(self.pair_fail.items(), key=lambda kv: -kv[1])
                 if n >= DEGRADED_STREAK}
        return inds, dict(list(pairs.items())[:30])

    # -- flow readiness (E5)
    def flow_through_ms(self):
        """``flow_flushed_through_ms`` published by feedrec: flow before it is on disk."""
        fs = self.flow_state
        now = time.time()
        if now - fs.get("read", 0.0) >= 5.0:
            fs["read"] = now
            thr = None
            try:
                with open(FEEDREC_STATUS_PATH, encoding="utf-8") as f:
                    st = json.load(f)
                age = now * 1000.0 - float(st.get("ts") or 0)
                if st.get("flow_flushed_through_ms") and age < 180_000:
                    thr = float(st["flow_flushed_through_ms"])
            except Exception:                                  # noqa: BLE001
                thr = None
            fs["through_ms"] = thr
        return fs.get("through_ms")

    def flow_ready(self, bar_end_ms):
        t = self.flow_through_ms()
        return t is not None and t >= bar_end_ms

    def _redo_jobs(self, res, now, skip):
        out = []
        for (sym, r), e in list(self.redo.items()):
            if r != res or sym in skip:
                continue
            if self.last_bar.get((sym, r)) != e["bar"]:          # a newer bar superseded it
                self.redo.pop((sym, r), None)
                continue
            bar_end = e["bar"] + TF_MS[res]
            run = []
            for ind, x in e["inds"].items():
                if x["why"] == "settle":
                    if self.flow_ready(bar_end):
                        run.append(ind)
                    elif now >= x["deadline"]:
                        self._err("flow_settle_timeout")
                        run.append(ind)
                else:
                    run.append(ind)
            if run:
                out.append((sym, e["bar"], run, True))
        return out

    def _plan_bar(self, sym, res, bar_ms, inds, now):
        """Split a new bar's indicators into run-now and settle-later (flow data not flushed yet)."""
        flow = [i for i in inds if i in FLOW_INDS]
        if not flow or self.flow_ready(bar_ms + TF_MS[res]):
            return list(inds), {}
        later = {i: {"why": "settle", "left": 1, "deadline": (bar_ms + TF_MS[res]) / 1000.0 + FLOW_SETTLE_MAX_SEC}
                 for i in flow}
        return [i for i in inds if i not in FLOW_INDS], later

    def _after_new_bar(self, sym, res, bar_ms, bad, later):
        ent = dict(later)
        for ind in bad:
            if self.pair_fail.get((ind, sym, res), 0) >= DEGRADED_STREAK:
                continue                       # persistently broken: one try per bar is enough
            if MAX_BAR_RETRY > 1:
                ent[ind] = {"why": "failed", "left": MAX_BAR_RETRY - 1, "deadline": 0.0}
        if ent:
            self.redo[(sym, res)] = {"bar": bar_ms, "inds": ent}
        else:
            self.redo.pop((sym, res), None)

    def _after_redo(self, sym, res, bar_ms, ok_inds, bad):
        e = self.redo.get((sym, res))
        if not e or e["bar"] != bar_ms:
            return
        for ind in ok_inds:
            e["inds"].pop(ind, None)
        for ind in bad:
            x = e["inds"].get(ind)
            if x is None:
                continue
            if x["why"] == "settle":
                # the settle run was the first real try of this indicator for the
                # bar (review fix 8): continue with the normal failure retries
                x["why"] = "failed"
                x["left"] = MAX_BAR_RETRY - 1
            else:
                x["left"] -= 1
            if x["left"] <= 0 or self.pair_fail.get((ind, sym, res), 0) >= DEGRADED_STREAK:
                e["inds"].pop(ind, None)
        if not e["inds"]:
            self.redo.pop((sym, res), None)

    def compute_res(self, res, now):
        self._ensure_state()
        inds = SCHEDULE.get(res) or []
        jobs, later_of = [], {}
        for sym, bar_ms in self.due(res, now):
            run, later = self._plan_bar(sym, res, bar_ms, inds, now)
            later_of[sym] = later
            jobs.append((sym, bar_ms, run, False))
        jobs += self._redo_jobs(res, now, skip=set(later_of))
        if not jobs:
            return 0
        added = 0

        def work(item):
            sym, bar_ms, run, is_redo = item
            got, ok_inds, bad = {}, [], {}
            for ind in run:
                try:
                    got[ind] = self.run_indicator(ind, sym, res, bar_ms)
                    ok_inds.append(ind)
                except Exception as exc:                        # noqa: BLE001
                    bad[ind] = exc
                    key = "%s:%s" % (ind, type(exc).__name__)
                    self.stats["errors"][key] = self.stats["errors"].get(key, 0) + 1
                    if self.stats["errors"][key] <= 3:
                        log.warning("%s %s %s failed: %r", ind, sym, res, exc)
                        log.debug("%s", traceback.format_exc())
            return sym, bar_ms, run, is_redo, got, ok_inds, bad

        with ThreadPoolExecutor(max_workers=IND_WORKERS) as ex:
            for sym, bar_ms, run, is_redo, got, ok_inds, bad in ex.map(work, jobs):
                for ind in ok_inds:
                    self._health(ind, sym, res, True)
                for ind, exc in bad.items():
                    self._health(ind, sym, res, False, exc)
                if is_redo:
                    self._after_redo(sym, res, bar_ms, ok_inds, bad)
                else:
                    later = later_of.get(sym) or {}
                    # ``last_bar`` must only advance for a bar that was really
                    # computed: recording it after an ``IndexError`` in one
                    # indicator made the feeder report stale data as fresh.  Retry a
                    # failed bar a few times (transient bar gaps happen), then give
                    # up so it cannot be recomputed every cycle for a whole day.
                    # Indicators that failed while others succeeded are retried
                    # alone (``redo``) instead of being dropped silently (E16).
                    if ok_inds or not run:
                        self.last_bar[(sym, res)] = bar_ms
                        self.failed_bar.pop((sym, res), None)
                        self._after_new_bar(sym, res, bar_ms, bad, later)
                    else:
                        key = (sym, res)
                        prev = self.failed_bar.get(key)
                        n = (prev[1] + 1) if prev and prev[0] == bar_ms else 1
                        self.failed_bar[key] = (bar_ms, n)
                        cnt = self._err("bar_no_indicator")
                        if cnt <= 3 or cnt % 100 == 0:
                            log.warning("%s %s: every indicator failed (%d/%d), bar %d not recorded",
                                        sym, res, n, MAX_BAR_RETRY, bar_ms)
                        if n >= MAX_BAR_RETRY:      # pathological bar: stop retrying it
                            self.last_bar[key] = bar_ms
                            self._after_new_bar(sym, res, bar_ms, {}, later)
                            log.warning("%s %s: bar %d skipped after %d failed tries",
                                        sym, res, bar_ms, n)
                now_ms = int(time.time() * 1000)
                for ind, votes in got.items():
                    added += self.merge_votes(sym, votes, now_ms, replace=(ind, res, bar_ms))
        return added

    def compute_walls(self, now):
        self._ensure_state()
        if now - self.last_walls < WALLS_SEC:
            return 0
        self.last_walls = now
        res = "5"
        inds = ["ob_walls"]

        def work(sym):
            got, oks, bad = [], [], {}
            for ind in inds:
                try:
                    got.extend(self.run_indicator(ind, sym, res, int(now * 1000)))
                    oks.append(ind)
                except Exception as exc:                        # noqa: BLE001
                    bad[ind] = exc
                    key = "%s:%s" % (ind, type(exc).__name__)
                    self.stats["errors"][key] = self.stats["errors"].get(key, 0) + 1
            return sym, got, oks, bad

        added = 0
        with ThreadPoolExecutor(max_workers=IND_WORKERS) as ex:
            for sym, got, oks, bad in ex.map(work, self.symbols):
                for ind in oks:
                    self._health(ind, sym, res, True)
                for ind, exc in bad.items():
                    self._health(ind, sym, res, False, exc)
                if got:
                    added += self.merge_votes(sym, got, int(time.time() * 1000))
        return added

    # -- feed
    def prune(self, now_ms):
        self._ensure_state()
        for sym in list(self.events):
            live = [v for v in self.events[sym] if v.get("exp", 0) > now_ms]
            if live:
                self.events[sym] = live
            else:
                del self.events[sym]
        # symbols that left the universe keep their last bar for ever otherwise
        # (the status file showed 4-12 h old bars as if they were live gaps)
        cur = set(self.symbols)
        if self.last_bar:
            self.last_bar = {k: v for k, v in self.last_bar.items() if k[0] in cur}
        if self.failed_bar:
            self.failed_bar = {k: v for k, v in self.failed_bar.items() if k[0] in cur}
        if self.redo:
            self.redo = {k: v for k, v in self.redo.items() if k[0] in cur}
        if self.pair_fail:
            self.pair_fail = {k: v for k, v in self.pair_fail.items() if k[1] in cur}
        if self.mk_seen:
            self.mk_seen = {k: v for k, v in self.mk_seen.items() if k[0] in cur}

    def build_feed(self, now_ms):
        signals, detail = {}, {}
        for sym, evs in self.events.items():
            # newest vote per (source, resolution): an old touch must not stack up
            best = {}
            for v in evs:
                if v.get("exp", 0) <= now_ms:
                    continue
                k = (v["src"], v.get("res", ""))
                cur = best.get(k)
                if cur is None or (v["t0"], v["w"]) > (cur["t0"], cur["w"]):
                    best[k] = v
            sel = list(best.values())
            if not sel:
                continue
            votes = {}
            ages = {}
            for v in sel:
                w = float(v["w"]) * (CONTEXT_W if v["kind"] == "context" else 1.0)
                votes[v["src"]] = votes.get(v["src"], 0.0) + v["side"] * w
                t0 = v.get("t0") or now_ms
                age = round(max(0.0, (now_ms - t0) / 1000.0), 1)
                if v["src"] not in ages or age < ages[v["src"]]:
                    ages[v["src"]] = age
            votes = {k: float(np.clip(x, -0.7, 0.7)) for k, x in votes.items()}
            net = sum(votes.values())
            trig = [v for v in sel if v["kind"] == "trigger"]
            n_agree = sum(1 for x in votes.values() if abs(x) >= 0.2)
            if abs(net) < MIN_NET or n_agree < 2:
                continue
            if not trig and abs(net) < 0.9:          # context alone must be very one-sided
                continue
            if trig:
                ttl = max((v["exp"] - now_ms) / 1000.0 for v in trig)
            else:
                ttl = max((v["exp"] - now_ms) / 1000.0 for v in sel)
            ttl = max(ENTRY_MIN_TTL, min(MAX_TTL_FEED, ttl))
            conf = float(min(0.95, np.tanh(abs(net) / 2.0)))
            signals[sym] = {
                "side": 1 if net > 0 else -1,
                "ttl_sec": round(ttl, 1),
                "conf": round(conf, 3),
                "ts": int(now_ms),
                "source": "V133-d159026",
                "vt": VOTE_TIME_VERSION,
                "votes": {k: round(v, 3) for k, v in sorted(votes.items())},
                # seconds since each source's event (vt 2: since the close of the
                # marker's bar); the sequence mode needs timing, and recording it
                # in the history file keeps replay faithful.
                "ages": {k: ages[k] for k in sorted(ages)},
            }
            top = sorted(sel, key=lambda v: -abs(v["w"]))[:5]
            detail[sym] = [{"src": v["src"], "res": v.get("res"), "side": v["side"], "w": v["w"],
                            "kind": v["kind"], "why": v["why"], "tb": v.get("tb")} for v in top]
        doc = {
            "ts": int(now_ms),
            "vt": VOTE_TIME_VERSION,
            "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "source": "V133 d159026 ind_local feeder (public klines, paper only)",
            "cycle": self.cycle_n,
            "n_symbols": len(self.symbols),
            "signals": signals,
            "detail": detail,
        }
        return doc

    def append_history(self, doc):
        """Append-only record of every published cycle (replay/audit material)."""
        try:
            with open(HISTORY_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": doc["ts"], "vt": doc.get("vt", VOTE_TIME_VERSION),
                                    "signals": doc["signals"]},
                                   ensure_ascii=False, separators=(",", ":")) + "\n")
            return True
        except Exception as exc:                                # noqa: BLE001
            n = self._err("history_append_failed")
            if n <= 3 or n % 100 == 0:                         # was log.debug: invisible (E9)
                log.warning("history append failed (%d so far): %r", n, exc)
            return False

    def prune_history(self):
        self.last_history_prune = time.time()
        if not os.path.exists(HISTORY_PATH):
            return
        cutoff = (time.time() - HISTORY_KEEP_H * 3600.0) * 1000.0
        keep = []
        try:
            with open(HISTORY_PATH, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        if float(json.loads(line).get("ts") or 0) >= cutoff:
                            keep.append(line)
                    except Exception:                           # noqa: BLE001
                        continue
            tmp = HISTORY_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write("\n".join(keep) + ("\n" if keep else ""))
            os.replace(tmp, HISTORY_PATH)
        except Exception as exc:                                # noqa: BLE001
            self._err("history_prune_failed")
            log.warning("history prune failed: %r", exc)

    def write_status(self, now_ms, n_sig, extra=None):
        ms = self.stats.get("ms", {})
        deg, pairs = self.degraded()
        st = {
            "ts": int(now_ms),
            "uptime_sec": round(time.time() - self.started, 1),
            "cycle": self.cycle_n,
            "symbols": len(self.symbols),
            "signals": n_sig,
            "vt": VOTE_TIME_VERSION,
            "events_by_source": dict(sorted(self.stats["events"].items(), key=lambda kv: -kv[1])),
            "indicator_ms_avg": {k: round(float(np.mean(v[-40:])), 1) for k, v in ms.items() if v},
            "notices": dict(sorted((self.stats["errors"].get("notices") or {}).items(), key=lambda kv: -kv[1])[:12]),
            "failures": {k: v for k, v in self.stats["errors"].items()
                         if isinstance(v, int) and k not in ROUTINE_COUNTERS},
            # expected in normal operation (not errors)
            "counters": {k: v for k, v in self.stats["errors"].items() if k in ROUTINE_COUNTERS},
            # E16: an indicator that keeps failing is listed here instead of only
            # producing no votes
            "degraded": deg,
            "failing_pairs": pairs,
            "indicator_health": {k: dict(v) for k, v in sorted(self.ind_health.items())},
            "redo_pending": sum(len(e["inds"]) for e in self.redo.values()),
            "clock": {"skew_ms": None if CLOCK.get("skew_ms") is None else round(CLOCK["skew_ms"], 1),
                      "samples": CLOCK.get("samples", 0), "close_grace_ms": CLOSE_GRACE_MS},
            "flow_flushed_through_ms": self.flow_state.get("through_ms"),
            "dependency": self.dependency,
            "klines": {tf: sum(1 for (s, t) in self.store.bars if t == tf) for tf in DEPTH},
            "last_bar": {"%s/%s" % (s, r): b for (s, r), b in list(self.last_bar.items())[:80]},
        }
        if extra:
            st.update(extra)
        write_json_atomic(STATUS_PATH, st)

    def cycle(self):
        self._ensure_state()
        t_cycle = time.perf_counter()
        now = time.time()
        now_ms = int(now * 1000)
        self.cycle_n += 1
        self.symbols = self.universe() or self.symbols
        if not self.symbols:
            return
        fetched = self.refresh_klines(self.tfs_for_cycle(now), now_ms)
        added = 0
        for res in ("5", "15", "60", "240", "D", "W", "1"):
            try:
                added += self.compute_res(res, now)
            except Exception as exc:                            # noqa: BLE001
                log.warning("compute_res %s failed: %r", res, exc)
        added += self.compute_walls(now)
        # E4: the feed is stamped when it is published, after the 20-30 s of
        # refresh + compute, not at cycle start
        pub_ms = int(time.time() * 1000)
        self.prune(pub_ms)
        doc = self.build_feed(pub_ms)
        doc["cycle_start_ms"] = now_ms
        if pub_ms - self.stats.get("last_feed_ms", 0) >= 1000:
            write_json_atomic(FEED_PATH, doc)
            self.stats["last_feed_ms"] = pub_ms
            self.append_history(doc)
        n_sig = len(doc["signals"])
        self.write_status(pub_ms, n_sig, {"cycle_sec": round(time.perf_counter() - t_cycle, 2),
                                          "fetched_bars": fetched, "new_votes": added})
        if self.cycle_n % 10 == 1 or n_sig:
            log.info("cycle %d: %d symbols, fetched=%d, new_votes=%d, signals=%d (%.1fs)",
                     self.cycle_n, len(self.symbols), fetched, added, n_sig,
                     time.perf_counter() - t_cycle)
        # E9: the 72 h retention used to run only at process start
        if time.time() - self.last_history_prune >= HISTORY_PRUNE_SEC:
            self.prune_history()
        if now - self.stats.get("last_flush", 0) > FLUSH_SEC:
            self.stats["last_flush"] = now
            self.store.flush()

    def run(self):
        self._ensure_state()
        self.symbols = self.universe()
        log.info("feeder starting: %d symbols, repo %s", len(self.symbols), REPO_SERVER)
        self.prune_history()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_a: setattr(self, "stop", True))
        while not self.stop:
            t0 = time.time()
            try:
                self.cycle()
            except Exception as exc:                            # noqa: BLE001
                log.warning("cycle failed: %r", exc)
                log.debug("%s", traceback.format_exc())
            dt = time.time() - t0
            time.sleep(max(1.0, CYCLE_SEC - dt))
        self.store.flush()
        log.info("feeder stopped")


def setup_logging():
    os.makedirs(config.LOGS, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    fh = logging.handlers.RotatingFileHandler(os.path.join(config.LOGS, "v133_feeder.log"),
                                              maxBytes=8 * 1024 * 1024, backupCount=3)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.setLevel(logging.INFO)
    log.addHandler(fh)
    log.addHandler(sh)


def selftest(symbols, cycles=1):
    """One or more cycles over a few symbols, printing what each source produced."""
    global FEED_PATH
    FEED_PATH = os.environ.get("V133_SELFTEST_FEED", "/tmp/v133_signals_selftest.json")
    f = Feeder()
    f.symbols = symbols
    for _ in range(cycles):
        f.cycle()
        print("events:", json.dumps(f.stats["events"], sort_keys=True))
        print("errors:", json.dumps({k: (v if isinstance(v, int) else v) for k, v in f.stats["errors"].items()}, ensure_ascii=False, default=str)[:1500])
        print("signals:", json.dumps({k: v for k, v in json.load(open(FEED_PATH))["signals"].items()}, ensure_ascii=False)[:1200])
    f.store.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", help="comma separated symbols, run cycles and print")
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--once", action="store_true", help="single cycle then exit")
    a = ap.parse_args()
    setup_logging()
    config.ensure_dirs()
    # E15: verify the external checkout before g3_adapter rebinds anything in it
    dep = assert_dependency()
    log.info("V133 checkout %s commit %s (expected %s)", REPO_SERVER, dep["commit"], EXPECTED_REPO_COMMIT)
    if a.selftest:
        selftest([s.strip() for s in a.selftest.split(",") if s.strip()], a.cycles)
        return
    f = Feeder()
    f.dependency = dep
    if a.once:
        f.symbols = f.universe()
        f.cycle()
        return
    f.run()


if __name__ == "__main__":
    main()
