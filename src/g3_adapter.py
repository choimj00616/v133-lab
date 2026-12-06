"""Run V133 ``server/ind_local`` group-3 indicators (liq, bubble, vp, delta, cvd)
on V133 EVO's own public Bybit data.

The V133 modules were written for a Windows live-monitor install and expect four
data locations that do not exist on this server:

========================================  ==========================================
V133 expectation                          here
========================================  ==========================================
``C.LM`` / ``feed/store``  (native bars)  the feeder's own kline store (``loader``)
``engine/liq/data/liq_*.jsonl``           ``data/v133_local/live_monitor/engine/liq/data``
                                          (written by ``feedrec.py``)
``engine/flow/data/flow_*.jsonl``         ``.../engine/flow/data/floww_*.parquet``
                                          (``feedrec.py``; legacy official archive
                                          parquet in ``cache_g3/flow``)
``ind_local/_cache/g3``                   ``data/v133_local/cache_g3`` (keeps the
                                          git checkout clean)
========================================  ==========================================

Nothing inside the V133 checkout is modified: the paths and three helper
functions are rebound on the imported modules at runtime.

The heavy archive backfill (``flowbackfill.py``) is done by a separate process,
so ``spawn_worker`` is disabled here: a detached worker would import
``g3lib_common`` fresh and write into the checkout's own cache, and the
Windows-only ``_alive`` check cannot see its pid on Linux.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

import config

BASE_DIR = os.environ.get("EVO_BASE", "/opt/v133_evo")
LOCAL = os.environ.get("V133_LOCAL_DIR", os.path.join(BASE_DIR, "data", "v133_local", "live_monitor"))
CACHE = os.environ.get("V133_G3_CACHE", os.path.join(BASE_DIR, "data", "v133_local", "cache_g3"))
LIQ_DIR = os.path.join(LOCAL, "engine", "liq", "data")
FLOW_WS_DIR = os.path.join(LOCAL, "engine", "flow", "data")
FLOW_DIR = os.path.join(CACHE, "flow")

_installed = False
_modules = {}


def _linux_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def _no_worker(job, sym, *a, **kw):
    return False


def make_load_ws(g3lib_flow):
    """Replace ``g3lib_flow.load_ws`` with a parquet reader for feedrec's files.

    Returns the same {kind: DataFrame} contract the original jsonl reader had
    (``m``: t,bq,sq,bu,su,n / ``b``: t,side,usd,q,n,vwap,pmin,pmax,t1 /
    ``p``: t5,px,bq,sq) but reads only this symbol's files.
    """
    flow_dir = FLOW_WS_DIR

    def load_ws(base, kinds=("m", "b", "p")):
        sym = base if str(base).endswith("USDT") else str(base).upper() + "USDT"
        out = {}
        for kind in kinds:
            files = sorted(glob.glob(os.path.join(flow_dir, "floww_%s_%s_*.parquet" % (kind, sym))))
            frames = []
            for f in files:
                try:
                    frames.append(pd.read_parquet(f))
                except Exception:                                 # noqa: BLE001
                    continue
            if kind == "m":
                if frames:
                    d = pd.concat(frames, ignore_index=True)
                    d = d.groupby("t", as_index=False).sum()
                    d["t"] = d["t"].astype("int64")
                else:
                    d = pd.DataFrame({"t": np.array([], "int64"), "bq": [], "sq": [], "bu": [], "su": [],
                                      "n": np.array([], "int64")})
                out["m"] = d
            elif kind == "b":
                cols = ["t", "side", "usd", "q", "n", "vwap", "pmin", "pmax", "t1"]
                if frames:
                    d = pd.concat(frames, ignore_index=True).sort_values("t")
                    d["t"] = d["t"].astype("int64")
                    d["t1"] = d["t1"].astype("int64")
                else:
                    d = pd.DataFrame({c: [] for c in cols})
                out["b"] = d
            else:
                if frames:
                    d = pd.concat(frames, ignore_index=True).groupby(["t5", "px"], as_index=False).sum()
                    d["t5"] = d["t5"].astype("int64")
                else:
                    d = pd.DataFrame({"t5": np.array([], "int64"), "px": [], "bq": [], "sq": []})
                out["p"] = d
        return out

    return load_ws


# feedrec.py appends one JSON object per WebSocket outage here (E10):
# {"worker": "trade"|"liq", "from_ms": .., "to_ms": .., "sec": .., "reason": ..}
REC_GAPS_PATH = os.path.join(LOCAL, "engine", "flow", "rec_gaps.jsonl")
FLOW_GAP_WORKERS = ("trade",)        # publicTrade outages make the minute flow inexact
MINUTE_MS = 60_000
DAY_MS = 86_400_000


def _require(mod, modname, attrs):
    """E15: refuse to run against an ind_local whose internals moved.

    The adapter rebinds module globals and functions; rebinding a name the
    module no longer has would silently do nothing (the module keeps reading
    its Windows paths).  Every attribute is checked before anything is touched.
    """
    missing = [a for a in attrs if not hasattr(mod, a)]
    if missing:
        raise RuntimeError("g3_adapter: ind_local.%s has no attribute(s) %s - the V133 checkout "
                           "changed; update g3_adapter.install() before running the feeder"
                           % (modname, ", ".join(missing)))


def load_rec_gaps(path=None, workers=FLOW_GAP_WORKERS):
    """[(from_ms, to_ms)] recorder outages of ``workers`` (minute-widened, merged).

    A minute the recorder was down for even part of is not exact, so each gap is
    widened to whole minutes.  A line without ``worker`` counts (conservative);
    unreadable lines are skipped.
    """
    path = path or REC_GAPS_PATH
    out = []
    try:
        f = open(path, encoding="utf-8")
    except OSError:
        return []
    with f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if workers and rec.get("worker") is not None and rec.get("worker") not in workers:
                    continue
                a = int(rec["from_ms"])
                b = int(rec["to_ms"])
            except (ValueError, KeyError, TypeError):
                continue
            if b <= a:
                continue
            out.append((a // MINUTE_MS * MINUTE_MS, -(-b // MINUTE_MS) * MINUTE_MS))
    return merge_spans(out)


def merge_spans(spans):
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def subtract_spans(spans, gaps):
    """[a, b) spans minus [g0, g1) gaps."""
    out = []
    for a, b in spans:
        cur = a
        for g0, g1 in gaps:
            if g1 <= cur or g0 >= b:
                continue
            if g0 > cur:
                out.append((cur, g0))
            cur = max(cur, g1)
            if cur >= b:
                break
        if cur < b:
            out.append((cur, b))
    return out


def make_exact_cover(F, gaps_path=None):
    """``g3lib_flow.exact_cover`` with the recorder's disconnects taken out.

    Same contract (merged [a, b) ms spans): archive UTC days are exact whatever
    the recorder did; the recorder's own span (first..last recorded minute) is
    exact only outside its outages, which used to count as exact data.
    """
    import calendar
    import time as _time

    def exact_cover(base, ex=None):
        cover = []
        for d in F.archive_days_cached(base):
            a = calendar.timegm(_time.strptime(d, "%Y%m%d")) * 1000
            cover.append((a, a + DAY_MS))
        if ex is None:
            ex = F.load_minutes(base)
        ws = ex[ex.src == "W"] if len(ex) else ex
        if len(ws):
            span = [(int(ws.t.min()), int(ws.t.max()) + MINUTE_MS)]
            cover.extend(subtract_spans(span, load_rec_gaps(gaps_path)))
        return merge_spans(cover)

    exact_cover.__wrapped__ = getattr(F, "exact_cover", None)
    return exact_cover


def _bind(C, G, F, loader=None):
    """Rebind paths/helpers on the imported modules (checked first, then set)."""
    _require(C, "_common", ("LM", "STORE_DIR", "load_bars", "to_full"))
    _require(G, "g3lib_common", ("CACHE", "LIQ_DIR", "FLOW_WS_DIR", "_alive", "spawn_worker"))
    _require(F, "g3lib_flow", ("FLOW_DIR", "load_ws", "exact_cover", "archive_days_cached",
                               "load_minutes"))
    C.LM = LOCAL
    if not os.environ.get("FEED_STORE_DIR"):
        C.STORE_DIR = os.path.join(LOCAL, "feed", "store")
    G.CACHE = CACHE
    G.LIQ_DIR = LIQ_DIR
    G.FLOW_WS_DIR = FLOW_WS_DIR
    F.FLOW_DIR = FLOW_DIR
    G._alive = _linux_alive
    G.spawn_worker = _no_worker
    F.load_ws = make_load_ws(F)
    F.exact_cover = make_exact_cover(F)
    if loader is not None:
        def load_bars(sym, res, end_ms=None, n=None):
            df = loader(C.to_full(sym), res, end_ms)
            if n is not None and len(df) > n:
                df = df.iloc[-n:]
            return df.reset_index(drop=True)
        C.load_bars = load_bars


def install(loader=None):
    """Rebind paths/helpers on the already-imported ind_local modules.

    ``loader`` is the feeder's ``(symbol, res, end_ms) -> bars`` callable; it
    replaces ``_common.load_bars`` so the candle-approximation paths read the
    feeder's own kline cache instead of a Windows store.  Every attribute is
    checked before it is rebound (E15), and ``g3lib_flow.exact_cover`` no longer
    counts a recorder disconnect as exact data.
    """
    global _installed
    repo = os.environ.get("V133_REPO_SERVER", "/opt/v133/v133_repo/server")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from ind_local import _common as C
    from ind_local import g3lib_common as G
    from ind_local import g3lib_flow as F
    from ind_local import g3lib_flowseries as FS
    from ind_local import g3lib_data as D

    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(FLOW_DIR, exist_ok=True)
    os.makedirs(LIQ_DIR, exist_ok=True)

    _bind(C, G, F, loader)
    _installed = True
    _modules.update({"C": C, "G": G, "F": F, "FS": FS, "D": D})
    return _modules


def installed():
    return _installed
