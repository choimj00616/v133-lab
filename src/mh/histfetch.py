"""Bybit PUBLIC market-history backfill for the mid-horizon lane (paper only).

Writes, per symbol, append-only parquet under data/hist/:
  kline_60/<SYM>.parquet    ts(ms, open time UTC) open high low close volume turnover
  funding/<SYM>.parquet     ts(ms, settlement time) rate
  oi_60/<SYM>.parquet       ts(ms) oi                      (top-N by turnover)
  premium_60/<SYM>.parquet  ts(ms) open high low close     (premium index, top-N)
  instruments.parquet       symbol launch_ms funding_interval_min turnover24h status
                            (trading today, sorted by today's turnover - mh.paper relies on it;
                            mh.panel re-sorts its columns by name, audit F1)
  instruments_hist.parquet  every USDT perp ever seen, never dropped (audit E6): status,
                            first_seen_ms last_seen_ms gone_ms delivery_ms
  spot_60/<PERP>.parquet    1 h klines of the mapped Bybit USDT spot pair (carry spot leg, F6)
  spot_meta.parquet         perp_symbol spot_symbol mult spot_first_ms price_ratio reject_reason

``spot_meta.parquet`` (separate file: ``instruments()`` rewrites its own file every day) says
which perp has a Bybit **USDT spot** pair and the open time of its first weekly spot kline -
the only public listing proxy, since spot instruments-info has no ``launchTime``.  It is what
makes the carry lane point-in-time hedgeable (``mh.panel`` -> ``has_spot``).

Resumable: every series continues from the last stored timestamp.  Internal holes (a window
that came back empty while later windows had data, audit E7) are detected on every job and
refetched; a hole that stays empty after ``GAP_MAX_TRIES`` attempts is recorded as confirmed
empty in ``data/hist/_gaps.json`` and no longer requested.
Only GET /v5/market/* endpoints are used.  No keys, no order API.

  python -m mh.histfetch                 # full / incremental backfill
  python -m mh.histfetch --symbols BTCUSDT,ETHUSDT --kinds kline,funding
  python -m mh.histfetch --spot-only     # refresh spot_symbol / spot_first_ms only
"""
import argparse
import json
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import mhconfig as C  # noqa: E402

log = logging.getLogger("histfetch")
H_MS = 3_600_000
STATUS = os.path.join(C.STATE_DIR, "histfetch_status.json")
KINDS = ("kline", "funding", "premium", "oi", "spot")
# Sub-hourly / higher-timeframe native klines (5-TF research lab).  DIR + Bybit ``interval``
# string.  These are never part of the default run: they are requested explicitly with
# ``--intervals 5,15`` so the daily incremental job keeps its old footprint.
INTERVAL_KINDS = {"kline5": ("kline_5", "5", 300_000), "kline15": ("kline_15", "15", 900_000),
                  "kline240": ("kline_240", "240", 14_400_000),
                  "kline1440": ("kline_1440", "D", 86_400_000)}
_SUB = {"kline": "kline_60", "funding": "funding", "premium": "premium_60", "oi": "oi_60",
        "spot": "spot_60"}
_KLINE_ROWS = ("kline", "spot", "kline5", "kline15", "kline240", "kline1440")   # 7-field rows
GAP_KINDS = ("kline", "premium", "oi", "spot") + tuple(INTERVAL_KINDS)
GAP_MAX_TRIES = 3          # attempts before a hole is recorded as confirmed empty
GAP_MAX_PER_JOB = 20       # newest holes first, bounded per job
CLOSED_MAX_TRIES = 2       # empty fetches of a closed symbol before it is no longer requested
_LEDGER_LOCK = threading.Lock()
_SUB.update({k: v[0] for k, v in INTERVAL_KINDS.items()})
ALL_KINDS = tuple(_SUB)


# perp base -> spot base: Bybit lists both prefix (1000PEPEUSDT) and suffix (SHIB1000USDT)
_SPOT_PREFIX = re.compile(r"^(1000000|100000|10000|1000)(?=[A-Z])")
_SPOT_SUFFIX = re.compile(r"(1000|10000)$")


class RateLimiter:
    def __init__(self, per_sec):
        self.gap = 1.0 / per_sec
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        d = t - time.monotonic()
        if d > 0:
            time.sleep(d)


# global request throttle (requests/second, one shared limiter per process).  Bybit's public
# market-data budget is far higher (hundreds/s per IP) but an unattended multi-hour backfill
# stays conservative; MH_RL_PER_SEC lets an operator raise it without touching the code.
_RL = RateLimiter(float(os.environ.get("MH_RL_PER_SEC", "18")))
_TL = threading.local()


def _sess():
    s = getattr(_TL, "s", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = "v133-evo-research/1.0"
        _TL.s = s
    return s


class BybitFinal(RuntimeError):
    """A non-transient Bybit answer (bad symbol / parameter): retrying cannot help (review M3)."""


# retCodes worth retrying: server timeout, request-time drift, rate limit, internal error.
# Every other non-zero retCode (e.g. 10001 params error / unknown symbol) is final at once.
TRANSIENT_RETCODES = (10000, 10002, 10006, 10016)


def get(path, params, tries=6):
    url = C.REST + path
    for i in range(tries):
        _RL.wait()
        try:
            r = _sess().get(url, params=params, timeout=15)
            if r.status_code in (403, 429) or r.status_code >= 500:
                raise RuntimeError(f"http {r.status_code}")
            j = r.json()
            if j.get("retCode") == 10006:  # rate limit
                raise RuntimeError("rate limited")
            if j.get("retCode") != 0:
                msg = f"retCode {j.get('retCode')} {j.get('retMsg')}"
                if j.get("retCode") not in TRANSIENT_RETCODES:
                    raise BybitFinal(msg)
                raise RuntimeError(msg)
            return j["result"]
        except BybitFinal:
            raise
        except Exception as e:  # noqa: BLE001
            back = min(60, 2 ** i)
            log.warning("GET %s %s failed (%s) retry in %ss", path, params.get("symbol"), e, back)
            time.sleep(back)
    raise RuntimeError(f"GET {path} {params} failed after {tries} tries")


# ---------------------------------------------------------------- storage
def path_of(kind, sym):
    return os.path.join(C.HIST_DIR, _SUB[kind], f"{sym}.parquet")


def last_ts(kind, sym):
    p = path_of(kind, sym)
    if not os.path.exists(p):
        return None
    try:
        s = pd.read_parquet(p, columns=["ts"])["ts"]
        return int(s.max()) if len(s) else None
    except Exception:  # noqa: BLE001
        return None


def append(kind, sym, df):
    if df is None or df.empty:
        return 0
    p = path_of(kind, sym)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p):
        old = pd.read_parquet(p)
        df = pd.concat([old, df], ignore_index=True)
    df = df.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)
    tmp = p + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, p)
    return len(df)


# ---------------------------------------------------------------- fetchers
def _now_ms():
    return int(time.time() * 1000)


def bar_ms(kind):
    """Bar length in ms for a kline-like kind (1 h for the legacy kinds)."""
    return INTERVAL_KINDS.get(kind, (None, "60", H_MS))[2]


def fetch_kline_like(kind, sym, start_ms, end_ms=None, category="linear"):
    """kline / premium-index-price-kline, forward in 1000-bar windows (any interval).

    ``end_ms`` bounds the last bar open time (refill of a hole, closed symbols);
    kind ``spot`` reads the spot market (``category=spot``)."""
    if kind in INTERVAL_KINDS:
        path, interval = "/v5/market/kline", INTERVAL_KINDS[kind][1]
    else:
        path = "/v5/market/kline" if kind in ("kline", "spot") else "/v5/market/premium-index-price-kline"
        interval = "60"
    if kind == "spot":
        category = "spot"
    bms = bar_ms(kind)
    end_all = (_now_ms() // bms) * bms - bms  # last fully closed bar open time
    if end_ms is not None:
        end_all = min(end_all, int(end_ms))
    rows, s = [], start_ms
    empty = 0
    while s <= end_all:
        e = min(s + 999 * bms, end_all)
        res = get(path, {"category": category, "symbol": sym, "interval": interval,
                         "start": s, "end": e, "limit": 1000})
        lst = res.get("list") or []
        if not lst:
            empty += 1
        for x in lst:
            if kind in _KLINE_ROWS:
                rows.append((int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]),
                             float(x[5]), float(x[6])))
            else:
                rows.append((int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4])))
        s = e + bms
    if empty and rows:
        log.info("%s %s: %d empty window(s) inside the fetched range (hole check follows)",
                 kind, sym, empty)
    cols = ["ts", "open", "high", "low", "close"] + (["volume", "turnover"] if kind in _KLINE_ROWS else [])
    df = pd.DataFrame(rows, columns=cols)
    return df[(df.ts >= start_ms) & (df.ts <= end_all)]


FUND_MAX_GAP_MS = 8 * H_MS            # longest Bybit funding interval


def fetch_funding(sym, start_ms, end_ms=None, contiguous=False):
    """funding history, newest-first pages of 200 walking backwards to start_ms.

    ``contiguous`` (incremental run: rows up to ``start_ms`` are already stored): if the walk
    ends on an empty / short page *before* reaching ``start_ms`` there is a hole between the
    stored history and the oldest new row.  Appending would make it permanent (the next run
    starts after the newest row, audit E7), so nothing is returned and the next run retries.
    """
    rows, end = [], (_now_ms() if end_ms is None else int(end_ms))
    reached = False
    while True:
        res = get("/v5/market/funding/history", {"category": "linear", "symbol": sym,
                                                 "endTime": end, "limit": 200})
        lst = res.get("list") or []
        if not lst:
            break
        ts = [int(x["fundingRateTimestamp"]) for x in lst]
        rows += [(t, float(x["fundingRate"])) for t, x in zip(ts, lst) if t >= start_ms]
        mn = min(ts)
        if mn <= start_ms:
            reached = True
            break
        if len(lst) < 200:
            break
        end = mn - 1
    df = pd.DataFrame(rows, columns=["ts", "rate"])
    if contiguous and len(df) and not reached and int(df.ts.min()) - start_ms > FUND_MAX_GAP_MS + H_MS:
        log.warning("funding %s: walk stopped %.1f h short of the stored history - not appended "
                    "(retry next run)", sym, (int(df.ts.min()) - start_ms) / H_MS)
        return df.iloc[0:0]
    return df


def fetch_oi(sym, start_ms, end_ms=None):
    end_all = _now_ms() if end_ms is None else min(_now_ms(), int(end_ms))
    rows, s = [], start_ms
    while s <= end_all:
        e = min(s + 199 * H_MS, end_all)
        res = get("/v5/market/open-interest", {"category": "linear", "symbol": sym,
                                               "intervalTime": "1h", "startTime": s,
                                               "endTime": e, "limit": 200})
        for x in res.get("list") or []:
            rows.append((int(x["timestamp"]), float(x["openInterest"])))
        s = e + H_MS
    return pd.DataFrame(rows, columns=["ts", "oi"])


# ---------------------------------------------------------------- universe
SPOT_META = os.path.join(C.HIST_DIR, "spot_meta.parquet")
SPOT_STATUS = os.path.join(C.STATE_DIR, "spot_meta_status.json")
_SPOT_COLS = ("perp_symbol", "spot_symbol", "mult", "spot_first_ms", "price_ratio", "reject_reason")


def _spot_pairs():
    """{USDT spot symbol: status} for every spot pair Bybit lists (public, paginated)."""
    out, cursor = {}, None
    while True:
        p = {"category": "spot", "limit": 1000}
        if cursor:
            p["cursor"] = cursor
        res = get("/v5/market/instruments-info", p)
        for x in res.get("list") or []:
            if x.get("quoteCoin") == "USDT":
                out[x["symbol"]] = x.get("status")
        cursor = res.get("nextPageCursor")
        if not cursor:
            break
    return out


def _tickers(category):
    res = get("/v5/market/tickers", {"category": category})
    return {x["symbol"]: float(x.get("lastPrice") or 0) for x in res.get("list") or []}


def spot_candidates(perp):
    """[(spot symbol, multiplier)] for a perp, multiplier-prefixed / suffixed forms included.

    Bybit lists both ``1000PEPEUSDT``/``1000000MOGUSDT`` (prefix) and ``SHIB1000USDT`` (suffix);
    a bare ``1INCHUSDT`` or ``0GUSDT`` must stay intact (the regex needs a leading ``1`` + zeros).
    """
    if not perp.endswith("USDT"):
        return []
    base = perp[:-4]
    out = [(perp, 1)]
    m = re.match(r"^(10+)(.+)$", base)
    if m:
        out.append((m.group(2) + "USDT", int(m.group(1))))
    m = re.match(r"^(.+?)(10+)$", base)
    if m:
        out.append((m.group(1) + "USDT", int(m.group(2))))
    m = re.match(r"^(10+)(.+?)(10+)$", base)
    if m:
        out.append((m.group(2) + "USDT", int(m.group(1)) * int(m.group(3))))
    seen, uniq = set(), []
    for sym, mult in out:
        if sym not in seen:
            seen.add(sym)
            uniq.append((sym, mult))
    return uniq


def spot_first_ms(sym):
    """Open time (ms) of the first weekly spot kline = listing proxy (0 when unknown)."""
    res = get("/v5/market/kline", {"category": "spot", "symbol": sym, "interval": "W",
                                   "start": 0, "limit": 1000})
    lst = res.get("list") or []
    return int(min(int(x[0]) for x in lst)) if lst else 0


def spot_meta(perps, workers=4):
    """Perp -> Bybit USDT spot pair, listing proxy and price-ratio guard (public GET only).

    Kept in its own file because ``instruments()`` rewrites ``instruments.parquet`` every day
    with its own columns.  Only pairs that are **trading now** count (a closed spot market is
    treated as never hedgeable: conservative).  A price ratio outside +-5 % rejects the mapping
    so a ticker collision or a renamed token cannot fabricate a hedge leg.
    """
    t0 = time.time()
    spots = _spot_pairs()
    live = {s for s, st in spots.items() if st == "Trading"}
    spx, ppx = _tickers("spot"), _tickers("linear")
    rows, todo = [], []
    for s in perps:
        hit = None
        for sym, mult in spot_candidates(s):
            if sym not in live:
                continue
            ratio = ppx.get(s, 0.0) / max(spx.get(sym, 0.0) * mult, 1e-30) if ppx.get(s) else 0.0
            if ratio and abs(ratio - 1) > 0.05:
                rows.append((s, "", mult, 0, round(ratio, 4), "price_mismatch"))
            else:
                rows.append((s, sym, mult, 0, round(ratio, 4), ""))
                todo.append(s)
            hit = True
            break
        if not hit:
            rows.append((s, "", 1, 0, 0.0, "no_spot"))
    idx = {r[0]: i for i, r in enumerate(rows)}
    first = {}
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(spot_first_ms, rows[idx[s]][1]): rows[idx[s]][1] for s in todo}
        for f in as_completed(futs):
            sym = futs[f]
            try:
                first[sym] = f.result()
            except Exception as e:  # noqa: BLE001
                log.warning("spot first-week failed for %s: %s", sym, e)
    for s in todo:
        i = idx[s]
        r = rows[i]
        ms = int(first.get(r[1], 0))
        rows[i] = (r[0], r[1], r[2], ms, r[4], "" if ms else "no_kline")
    # a previous listing date is never dropped by a failed request
    try:
        prev = pd.read_parquet(SPOT_META)
        old = {r.perp_symbol: (r.spot_symbol, int(r.spot_first_ms or 0), int(r.mult or 1), float(r.price_ratio or 0))
               for r in prev.itertuples()}
    except Exception:  # noqa: BLE001
        old = {}
    for i, r in enumerate(rows):
        if not r[3] and r[0] in old and old[r[0]][1]:
            o = old[r[0]]
            rows[i] = (r[0], o[0], o[1] and o[2] or r[2], o[1], o[3] or r[4], r[5] or "")
    df = pd.DataFrame(rows, columns=list(_SPOT_COLS))
    os.makedirs(C.HIST_DIR, exist_ok=True)
    tmp = SPOT_META + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, SPOT_META)
    n_hit = int((df.spot_first_ms > 0).sum())
    st = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "perps": len(df), "hedgeable": n_hit,
          "no_spot": int((df.reject_reason == "no_spot").sum()),
          "price_mismatch": int((df.reject_reason == "price_mismatch").sum()),
          "no_kline": int((df.reject_reason == "no_kline").sum()),
          "elapsed_s": round(time.time() - t0, 1)}
    os.makedirs(C.STATE_DIR, exist_ok=True)
    with open(SPOT_STATUS + ".tmp", "w") as f:
        json.dump(st, f, indent=1)
    os.replace(SPOT_STATUS + ".tmp", SPOT_STATUS)
    log.info("spot_meta: %d/%d perps have a dated USDT spot pair (%.1fs)", n_hit, len(df),
             time.time() - t0)
    return df


def load_spot_meta():
    """{perp: spot_first_ms} (empty dict when the file is missing: carry stays locked)."""
    try:
        df = pd.read_parquet(SPOT_META)
        return {str(s): int(v or 0) for s, v in zip(df.perp_symbol, df.spot_first_ms)
                if int(v or 0) > 0}
    except Exception:  # noqa: BLE001
        return {}


def _inst_pages(status=None):
    out, cursor = [], None
    while True:
        p = {"category": "linear", "limit": 1000}
        if status:
            p["status"] = status
        if cursor:
            p["cursor"] = cursor
        res = get("/v5/market/instruments-info", p)
        out += res.get("list") or []
        cursor = res.get("nextPageCursor")
        if not cursor:
            break
    return out


# statuses requested in addition to the default listing (E6).  Whether Bybit's public
# instruments-info still returns closed perps for ``status=Closed`` is NOT verified offline:
# each request is fail-soft, and a symbol that silently disappears from every listing is
# recorded as ``Gone`` in the history file anyway.
EXTRA_STATUSES = ("Closed", "Delivering", "Settling")
_HIST_COLS = ("symbol", "launch_ms", "funding_interval_min", "status", "symbol_type",
              "delivery_ms", "first_seen_ms", "last_seen_ms", "gone_ms")


def inst_hist_path():
    return os.path.join(C.HIST_DIR, "instruments_hist.parquet")


def update_inst_hist(listed, now_ms=None):
    """Merge one listing snapshot into ``instruments_hist.parquet`` - rows are never dropped.

    ``listed``: {symbol: dict(launch_ms, funding_interval_min, status, symbol_type, delivery_ms)}
    for every USDT linear perp seen in this snapshot (any status).  A stored symbol that is in
    no listing any more becomes ``Gone`` (``gone_ms`` = first snapshot without it).
    """
    now_ms = _now_ms() if now_ms is None else int(now_ms)
    p = inst_hist_path()
    try:
        old = pd.read_parquet(p)
        rows = {str(r["symbol"]): dict(r) for r in old.to_dict("records")}
    except Exception:  # noqa: BLE001
        rows = {}
    for s, x in listed.items():
        r = rows.get(s, {"symbol": s, "first_seen_ms": now_ms, "gone_ms": 0, "last_seen_ms": 0})
        for k in ("launch_ms", "funding_interval_min", "status", "symbol_type", "delivery_ms"):
            if x.get(k) not in (None, ""):
                r[k] = x[k]
        if x.get("status") == "Trading":
            r["last_seen_ms"] = now_ms
            r["gone_ms"] = 0
        elif not int(r.get("gone_ms") or 0):
            r["gone_ms"] = now_ms
        rows[s] = r
    for s, r in rows.items():
        if s not in listed:
            r["status"] = "Gone"
            if not int(r.get("gone_ms") or 0):
                r["gone_ms"] = now_ms
    df = pd.DataFrame([{c: r.get(c) for c in _HIST_COLS} for r in rows.values()],
                      columns=list(_HIST_COLS))
    for c in ("launch_ms", "funding_interval_min", "delivery_ms", "first_seen_ms", "last_seen_ms", "gone_ms"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype("int64")
    for c in ("status", "symbol_type"):
        df[c] = df[c].fillna("").astype(str)
    df = df.sort_values("symbol").reset_index(drop=True)
    os.makedirs(C.HIST_DIR, exist_ok=True)
    tmp = p + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, p)
    return df


def instruments():
    out = _inst_pages()
    extra = []
    for st in EXTRA_STATUSES:
        try:
            extra += _inst_pages(st)
        except Exception as e:  # noqa: BLE001
            log.warning("instruments-info status=%s failed (%s): history keeps the old rows", st, e)
    tick = {x["symbol"]: float(x.get("turnover24h") or 0)
            for x in get("/v5/market/tickers", {"category": "linear"}).get("list") or []}
    rows, listed = [], {}
    for x in out + extra:
        if x.get("quoteCoin") != "USDT" or x.get("contractType") != "LinearPerpetual":
            continue
        if x.get("isPreListing") or x.get("status") == "PreLaunch":
            continue
        listed.setdefault(x["symbol"], {
            "launch_ms": int(x.get("launchTime") or 0),
            "funding_interval_min": int(x.get("fundingInterval") or 480),
            "status": x.get("status") or "", "symbol_type": x.get("symbolType") or "",
            "delivery_ms": int(x.get("deliveryTime") or 0)})
        if x.get("status") != "Trading" or x["symbol"] in {r["symbol"] for r in rows}:
            continue
        rows.append({"symbol": x["symbol"], "launch_ms": int(x.get("launchTime") or 0),
                     "funding_interval_min": int(x.get("fundingInterval") or 480),
                     "turnover24h": tick.get(x["symbol"], 0.0), "status": x["status"],
                     "symbol_type": x.get("symbolType") or ""})
    # today's list stays sorted by today's turnover: mh.paper.refresh takes its head().  The
    # panel never uses this order for its columns (audit F1).
    df = pd.DataFrame(rows).sort_values("turnover24h", ascending=False).reset_index(drop=True)
    os.makedirs(C.HIST_DIR, exist_ok=True)
    df.to_parquet(os.path.join(C.HIST_DIR, "instruments.parquet"), index=False)
    try:
        update_inst_hist(listed)
    except Exception as e:  # noqa: BLE001
        log.warning("instruments_hist update failed: %s", e)
    return df


def closed_symbols():
    """[(symbol, launch_ms, end_ms)] of perps in the history that no longer trade (E6)."""
    try:
        h = pd.read_parquet(inst_hist_path())
    except Exception:  # noqa: BLE001
        return []
    h = h[h.symbol_type.fillna("").isin(C.CRYPTO_SYMBOL_TYPES) & (h.status != "Trading")]
    out = []
    for r in h.itertuples():
        end = max(int(r.gone_ms or 0), int(r.delivery_ms or 0), int(r.last_seen_ms or 0))
        out.append((str(r.symbol), int(r.launch_ms or 0), (end + 2 * 86_400_000) if end else None))
    return out


# ---------------------------------------------------------------- holes (E7)
def _ledger_path(name):
    return os.path.join(C.HIST_DIR, name)


def _ledger_load(name):
    try:
        with open(_ledger_path(name)) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def _ledger_bump(name, k, rows):
    """tries += 1 (rows == 0) or mark filled; thread safe, atomic write."""
    with _LEDGER_LOCK:
        led = _ledger_load(name)
        e = led.get(k, {"tries": 0, "rows": 0})
        e["tries"] = int(e.get("tries", 0)) + (0 if rows else 1)
        e["rows"] = int(e.get("rows", 0)) + int(rows)
        e["ts"] = _now_ms()
        led[k] = e
        os.makedirs(C.HIST_DIR, exist_ok=True)
        tmp = _ledger_path(name) + f".{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w") as f:
            json.dump(led, f, indent=0, sort_keys=True)
        os.replace(tmp, _ledger_path(name))
        return e


def find_gaps(ts, bms):
    """Internal holes of a sorted open-time series -> [(first missing, last missing)]."""
    ts = np.asarray(sorted(set(int(x) for x in ts)), np.int64)
    if len(ts) < 2:
        return []
    d = np.diff(ts)
    i = np.nonzero(d > bms)[0]
    return [(int(ts[k] + bms), int(ts[k + 1] - bms)) for k in i]


def gap_key(kind, sym, gap):
    """Ledger key of a hole: (start, end).  A hole whose end moved (part of it was filled by
    another fetch) is a different hole and gets its own tries (review item 7)."""
    return f"{kind}:{sym}:{int(gap[0])}:{int(gap[1])}"


def refill_gaps(kind, sym, fetch_sym=None):
    """Refetch internal holes of a stored series; give up on a hole after GAP_MAX_TRIES."""
    if kind not in GAP_KINDS:
        return 0
    p = path_of(kind, sym)
    if not os.path.exists(p):
        return 0
    try:
        ts = pd.read_parquet(p, columns=["ts"])["ts"].values
    except Exception:  # noqa: BLE001
        return 0
    bms = H_MS if kind == "oi" else bar_ms(kind)
    gaps = find_gaps(ts, bms)
    if not gaps:
        return 0
    led = _ledger_load("_gaps.json")
    todo = [g for g in reversed(gaps)
            if int(led.get(gap_key(kind, sym, g), {}).get("tries", 0)) < GAP_MAX_TRIES
            and not int(led.get(gap_key(kind, sym, g), {}).get("rows", 0))][:GAP_MAX_PER_JOB]
    got = 0
    for a, b in todo:
        if kind == "oi":
            df = fetch_oi(fetch_sym or sym, a, end_ms=b)
            df = df[(df.ts >= a) & (df.ts <= b)]
        else:
            df = fetch_kline_like(kind, fetch_sym or sym, a, end_ms=b)
        n = len(df)
        if n:
            append(kind, sym, df)
            got += n
        _ledger_bump("_gaps.json", gap_key(kind, sym, (a, b)), n)
    return got


# ---------------------------------------------------------------- spot leg (F6)
_SPOT_MAP = None
_SPOT_LOCK = threading.Lock()


def _spot_map():
    """{perp: (spot symbol, spot_first_ms)} from spot_meta.parquet (read once per process)."""
    global _SPOT_MAP
    with _SPOT_LOCK:
        if _SPOT_MAP is None:
            try:
                df = pd.read_parquet(SPOT_META)
                _SPOT_MAP = {str(r.perp_symbol): (str(r.spot_symbol), int(r.spot_first_ms or 0))
                             for r in df.itertuples() if str(r.spot_symbol or "")}
            except Exception:  # noqa: BLE001
                _SPOT_MAP = {}
        return _SPOT_MAP


# ---------------------------------------------------------------- driver
def job(kind, sym, launch_ms, end_ms=None):
    """One (kind, symbol) incremental fetch + hole refill.  ``end_ms`` bounds closed symbols."""
    bms = bar_ms(kind)
    t0 = time.time()
    fetch_sym = sym
    if kind == "spot":
        m = _spot_map().get(sym)
        if not m:
            return kind, sym, 0, 0, 0.0
        fetch_sym, launch_ms = m[0], max(int(launch_ms or 0), int(m[1] or 0))
    lt = last_ts(kind, sym)
    start = max(C.HIST_START_MS, (launch_ms // bms) * bms)
    if lt is not None:
        start = lt + (1 if kind == "funding" else bms)
    if end_ms is not None and start > end_ms:
        df = pd.DataFrame()
    elif kind in ("kline", "premium", "spot") or kind in INTERVAL_KINDS:
        df = fetch_kline_like(kind, fetch_sym, start, end_ms=end_ms)
    elif kind == "funding":
        df = fetch_funding(sym, start, end_ms=end_ms, contiguous=lt is not None)
    else:
        df = fetch_oi(sym, start, end_ms=end_ms)
    n = append(kind, sym, df)
    filled = refill_gaps(kind, sym, fetch_sym=fetch_sym)
    if filled:
        n = len(pd.read_parquet(path_of(kind, sym), columns=["ts"]))
    return kind, sym, len(df) + filled, n, round(time.time() - t0, 1)


def pit_union(n, months=None, bucket_ms=2_592_000_000):
    """Union of the monthly (30-day bucket) point-in-time top-N by 1 h turnover.

    Storing "today's top 50" would keep only ~14 % of the symbols that ever entered the
    universe (measured 2026-11-16: 356 symbols over 73 months).  The union is the storage
    list; the evaluated universe is still cut point-in-time inside the panel.
    """
    inst = pd.read_parquet(os.path.join(C.HIST_DIR, "instruments.parquet"))
    inst = inst[inst.symbol_type.fillna("").isin(C.CRYPTO_SYMBOL_TYPES)]
    names = list(inst.symbol) + [s for s, _l, _e in closed_symbols() if s not in set(inst.symbol)]
    frames = []
    for s in names:
        p = os.path.join(C.HIST_DIR, "kline_60", f"{s}.parquet")
        if not os.path.exists(p):
            continue
        try:
            k = pd.read_parquet(p, columns=["ts", "turnover"])
        except Exception:  # noqa: BLE001
            continue
        if not len(k):
            continue
        m = (k.ts.values // bucket_ms).astype("int64")
        g = pd.DataFrame({"m": m, "t": k.turnover.values}).groupby("m").t.sum()
        frames.append(pd.DataFrame({"m": g.index.values, "sym": s, "turn": g.values}))
    if not frames:
        return []
    df = pd.concat(frames, ignore_index=True)
    last = int(df.m.max())
    if months:
        df = df[df.m > last - months]
    keep = set()
    for _, g in df.groupby("m"):
        keep |= set(g.nlargest(min(n, len(g)), "turn").sym)
    return sorted(keep)


def closed_count(j, new=None, err=None):
    """Book one attempt of a closed-symbol job (``j`` = (kind, sym, launch, end)) in
    ``_closed_fetch.json`` (review M3).  An empty fetch or a transient failure is one try; a
    final Bybit answer (``BybitFinal``) exhausts the budget at once.  Live symbols are ignored."""
    if len(j) <= 3 or j[3] is None:
        return None
    k = f"{j[0]}:{j[1]}"
    if isinstance(err, BybitFinal):
        e = None
        for _ in range(CLOSED_MAX_TRIES):
            e = _ledger_bump("_closed_fetch.json", k, 0)
        return e
    return _ledger_bump("_closed_fetch.json", k, 0 if err is not None else int(new or 0))


def oi_premium_top(inst, n, union=None):
    """Symbols that get OI / premium history: the point-in-time union of the monthly top-n
    by 1 h turnover (audit F3), plus today's head as a fallback while the kline history
    cannot rank yet.  Today's top-n alone kept only the names that are big *now*."""
    top = set(inst.symbol.head(n))
    try:
        top |= set((union or pit_union)(n))
    except Exception as e:  # noqa: BLE001
        log.warning("pit_union for OI/premium failed (%s): today's top %d only", e, n)
    return top


def write_status(st):
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    tmp = STATUS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, STATUS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--top", type=int, default=C.OI_PREMIUM_TOP)
    ap.add_argument("--intervals", default="",
                    help="extra native kline intervals to fetch, e.g. 5,15 (dirs kline_5/, kline_15/)")
    ap.add_argument("--pit-union", type=int, default=0,
                    help="restrict to the union of monthly PIT top-N by 1 h turnover")
    ap.add_argument("--pit-months", type=int, default=0,
                    help="only buckets within the last N months for --pit-union (0 = full history)")
    ap.add_argument("--all-crypto", action="store_true",
                    help="with --intervals: every trading crypto perp, ignoring --pit-union")
    ap.add_argument("--no-refresh", action="store_true",
                    help="reuse the stored instruments.parquet / spot_meta.parquet (no metadata GETs)")
    ap.add_argument("--spot-only", action="store_true",
                    help="refresh only spot_symbol / spot_first_ms on the existing instruments.parquet")
    a = ap.parse_args()
    os.makedirs(C.LOG_DIR, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(C.LOG_DIR, "histfetch.log")),
                                  logging.StreamHandler()])
    if a.spot_only:
        df = pd.read_parquet(os.path.join(C.HIST_DIR, "instruments.parquet"))
        try:
            sm = spot_meta(list(df.symbol))
            print(f"spot-only: {int((sm.spot_first_ms > 0).sum())}/{len(sm)} perps have a dated "
                  f"USDT spot pair -> {SPOT_META}")
        except Exception as e:  # noqa: BLE001
            print(f"spot-only failed, previous spot_meta.parquet kept: {e}")
        return
    if a.no_refresh:
        inst = pd.read_parquet(os.path.join(C.HIST_DIR, "instruments.parquet"))
    else:
        inst = instruments()
        try:                                 # spot listing metadata (carry hedge leg)
            spot_meta(list(inst.symbol))
        except Exception as e:  # noqa: BLE001
            log.warning("spot_meta refresh failed (%s): previous file kept", e)
        inst = pd.read_parquet(os.path.join(C.HIST_DIR, "instruments.parquet"))
    inst = inst[inst.symbol_type.fillna("").isin(C.CRYPTO_SYMBOL_TYPES)]   # crypto perps only
    intervals = [int(x) for x in a.intervals.split(",") if x.strip().isdigit()]
    ivals = {5: "kline5", 15: "kline15", 240: "kline240", 1440: "kline1440"}
    kinds = [k for k in a.kinds.split(",") if k in KINDS]
    kinds += [ivals[i] for i in intervals if i in ivals]
    if a.pit_union and not a.all_crypto:
        uni = set(pit_union(a.pit_union, a.pit_months or None))
        log.info("PIT union top%d%s: %d symbols", a.pit_union,
                 " (last %d months)" % a.pit_months if a.pit_months else " (full history)", len(uni))
        inst = inst[inst.symbol.isin(uni)]
    if a.symbols:
        want = set(a.symbols.split(","))
        inst = inst[inst.symbol.isin(want)]
    top = oi_premium_top(inst, a.top) if ("oi" in kinds or "premium" in kinds) else set()
    # closed / delisted perps from the never-dropped history (E6), bounded at their end
    closed = [] if (a.symbols or intervals) else closed_symbols()
    cled = _ledger_load("_closed_fetch.json")
    live = set(inst.symbol)
    jobs = []
    for k in kinds:  # cheap kinds first for every symbol, heavy kinds after
        for _, r in inst.iterrows():
            if k in ("oi", "premium") and r.symbol not in top:
                continue
            jobs.append((k, r.symbol, int(r.launch_ms)))
        for s, lm, end in closed:
            if s in live or k == "spot":
                continue
            if k in ("oi", "premium") and s not in top:
                continue
            if int(cled.get(f"{k}:{s}", {}).get("tries", 0)) >= CLOSED_MAX_TRIES:
                continue
            jobs.append((k, s, int(lm), end))
    global STATUS
    if intervals:                     # keep the daily incremental job's status file untouched
        STATUS = os.path.join(C.STATE_DIR, "histfetch_5tf_status.json")
    st = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": len(jobs), "done": 0,
          "failed": [], "rows": {k: 0 for k in kinds}, "symbols": int(len(inst)),
          "kinds": kinds, "state": "running"}
    write_status(st)
    log.info("histfetch: %d symbols, %d jobs, kinds=%s", len(inst), len(jobs), kinds)
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(job, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            j = futs[f]
            try:
                k, s, new, tot, sec = f.result()
                closed_count(j, new=new)                  # closed symbol: count empty fetches
                st["rows"][k] += new
                if i % 25 == 0 or new > 5000:
                    log.info("[%d/%d] %s %s +%d (total %d) %.1fs", i, len(jobs), k, s, new, tot, sec)
            except Exception as e:  # noqa: BLE001
                closed_count(j, err=e)                    # M3: failures count too
                st["failed"].append(f"{j[0]}:{j[1]}:{e}"[:200])
                log.error("job %s failed: %s", j[:2], e)
            st["done"] = i
            if i % 50 == 0:
                st["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
                write_status(st)
    st["state"] = "ok" if not st["failed"] else "partial"
    st["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_status(st)
    log.info("histfetch done: %s", {k: v for k, v in st.items() if k != "failed"})


if __name__ == "__main__":
    main()
