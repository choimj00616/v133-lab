"""Extra PUBLIC market-data collector for the mid-horizon lane (COLLECT-ONLY, paper project).

Nothing in this module reads or scores the data it writes: it is stored raw, with the
exchange's own timestamps, for a later pre-registered research epoch.  No keys, no order
endpoints, GET requests to public market-data paths only.

Bybit v5 (same host / client conventions as mh.histfetch), USDT linear perps of the crypto
universe, one parquet per symbol under data/hist/<dir>/<SYM>.parquet:

  x_bybit_lsr_60/     ts buy_ratio sell_ratio fetched_ms        GET /v5/market/account-ratio (1h)
  x_bybit_mark_60/    ts open high low close fetched_ms         GET /v5/market/mark-price-kline (60)
  x_bybit_index_60/   ts open high low close fetched_ms         GET /v5/market/index-price-kline (60)

Binance USD-M futures (fapi), USDT PERPETUAL symbols whose base coin also exists on Bybit.
Files are keyed by the BINANCE symbol (raw source naming); the Bybit <-> Binance join table is
data/hist/x_symbol_map.parquet:

  x_binance_kline_60/ ts open high low close volume close_time quote_volume trades
                      taker_buy_base taker_buy_quote fetched_ms  GET /fapi/v1/klines (1h, closed bars only)
  x_binance_funding/  ts rate mark_price fetched_ms              GET /fapi/v1/fundingRate
  x_binance_oi_60/    ts sum_oi sum_oi_value fetched_ms          GET /futures/data/openInterestHist (1h)

``ts`` is always the exchange-reported time in ms UTC; ``fetched_ms`` is the local receipt time.
Incremental per (kind, symbol) from the last stored ``ts``; atomic parquet writes.  A failure of
one job or one kind never aborts the others.  Binance 418 / 403 / 451 stops every further
Binance request of the run (Bybit kinds continue); 429 backs off (Retry-After honoured).

  python -m mh.xfetch                                  # dry-run: prints the plan, writes nothing
  python -m mh.xfetch --run --kinds lsr,bnfund --workers 4 --max-symbols 10
"""
import argparse
import json
import logging
import os
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import histfetch as H  # noqa: E402
from mh import mhconfig as C  # noqa: E402

log = logging.getLogger("xfetch")
H_MS = 3_600_000
DAY_MS = 86_400_000

# overridable in tests
HIST_DIR = C.HIST_DIR
STATE_DIR = C.STATE_DIR
BYBIT_BASE = C.REST
BINANCE_BASE = os.environ.get("XF_BINANCE_BASE", "https://fapi.binance.com")

# kind -> (directory, source)
KINDS = {
    "lsr": ("x_bybit_lsr_60", "bybit"),
    "bymark": ("x_bybit_mark_60", "bybit"),
    "byindex": ("x_bybit_index_60", "bybit"),
    "bnkline": ("x_binance_kline_60", "binance"),
    "bnfund": ("x_binance_funding", "binance"),
    "bnoi": ("x_binance_oi_60", "binance"),
}
COLS = {
    "lsr": ["ts", "buy_ratio", "sell_ratio", "fetched_ms"],
    "bymark": ["ts", "open", "high", "low", "close", "fetched_ms"],
    "byindex": ["ts", "open", "high", "low", "close", "fetched_ms"],
    "bnkline": ["ts", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
                "taker_buy_base", "taker_buy_quote", "fetched_ms"],
    "bnfund": ["ts", "rate", "mark_price", "fetched_ms"],
    "bnoi": ["ts", "sum_oi", "sum_oi_value", "fetched_ms"],
}
SYMBOL_MAP_FILE = "x_symbol_map.parquet"

# page sizes (module level so tests can shrink them)
LSR_LIMIT = 500
BN_KLINE_LIMIT = 1000            # request weight 5 for 500 <= limit <= 1000 (per Binance docs, verify)
BN_FUND_LIMIT = 1000
BN_OI_LIMIT = 500
BN_OI_DAYS = int(os.environ.get("XF_BN_OI_DAYS", "29"))   # Binance serves ~30 d of OI hist (verify)

# ------------------------------------------------------------------------------ rate limiting
_sleep = time.sleep


def _now_ms():
    return int(time.time() * 1000)


class Limiter:
    """Spaces calls ``cost`` seconds apart (shared across threads); ``penalize`` adds a pause."""

    def __init__(self):
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self, cost):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + cost
        d = t - time.monotonic()
        if d > 0:
            _sleep(d)

    def penalize(self, seconds):
        with self.lock:
            self.next = max(self.next, time.monotonic() + seconds)


# Bybit: deliberately below histfetch's 18/s (it may run in the same minute on the same IP).
BYBIT_PER_SEC = float(os.environ.get("XF_BYBIT_PER_SEC", "8"))
# Binance fapi: documented IP budget 2400 weight/min; stay at one third of it by default.
BN_WEIGHT_PER_MIN = float(os.environ.get("XF_BN_WEIGHT_PER_MIN", "800"))
# endpoint specific minimum spacing in seconds (documented separate budgets, verify on server):
# fundingRate 500 req / 5 min / IP -> 0.8 s (75 %); openInterestHist 1000 req / 5 min / IP -> 0.5 s (60 %)
BN_ENDPOINT_GAP = {"/fapi/v1/fundingRate": 0.8, "/futures/data/openInterestHist": 0.5}
_BYBIT_RL = Limiter()
_BN_GLOBAL = Limiter()
_BN_EP = defaultdict(Limiter)
_BN_BAN = threading.Event()
_TL = threading.local()


def _sess():
    s = getattr(_TL, "s", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = "v133-evo-research/1.0"
        _TL.s = s
    return s


def _http_get(url, params, timeout=20):
    """-> (status, headers dict, parsed json or None).  The only network call; tests patch it."""
    r = _sess().get(url, params=params, timeout=timeout)
    try:
        body = r.json()
    except ValueError:
        body = None
    return r.status_code, dict(r.headers), body


class BinanceBan(RuntimeError):
    """418 / 403 / 451: every further Binance request of this run is stopped."""


class BinanceFinal(RuntimeError):
    """Non-transient Binance answer for one request (bad symbol / parameter)."""


def bybit_get(path, params, tries=6):
    for i in range(tries):
        _BYBIT_RL.wait(1.0 / BYBIT_PER_SEC)
        try:
            st, _hd, j = _http_get(BYBIT_BASE + path, params)
            if st in (403, 429) or st >= 500:
                raise RuntimeError(f"http {st}")
            if not isinstance(j, dict):
                raise RuntimeError("non-json answer")
            rc = j.get("retCode")
            if rc != 0:
                msg = f"retCode {rc} {j.get('retMsg')}"
                if rc not in H.TRANSIENT_RETCODES:
                    raise H.BybitFinal(msg)
                raise RuntimeError(msg)
            return j.get("result") or {}
        except H.BybitFinal:
            raise
        except Exception as e:  # noqa: BLE001
            back = min(60, 2 ** i)
            log.warning("bybit GET %s %s failed (%s) retry in %ss", path, params.get("symbol"), e, back)
            _sleep(back)
    raise RuntimeError(f"bybit GET {path} {params.get('symbol')} failed after {tries} tries")


def binance_get(path, params, weight, tries=5):
    for i in range(tries):
        if _BN_BAN.is_set():
            raise BinanceBan("Binance requests stopped earlier in this run")
        _BN_GLOBAL.wait(weight * 60.0 / BN_WEIGHT_PER_MIN)
        gap = BN_ENDPOINT_GAP.get(path)
        if gap:
            _BN_EP[path].wait(gap)
        try:
            st, hd, j = _http_get(BINANCE_BASE + path, params)
        except requests.RequestException as e:
            back = min(60, 2 ** i)
            log.warning("binance GET %s %s network error (%s) retry in %ss", path, params.get("symbol"), e, back)
            _sleep(back)
            continue
        hd = {str(k).lower(): v for k, v in (hd or {}).items()}
        try:
            used = int(hd.get("x-mbx-used-weight-1m", 0))
        except (TypeError, ValueError):
            used = 0
        if used > 1800:                      # 75 % of 2400/min: cool down regardless of status
            _BN_GLOBAL.penalize(15)
        if st in (418, 403, 451):
            _BN_BAN.set()
            raise BinanceBan(f"http {st} on {path}: stopping all Binance requests this run")
        if st == 429:
            try:
                ra = float(hd.get("retry-after", 0))
            except (TypeError, ValueError):
                ra = 0.0
            back = max(ra, min(120.0, 5.0 * 2 ** i))
            log.warning("binance 429 on %s: back off %.0fs (try %d/%d)", path, back, i + 1, tries)
            _BN_GLOBAL.penalize(back)
            continue
        if st >= 500:
            back = min(60, 2 ** i)
            log.warning("binance http %s on %s: retry in %ss", st, path, back)
            _BN_GLOBAL.penalize(back)
            continue
        if st != 200:
            msg = (j or {}).get("msg") if isinstance(j, dict) else None
            raise BinanceFinal(f"http {st} {path} {params.get('symbol')}: {msg}")
        if j is None:
            raise RuntimeError(f"binance non-json answer on {path}")
        return j
    raise RuntimeError(f"binance GET {path} {params.get('symbol')} failed after {tries} tries")


# ------------------------------------------------------------------------------ storage
def kind_dir(kind):
    return os.path.join(HIST_DIR, KINDS[kind][0])


def path_of(kind, key):
    return os.path.join(kind_dir(kind), f"{key}.parquet")


def last_ts(kind, key):
    p = path_of(kind, key)
    if not os.path.exists(p):
        return None
    try:
        s = pd.read_parquet(p, columns=["ts"])["ts"]
        return int(s.max()) if len(s) else None
    except Exception:  # noqa: BLE001
        return None


def atomic_parquet(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def append(kind, key, df):
    """Merge new rows into the symbol file (dedupe on ts, keep last, sorted).  Returns total rows."""
    if df is None or df.empty:
        return 0
    p = path_of(kind, key)
    df = df[COLS[kind]]
    if os.path.exists(p):
        df = pd.concat([pd.read_parquet(p), df], ignore_index=True)
    df = df.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)
    atomic_parquet(df, p)
    return len(df)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def status_path():
    return os.path.join(STATE_DIR, "xfetch_status.json")


def state_path():
    return os.path.join(STATE_DIR, "xfetch_state.json")


_NOTES = []
_NOTES_LOCK = threading.Lock()


def _note(kind, msg):
    log.warning("%s: %s", kind, msg)
    with _NOTES_LOCK:
        if len(_NOTES) < 50:
            _NOTES.append(f"{kind}: {msg}")


# ------------------------------------------------------------------------------ fetchers
def _frame(kind, rows, now):
    cols = COLS[kind][:-1]
    df = pd.DataFrame(rows, columns=cols)
    df["fetched_ms"] = int(now)
    return df


def fetch_bybit_kline(kind, sym, start_ms, now):
    """mark / index price kline, forward in 1000-bar windows (closed bars only)."""
    path = "/v5/market/mark-price-kline" if kind == "bymark" else "/v5/market/index-price-kline"
    end_all = (now // H_MS) * H_MS - H_MS
    s = -(-int(start_ms) // H_MS) * H_MS
    rows = []
    while s <= end_all:
        e = min(s + 999 * H_MS, end_all)
        res = bybit_get(path, {"category": "linear", "symbol": sym, "interval": "60",
                               "start": s, "end": e, "limit": 1000})
        for x in res.get("list") or []:
            rows.append((int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4])))
        s = e + H_MS
    df = _frame(kind, rows, now)
    return df[(df.ts >= start_ms) & (df.ts <= end_all)]


def fetch_lsr(sym, start_ms, now):
    """account-ratio 1h, newest-first pages walking back.  ``start_ms`` None = take whatever the
    API serves (history depth is not assumed; to be verified on the server)."""
    rows, end, pages = [], int(now), 0
    reached = start_ms is None
    while pages < 5000:
        pages += 1
        p = {"category": "linear", "symbol": sym, "period": "1h", "endTime": end, "limit": LSR_LIMIT}
        if start_ms is not None:
            p["startTime"] = int(start_ms)
        lst = bybit_get("/v5/market/account-ratio", p).get("list") or []
        if not lst:
            break
        ts = [int(x["timestamp"]) for x in lst]
        rows += [(t, float(x["buyRatio"]), float(x["sellRatio"]))
                 for t, x in zip(ts, lst) if start_ms is None or t >= start_ms]
        mn = min(ts)
        if start_ms is not None and mn <= start_ms:
            reached = True
            break
        if len(lst) < LSR_LIMIT:
            break
        end = mn - 1
    df = _frame("lsr", rows, now)
    if start_ms is not None and len(df) and not reached and int(df.ts.min()) - start_ms > 2 * H_MS:
        _note("lsr", f"{sym}: walk ended {(int(df.ts.min()) - start_ms) / H_MS:.1f} h after the stored "
                     f"history (API depth limit or hole); appended as served")
    return df


def fetch_bn_kline(sym, start_ms, now):
    rows, s = [], int(start_ms)
    while s <= now:
        lst = binance_get("/fapi/v1/klines", {"symbol": sym, "interval": "1h", "startTime": s,
                                              "limit": BN_KLINE_LIMIT}, weight=5)
        if not lst:
            break
        for x in lst:
            if int(x[6]) >= now:             # still-open bar: never stored
                continue
            rows.append((int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]),
                         int(x[6]), float(x[7]), int(x[8]), float(x[9]), float(x[10])))
        last_open = int(lst[-1][0])
        if len(lst) < BN_KLINE_LIMIT or last_open + 1 <= s:
            break
        s = last_open + 1
    return _frame("bnkline", rows, now)


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def fetch_bn_funding(sym, start_ms, now):
    rows, s = [], int(start_ms)
    while s <= now:
        lst = binance_get("/fapi/v1/fundingRate", {"symbol": sym, "startTime": s,
                                                   "limit": BN_FUND_LIMIT}, weight=1)
        if not lst:
            break
        for x in lst:
            rows.append((int(x["fundingTime"]), float(x["fundingRate"]), _f(x.get("markPrice"))))
        last = max(int(x["fundingTime"]) for x in lst)
        if len(lst) < BN_FUND_LIMIT or last + 1 <= s:
            break
        s = last + 1
    return _frame("bnfund", rows, now)


def fetch_bn_oi(sym, start_ms, now):
    rows = []
    s = max(int(start_ms), now - BN_OI_DAYS * DAY_MS)          # Binance serves ~30 d only (verify)
    while s <= now:
        e = min(s + (BN_OI_LIMIT - 1) * H_MS, now)
        lst = binance_get("/futures/data/openInterestHist",
                          {"symbol": sym, "period": "1h", "limit": BN_OI_LIMIT, "startTime": s, "endTime": e},
                          weight=1)
        for x in lst or []:
            t = int(x["timestamp"])
            if t <= now:
                rows.append((t, float(x["sumOpenInterest"]), float(x["sumOpenInterestValue"])))
        s = e + 1
    return _frame("bnoi", rows, now)


FETCH = {
    "lsr": lambda sym, s, now: fetch_lsr(sym, s, now),
    "bymark": lambda sym, s, now: fetch_bybit_kline("bymark", sym, s, now),
    "byindex": lambda sym, s, now: fetch_bybit_kline("byindex", sym, s, now),
    "bnkline": fetch_bn_kline,
    "bnfund": fetch_bn_funding,
    "bnoi": fetch_bn_oi,
}


# ------------------------------------------------------------------------------ universe / mapping
def bybit_universe():
    """{bybit symbol: launch_ms} of trading crypto USDT linear perps (same filter as histfetch)."""
    out = {}
    for x in H._inst_pages():
        if x.get("quoteCoin") != "USDT" or x.get("contractType") != "LinearPerpetual":
            continue
        if x.get("isPreListing") or x.get("status") != "Trading":
            continue
        if (x.get("symbolType") or "") not in C.CRYPTO_SYMBOL_TYPES:
            continue
        out[x["symbol"]] = int(x.get("launchTime") or 0)
    return out


def binance_universe():
    """{binance symbol: dict(base, onboard_ms)} of TRADING USDT PERPETUAL contracts."""
    info = binance_get("/fapi/v1/exchangeInfo", {}, weight=10)
    out = {}
    for x in info.get("symbols") or []:
        if x.get("contractType") != "PERPETUAL" or x.get("quoteAsset") != "USDT" or x.get("status") != "TRADING":
            continue
        out[x["symbol"]] = {"base": x.get("baseAsset") or "", "onboard_ms": int(x.get("onboardDate") or 0)}
    return out


_PRE = re.compile(r"^(1000000|100000|10000|1000|1M)(?=[A-Z])")
_SUF = re.compile(r"^(.+?[A-Z])(10000|1000)$")
_MULT = {"1M": 1_000_000}


def canon_base(base):
    """base coin -> (core, multiplier): 1000PEPE -> (PEPE, 1000), SHIB1000 -> (SHIB, 1000),
    1MBABYDOGE -> (BABYDOGE, 1e6); 1INCH / 0G stay intact (needs 1 + zeros + a letter)."""
    m = _PRE.match(base)
    if m:
        return base[m.end():], _MULT.get(m.group(1)) or int(m.group(1))
    m = _SUF.match(base)
    if m:
        return m.group(1), int(m.group(2))
    return base, 1


def map_symbols(bybit_syms, binance):
    """Explicit Bybit -> Binance table.  Only unambiguous, same-multiplier matches are 'mapped'.

    reason: '' | no_binance | mult_mismatch | ambiguous_binance | ambiguous_bybit.
    ``binance`` = {symbol: {"base": ..., ...}}."""
    by_core = defaultdict(list)
    for s, i in binance.items():
        core, mult = canon_base(i["base"])
        by_core[core].append((s, mult))
    rows = []
    for b in sorted(bybit_syms):
        base = b[:-4] if b.endswith("USDT") else b
        core, mult = canon_base(base)
        cands = by_core.get(core, [])
        same = [s for s, m in cands if m == mult]
        bn, reason = "", ""
        if not cands:
            reason = "no_binance"
        elif len(same) == 1:
            bn = same[0]
        elif not same:
            reason = "mult_mismatch"
        elif b in same:
            bn = b
        else:
            reason = "ambiguous_binance"
        bn_mult = next((m for s, m in cands if s == bn), 0)
        rows.append({"bybit_symbol": b, "binance_symbol": bn, "core": core, "bybit_mult": mult,
                     "binance_mult": bn_mult, "reason": reason})
    cnt = defaultdict(int)
    for r in rows:
        if r["binance_symbol"]:
            cnt[r["binance_symbol"]] += 1
    for r in rows:
        if r["binance_symbol"] and cnt[r["binance_symbol"]] > 1:
            r["binance_symbol"], r["binance_mult"], r["reason"] = "", 0, "ambiguous_bybit"
    for r in rows:
        r["status"] = "mapped" if r["binance_symbol"] else "skip"
    return rows


def log_mapping(rows):
    n = sum(1 for r in rows if r["status"] == "mapped")
    reasons = defaultdict(int)
    for r in rows:
        if r["status"] == "skip":
            reasons[r["reason"]] += 1
    log.info("symbol map: %d mapped, skipped %s", n, dict(reasons))
    for r in rows:
        if r["status"] == "mapped" and (r["bybit_symbol"] != r["binance_symbol"] or r["bybit_mult"] != 1):
            log.info("map %s -> %s (core %s, x%d)", r["bybit_symbol"], r["binance_symbol"], r["core"], r["bybit_mult"])
        elif r["status"] == "skip" and r["reason"] != "no_binance":
            log.warning("map SKIP %s: %s (core %s, x%d)", r["bybit_symbol"], r["reason"], r["core"], r["bybit_mult"])
    return n, dict(reasons)


# ------------------------------------------------------------------------------ driver
def job(kind, key, floor_ms, since_ms):
    now = _now_ms()
    lt = last_ts(kind, key)
    start = lt + 1 if lt is not None else max(int(floor_ms or 0), C.HIST_START_MS)
    start = max(start, int(since_ms or 0))
    if kind == "lsr" and lt is None and not since_ms:
        start = None                       # first run: no startTime, accept whatever depth is served
    df = FETCH[kind](key, start, now)
    total = append(kind, key, df)
    if not total and os.path.exists(path_of(kind, key)):
        total = len(pd.read_parquet(path_of(kind, key), columns=["ts"]))
    return len(df), total


def build_plan(kinds, bybit_uni, bn_uni, mapping, max_symbols=0, only=None):
    """{kind: [(key, floor_ms)]}"""
    plan = {}
    by = sorted(bybit_uni)
    if only:
        by = [s for s in by if s in only]
    if max_symbols:
        by = by[:max_symbols]
    mapped = {r["bybit_symbol"]: r["binance_symbol"] for r in mapping if r["status"] == "mapped"}
    for k in kinds:
        if KINDS[k][1] == "bybit":
            plan[k] = [(s, bybit_uni[s]) for s in by]
        else:
            plan[k] = [(mapped[s], bn_uni[mapped[s]]["onboard_ms"]) for s in by if s in mapped]
    return plan


def run(kinds, workers=4, max_symbols=0, only=None, since_days=0, dry_run=True):
    _BN_BAN.clear()
    with _NOTES_LOCK:
        del _NOTES[:]
    st = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": "dry-run" if dry_run else "run",
          "state": "running", "kinds": {}, "binance_stopped": False, "notes": [],
          "paper_only": True, "note": "collect-only; not used for any score"}
    need_bn = any(KINDS[k][1] == "binance" for k in kinds)
    need_by = True                                    # Binance mapping needs the Bybit universe
    bybit_uni, bn_uni, mapping = {}, {}, []
    try:
        if need_by:
            bybit_uni = bybit_universe()
    except Exception as e:  # noqa: BLE001
        st["universe_error_bybit"] = str(e)[:200]
        log.error("bybit universe failed: %s", e)
    if need_bn and bybit_uni:
        try:
            bn_uni = binance_universe()
            mapping = map_symbols(list(bybit_uni), bn_uni)
            n, reasons = log_mapping(mapping)
            st["mapping"] = {"mapped": n, "skipped": reasons, "bybit": len(bybit_uni), "binance": len(bn_uni)}
            if not dry_run:
                atomic_parquet(pd.DataFrame(mapping, columns=["bybit_symbol", "binance_symbol", "core", "bybit_mult",
                                                              "binance_mult", "status", "reason"]),
                               os.path.join(HIST_DIR, SYMBOL_MAP_FILE))
        except Exception as e:  # noqa: BLE001
            st["universe_error_binance"] = str(e)[:200]
            st["binance_stopped"] = _BN_BAN.is_set()
            log.error("binance universe/mapping failed: %s", e)
    plan = build_plan(kinds, bybit_uni, bn_uni, mapping, max_symbols, only)
    since_ms = _now_ms() - int(since_days) * DAY_MS if since_days else 0
    for k in kinds:
        st["kinds"][k] = {"dir": KINDS[k][0], "source": KINDS[k][1], "jobs": len(plan.get(k, [])), "done": 0,
                          "rows_new": 0, "symbols_with_data": 0, "last_ts_max": None, "failed": [],
                          "error": None}
    if dry_run:
        for k in kinds:
            ks = st["kinds"][k]
            have = sum(1 for key, _ in plan.get(k, []) if os.path.exists(path_of(k, key)))
            ks["stored_symbols"] = have
            print(f"[dry-run] {k:8s} -> {kind_dir(k)}: {ks['jobs']} symbols ({have} already stored), "
                  f"source={KINDS[k][1]}")
        if "mapping" in st:
            print(f"[dry-run] Binance mapping: {st['mapping']}")
        st["state"] = "dry-run"
        print("[dry-run] nothing written; add --run to fetch")
        return st
    write_json(status_path(), st)
    for k in kinds:
        ks = st["kinds"][k]
        try:
            jobs = plan.get(k, [])
            with ThreadPoolExecutor(max(1, workers)) as ex:
                futs = {ex.submit(job, k, key, fl, since_ms): key for key, fl in jobs}
                for i, f in enumerate(as_completed(futs), 1):
                    key = futs[f]
                    try:
                        new, total = f.result()
                        ks["rows_new"] += new
                        ks["symbols_with_data"] += 1 if total else 0
                    except BinanceBan as e:
                        ks["failed"].append(f"{key}:{e}"[:160])
                        st["binance_stopped"] = True
                    except Exception as e:  # noqa: BLE001
                        ks["failed"].append(f"{key}:{e}"[:160])
                        log.error("%s %s failed: %s", k, key, e)
                    ks["done"] = i
                    if i % 50 == 0:
                        write_json(status_path(), st)
            tss = [t for key, _ in jobs for t in [last_ts(k, key)] if t is not None]
            ks["last_ts_max"] = max(tss) if tss else None
            ks["failed_count"] = len(ks["failed"])
            ks["failed"] = ks["failed"][:20]
        except Exception as e:  # noqa: BLE001
            ks["error"] = str(e)[:200]
            log.error("kind %s aborted: %s", k, e)
        write_json(status_path(), st)
    st["binance_stopped"] = st["binance_stopped"] or _BN_BAN.is_set()
    bad = [k for k, v in st["kinds"].items() if v["error"] or v.get("failed_count")]
    st["state"] = "ok" if not bad and not st["binance_stopped"] else "partial"
    st["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with _NOTES_LOCK:
        st["notes"] = list(_NOTES)
    write_json(status_path(), st)
    write_json(state_path(), {"last_run_ms": _now_ms(), "state": st["state"],
                              "kinds": {k: {"rows_new": v["rows_new"], "last_ts_max": v["last_ts_max"]}
                                        for k, v in st["kinds"].items()}})
    log.info("xfetch done: %s", {k: (v["rows_new"], v.get("failed_count", 0)) for k, v in st["kinds"].items()})
    return st


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kinds", default=",".join(KINDS), help="comma list of: " + ",".join(KINDS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-symbols", type=int, default=0, help="first N Bybit symbols (sorted); 0 = all")
    ap.add_argument("--symbols", default="", help="comma list of Bybit symbols to restrict to")
    ap.add_argument("--since-days", type=int, default=0, help="cap the initial depth (0 = from listing)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan only (this is also the default)")
    ap.add_argument("--run", action="store_true", help="actually fetch and write (default is dry-run)")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    kinds = [k for k in a.kinds.split(",") if k in KINDS]
    if not kinds:
        print("no valid --kinds", file=sys.stderr)
        return 2
    dry = a.dry_run or not a.run
    handlers = [logging.StreamHandler()]
    if not dry:
        os.makedirs(C.LOG_DIR, exist_ok=True)
        handlers.append(logging.FileHandler(os.path.join(C.LOG_DIR, "xfetch.log")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)
    only = {s for s in a.symbols.split(",") if s} or None
    st = run(kinds, workers=a.workers, max_symbols=a.max_symbols, only=only, since_days=a.since_days, dry_run=dry)
    return 0 if st["state"] in ("ok", "dry-run", "partial") else 1


if __name__ == "__main__":
    sys.exit(main())
