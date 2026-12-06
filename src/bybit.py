"""Bybit v5 public REST helpers (read-only, no API key, public market data)."""
import asyncio
import json
import time
import urllib.parse

import aiohttp

import config

_UA = {"User-Agent": "v133-evo/1.1 (paper research)"}

# Bybit v5 retCodes worth retrying: rate limit (10006), too many visits (10018),
# server/timeout errors (10000, 10016).  Anything else (10001 bad params / unknown
# symbol, ...) fails the same way on every retry (E17).
RETRY_RET_CODES = {10000, 10006, 10016, 10018}
RATE_RET_CODES = {10006, 10018}
_breaker = {"until": 0.0, "why": ""}     # process-wide REST circuit breaker


class BybitError(RuntimeError):
    """A public REST call failed; ``retryable`` False means do not repeat it."""

    def __init__(self, msg, retryable=True):
        super().__init__(msg)
        self.retryable = retryable


def breaker_open(now=None):
    now = time.monotonic() if now is None else now
    return now < _breaker["until"]


def _trip(seconds, why):
    _breaker["until"] = max(_breaker["until"], time.monotonic() + float(seconds))
    _breaker["why"] = why


async def _get(session, path, params=None, timeout=10, sleep=asyncio.sleep):
    if breaker_open():
        raise BybitError("bybit GET %s skipped: breaker open (%s, %.0fs left)"
                         % (path, _breaker["why"], _breaker["until"] - time.monotonic()),
                         retryable=False)
    url = config.REST_BASE + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    last = None
    for attempt in range(3):
        try:
            async with session.get(url, headers=_UA, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                if r.status == 403:
                    # Bybit answers 403 to a banned IP; hammering it extends the ban
                    cool = float(getattr(config, "BYBIT_BAN_COOLDOWN_SEC", 600.0))
                    _trip(cool, "HTTP 403")
                    raise BybitError("bybit GET %s: HTTP 403 (IP ban?) - REST paused %.0fs"
                                     % (path, cool), retryable=False)
                if r.status == 429:
                    last = "HTTP 429"
                    await sleep(2.0 * (2 ** attempt))
                    continue
                if 400 <= r.status < 500:
                    raise BybitError("bybit GET %s: HTTP %s" % (path, r.status), retryable=False)
                if r.status != 200:
                    last = "HTTP %s" % r.status
                    await sleep(0.6 * (attempt + 1))
                    continue
                data = await r.json()
                code = data.get("retCode")
                if code != 0:
                    last = "retCode %s %s" % (code, data.get("retMsg"))
                    if code not in RETRY_RET_CODES:
                        raise BybitError("bybit GET %s failed: %s" % (path, last),
                                         retryable=False)
                    await sleep((2.0 * (2 ** attempt)) if code in RATE_RET_CODES
                                else 0.6 * (attempt + 1))
                    continue
                return data.get("result", {})
        except BybitError:
            raise
        except Exception as exc:  # network hiccup
            last = repr(exc)[:200]
            await sleep(0.8 * (attempt + 1))
    raise BybitError("bybit GET %s failed: %s" % (path, last))


async def tickers(session):
    res = await _get(session, "/v5/market/tickers", {"category": config.CATEGORY})
    return res.get("list", [])


async def instruments(session):
    """All linear instruments, following the pagination cursor (symbolType et al)."""
    out = []
    cursor = ""
    for _ in range(5):
        params = {"category": config.CATEGORY, "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        res = await _get(session, "/v5/market/instruments-info", params)
        out.extend(res.get("list", []))
        cursor = res.get("nextPageCursor") or ""
        if not cursor:
            break
    return out


async def open_interest(session, symbol, interval_time="5min"):
    res = await _get(session, "/v5/market/open-interest",
                     {"category": config.CATEGORY, "symbol": symbol,
                      "intervalTime": interval_time, "limit": 1})
    lst = res.get("list", [])
    if not lst:
        return None
    return float(lst[0]["openInterest"])


async def klines(session, symbol, interval="1", limit=200):
    res = await _get(session, "/v5/market/kline",
                     {"category": config.CATEGORY, "symbol": symbol,
                      "interval": interval, "limit": limit})
    return res.get("list", [])


def _is_excluded_type(instruments):
    """Map symbol -> symbolType for the 24/7-crypto exclusion check."""
    types = {}
    for r in instruments or ():
        sym = r.get("symbol")
        if sym:
            types[sym] = (r.get("symbolType") or "").strip()
    return types


def _tradable(instruments, now_ms=None):
    """symbol -> False for instruments that are not trading or too newly listed (B14)."""
    out = {}
    now_ms = time.time() * 1000.0 if now_ms is None else now_ms
    min_age_ms = float(getattr(config, "MIN_LISTING_DAYS", 0) or 0) * 86400000.0
    for r in instruments or ():
        sym = r.get("symbol")
        if not sym:
            continue
        ok = True
        status = (r.get("status") or "").strip()
        if status and status != "Trading":
            ok = False
        try:
            launch = float(r.get("launchTime") or 0)
        except (TypeError, ValueError):
            launch = 0.0
        if min_age_ms > 0 and launch > 0 and now_ms - launch < min_age_ms:
            ok = False
        out[sym] = ok
    return out


def rank_universe(ticker_rows, instruments=None, current=None, now_ms=None):
    """Top liquid USDT perps by 24h turnover, 24/7 crypto only.

    ``instruments`` is the /v5/market/instruments-info list; when given, any
    symbol whose symbolType is stock/ETF/commodity is dropped (tokenised
    equities and metals have exchange sessions and are not crypto
    microstructure), as is any instrument whose status is not "Trading" or that
    was listed less than ``MIN_LISTING_DAYS`` ago. config.STOCK_LIKE stays as a
    fallback.

    ``current`` (the live universe) adds hysteresis (B13): an incumbent keeps
    its seat while it still ranks within ``MAX_SYMBOLS + UNIVERSE_HYSTERESIS_RANKS``,
    so a symbol near rank 50 no longer flips in and out every 15 minutes
    (each flip reset its rolling features and flattened its positions).  The
    result never exceeds MAX_SYMBOLS (+ the PREFER majors, as before).
    """
    excluded_types = set(getattr(config, "EXCLUDE_SYMBOL_TYPES", ()))
    type_by_sym = _is_excluded_type(instruments)
    tradable = _tradable(instruments, now_ms)
    cand = []
    for r in ticker_rows:
        sym = r.get("symbol", "")
        if not sym.endswith("USDT") or sym in config.STOCK_LIKE:
            continue
        if type_by_sym.get(sym) in excluded_types:
            continue
        if not tradable.get(sym, True):
            continue
        try:
            turnover = float(r.get("turnover24h") or 0)
            last = float(r.get("lastPrice") or 0)
        except (TypeError, ValueError):
            continue
        if turnover < config.MIN_TURNOVER_24H or last <= 0:
            continue
        cand.append((sym, turnover))
    cand.sort(key=lambda x: -x[1])
    n_max = config.MAX_SYMBOLS
    hyst = int(getattr(config, "UNIVERSE_HYSTERESIS_RANKS", 0) or 0)
    if current and hyst > 0:
        cur = set(current)
        ranked = [s for s, _ in cand]
        keep = [s for s in ranked[:n_max + hyst] if s in cur][:n_max]
        chosen = list(keep)
        seen = set(chosen)
        for s in ranked:
            if len(chosen) >= n_max:
                break
            if s not in seen:
                chosen.append(s)
                seen.add(s)
        pos = {s: i for i, s in enumerate(ranked)}
        chosen.sort(key=lambda s: pos[s])      # rank order, as without hysteresis
    else:
        chosen = [s for s, _ in cand[:n_max]]
    # keep preferred majors when they qualify but fell just outside the cut
    for p in config.PREFER:
        if p in chosen:
            continue
        if any(s == p for s, _ in cand) and len(chosen) >= config.MAX_SYMBOLS:
            chosen[-1] = p
        elif any(s == p for s, _ in cand):
            chosen.append(p)
    return chosen


if __name__ == "__main__":
    async def _main():
        async with aiohttp.ClientSession() as s:
            rows = await tickers(s)
            instr = await instruments(s)
            u = rank_universe(rows, instr)
            print(json.dumps(u, indent=1))
            print("count", len(u), "instruments", len(instr))
            t0 = time.time()
            oi = await open_interest(s, "BTCUSDT")
            print("BTC OI", oi, "%.2fs" % (time.time() - t0))
    asyncio.run(_main())
