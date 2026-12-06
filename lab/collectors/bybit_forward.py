"""Bybit public-data collector for the crypto forward record (no API key, no orders; public market endpoints only).

Writes a raw folder in the layout ``lab.collectors.import_crypto`` reads (``kline_60/<SYM>.parquet`` with ``ts`` epoch
ms bar open UTC + ``open high low close volume turnover``; ``funding/<SYM>.parquet`` with ``ts`` + ``rate``;
``instruments.parquet``), so the forward store is built by the same importer as the research store.

Point in time: unlike the old system's fetcher (``Trading`` symbols only), every USDT linear perpetual ever seen is
kept. ``instruments_history/<YYYYMMDD>.parquet`` stores each day's full instrument list (any status) and
``instruments.parquet`` is the cumulative registry (``first_seen_ms``, ``last_seen_ms``, ``last_status``,
``delisted_seen`` when a symbol left the list or stopped trading). Raw files are never deleted; a delisted symbol's
history stays. Only complete 1h bars are stored (bar open + 1h <= now - 2 min).

    python -m lab.collectors.bybit_forward --raw-dir /opt/v133_lab/lab_data_crypto_fwd/raw [--symbols A,B] [--rps 8]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

BASE = "https://api.bybit.com"
HIST_START_MS = 1609459200000          # 2021-01-01 00:00 UTC (the research store's start)
HOUR_MS = 3_600_000
SETTLE_GRACE_MS = 120_000
EXT_START_MS = 1788220800000           # 2026-09-01 00:00 UTC: open interest / premium index (G3E features, F3E)
USER_AGENT = "v133-lab-forward-recorder/1 (public market data)"


class Api:
    def __init__(self, rps: float = 8.0, retries: int = 6):
        self.dt = 1.0 / rps
        self.last = 0.0
        self.retries = retries
        self.n_calls = 0

    def get(self, path: str, params: dict) -> dict:
        url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
        for attempt in range(self.retries):
            wait = self.last + self.dt - time.time()
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=20) as r:
                    j = json.loads(r.read().decode("utf-8"))
                self.n_calls += 1
                if j.get("retCode") == 0:
                    return j.get("result") or {}
                if j.get("retCode") == 10006:
                    raise RuntimeError("rate limited")
                raise RuntimeError(f"retCode {j.get('retCode')}: {j.get('retMsg')}")
            except Exception as exc:  # network errors, rate limits: back off
                if attempt == self.retries - 1:
                    raise
                time.sleep(min(60.0, 2.0 ** attempt))
                log.warning("retry %d %s: %s", attempt + 1, path, exc)
        raise RuntimeError("unreachable")


def instruments_now(api: Api) -> pd.DataFrame:
    out, cursor = [], None
    while True:
        p = {"category": "linear", "limit": 1000}
        if cursor:
            p["cursor"] = cursor
        res = api.get("/v5/market/instruments-info", p)
        out += res.get("list") or []
        cursor = res.get("nextPageCursor")
        if not cursor:
            break
    rows = [{"symbol": x["symbol"], "status": x.get("status") or "", "launch_ms": int(x.get("launchTime") or 0),
             "delivery_ms": int(x.get("deliveryTime") or 0),
             "funding_interval_min": int(x.get("fundingInterval") or 480),
             "symbol_type": x.get("symbolType") or "", "is_prelisting": bool(x.get("isPreListing"))}
            for x in out if x.get("quoteCoin") == "USDT" and x.get("contractType") == "LinearPerpetual"]
    return pd.DataFrame(rows).sort_values("symbol").reset_index(drop=True)


def update_registry(raw: Path, now: pd.DataFrame, now_ms: int) -> pd.DataFrame:
    hist = raw / "instruments_history"
    hist.mkdir(parents=True, exist_ok=True)
    now.assign(snapshot_ms=now_ms).to_parquet(hist / f"{time.strftime('%Y%m%d', time.gmtime(now_ms / 1000))}.parquet",
                                              index=False)
    p = raw / "instruments.parquet"
    reg = pd.read_parquet(p) if p.exists() else pd.DataFrame(
        columns=["symbol", "launch_ms", "funding_interval_min", "turnover24h", "status", "symbol_type",
                 "first_seen_ms", "last_seen_ms", "last_status", "delisted_seen"])
    reg = reg.set_index("symbol")
    cur = now.set_index("symbol")
    for s, x in cur.iterrows():
        if s not in reg.index:
            reg.loc[s, ["first_seen_ms", "launch_ms", "symbol_type"]] = [now_ms, x.launch_ms, x.symbol_type]
        reg.loc[s, ["last_seen_ms", "last_status", "status", "funding_interval_min"]] = \
            [now_ms, x.status, x.status, x.funding_interval_min]
        reg.loc[s, "delisted_seen"] = x.status not in ("Trading", "PreLaunch")
    gone = [s for s in reg.index if s not in cur.index]
    reg.loc[gone, "delisted_seen"] = True
    reg["turnover24h"] = 0.0                    # never a ranking input (today's value would be look-ahead)
    reg = reg.reset_index().sort_values("symbol")
    for c in ("launch_ms", "first_seen_ms", "last_seen_ms", "funding_interval_min"):
        reg[c] = reg[c].astype("int64")
    reg["delisted_seen"] = reg["delisted_seen"].astype(bool)
    tmp = p.with_suffix(".tmp.parquet")
    reg.to_parquet(tmp, index=False)
    tmp.replace(p)
    return reg


def _last_ts(path: Path) -> int | None:
    if not path.exists():
        return None
    s = pd.read_parquet(path, columns=["ts"])["ts"]
    return int(s.max()) if len(s) else None


def _append(path: Path, new: pd.DataFrame) -> int:
    if new.empty:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_parquet(path) if path.exists() else new.iloc[:0]
    df = pd.concat([old, new], ignore_index=True).drop_duplicates("ts", keep="first").sort_values("ts")
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return int(len(df) - len(old))


def fetch_klines(api: Api, sym: str, start_ms: int, now_ms: int) -> pd.DataFrame:
    end_ok = now_ms - SETTLE_GRACE_MS - HOUR_MS          # last bar open whose bar is complete
    rows, s = [], start_ms
    while s <= end_ok:
        e = min(end_ok, s + 999 * HOUR_MS)
        lst = api.get("/v5/market/kline", {"category": "linear", "symbol": sym, "interval": "60",
                                           "start": s, "end": e, "limit": 1000}).get("list") or []
        rows += lst
        s = e + HOUR_MS
    if not rows:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume", "turnover"])
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume", "turnover"])
    df["ts"] = df["ts"].astype("int64")
    for c in ("open", "high", "low", "close", "volume", "turnover"):
        df[c] = df[c].astype(float)
    df = df[(df.ts >= start_ms) & (df.ts <= end_ok)]
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def fetch_funding(api: Api, sym: str, start_ms: int, now_ms: int) -> pd.DataFrame:
    rows, end = [], now_ms
    while True:
        lst = api.get("/v5/market/funding/history", {"category": "linear", "symbol": sym, "startTime": start_ms,
                                                     "endTime": end, "limit": 200}).get("list") or []
        if not lst:
            break
        rows += lst
        oldest = min(int(x["fundingRateTimestamp"]) for x in lst)
        if len(lst) < 200 or oldest <= start_ms:
            break
        end = oldest - 1
    if not rows:
        return pd.DataFrame(columns=["ts", "rate"])
    df = pd.DataFrame({"ts": [int(x["fundingRateTimestamp"]) for x in rows],
                       "rate": [float(x["fundingRate"]) for x in rows]})
    df = df[(df.ts >= start_ms) & (df.ts <= now_ms)]
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def fetch_oi(api: Api, sym: str, start_ms: int, now_ms: int) -> pd.DataFrame:
    """Hourly open-interest snapshots ``ts`` (epoch ms), ``oi`` (base units), windows of 200 hours."""
    end_ok = now_ms - SETTLE_GRACE_MS
    rows, s = [], start_ms
    while s <= end_ok:
        e = min(end_ok, s + 199 * HOUR_MS)
        lst = api.get("/v5/market/open-interest", {"category": "linear", "symbol": sym, "intervalTime": "1h",
                                                   "startTime": s, "endTime": e, "limit": 200}).get("list") or []
        rows += lst
        s = e + HOUR_MS
    if not rows:
        return pd.DataFrame(columns=["ts", "oi"])
    df = pd.DataFrame({"ts": [int(x["timestamp"]) for x in rows], "oi": [float(x["openInterest"]) for x in rows]})
    df = df[(df.ts >= start_ms) & (df.ts <= end_ok)]
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def fetch_premium(api: Api, sym: str, start_ms: int, now_ms: int) -> pd.DataFrame:
    """Hourly premium-index bars (complete bars only): ``ts`` (bar open), ``open high low close``."""
    end_ok = now_ms - SETTLE_GRACE_MS - HOUR_MS
    rows, s = [], start_ms
    while s <= end_ok:
        e = min(end_ok, s + 999 * HOUR_MS)
        lst = api.get("/v5/market/premium-index-price-kline", {"category": "linear", "symbol": sym,
                                                               "interval": "60", "start": s, "end": e,
                                                               "limit": 1000}).get("list") or []
        rows += lst
        s = e + HOUR_MS
    if not rows:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close"])
    df = pd.DataFrame([r[:5] for r in rows], columns=["ts", "open", "high", "low", "close"])
    df["ts"] = df["ts"].astype("int64")
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    df = df[(df.ts >= start_ms) & (df.ts <= end_ok)]
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def run(raw: Path, symbols: list[str] | None, rps: float) -> dict:
    api = Api(rps)
    now_ms = int(time.time() * 1000)
    inst = instruments_now(api)
    reg = update_registry(raw, inst, now_ms)
    from lab.labcfg import CRYPTO_SYMBOL_TYPES
    todo = reg[reg.symbol_type.fillna("").isin(CRYPTO_SYMBOL_TYPES)]      # crypto perps (the importer's types)
    if symbols is not None:
        todo = todo[todo.symbol.isin(symbols)]
    st = {"started_ms": now_ms, "n_registry": int(len(reg)), "n_listed_now": int(len(inst)),
          "n_delisted_seen": int(reg.delisted_seen.sum()), "symbols": {}, "failed": {}}
    for _, x in todo.iterrows():
        sym = x.symbol
        if bool(x.delisted_seen) and (raw / "kline_60" / f"{sym}.parquet").exists() and \
                now_ms - int(x.last_seen_ms) > 7 * 24 * HOUR_MS:
            continue                                          # gone for a week: history kept, nothing new
        try:
            kp, fp = raw / "kline_60" / f"{sym}.parquet", raw / "funding" / f"{sym}.parquet"
            lk, lf = _last_ts(kp), _last_ts(fp)
            base = max(HIST_START_MS, (int(x.launch_ms) // HOUR_MS) * HOUR_MS)
            nk = _append(kp, fetch_klines(api, sym, base if lk is None else lk + HOUR_MS, now_ms))
            nf = _append(fp, fetch_funding(api, sym, base if lf is None else lf + 1, now_ms))
            st["symbols"][sym] = {"new_bars": nk, "new_funding": nf}
            try:                                              # extension series (G3E); never blocks the klines
                op, pp = raw / "oi_60" / f"{sym}.parquet", raw / "premium_60" / f"{sym}.parquet"
                lo, lp = _last_ts(op), _last_ts(pp)
                b2 = max(EXT_START_MS, base)
                st["symbols"][sym]["new_oi"] = _append(op, fetch_oi(api, sym, b2 if lo is None else lo + HOUR_MS,
                                                                    now_ms))
                st["symbols"][sym]["new_premium"] = _append(pp, fetch_premium(
                    api, sym, b2 if lp is None else lp + HOUR_MS, now_ms))
            except Exception as exc2:
                st.setdefault("failed_ext", {})[sym] = str(exc2)[:300]
        except Exception as exc:
            st["failed"][sym] = str(exc)[:300]
            log.error("%s failed: %s", sym, exc)
    st.update({"finished_ms": int(time.time() * 1000), "n_calls": api.n_calls, "n_failed": len(st["failed"]),
               "n_new_bars": sum(v["new_bars"] for v in st["symbols"].values())})
    (raw / "collector_status.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    return st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--symbols")
    ap.add_argument("--rps", type=float, default=8.0)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a.raw_dir.mkdir(parents=True, exist_ok=True)
    st = run(a.raw_dir, a.symbols.split(",") if a.symbols else None, a.rps)
    print(json.dumps({k: v for k, v in st.items() if k not in ("symbols",)}, indent=1)[:3000])
    return 1 if st["n_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
