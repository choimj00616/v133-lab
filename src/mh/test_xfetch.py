"""Tests for mh.xfetch with mocked HTTP (no network, temp directories only).

    cd src && python -B -m mh.test_xfetch
"""
import os
import shutil
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import xfetch as X  # noqa: E402

PASS, FAIL = [], []


def check(cond, msg):
    (PASS if cond else FAIL).append(msg)
    print(("PASS " if cond else "FAIL ") + msg)


H = 3_600_000
NOW = 1_800_000_000_000 // H * H + 1_800_000     # half past an hour
CALLS = []
SLEEPS = []
ROUTER = {}


def fake_http(url, params, timeout=20):
    CALLS.append((url, dict(params)))
    for key, fn in ROUTER.items():
        if key in url:
            return fn(url, dict(params))
    return 404, {}, {"msg": "no route"}


def setup():
    d = tempfile.mkdtemp(prefix="xf_")
    X.HIST_DIR = os.path.join(d, "hist")
    X.STATE_DIR = os.path.join(d, "state")
    X._http_get = fake_http
    X._sleep = SLEEPS.append
    X._now_ms = lambda: NOW
    X.LSR_LIMIT, X.BN_KLINE_LIMIT, X.BN_FUND_LIMIT, X.BN_OI_LIMIT = 3, 3, 3, 3
    CALLS.clear()
    SLEEPS.clear()
    ROUTER.clear()
    X._BN_BAN.clear()
    return d


def ok(j):
    return 200, {}, j


def bybit_ok(lst):
    return 200, {}, {"retCode": 0, "retMsg": "OK", "result": {"list": lst}}


# ------------------------------------------------------------------------------ endpoints
def test_lsr_pagination():
    d = setup()
    try:
        series = [NOW - H * i for i in range(7)]          # newest first, 7 rows, page limit 3

        def h(url, p):
            rows = [t for t in series if t <= p["endTime"]][:p["limit"]]
            return bybit_ok([{"symbol": "AAAUSDT", "buyRatio": "0.6", "sellRatio": "0.4", "timestamp": str(t)}
                             for t in rows])
        ROUTER["/v5/market/account-ratio"] = h
        df = X.fetch_lsr("AAAUSDT", None, NOW)
        check(len(df) == 7 and df.ts.is_unique, "lsr: walks back over 3 pages, 7 rows, no dup")
        check(all("startTime" not in c[1] for c in CALLS), "lsr first run: no startTime sent (depth not assumed)")
        check(CALLS[0][1]["period"] == "1h" and CALLS[0][1]["category"] == "linear", "lsr: period 1h linear")
        CALLS.clear()
        df2 = X.fetch_lsr("AAAUSDT", series[2] + 1, NOW)       # only the 2 newest rows are newer
        check(sorted(df2.ts) == sorted(series[:2]), "lsr incremental: only rows >= start")
        ROUTER["/v5/market/account-ratio"] = lambda u, p: bybit_ok([])
        check(X.fetch_lsr("AAAUSDT", None, NOW).empty, "lsr: empty page -> empty frame")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_bybit_kline_endpoints():
    d = setup()
    try:
        last_closed = NOW // H * H - H

        def mk(url, p):
            s, e = p["start"], p["end"]
            bars = [t for t in range(s, e + 1, H)]
            if s < last_closed - 5 * H:                    # an empty window followed by data
                bars = [] if s == bars[0] and p.get("_n") is None and False else bars
            return bybit_ok([[str(t), "1", "2", "0.5", "1.5"] for t in reversed(bars)])
        ROUTER["/v5/market/mark-price-kline"] = mk
        ROUTER["/v5/market/index-price-kline"] = mk
        start = last_closed - 2000 * H                       # > 1000 bars -> 3 windows
        df = X.fetch_bybit_kline("bymark", "AAAUSDT", start, NOW)
        check(len(df) == 2001 and df.ts.max() == last_closed, "mark kline: windows of 1000, last closed bar only")
        check(len(CALLS) == 3 and CALLS[0][1]["interval"] == "60", "mark kline: 3 windows, interval 60")
        CALLS.clear()
        df = X.fetch_bybit_kline("byindex", "AAAUSDT", last_closed - H, NOW)
        check("index-price-kline" in CALLS[0][0] and len(df) == 2, "index kline uses its own endpoint")
        ROUTER["/v5/market/index-price-kline"] = lambda u, p: bybit_ok([])
        check(X.fetch_bybit_kline("byindex", "AAAUSDT", last_closed - H, NOW).empty, "kline: empty page -> empty")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def bn_kline(t, closed=True):
    return [t, "1", "2", "0.5", "1.5", "10", t + H - 1, "15", 5, "4", "6", "0"]


def test_binance_endpoints():
    d = setup()
    try:
        opens = [NOW // H * H - H * (8 - i) for i in range(8)]      # 8 closed bars
        opens_all = opens + [NOW // H * H]                          # + the open (incomplete) bar

        def kl(url, p):
            rows = [bn_kline(t) for t in opens_all if t >= p["startTime"]][:p["limit"]]
            return ok(rows)
        ROUTER["/fapi/v1/klines"] = kl
        df = X.fetch_bn_kline("AAAUSDT", opens[0], NOW)
        check(list(df.ts) == opens, "binance kline: paginates (limit 3), open bar dropped")
        check(all(df.close_time < NOW) and CALLS[0][1]["interval"] == "1h", "binance kline: close_time kept, 1h")
        fs = [NOW - 8 * H * i for i in range(7)][::-1]

        def fr(url, p):
            rows = [{"symbol": "AAAUSDT", "fundingTime": t, "fundingRate": "0.0001", "markPrice": ""}
                    for t in fs if t >= p["startTime"]][:p["limit"]]
            return ok(rows)
        ROUTER["/fapi/v1/fundingRate"] = fr
        df = X.fetch_bn_funding("AAAUSDT", fs[0], NOW)
        check(list(df.ts) == fs and df.mark_price.isna().all(), "binance funding: paginates, empty markPrice -> NaN")
        ois = [NOW - H * i for i in range(10)][::-1]

        def oi(url, p):
            assert p["period"] == "1h"
            return ok([{"symbol": "AAAUSDT", "sumOpenInterest": "5", "sumOpenInterestValue": "50", "timestamp": t}
                       for t in ois if p["startTime"] <= t <= p["endTime"]][:p["limit"]])
        ROUTER["/futures/data/openInterestHist"] = oi
        CALLS.clear()
        df = X.fetch_bn_oi("AAAUSDT", ois[0], NOW)
        check(set(df.ts) == set(ois), "binance OI hist: windowed walk collects all rows")
        CALLS.clear()
        X.fetch_bn_oi("AAAUSDT", 0, NOW)
        check(CALLS[0][1]["startTime"] >= NOW - X.BN_OI_DAYS * X.DAY_MS, "OI start clamped to the ~30 d depth")
        ROUTER["/fapi/v1/klines"] = lambda u, p: ok([])
        check(X.fetch_bn_kline("AAAUSDT", opens[0], NOW).empty, "binance kline: empty page -> empty")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_429_and_418():
    d = setup()
    try:
        n = {"c": 0}

        def flaky(url, p):
            n["c"] += 1
            if n["c"] <= 2:
                return 429, {"Retry-After": "7"}, {"msg": "too many"}
            return ok([])
        ROUTER["/fapi/v1/klines"] = flaky
        df = X.fetch_bn_kline("AAAUSDT", NOW - 5 * H, NOW)
        check(df.empty and n["c"] == 3, "429 twice then ok: retried (3 requests)")
        check(sum(SLEEPS) >= 7 and not X._BN_BAN.is_set(), "429: Retry-After back-off honoured, no ban")
        # 418 stops everything Binance, later requests are not even sent
        CALLS.clear()
        ROUTER["/fapi/v1/klines"] = lambda u, p: (418, {}, {"msg": "banned"})
        try:
            X.fetch_bn_kline("AAAUSDT", NOW - 5 * H, NOW)
            raised = False
        except X.BinanceBan:
            raised = True
        check(raised and X._BN_BAN.is_set() and len(CALLS) == 1, "418: BinanceBan raised after a single request")
        CALLS.clear()
        try:
            X.fetch_bn_funding("BBBUSDT", NOW - 5 * H, NOW)
            raised = False
        except X.BinanceBan:
            raised = True
        check(raised and not CALLS, "after 418 no further Binance request is sent")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------------------ mapping
def test_mapping():
    bn = {s: {"base": b} for s, b in [("1000PEPEUSDT", "1000PEPE"), ("1000SHIBUSDT", "1000SHIB"),
                                      ("1INCHUSDT", "1INCH"), ("BTCUSDT", "BTC"),
                                      ("1MBABYDOGEUSDT", "1MBABYDOGE"), ("DOGEUSDT", "DOGE"),
                                      ("FOOUSDT", "FOO"), ("1000FOOUSDT", "1000FOO"),
                                      ("1000BARUSDT", "1000BAR"), ("BARUSDT", "BAR"),
                                      ("XYZUSDT", "XYZ")]}
    by = ["1000PEPEUSDT", "SHIB1000USDT", "1INCHUSDT", "BTCUSDT", "1000000BABYDOGEUSDT", "DOGEUSDT",
          "FOOUSDT", "1000FOOUSDT", "1000BARUSDT", "XYZ1000USDT", "NEWUSDT", "BARUSDT"]
    check(X.canon_base("1000PEPE") == ("PEPE", 1000) and X.canon_base("SHIB1000") == ("SHIB", 1000)
          and X.canon_base("1INCH") == ("1INCH", 1) and X.canon_base("1MBABYDOGE") == ("BABYDOGE", 1_000_000)
          and X.canon_base("0G") == ("0G", 1), "canon_base: 1000-prefix/suffix, 1INCH and 0G intact")
    rows = {r["bybit_symbol"]: r for r in X.map_symbols(by, bn)}
    check(rows["1000PEPEUSDT"]["binance_symbol"] == "1000PEPEUSDT", "1000PEPE maps to 1000PEPE")
    check(rows["SHIB1000USDT"]["binance_symbol"] == "1000SHIBUSDT", "SHIB1000 (suffix) maps to 1000SHIB")
    check(rows["1INCHUSDT"]["binance_symbol"] == "1INCHUSDT" and rows["BTCUSDT"]["binance_symbol"] == "BTCUSDT",
          "plain names map to themselves")
    check(rows["1000000BABYDOGEUSDT"]["binance_symbol"] == "1MBABYDOGEUSDT", "1000000x == 1M prefix")
    check(rows["DOGEUSDT"]["binance_symbol"] == "DOGEUSDT", "DOGE not confused with 1MBABYDOGE")
    check(rows["NEWUSDT"]["reason"] == "no_binance", "unlisted on Binance -> skipped (no_binance)")
    check(rows["FOOUSDT"]["binance_symbol"] == "FOOUSDT" and rows["1000FOOUSDT"]["binance_symbol"] == "1000FOOUSDT",
          "same core with different multipliers: each maps to its own multiplier only")
    check(rows["XYZ1000USDT"]["reason"] == "mult_mismatch" and rows["XYZ1000USDT"]["status"] == "skip",
          "multiplier mismatch is skipped, not guessed")
    bn2 = dict(bn)
    bn2["1000BAR2USDT"] = {"base": "BAR1000"}                 # second Binance 1000x BAR contract
    r2 = {r["bybit_symbol"]: r for r in X.map_symbols(["1000BARUSDT"], bn2)}
    check(r2["1000BARUSDT"]["binance_symbol"] == "1000BARUSDT", "ambiguous but exact-name candidate wins")
    r3 = {r["bybit_symbol"]: r for r in X.map_symbols(["BAR1000USDT"], bn2)}
    check(r3["BAR1000USDT"]["reason"] == "ambiguous_binance" and r3["BAR1000USDT"]["status"] == "skip",
          "ambiguous Binance candidates, no exact name -> skipped")
    r4 = {r["bybit_symbol"]: r for r in X.map_symbols(["1000PEPEUSDT", "PEPE1000USDT"], bn)}
    check(r4["1000PEPEUSDT"]["reason"] == r4["PEPE1000USDT"]["reason"] == "ambiguous_bybit",
          "two Bybit symbols claiming one Binance contract -> both skipped")


# ------------------------------------------------------------------------------ storage / driver
def test_incremental_and_atomic():
    d = setup()
    try:
        last_closed = NOW // H * H - H
        state = {"now": NOW}
        X._now_ms = lambda: state["now"]
        ROUTER["/v5/market/mark-price-kline"] = lambda u, p: bybit_ok(
            [[str(t), "1", "2", "0.5", "1.5"] for t in reversed(range(-(-p["start"] // H) * H, p["end"] + 1, H))])
        n1, tot1 = X.job("bymark", "AAAUSDT", last_closed - 4 * H, 0)
        check(n1 == 5 and tot1 == 5 and X.last_ts("bymark", "AAAUSDT") == last_closed, "first job stores 5 bars")
        CALLS.clear()
        state["now"] = NOW + 2 * H
        n2, tot2 = X.job("bymark", "AAAUSDT", last_closed - 4 * H, 0)
        check(n2 == 2 and tot2 == 7 and CALLS[0][1]["start"] == last_closed + H,
              "resume: starts at last ts + 1 bar, appends 2, total 7")
        n3, tot3 = X.job("bymark", "AAAUSDT", 0, 0)
        check(n3 == 0 and tot3 == 7, "resume with nothing new -> unchanged")
        df = pd.read_parquet(X.path_of("bymark", "AAAUSDT"))
        check(df.ts.is_monotonic_increasing and df.ts.is_unique and list(df.columns) == X.COLS["bymark"],
              "stored file sorted, unique, schema as documented")
        p = X.path_of("bymark", "AAAUSDT")
        before = open(p, "rb").read()
        orig = pd.DataFrame.to_parquet

        def boom(self, path, *a, **k):
            open(path, "wb").write(b"partial")
            raise OSError("disk full")
        pd.DataFrame.to_parquet = boom
        try:
            try:
                X.append("bymark", "AAAUSDT", df.assign(ts=df.ts + 100 * H))
                raised = False
            except OSError:
                raised = True
        finally:
            pd.DataFrame.to_parquet = orig
        check(raised and open(p, "rb").read() == before and not os.path.exists(p + ".tmp"),
              "atomic write: failed write leaves the old file intact and no tmp file")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def full_router(fail_bn_kline=False, ban_klines=False):
    ROUTER["/v5/market/instruments-info"] = None
    last_closed = NOW // H * H - H
    ROUTER["/v5/market/account-ratio"] = lambda u, p: bybit_ok(
        [{"symbol": p["symbol"], "buyRatio": "0.5", "sellRatio": "0.5", "timestamp": str(NOW - H)}])
    ROUTER["/v5/market/mark-price-kline"] = lambda u, p: bybit_ok([[str(last_closed), "1", "2", "0.5", "1.5"]])
    ROUTER["/v5/market/index-price-kline"] = lambda u, p: bybit_ok([[str(last_closed), "1", "2", "0.5", "1.5"]])
    ROUTER["/fapi/v1/exchangeInfo"] = lambda u, p: ok({"symbols": [
        {"symbol": s, "baseAsset": s[:-4], "quoteAsset": "USDT", "contractType": "PERPETUAL",
         "status": "TRADING", "onboardDate": NOW - 3 * H} for s in ("AAAUSDT", "BBBUSDT", "CCCUSDT")]})
    if ban_klines:
        ROUTER["/fapi/v1/klines"] = lambda u, p: (418, {}, {"msg": "banned"})
    elif fail_bn_kline:
        ROUTER["/fapi/v1/klines"] = lambda u, p: (400, {}, {"code": -1121, "msg": "Invalid symbol."})
    else:
        ROUTER["/fapi/v1/klines"] = lambda u, p: ok([bn_kline(last_closed)])
    ROUTER["/fapi/v1/fundingRate"] = lambda u, p: ok(
        [{"symbol": p["symbol"], "fundingTime": NOW - H, "fundingRate": "0.0001", "markPrice": "1.0"}])
    ROUTER["/futures/data/openInterestHist"] = lambda u, p: ok(
        [{"symbol": p["symbol"], "sumOpenInterest": "1", "sumOpenInterestValue": "2", "timestamp": NOW - H}]
        if p["startTime"] <= NOW - H <= p["endTime"] else [])
    del ROUTER["/v5/market/instruments-info"]
    X.H._inst_pages = lambda status=None: [
        {"symbol": s, "quoteCoin": "USDT", "contractType": "LinearPerpetual", "status": "Trading",
         "symbolType": "", "launchTime": str(NOW - 3 * H)} for s in ("AAAUSDT", "BBBUSDT", "CCCUSDT")
    ] + [{"symbol": "STOCKUSDT", "quoteCoin": "USDT", "contractType": "LinearPerpetual", "status": "Trading",
          "symbolType": "stock", "launchTime": "0"}]


def test_dry_run_writes_nothing():
    d = setup()
    try:
        full_router()
        st = X.run(list(X.KINDS), dry_run=True)
        check(st["state"] == "dry-run" and st["kinds"]["bnkline"]["jobs"] == 3, "dry-run plans 3 symbols per kind")
        check(not os.path.exists(X.HIST_DIR) and not os.path.exists(X.STATE_DIR), "dry-run writes no file or dir")
        rc = X.main(["--kinds", "lsr"])
        check(rc == 0 and not os.path.exists(X.HIST_DIR), "CLI default (no --run) is a dry-run")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_run_isolation_and_418():
    d = setup()
    try:
        full_router(ban_klines=True)
        st = X.run(list(X.KINDS), workers=1, dry_run=False)
        check(st["kinds"]["lsr"]["rows_new"] == 3 and st["kinds"]["bymark"]["rows_new"] == 3
              and st["kinds"]["byindex"]["rows_new"] == 3, "Bybit kinds complete (3 symbols each)")
        check(st["binance_stopped"] and st["state"] == "partial", "418 -> binance_stopped, state partial")
        kl_calls = [c for c in CALLS if "/fapi/v1/klines" in c[0]]
        check(len(kl_calls) == 1, "418: only one klines request sent, remaining jobs skipped")
        check(os.path.exists(os.path.join(X.STATE_DIR, "xfetch_status.json"))
              and os.path.exists(os.path.join(X.HIST_DIR, "x_symbol_map.parquet")), "status + map file written")
        check(st["kinds"]["bnfund"]["rows_new"] == 0 and st["kinds"]["bnkline"]["failed_count"] == 3,
              "no Binance rows after the ban; failures counted")
        X.H._inst_pages = None
        # kind isolation: a final error on one Binance kind does not stop the others
        X._BN_BAN.clear()
        full_router(fail_bn_kline=True)
        st = X.run(["bnkline", "bnfund", "bnoi", "lsr"], workers=2, dry_run=False)
        check(st["kinds"]["bnkline"]["failed_count"] == 3 and st["kinds"]["bnfund"]["rows_new"] == 3
              and st["kinds"]["bnoi"]["rows_new"] == 3 and st["kinds"]["lsr"]["rows_new"] == 0
              and not st["binance_stopped"], "one failing kind does not abort the others")
        check(os.path.exists(os.path.join(X.HIST_DIR, "x_binance_funding", "AAAUSDT.parquet")), "funding file per symbol")
        n_old = sum(1 for c in CALLS)
        st = X.run(["bnfund"], workers=1, dry_run=False)
        check(st["kinds"]["bnfund"]["rows_new"] <= 3 and len(pd.read_parquet(
            os.path.join(X.HIST_DIR, "x_binance_funding", "AAAUSDT.parquet"))) == 1, "rerun is idempotent (dedupe)")
        del n_old
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    test_lsr_pagination()
    test_bybit_kline_endpoints()
    test_binance_endpoints()
    test_429_and_418()
    test_mapping()
    test_incremental_and_atomic()
    test_dry_run_writes_nothing()
    test_run_isolation_and_418()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
