"""Tests for mh.l2rec (book reconstruction, sampling, writer) and mh.fillmodel
(impact, maker estimate, rebalance_cost_bps gating) on synthetic data.
No network, no services, writes only to a temp directory.

    cd /opt/v133_evo/src && /opt/v133_evo/venv/bin/python -m mh.test_l2rec
"""
import asyncio
import os
import shutil
import sys
import tempfile

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import fillmodel as F  # noqa: E402
from mh import l2rec as R  # noqa: E402
from mh import mhconfig as C  # noqa: E402

PASS, FAIL = [], []


def check(cond, msg):
    (PASS if cond else FAIL).append(msg)
    print(("PASS " if cond else "FAIL ") + msg)


S = "TESTUSDT"


# ------------------------------------------------------------------------------------------ book
def test_book():
    b = R.Book()
    check(b.apply("delta", {"u": 5, "b": [["1", "1"]]}) == "ignored" and not b.ok, "delta before snapshot ignored")
    r = b.apply("snapshot", {"u": 10, "seq": 1, "b": [["100", "1"], ["99.5", "2"], ["99", "0"]],
                             "a": [["100.5", "3"], ["101", "4"]]})
    check(r == "snapshot" and b.ok and b.u == 10, "snapshot accepted")
    check(set(b.bids) == {100.0, 99.5}, "size-0 level in snapshot dropped")
    check(b.apply("delta", {"u": 11, "b": [["99.8", "5"]], "a": [["100.5", "0"]]}) == "ok", "delta applied")
    check(b.bids[99.8] == 5 and 100.5 not in b.asks and min(b.asks) == 101.0, "insert + delete (size 0)")
    check(b.apply("delta", {"u": 12, "b": [["100", "7"]], "a": [["123", "0"]]}) == "ok" and b.bids[100.0] == 7,
          "size update; delete of unknown level harmless")
    check(b.apply("delta", {"u": 12, "b": [["98", "1"]]}) == "stale" and 98.0 not in b.bids, "stale u ignored")
    check(b.apply("delta", {"u": 14, "b": [["97", "1"]]}) == "gap" and not b.ok, "u gap -> invalid")
    check(b.apply("delta", {"u": 15, "b": []}) == "ignored", "deltas after gap ignored until snapshot")
    check(b.apply("snapshot", {"u": 1, "b": [["50", "1"]], "a": [["51", "1"]]}) == "snapshot"
          and b.ok and list(b.bids) == [50.0] and list(b.asks) == [51.0], "u=1 snapshot overwrites book")
    check(b.apply("delta", {"u": 2, "a": [["49.9", "1"]]}) == "crossed" and not b.ok, "crossed -> invalid")
    b.apply("snapshot", {"u": 3, "b": [[str(100 - i), "1"] for i in range(70)],
                         "a": [[str(101 + i), "1"] for i in range(70)]})
    bp, bq, ap, aq = b.top(10)
    check(bp[0] == 100 and bp[9] == 91 and ap[0] == 101 and ap[9] == 110 and len(b.bids) == R.DEPTH,
          "top-10 ordering and trim to depth")


def test_recorder_resync():
    rec = R.Recorder(tempfile.mkdtemp(prefix="l2t_"), os.devnull, symbols=[S])
    rec.set_symbols([S])
    rec.handle(R._snap(S, 100, [(10.0, 1)], [(10.1, 1)]))
    check(rec.books[S].ok, "recorder: snapshot via handle()")
    check(rec.handle(R._delta(S, 101, bids=[(10.0, 2)])) is None, "recorder: consecutive delta no resync")
    bad = rec.handle(R._delta(S, 103, bids=[(9.9, 1)]))
    check(bad == S and rec.gap_events == 1, "recorder: gap returns symbol to resync")

    async def go():
        rec.stop = asyncio.Event()
        await rec.resync(S)            # no live ws: must still mark state
        await rec.resync(S)            # rate-limited duplicate
    asyncio.run(go())
    check(rec.resyncs[S] == 1 and S in rec.resync_req and not rec.books[S].ok, "recorder: resync flagged once")
    rec.handle(R._snap(S, 200, [(10.0, 1)], [(10.1, 1)]))
    check(S not in rec.resync_req and rec.books[S].ok, "recorder: snapshot clears pending resync")
    # sampling + trade attribution
    rec.sample(1_700_000_000_000)
    rec.handle(R._trades(S, [("Buy", 10.1, 1), ("Buy", 10.05, 2), ("Sell", 10.0, 3), ("Sell", 9.9, 4)]))
    rec.sample(1_700_000_001_000)
    row = rec.bufs[S].rows()[-1]
    check(row[R.CI["buy_vol"]] == 3 and row[R.CI["buy_vol_touch"]] == 1, "trades: buy at/through ask")
    check(row[R.CI["sell_vol_touch"]] == 7 and row[R.CI["sell_px_min"]] == 9.9, "trades: sell at/through bid")
    rec.books[S].invalidate()
    rec.sample(1_700_000_002_000)
    row = rec.bufs[S].rows()[-1]
    check(row[R.CI["ok"]] == 0 and np.isnan(row[R.CI["bid"]]), "invalid book sampled as ok=0 / NaN")
    # hour roll-over -> pending flush
    rec.sample(1_700_000_000_000 + 3_600_000)
    jobs = rec.take_flush()
    check(len(jobs) == 1 and jobs[0][1].n == 3, "hour change queues completed hour for flush")
    rec.write_jobs(jobs)
    p = R.hour_path(rec.out_dir, S, R.utc_key(1_700_000_000_000))
    check(os.path.exists(p) and pq.read_table(p).num_rows == 3, "hour parquet written")
    shutil.rmtree(rec.out_dir, ignore_errors=True)


# ------------------------------------------------------------------------------------------ fillmodel
def synth_rows(n, t0_ms, bid=100.0, tick=0.1, size=10.0, touch_vol=1.0):
    a = np.full((n, R.NCOL), np.nan)
    a[:, R.CI["ts"]] = t0_ms + np.arange(n) * 1000
    a[:, R.CI["ok"]] = 1
    a[:, R.CI["bid"]] = bid
    a[:, R.CI["ask"]] = bid + tick
    for i in range(R.LEVELS):
        a[:, R.CI[f"bp{i}"]] = bid - i * tick
        a[:, R.CI[f"ap{i}"]] = bid + tick + i * tick
        a[:, R.CI[f"bq{i}"]] = size
        a[:, R.CI[f"aq{i}"]] = size
    for c in ("buy_vol", "sell_vol", "buy_vol_touch", "sell_vol_touch"):
        a[:, R.CI[c]] = touch_vol
    for c in ("buy_cnt", "sell_cnt", "buy_cnt_touch", "sell_cnt_touch"):
        a[:, R.CI[c]] = 1
    a[:, R.CI["last_px"]] = bid
    return a


def write_days(d, sym, ndays, t0_ms=1_700_006_400_000):  # 2023-11-15 00:00 UTC
    for k in range(ndays):
        t = t0_ms + k * 86_400_000
        R.write_hour(d, sym, (R.utc_key(t)[0], "00"), synth_rows(86_400, t))


def test_fillmodel():
    d = tempfile.mkdtemp(prefix="l2fm_")
    try:
        R.write_hour(d, "AAAUSDT", R.utc_key(1_700_006_400_000), synth_rows(3600, 1_700_006_400_000))
        mid = 100.05
        imp = F.impact_bps("AAAUSDT", 1000, "buy", data_dir=d)
        check(abs(imp["median"] - (100.1 - mid) / mid * 1e4) < 1e-6, f"impact $1k = half spread ({imp['median']:.4f})")
        i5 = F.impact_bps("AAAUSDT", 5000, "both", data_dir=d)["median"]
        i20 = F.impact_bps("AAAUSDT", 20000, "both", data_dir=d)
        check(i5 > imp["median"] and i20["median"] > i5 and i20["exhausted_frac"] == 1.0,
              "impact grows with size; > top-10 depth flagged")
        sp = F.spread_stats("AAAUSDT", data_dir=d)
        check(abs(sp["spread_bps"]["median"] - 0.1 / mid * 1e4) < 1e-6, "spread stats")
        # queue ahead 10 units, 1 unit/s at our price, our size 1 unit ($100 @ 100) -> fill at t=11 s
        m5 = F.maker_estimate("AAAUSDT", 100, horizon_s=5, data_dir=d)
        m30 = F.maker_estimate("AAAUSDT", 100, horizon_s=30, data_dir=d)
        check(m5["n_starts"] > 0 and m5["p_fill"] == 0.0, "maker: queue not reached -> p_fill 0")
        check(m30["p_fill"] == 1.0, "maker: queue consumed -> p_fill 1")
        check(abs(m5["cost_bps"] - (2.0 + 10.5)) < 0.05,
              f"maker non-fill = fee + taker fallback ({m5['cost_bps']:.3f})")
        check(m30["cost_bps"] == F.MIN_COST_BPS, "maker cost floored at fee + 0.5")
        # trade-through fills immediately even with a huge queue
        a = synth_rows(3600, 1_700_006_400_000, size=1e9)
        a[1::7, R.CI["sell_px_min"]] = 99.9
        a[1::7, R.CI["buy_px_max"]] = 100.2
        R.write_hour(d, "BBBUSDT", R.utc_key(1_700_006_400_000), a)
        mt = F.maker_estimate("BBBUSDT", 100, horizon_s=10, data_dir=d)
        check(mt["p_fill"] == 1.0, "maker: print through our price -> filled")
        rc = F.rebalance_cost_bps("AAAUSDT", 10_000, "maker", data_dir=d)
        check(rc["usable"] is False and rc["bps"] == C.PERP_COST_BPS_SIDE and rc["days"] < 1,
              "rebalance_cost: < 7 days -> unusable, taker fallback")
        write_days(d, "CCCUSDT", 6)
        rc6 = F.rebalance_cost_bps("CCCUSDT", 10_000, "best", window_days=1, data_dir=d)
        check(rc6["usable"] is False and abs(rc6["days"] - 6) < 1e-6, "6 days -> still unusable")
        write_days(d, "CCCUSDT", 8)
        rcs = {m: F.rebalance_cost_bps("CCCUSDT", 100, m, horizon_s=60, window_days=1, data_dir=d)
               for m in ("taker", "maker", "best")}
        check(all(r["usable"] for r in rcs.values()) and abs(rcs["taker"]["days"] - 8) < 1e-6, "8 days -> usable")
        check(rcs["taker"]["bps"] >= C.PERP_COST_BPS_SIDE, "taker never below PERP_COST_BPS_SIDE")
        check(all(r["bps"] >= F.MIN_COST_BPS for r in rcs.values()), "never below maker fee + 0.5")
        check(rcs["best"]["bps"] == min(rcs["taker"]["bps"], rcs["maker"]["bps"]), "best = min(taker, maker)")
        md, js = F.build_report(d, 7, ["AAAUSDT", "CCCUSDT"], (30, 60), 100)
        check("체결비용 모델" in md and js["CCCUSDT"]["rebalance_best"]["usable"], "report builds")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_top_n_env():
    check(R.TOP_N_DEFAULT == 20 and R.resolve_top_n({}) == 20, "L2_TOP_N unset -> default 20 unchanged")
    check(R.resolve_top_n({"L2_TOP_N": "50"}) == 50, "L2_TOP_N=50 -> 50 symbols")
    check(R.resolve_top_n({"L2_TOP_N": "9999"}) == R.TOP_N_MAX == 150, "L2_TOP_N above bound -> clamped to 150")
    check(R.resolve_top_n({"L2_TOP_N": "abc"}) == 20 and R.resolve_top_n({"L2_TOP_N": "0"}) == 20,
          "invalid L2_TOP_N -> default")
    check(R.SYMS_PER_CONN == 5, "5 symbols per connection kept")
    check(R.TOP_N == R.resolve_top_n(os.environ), "module TOP_N follows the environment")


def main():
    test_book()
    test_recorder_resync()
    test_fillmodel()
    test_top_n_env()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
