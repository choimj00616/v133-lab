#!/usr/bin/env python3
"""15 m / 1 h / 4 h 문맥(mtf.py) 라이브 ↔ 리플레이 패리티 테스트.

라이브 경로는 collector 의 2 초 스냅샷마다 ``features.SymbolState`` 가 자기
1 분봉 deque 로 계산하고, 리플레이 경로는 ``evolve.load_history`` 가 parquet 의
2 초 행에서 같은 봉을 다시 만들어 계산한다.  두 경로의 정의가 갈라지면 리플레이에서
좋아 보인 스윙 게놈이 라이브에서는 다른 전략이 되므로, 같은 틱 스트림을 양쪽에
통과시켜 모든 열이 일치하는지 확인한다.

    python3 test_mtf_parity.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import features   # noqa: E402
import mtf        # noqa: E402

T0 = 1794700000000
STEP = 2000                     # 2 s snapshots
# 2026-11-21 (C6): the extra hourly ATR column (atr_1h_bps) must agree too
COLS = tuple(getattr(mtf, "ALL_MTF_COLUMNS", mtf.MTF_COLUMNS))


def synthetic_rows(n=5 * 1800, seed=11):
    """5 h of 2 s snapshots: a trending random walk with taker flow."""
    rnd = random.Random(seed)
    rows = []
    px = 100.0
    drift = 0.000004
    for i in range(n):
        px *= 1.0 + rnd.gauss(drift, 0.00035)
        buy = rnd.uniform(8_000, 60_000)
        sell = rnd.uniform(8_000, 60_000)
        delta = (buy - sell) / (buy + sell)
        # parquet rows carry the book top, not ``mid`` (HIST_COLS has no mid
        # column) - the replay must rebuild the same price the collector used
        rows.append({"ts": float(T0 + i * STEP), "bid1": px - 0.005, "ask1": px + 0.005,
                     "buy_vol_60s": buy, "sell_vol_60s": sell, "delta_60s": delta})
    return rows


def live_columns(rows):
    """Run the collector's own SymbolState over the rows (live path)."""
    st = features.SymbolState("TESTUSDT")
    out = []
    for r in rows:
        st.bids = {r["bid1"]: 10.0}
        st.asks = {r["ask1"]: 10.0}
        st.bid1 = r["bid1"]
        st.ask1 = r["ask1"]
        st.last = (r["bid1"] + r["ask1"]) / 2.0
        st.book_ready = True
        st.oi = 1_000_000.0
        # mimic the taker buckets the collector fills from public trades
        sec = int(r["ts"] // 1000)
        st.cur_sec = sec
        st.cur_buy = r["buy_vol_60s"]
        st.cur_sell = r["sell_vol_60s"]
        st.cur_n = 20
        st.trade_buckets.clear()
        st.trade_buckets.append((sec, r["buy_vol_60s"], r["sell_vol_60s"], 20, 0.0))
        out.append(st.build_row(r["ts"]))
    return out


def main():
    rows = synthetic_rows()
    live = live_columns(rows)
    replay = mtf.add_mtf([dict(r) for r in rows], mtf.bars_from_rows(rows))
    assert len(live) == len(replay)

    worst = {c: 0.0 for c in COLS}
    nonzero = {c: 0 for c in COLS}
    for a, b in zip(live, replay):
        for c in COLS:
            assert c in a and c in b, "missing column %s" % c
            d = abs(float(a[c]) - float(b[c]))
            if d > worst[c]:
                worst[c] = d
            if abs(float(b[c])) > 0:
                nonzero[c] += 1

    fail = []
    for c in COLS:
        ok = worst[c] < 1e-6
        print("  %-4s %-16s max|live-replay| = %.3e  (non-zero rows %d)"
              % ("ok" if ok else "FAIL", c, worst[c], nonzero[c]))
        if not ok:
            fail.append(c)
        if nonzero[c] == 0:
            fail.append(c + " (all zero)")

    # 4 h 를 넘는 워밍업이 없으면 ret_14400s 는 0 이어야 한다 (값을 지어내지 않는다)
    early = replay[200]
    assert early["ret_14400s"] == 0.0 and early["ret_3600s"] == 0.0, early
    assert abs(replay[-1]["ret_14400s"]) > 0, "4 h column never populated"
    assert abs(replay[-1]["flow_3600s"]) > 0, "1 h flow never populated"
    print("  ok   short history -> neutral context, long history -> populated")
    print("  ok   atr_3600s sanity: last = %.2f bps, 1h range = %.2f bps"
          % (replay[-1]["atr_3600s"], replay[-1]["range_3600s_bps"]))
    if "atr_1h_bps" in COLS:
        # the hourly ATR is the 1 h true range scale, several times the 1 m ATR
        a1, a1m = replay[-1]["atr_1h_bps"], replay[-1]["atr_3600s"]
        assert a1 > 3.0 * a1m, (a1, a1m)
        assert replay[100]["atr_1h_bps"] == 0.0, "hourly ATR invented before 61 bars"
        print("  ok   atr_1h_bps = %.2f bps vs atr_3600s = %.2f bps (x%.1f)" % (a1, a1m, a1 / a1m))
    if fail:
        raise SystemExit("FAILED: %s" % fail)
    print("OK - MTF live/replay parity (%d rows, %d columns)" % (len(rows), len(COLS)))


if __name__ == "__main__":
    main()
