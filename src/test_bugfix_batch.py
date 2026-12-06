#!/usr/bin/env python3
"""단위테스트 — 2026-11-15 상시점검 결함 일괄패치 (4건).

2026-11-21 (sim v2, WP-A): 진입은 신호 다음 스냅샷에서 체결되고(FILL_DELAY_ROWS=1),
청산에도 슬리피지가 붙는다.  [1]~[3]의 기대값을 그에 맞췄다.

    EVO_BASE=/tmp/evo_bugfix_test python3 test_bugfix_batch.py

검증:
 1) 유니버스 로테이션으로 심볼이 스냅샷에서 사라져도 열린 포지션이 고아로 남지
    않고 마지막으로 관측된 호가로 "stale" 청산된다 (유예 시간 안이면 유지).
 2) 페어 포지션도 한쪽 다리가 피드에서 사라지면 마지막 가격으로 정리되고,
    사라진 심볼의 동결 가격이 스프레드 창에 계속 밀리지 않는다.
 3) 전략 1개의 예외가 틱 전체를 멈추지 않고 에러 카운터/로그만 남긴다.
 4) collector 재시작 워밍업 바의 flow 가 parquet 의 delta_60s 로 채워져
    라이브(mtf.bars_from_rows)와 일치한다 (0 편향 없음).
 5) parquet flush 실패 시 미저장 버퍼 전체가 보존되고(상한 cap), 실패가
    로그로 남는다 (조용한 손실 없음).
 6) feeder 는 모든 지표가 실패한 바를 last_bar 에 기록하지 않고, 유니버스에서
    빠진 심볼의 last_bar 를 정리한다.
"""
import json
import os
import sys
import tempfile
import time

BASE = os.environ.get("EVO_BASE") or tempfile.mkdtemp(prefix="evo_bugfix_")
os.environ["EVO_BASE"] = BASE
os.makedirs(os.path.join(BASE, "state"), exist_ok=True)
os.environ.setdefault("V133_SIGNAL_FEED", os.path.join(BASE, "state", "v133_signals.json"))
os.environ.setdefault("V133_SIGNAL_HISTORY", os.path.join(BASE, "state", "v133_signal_history.jsonl"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import arena       # noqa: E402
import collector   # noqa: E402
import config      # noqa: E402
import features    # noqa: E402
import mtf         # noqa: E402
import strategies  # noqa: E402
import v133_feeder  # noqa: E402

FAILS = []
N = [0]


def check(name, cond, detail=""):
    N[0] += 1
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILS.append(name)


T0 = 1794700000000
STEP = 2000


def row(sym, ts, mid, spread=0.01):
    """One collector snapshot row, shaped like features.SymbolState.build_row."""
    r = {c: 0.0 for c in features.FEATURE_COLUMNS}
    r.update({"symbol": sym, "ts": float(ts), "bid1": mid - spread / 2.0,
              "ask1": mid + spread / 2.0, "mid": mid, "last": mid})
    return r


def strat(name, fn, tp=45.0, sl=40.0, hold=300.0, flip=0, scope="all"):
    """A compiled runtime record, same keys as Arena._compile()."""
    return {"name": name, "family": "unit", "fn": fn,
            "params": {"tp": tp, "sl": sl, "hold": hold},
            "scope": scope, "tp": tp, "sl": sl, "hold_ms": hold * 1000.0,
            "trail": 0, "trail_give": 20.0, "flip": flip, "cool_ms": 0.0,
            "budget": 5000, "generation": 0}


def mk_arena(strats):
    a = arena.Arena()
    a.strats = list(strats)
    a.by_scope = {"all": list(strats), "majors": [], "alts": []}
    a.active_names = {s["name"] for s in strats}
    a.open_count = {n: 0 for n in a.active_names}
    return a


# ---------------------------------------------------------------- 1) stale row
def test_stale_symbol_position():
    print("[1] 유니버스 이탈 심볼의 열린 포지션 강제 청산")
    a = mk_arena([strat("t_long", lambda r, p: 1)])
    a.on_rows([row("BTCUSDT", T0, 100.0)])
    # sim v2: the signal on T0 fills on the symbol's next snapshot
    check("신호 행에서는 미체결 (sim v2)", not a.pos.get("BTCUSDT"), repr(a.pos))
    a.on_rows([row("BTCUSDT", T0 + STEP, 100.0)])
    check("포지션 진입", "BTCUSDT" in a.pos and "t_long" in a.pos["BTCUSDT"], repr(a.pos))

    # 남은 유예 시간(120 s) 안에서는 계속 보유한다
    for i in range(1, 61):
        a.on_rows([row("ETHUSDT", T0 + i * STEP, 50.0)])
    check("유예 시간 내 유지", "t_long" in a.pos.get("BTCUSDT", {}),
          "stale_ms=%.0f" % a.stale_ms)

    # 유니버스에서 빠진 뒤 3 분(180 s)을 넘기면 마지막 호가로 청산
    a.on_rows([row("ETHUSDT", T0 + 200000, 50.0)])
    check("유예 초과 후 청산", not a.pos.get("BTCUSDT"), repr(a.pos))
    stale = [t for t in a.pending if t["exit_reason"] == "stale"]
    check("stale 사유 기록", len(stale) == 1, repr([t["exit_reason"] for t in a.pending]))
    if stale:
        rec = stale[0]
        # sim v2: slippage on the exit as well as the entry
        slip = config.SLIP_BPS_FIXED / 1e4
        want = (99.995 * (1 - slip) / (100.005 * (1 + slip)) - 1.0) * 1e4
        check("마지막 관측가로 손익 확정", abs(rec["gross_bps"] - want) < 0.02,
              "gross=%.5f want=%.5f" % (rec["gross_bps"], want))
        check("심볼 유지", rec["symbol"] == "BTCUSDT", rec["symbol"])
        check("청산 시각 = 강제 청산 시각", int(rec["ts_close"]) == T0 + 200000,
              rec["ts_close"])
    check("stale 카운터", a.stale_closed == 1, a.stale_closed)
    live = sum(1 for sp in a.pos.values() if "t_long" in sp)
    check("open_count 복원", a.open_count.get("t_long") == live,
          "open_count=%s live=%d" % (a.open_count, live))
    check("실계좌 주문 없음 (paper 전용)", all("order" not in k for k in rec) if stale else True)


def test_stale_keeps_quoted_symbols():
    print("[1b] 계속 시세가 오는 심볼은 건드리지 않는다")
    a = mk_arena([strat("t_long", lambda r, p: 1)])
    seen = set()
    for i in range(0, 200):
        rows = [row("BTCUSDT", T0 + i * STEP, 100.0), row("ETHUSDT", T0 + i * STEP, 50.0)]
        a.on_rows(rows)
        seen |= set(a.pos)
    check("두 심볼 모두 포지션 보유", seen == {"BTCUSDT", "ETHUSDT"}, repr(seen))
    check("stale 청산 0건", a.stale_closed == 0, a.stale_closed)
    check("stale 사유 레코드 0건",
          not any(t["exit_reason"] == "stale" for t in a.pending),
          repr([t["exit_reason"] for t in a.pending][:5]))


def test_feed_gap_rearm():
    print("[1c] 피드 공백(수집기 재시작)은 심볼 이탈이 아니다")
    a = mk_arena([strat("t_long", lambda r, p: 1, hold=100000.0)])
    a.on_rows([row("BTCUSDT", T0, 100.0), row("ETHUSDT", T0, 50.0)])
    a.on_rows([row("BTCUSDT", T0 + STEP, 100.0), row("ETHUSDT", T0 + STEP, 50.0)])  # fill (v2)
    check("진입", "BTCUSDT" in a.pos, repr(list(a.pos)))

    # 10 분 공백 뒤 첫 틱: BTC 의 호가가 아직 없다 (재시작 직후 book 미준비)
    ts = T0 + 600000
    a.on_rows([row("ETHUSDT", ts, 50.0)])
    check("공백 직후에는 청산하지 않음", "BTCUSDT" in a.pos, repr(list(a.pos)))

    # 공백이 끝난 뒤에도 3 분 넘게 계속 없으면 그때 청산
    for i in range(1, 101):
        a.on_rows([row("ETHUSDT", ts + i * STEP, 50.0)])
    check("공백 이후 3분 더 없으면 청산", "BTCUSDT" not in a.pos, repr(list(a.pos)))
    check("청산 사유 stale", any(t["exit_reason"] == "stale" for t in a.pending),
          repr([t["exit_reason"] for t in a.pending][:4]))


# ---------------------------------------------------------------- 2) stale pair
def test_stale_pair_leg():
    print("[2] 페어 포지션: 한쪽 다리가 피드에서 사라지면 정리")
    params = {"z_entry": 1.0, "z_exit": 0.1, "min_corr": 0.0, "window_sec": 600,
              "hold": 3600, "cost_bps": 24, "max_open_pairs": 1, "min_edge_bps": 1}
    pair = ("AAAUSDT", "BBBUSDT")
    runner = strategies.PairRunner(params, [pair])
    st = {"name": "pair_unit", "family": "pair_arb", "fn": None, "params": params,
          "scope": "all", "tp": 90.0, "sl": 90.0, "hold_ms": 3600000.0, "trail": 0,
          "trail_give": 20.0, "flip": 0, "cool_ms": 0.0, "budget": 5000,
          "generation": 0, "runner": runner}
    a = arena.Arena()
    a.pair_strats = [st]
    a.pair_runners = {"pair_unit": (json.dumps(params, sort_keys=True, default=str), runner)}

    # 스프레드 창을 미리 채운다: ±40 bps 진동 (std 가 있어야 z 가 정의된다)
    for i in range(120):
        runner.windows[pair].push(T0 + i * STEP, 100.0 + 0.4 * ((i % 2) * 2 - 1), 100.0)
    ts = T0 + 120 * STEP
    a.on_rows([row("AAAUSDT", ts, 101.5), row("BBBUSDT", ts, 100.0)])
    # sim v2 pair fill-delay seam (FILL_DELAY_ROWS=1): the signal tick only queues
    check("페어 신호 틱: 대기열에만 (sim v2)",
          runner.open_positions() == 0 and pair in getattr(runner, "pend", {}),
          "open=%d pend=%r" % (runner.open_positions(), getattr(runner, "pend", None)))
    a.on_rows([row("AAAUSDT", ts + STEP, 101.5), row("BBBUSDT", ts + STEP, 100.0)])
    check("페어 진입", runner.open_positions() == 1, runner.open_positions())

    # BBB 가 유니버스에서 빠진다: AAA 만 계속 온다 (z 가 고정된 채 시간만 흐름)
    for i in range(122, 241):
        ts = T0 + i * STEP
        a.on_rows([row("AAAUSDT", ts, 101.5)])
    check("다리 실종 후 정리", runner.open_positions() == 0, runner.open_positions())
    pair_recs = [t for t in a.pending if t["strategy"] == "pair_unit"]
    check("stale 사유로 기록", any(t["exit_reason"] == "stale" for t in pair_recs),
          repr([t["exit_reason"] for t in pair_recs]))
    check("stale 페어 카운터", a.stale_pairs == 1, a.stale_pairs)
    check("stale 페어는 한 건", len(pair_recs) == 1, len(pair_recs))

    # 동결된 가격이 창에 계속 밀리지 않는지: 새 진입이 없어야 한다
    before = len(pair_recs)
    for i in range(241, 301):
        ts = T0 + i * STEP
        a.on_rows([row("AAAUSDT", ts, 101.5 + 0.4 * ((i % 2) * 2 - 1))])
    after = len([t for t in a.pending if t["strategy"] == "pair_unit"])
    check("사라진 심볼로 재진입하지 않음", after == before and runner.open_positions() == 0,
          "%d -> %d open=%d" % (before, after, runner.open_positions()))


# --------------------------------------------------------- 3) per-strategy try
def test_strategy_exception_isolated():
    print("[3] 전략 1개 예외가 틱 전체를 중단시키지 않는다")

    def boom(r, p):
        raise RuntimeError("bad genome")

    a = mk_arena([strat("t_bad", boom), strat("t_good", lambda r, p: 1)])
    a.on_rows([row("BTCUSDT", T0, 100.0)])
    a.on_rows([row("BTCUSDT", T0 + STEP, 100.0)])        # sim v2: fill on the next snapshot
    check("정상 전략은 진입", "t_good" in a.pos.get("BTCUSDT", {}), repr(a.pos))
    check("예외 카운터", a.strat_errors == 2, a.strat_errors)
    check("전략별 카운터", a.strat_error_by_name.get("t_bad") == 2, a.strat_error_by_name)

    for i in range(2, 5):
        a.on_rows([row("BTCUSDT", T0 + i * STEP, 100.0 + i)])
    check("이후 틱도 계속 처리", a.strat_errors == 5, "%s errors" % a.strat_errors)
    check("정상 전략 포지션 유지", "t_good" in a.pos.get("BTCUSDT", {}), repr(a.pos))
    st = a._status()
    check("상태 파일에 에러 노출",
          st["strategy_errors"] == 5 and st["strategy_error_top"] == [["t_bad", 5]],
          repr((st["strategy_errors"], st["strategy_error_top"])))
    a._audit_counts()
    live = sum(1 for sp in a.pos.values() if "t_good" in sp)
    check("open_count 감사/복구", a.open_count.get("t_good") == live,
          "audit=%s live=%d" % (a.open_count, live))


# ------------------------------------------------------------- 4) warmup flow
def test_warmup_flow_parity():
    print("[4] 워밍업 바 flow == 라이브 바 flow (delta_60s)")
    import datetime as _dt
    day = _dt.datetime.fromtimestamp(T0 / 1000.0, _dt.timezone.utc).strftime("%Y-%m-%d")
    d = os.path.join(config.TICKS, day)
    os.makedirs(d, exist_ok=True)
    rows = []
    px = 100.0
    now_ms = int(time.time() * 1000)
    start = now_ms - 6 * 3600 * 1000
    for i in range(int(5.5 * 1800)):            # 5.5 h of 2 s snapshots
        px += 0.01 * ((i % 7) - 3)
        buy = 1000.0 + (i % 13) * 10
        sell = 900.0 + (i % 11) * 10
        rows.append({"symbol": "BTCUSDT", "ts": float(start + i * STEP),
                     "bid1": px - 0.005, "ask1": px + 0.005, "mid": px,
                     "buy_vol_60s": buy, "sell_vol_60s": sell,
                     "delta_60s": (buy - sell) / (buy + sell)})
    import pyarrow as pa
    import pyarrow.parquet as pq
    full = []
    for r in rows:
        f = {c: 0.0 for c in features.FEATURE_COLUMNS}
        f.update(r)
        f["regime"] = "trend"
        full.append(f)
    pq.write_table(pa.Table.from_pylist(full, schema=features.PARQUET_SCHEMA),
                   os.path.join(d, "warmup_test.parquet"))

    collector.state.clear()
    st = features.SymbolState("BTCUSDT")
    collector.state["BTCUSDT"] = st
    collector.warmup_bars(hours=5.0)
    flows = [b[4] for b in st.mb]
    check("워밍업 바 생성", len(flows) > 200, len(flows))
    check("flow 가 0이 아님", any(abs(f) > 1e-9 for f in flows),
          "zeros=%d/%d" % (sum(1 for f in flows if f == 0.0), len(flows)))
    # 라이브 정의와 일치: mtf.bars_from_rows 의 마지막 마감 바 flow
    ref = mtf.bars_from_rows(rows)
    now_min = int(time.time() * 1000 // mtf.BAR_MS)
    while ref and ref[-1][0] >= now_min:
        ref.pop()
    tail = ref[-len(flows):] if len(ref) >= len(flows) else ref
    match = sum(1 for x, y in zip(tail, flows[-(len(tail)):]) if abs(x[4] - y) < 1e-12)
    check("라이브 정의와 flow 일치", match == len(tail) and len(tail) > 200,
          "%d/%d" % (match, len(tail)))


# ---------------------------------------------------------- 5) flush retention
def test_flush_retention():
    print("[5] parquet flush 실패 시 미저장 버퍼 보존 (+cap)")
    class _Boom:
        class Table:
            @staticmethod
            def from_pylist(rows, schema=None):
                raise OSError("disk full")

    saved_pa, saved_max = collector.pa, collector.FLUSH_RETAIN_MAX
    try:
        collector.pa = _Boom
        collector.buffers = [{"symbol": "X", "ts": float(i)} for i in range(1000)]
        raised = False
        try:
            collector.flush_buffer(force=True)
        except OSError:
            raised = True
        check("예외는 호출부로 전달", raised)
        check("버퍼 1000행 전부 보존", len(collector.buffers) == 1000, len(collector.buffers))
        check("가장 최근 행이 마지막", collector.buffers[-1]["ts"] == 999.0,
              collector.buffers[-1])

        collector.FLUSH_RETAIN_MAX = 100
        collector.buffers = [{"symbol": "X", "ts": float(i)} for i in range(1000)]
        try:
            collector.flush_buffer(force=True)
        except OSError:
            pass
        check("cap 초과 시 최근 100행만", len(collector.buffers) == 100
              and collector.buffers[0]["ts"] == 900.0, len(collector.buffers))
    finally:
        collector.pa, collector.FLUSH_RETAIN_MAX = saved_pa, saved_max
        collector.buffers = []


# ------------------------------------------------------------- 6) feeder guard
def test_feeder_last_bar():
    print("[6] feeder: 실패한 바를 last_bar 에 기록하지 않는다 / 유니버스 이탈 정리")
    f = object.__new__(v133_feeder.Feeder)
    f.last_bar = {}
    f.failed_bar = {}
    f.events = {}
    f.stats = {"errors": {}, "events": {}}
    f.symbols = ["BTCUSDT"]
    now = time.time()

    def failing(ind, sym, res, bar_ms):
        raise IndexError("key_levels: no daily bar")

    f.run_indicator = failing
    f.compute_res("60", now)
    check("전 지표 실패 시 last_bar 미기록", ("BTCUSDT", "60") not in f.last_bar,
          repr(f.last_bar))
    check("실패 카운터 기록", f.stats["errors"].get("bar_no_indicator", 0) == 1,
          repr(f.stats["errors"]))

    f.run_indicator = lambda ind, sym, res, bar_ms: []
    f.compute_res("60", now + 3600)
    check("정상(이벤트 0) 바는 기록", ("BTCUSDT", "60") in f.last_bar, repr(f.last_bar))

    # 같은 바가 계속 실패하면 3회에서 포기하고 기록 (하루 종일 재계산 방지)
    f.run_indicator = failing
    for k in range(3):
        f.compute_res("60", now + 7200 + k * 3)
    period = v133_feeder.TF_MS["60"]
    want = (int((now + 7200 + 6) * 1000) // period - 1) * period
    check("3회 실패 후 포기하고 기록", f.last_bar.get(("BTCUSDT", "60")) == want,
          "%s want=%s" % (f.last_bar.get(("BTCUSDT", "60")), want))

    f.last_bar[("GONEUSDT", "60")] = 1
    f.prune(int(now * 1000))
    check("유니버스 이탈 심볼 last_bar 정리",
          ("GONEUSDT", "60") not in f.last_bar and ("BTCUSDT", "60") in f.last_bar,
          repr(f.last_bar))


def main():
    for t in (test_stale_symbol_position, test_stale_keeps_quoted_symbols,
              test_feed_gap_rearm, test_stale_pair_leg, test_strategy_exception_isolated,
              test_warmup_flow_parity, test_flush_retention, test_feeder_last_bar):
        try:
            t()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            FAILS.append("%s crashed: %r" % (t.__name__, exc))
    print("\n%d checks, %d failed" % (N[0], len(FAILS)))
    if FAILS:
        print("FAILED:", FAILS)
        return 1
    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
