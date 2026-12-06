#!/usr/bin/env python3
"""단위통테스트 — 2026-11-19 페어 은퇴 장부 버그 수정 (`arena.py:_pair_runners`).

    EVO_BASE=/tmp/evo_pair_retire python3 test_pair_retire_ledger.py

검증:
 1) 파라미터가 바뀐 페어 전략: 미청산 레그가 `trades` 장부(pending)에 `retired` 1건으로
    기록되고, 로그의 flattened 수가 실제 청산 수와 같다(예전: pop 뒤 open_positions()
    라 항상 0).
 2) `last_px` 에 호가가 하나도 없어도 레그가 사라지지 않고 진입가 기준으로 기록된다
    (P2: 기록 없이 소멸 금지).
 3) 풀에서 제거된(은퇴) 페어 전략도 다음 reload 에서 청산·기록된다.
 4) 같은 프리셋이 유지되면 청산·기록이 없다(스프레드 창 유지).
 5) 기록 실패(예외)해도 포지션은 이미 빠져 있고, 재호출로 이중 기록되지 않는다.
 6) 청산 후 `pair_runners` 에 러너가 남지 않고 미청산 레그가 0 이다.
"""
import json
import logging
import os
import sys
import tempfile

BASE = os.environ.get("EVO_BASE") or tempfile.mkdtemp(prefix="evo_pair_retire_")
os.environ["EVO_BASE"] = BASE
os.makedirs(os.path.join(BASE, "state"), exist_ok=True)
os.environ.setdefault("V133_SIGNAL_FEED", os.path.join(BASE, "state", "v133_signals.json"))
os.environ.setdefault("V133_SIGNAL_HISTORY", os.path.join(BASE, "state", "v133_signal_history.jsonl"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import arena        # noqa: E402
import config       # noqa: E402
import strategies   # noqa: E402

FAILS = []
N = [0]
T0 = 1794700000000


def check(name, cond, detail=""):
    N[0] += 1
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILS.append(name)


def params(z=2.0):
    return {"z_entry": z, "z_exit": 0.3, "min_corr": 0.0, "window_sec": 600,
            "hold": 3600, "cost_bps": 24, "max_open_pairs": 1, "min_edge_bps": 36,
            "pairs": "AAAUSDT|BBBUSDT"}


def strat(p, name="pair_unit", generation=3):
    """A compiled runtime record, same keys as Arena._compile() for pair families."""
    return {"name": name, "family": "pair_arb", "fn": None, "params": p,
            "scope": "all", "tp": 90.0, "sl": 90.0, "hold_ms": 3600000.0, "trail": 0,
            "trail_give": 20.0, "flip": 0, "cool_ms": 0.0, "budget": 5000,
            "generation": generation}


def mk_arena():
    a = arena.Arena()
    a.strats = []
    a.active_names = set()
    a.open_count = {}
    a.pair_strats = []
    a.pair_runners = {}
    return a


def open_leg(a, st, pair=("AAAUSDT", "BBBUSDT"), entry_a=100.0, entry_b=100.0,
             side=1, ts=T0):
    """Place one open pair position in the runner the arena keeps for ``st``."""
    runner = st["runner"]
    runner.pos[pair] = {"side": side, "entry_a": entry_a, "entry_b": entry_b,
                        "ts_open": ts, "best": -1e9, "z": 2.1, "beta": 1.0,
                        "edge_bps": 40.0}
    return runner


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, rec):
        self.records.append(rec)


def capture_arena_log():
    h = Capture()
    lg = logging.getLogger("arena")
    old_level = lg.level
    lg.setLevel(logging.DEBUG)
    lg.addHandler(h)
    return h, (lambda: (lg.removeHandler(h), lg.setLevel(old_level)))


# ------------------------------------------------- 1) params changed, quotes present
def test_params_changed_with_quotes():
    print("[1] 파라미터 변경: 미청산 레그가 retired 로 기록된다")
    a = mk_arena()
    p = params()
    st = strat(p)
    a._pair_runners([st])                     # first load: no previous runner
    runner = open_leg(a, st)
    a.last_px.update({"AAAUSDT": 101.0, "BBBUSDT": 100.0})

    h, stop = capture_arena_log()
    st2 = strat(params(z=3.0))                # genome params changed -> fresh runner
    a._pair_runners([st2])
    stop()

    recs = [t for t in a.pending if t["strategy"] == "pair_unit"]
    check("retired 1건 기록", len(recs) == 1, repr([r["exit_reason"] for r in recs]))
    check("청산 사유 retired", recs and recs[0]["exit_reason"] == "retired",
          recs and recs[0]["exit_reason"])
    want = (101.0 / 100.0 - 1.0) * 1e4 - config.PAIR_COST_BPS
    check("마지막 호가로 손익 확정", recs and abs(recs[0]["net_bps"] - want) < 0.05,
          "net=%.4f want=%.4f" % (recs[0]["net_bps"] if recs else 1e9, want))
    check("세대는 포지션을 연 게놈(3)", recs and recs[0]["generation"] == 3,
          recs and recs[0]["generation"])
    check("청산 후 미청산 0", runner.open_positions() == 0, runner.open_positions())
    msgs = [r.getMessage() for r in h.records if "flattened" in r.getMessage()]
    check("로그 flattened 1/1 (예전엔 0)", bool(msgs) and "1/1" in msgs[-1], repr(msgs[-1:]))
    check("새 러너가 그 전략에 붙음", st2.get("runner") is not runner, st2.get("runner"))


# --------------------------------------------- 2) params changed, no quote at all (P2)
def test_params_changed_without_quote():
    print("[2] 호가가 없어도 레그는 기록 없이 사라지지 않는다 (P2)")
    a = mk_arena()
    st = strat(params())
    a._pair_runners([st])
    open_leg(a, st, entry_a=50.0, entry_b=25.0)
    check("last_px 비어 있음", not a.last_px, a.last_px)

    st2 = strat(params(z=2.5))
    a._pair_runners([st2])

    recs = [t for t in a.pending if t["strategy"] == "pair_unit"]
    check("호가 없어도 retired 1건", len(recs) == 1, len(recs))
    check("진입가 기준 손익(0 gross − 비용)", recs and abs(recs[0]["gross_bps"]) < 1e-9
          and abs(recs[0]["net_bps"] + config.PAIR_COST_BPS) < 1e-9,
          recs and (recs[0]["gross_bps"], recs[0]["net_bps"]))
    check("진입가 보존", recs and recs[0]["entry_px"] == 50.0, recs and recs[0]["entry_px"])


# --------------------------------------------------------------- 3) genome retired
def test_genome_left_pool():
    print("[3] 풀에서 제거된 페어 전략도 청산·기록된다")
    a = mk_arena()
    st = strat(params())
    a._pair_runners([st])
    runner = open_leg(a, st)
    a.last_px.update({"AAAUSDT": 99.0, "BBBUSDT": 100.0})

    a._pair_runners([])                        # genome culled: nothing in the pool

    recs = [t for t in a.pending if t["strategy"] == "pair_unit"]
    check("retired 1건 기록", len(recs) == 1, len(recs))
    check("손익 = (99/100−1)×1e4 − 24", recs and abs(recs[0]["net_bps"] - (-100.0 - 24.0)) < 0.05,
          recs and recs[0]["net_bps"])
    check("레그 0", runner.open_positions() == 0, runner.open_positions())
    check("러너 제거", a.pair_runners == {}, a.pair_runners)


# --------------------------------------------------------- 4) unchanged params keep
def test_unchanged_keeps_runner():
    print("[4] 같은 프리셋은 러너·포지션을 유지한다")
    a = mk_arena()
    st = strat(params())
    a._pair_runners([st])
    runner = open_leg(a, st)
    for _ in range(3):
        st_again = strat(params())
        a._pair_runners([st_again])
        check("러너 유지", st_again.get("runner") is runner, st_again.get("runner"))
    check("기록 0건", not a.pending, len(a.pending))
    check("포지션 유지", runner.open_positions() == 1, runner.open_positions())


# --------------------------------------------------- 5) failing record: no double book
def test_record_failure_no_double_book():
    print("[5] 기록 실패해도 이중 기록되지 않는다")
    a = mk_arena()
    st = strat(params())
    a._pair_runners([st])
    runner = open_leg(a, st)
    a.last_px.update({"AAAUSDT": 101.0, "BBBUSDT": 100.0})

    calls = [0]

    def boom(name, t, s):
        calls[0] += 1
        raise RuntimeError("ledger down")

    a._record_pair = boom
    a._pair_runners([strat(params(z=3.0))])
    check("기록 시도 1회", calls[0] == 1, calls[0])
    check("실패해도 포지션은 빠짐", runner.open_positions() == 0, runner.open_positions())
    a._retire_pair_runner("pair_unit", runner, st, T0 + 1, "left the pool")
    check("재호출에도 추가 기록 없음", calls[0] == 1, calls[0])
    check("장부 0건", len(a.pending) == 0, len(a.pending))


# ------------------------------------------------------------ 6) two legs -> two rows
def test_two_pairs_two_rows():
    print("[6] 열린 페어가 2건이면 2건 모두 기록")
    a = mk_arena()
    p = params()
    p["pairs"] = "AAAUSDT|BBBUSDT,CCCUSDT|DDDUSDT"
    p["max_open_pairs"] = 2
    st = strat(p)
    a._pair_runners([st])
    runner = st["runner"]
    for pair, ea, eb in ((("AAAUSDT", "BBBUSDT"), 100.0, 100.0),
                         (("CCCUSDT", "DDDUSDT"), 10.0, 20.0)):
        runner.pos[pair] = {"side": 1, "entry_a": ea, "entry_b": eb, "ts_open": T0,
                            "best": -1e9, "z": 2.0, "beta": 1.0, "edge_bps": 40.0}
    a.last_px.update({"AAAUSDT": 100.0, "BBBUSDT": 100.0})   # CCC/DDD: no quote
    h, stop = capture_arena_log()
    a._pair_runners([])
    stop()
    recs = [t for t in a.pending if t["strategy"] == "pair_unit"]
    check("2건 기록", len(recs) == 2, len(recs))
    check("심볼 쌍 보존", sorted(r["symbol"] for r in recs) == ["AAAUSDT|BBBUSDT",
                                                               "CCCUSDT|DDDUSDT"],
          sorted(r["symbol"] for r in recs))
    msgs = [r.getMessage() for r in h.records if "flattened" in r.getMessage()]
    check("로그 flattened 2/2", bool(msgs) and "2/2" in msgs[-1], repr(msgs[-1:]))


def main():
    test_params_changed_with_quotes()
    test_params_changed_without_quote()
    test_genome_left_pool()
    test_unchanged_keeps_runner()
    test_record_failure_no_double_book()
    test_two_pairs_two_rows()
    print("\n%d checks, %d FAIL" % (N[0], len(FAILS)))
    if FAILS:
        print("FAILED:", ", ".join(FAILS))
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
