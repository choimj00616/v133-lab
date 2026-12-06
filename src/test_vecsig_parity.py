#!/usr/bin/env python3
"""축 3 검증: 벡터 신호 경로 == 스칼라 신호 경로 (엄격 대조).

무엇을 하나
  1. 라이브 DB 사본의 실제 전략 2,416개 x 현재 스냅샷 50종목에서
     ``vecsig`` 의 가족별 (전략 x 종목) side 행렬을 스칼라 신호 함수의
     결과와 하나씩 대조한다 (스코프 마스킹 포함).
  2. 실측 행을 난수 교란한 적대적 행(NaN, 키 누락, 0, ±1e9, 극단값)으로
     같은 대조를 반복한다 — 경계·결측·부호 우선순위가 어긋나면 잡힌다.
  3. V133 피드 가족은 합성 피드(votes/ages/ttl 포함)를 넣고 대조한다.
     sum / all / quorum / sequence / veto 전 모드를 덮는다.

실행 (서버 venv):
    /opt/v133_evo/venv/bin/python /opt/v133_evo/src/test_vecsig_parity.py
"""
import json
import os
import random
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("EVO_BASE", "/opt/v133_evo")

import config  # noqa: E402

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        if len(FAILS) <= 25:
            print("FAIL:", msg)


def snapshot_rows():
    path = os.path.join(config.STATE, "live_snapshot.json")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        doc = json.load(f)
    return doc.get("rows") or []


def adversarial(rows, seed=7):
    """Real rows perturbed so every gate sees NaN / missing / extreme values."""
    rnd = random.Random(seed)
    out = []
    keys = [k for k in rows[0] if k not in ("symbol", "ts")] if rows else []
    for r in rows[:8]:                       # 8 symbols is plenty for edge cases
        for mode in range(6):
            d = dict(r)
            for k in keys:
                x = d.get(k)
                try:
                    v = float(x)
                except (TypeError, ValueError):
                    continue
                if mode == 0:
                    d[k] = float("nan")
                elif mode == 1:
                    d.pop(k, None)
                elif mode == 2:
                    d[k] = 0.0
                elif mode == 3:
                    d[k] = 1e9 if rnd.random() < 0.5 else -1e9
                elif mode == 4:
                    d[k] = v * rnd.choice([-1.0, -0.5, 0.5, 1.5, 2.0])
                else:
                    d[k] = int(round(v)) if rnd.random() < 0.5 else v
            out.append(d)
    return out


def fake_feed(ts, symbols, seed=3):
    """A feed cycle with every resolver mode reachable (votes, ages, ttls)."""
    rnd = random.Random(seed)
    srcs = list(config.V133_SOURCES)
    sigs = {}
    for i, sym in enumerate(symbols):
        if i % 7 == 6:
            continue                                  # symbol without an entry
        votes = {}
        for s in srcs:
            if rnd.random() < 0.45:
                continue
            votes[s] = round(rnd.choice([-1, -0.6, -0.3, 0.25, 0.5, 0.9]), 3)
        ages = {s: round(rnd.uniform(0, 240), 1) for s in votes}
        sigs[sym] = {"side": rnd.choice([1, -1, 0]), "ttl_sec": rnd.choice([120, 300, 600]),
                     "conf": round(rnd.uniform(0, 1), 3), "votes": votes, "ages": ages,
                     "ts": ts - rnd.choice([0, 1000, 6000, 400000])}
    return {"ts": ts, "signals": sigs}


def run():
    import ledger
    import strategies
    import vecsig
    import v133_bridge

    strategies.load_plugins()
    tmpdir = tempfile.mkdtemp(prefix="vecparity_")
    tmpdb = os.path.join(tmpdir, "arena.sqlite")
    shutil.copy(config.DB_PATH, tmpdb)
    config.DB_PATH = tmpdb

    base = ledger.load_strategies(("active", "candidate"))
    print("strategies in db: %d" % len(base))
    compiled = []
    for s in base:
        fn = strategies.SIGNALS.get(s["family"])
        if fn is None and s["family"] not in strategies.PAIR_FAMILIES:
            continue
        p = dict(s["params"])
        p.setdefault("scope", s["scope"])
        compiled.append({"name": s["name"], "family": s["family"], "params": p,
                         "scope": p.get("scope", s["scope"])})
    groups = vecsig.build_groups(compiled)
    print("vector groups: %d covering %d strategies"
          % (len(groups), sum(g.n for g in groups)))
    check(len(groups) > 0, "no vector group built")

    rows = snapshot_rows()
    check(len(rows) > 0, "no live snapshot rows on disk")
    if not rows:
        return 1

    def compare(panel, label):
        n_cmp = 0
        for g in groups:
            res = g.side(panel)
            if res is None:
                continue
            mat, cols = res
            fn = strategies.SIGNALS[g.family]
            for i in range(g.n):
                p = g.p[i]
                for j, c in enumerate(cols):
                    row = panel.rows[int(c)]
                    try:
                        exp = fn(row, p)
                    except Exception as exc:          # a raising genome cannot fire
                        exp = 0
                        check(False, "%s[%s] scalar raised %r" % (label, g.family, exc))
                    got = int(mat[i, j])
                    n_cmp += 1
                    if got != exp:
                        check(False, "%s %s/%s %s: vec=%d scalar=%d"
                              % (label, g.family, g.names[i], row.get("symbol"), got, exp))
        print("  %-22s compared %d (strategy,symbol) decisions" % (label, n_cmp))
        return n_cmp

    # ---- 1. live snapshot
    panel = vecsig.Panel(rows)
    total = compare(panel, "live snapshot")

    # ---- 2. adversarial rows
    adv = adversarial(rows)
    if adv:
        total += compare(vecsig.Panel(adv), "adversarial rows")

    # ---- 3. synthetic feed
    symbols = [r["symbol"] for r in rows]
    ts = int(rows[0]["ts"])
    doc = fake_feed(ts, symbols)
    orig_load = v133_bridge._load

    def fake_load():
        v133_bridge._cache["signals"] = doc["signals"]
        v133_bridge._cache["ts"] = doc["ts"]
        v133_bridge._cache["gen"] = (id(doc) % 1000000) + 1
        v133_bridge._cache["checked"] = 1e18      # never re-read the real file
        return v133_bridge._cache

    v133_bridge._load = fake_load
    try:
        v133_bridge.REPLAY_ACTIVE = False
        total += compare(vecsig.Panel(rows), "synthetic feed")
        # a second cycle with different votes / ttl expires
        doc2 = fake_feed(ts + 900000, symbols, seed=11)
        v133_bridge._cache["signals"] = doc2["signals"]
        v133_bridge._cache["ts"] = doc2["ts"]
        v133_bridge._cache["gen"] = (id(doc2) % 1000000) + 1
        total += compare(vecsig.Panel(rows), "synthetic feed (stale ttl)")
    finally:
        v133_bridge._load = orig_load
        v133_bridge.REPLAY_ACTIVE = False
        v133_bridge._cache["checked"] = 0.0

    print("\ncompared %d decisions total" % total)
    if FAILS:
        print("\nPARITY FAILED: %d mismatch(es)" % len(FAILS))
        for f in FAILS[:25]:
            print("  -", f)
        return 1
    print("PARITY OK: vector and scalar signal paths agree on every decision")
    return 0


if __name__ == "__main__":
    sys.exit(run())
