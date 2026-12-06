#!/usr/bin/env python3
"""V1 ↔ V2 사이클 비교 기록기 — 2026-11-20 TERMS_V2 교대(V1 :10 / V2 :40) 이후의 실측 장부.

    /opt/v133_evo/venv/bin/python analysis/v2_cycle_log.py              # 1회 기록(기본)
    /opt/v133_evo/venv/bin/python analysis/v2_cycle_log.py --print      # 기록 + 사이클 표
    /opt/v133_evo/venv/bin/python analysis/v2_cycle_log.py --db-v2 /tmp/x.sqlite

원칙:
  * 두 DB(`db/mh.sqlite`, `db/mh_v2.sqlite`)를 **`mode=ro`** 로만 연다.  쓰기·잠금·VACUUM 없음.
  * `src/` 를 import 하지 않는다 → `MH_TF`·`MH_TERMS` 부작용 없음(사이클 코드와 격리).
  * 추가 전용(append-only) JSONL + 상태 파일로 **한 사이클을 두 번 쓰지 않는다**(`gen` 기준).

출력 (`reports/v2_compare/`):
  cycles.jsonl       한 줄 = 한 사이클(V1·V2 각각).  필드:
                     ts(기록시각) · db · gen · lane · cycle_ts · dur · n_gen(runs.n_generated) ·
                     res1 · res2(fidelity-1/2 평가 수 = runs.n_eval1/n_eval2) · n_new · n_prom ·
                     n_gated · best · rho · n_trials · dN · cpu_s · wall_s · overlap_s ·
                     dedup(=runs.notes.dedup.dup) · dedup_detail · gate_v3(=runs.notes.gate_v3) ·
                     n_errors(=runs.notes.n_errors) · errors
  gates.jsonl        한 줄 = 게이트 시도 1건(`gate_log` 신규 행).  필드:
                     ts · db · id · key · lane · gate_ts · stage · verdict · dsr_v2 · null_p ·
                     ho_sr · ho_t · btc_corr · pos_folds · n_trials_v2 · dup_of · v3
  daily_YYYYMMDD.json  그 날(KST) 의 cycles·gates 집계 — db 별 사이클 수·예산·승격·dedup·오류,
                     게이트 verdict 분포, V3 통과 수(`detail.v3` 가 있을 때만).
  state.json         db 별 마지막 gen / gate id / n_trials (중복 방지·dN 계산용).
                     **DB 를 새로 만들면(gen 이 1부터 다시) state.json 을 지운다** — 그러지 않으면
                     last_gen 이 커서 새 행을 영영 기록하지 않는다.

호출: 슬롯이 끝난 뒤에 돌려야 cpu_s·wall_s 가 붙는다.  **V2 DB 시드 직후 `--baseline` 1회**
(그러지 않으면 V1 이력이 V2 이름으로 복제된다).  rr 유닛의 ExecStopPost 에 걸지 말 것
(그 시점 ActiveState=deactivating 이라 idle 이 아니고, 값이 영원히 비게 된다).

`cpu_s` 는 systemd `CPUUsageNSec`(그 invocation 의 cgroup CPU 시간), `wall_s` 는 슬롯 구간
(`InactiveExitTimestampMonotonic` ~ `InactiveEnterTimestampMonotonic`)의 길이다.  oneshot 유닛은 마지막
실행 값만 남으므로 **그 유닛이 지금 돌고 있지 않을 때 쓰인 마지막 사이클 행에만** 붙이고, 아니면 null 로
둔다(추정하지 않는다).  `overlap_s` 는 두 유닛의 마지막 슬롯 구간이 겹친 초 — 0 이어야 교대
(V1 :10 / V2 :40)가 지켜진 것이고, 양수면 그만큼 과부하로 같이 돌았다는 뜻이다.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import time
from datetime import datetime, timedelta, timezone

BASE = "/opt/v133_evo"
OUT_DIR = os.path.join(BASE, "reports", "v2_compare")
DB_V1 = os.path.join(BASE, "db", "mh.sqlite")
DB_V2 = os.path.join(BASE, "db", "mh_v2.sqlite")
UNITS = {"V1": "v133-evo-mh-rr.service", "V2": "v133-evo-mh-rr-v2.service"}
KST = timezone(timedelta(hours=9))
# 게이트 V3 판정 상수(사전등록 §5): DSR 0.95 · ho_t 1.0.  detail.v3 가 있을 때만 센다.
V3_DSR_MIN, V3_HO_T_MIN = 0.95, 1.0
MAX_ERR_KEEP = 20


def _now_kst():
    return datetime.now(KST)


def _ro(path):
    con = sqlite3.connect("file:%s?mode=ro" % path, uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    return con


def _json(text, default):
    try:
        v = json.loads(text or "")
        return v if isinstance(v, type(default)) else default
    except Exception:  # noqa: BLE001
        return default


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _systemd(unit):
    """`systemctl show` 의 `Key=Value` 사전.  유닛이 없거나 systemd 가 없으면 빈 dict(예외 없음).

    `--value` 는 빈 값을 빈 줄로 내고 splitlines 가 그 줄을 지워 위치 대응이 깨진다(2026-11-19 실측:
    실행 중 oneshot 은 ExecMainEndTimestampMonotonic 이 비어 5줄만 나온다).  그래서 Key=Value 로 읽는다.
    """
    props = ("ActiveState", "Result", "NRestarts", "CPUUsageNSec",
             "InactiveExitTimestampMonotonic", "InactiveEnterTimestampMonotonic")
    cmd = ["systemctl", "show"] + [x for p in props for x in ("-p", p)] + [unit]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except Exception:  # noqa: BLE001
        return {}
    d = {}
    for line in (out.stdout or "").splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        d[k.strip()] = v.strip()
    if not d:
        return {}
    for k in ("CPUUsageNSec", "InactiveExitTimestampMonotonic", "InactiveEnterTimestampMonotonic"):
        try:
            d[k] = int(d[k])
        except (KeyError, TypeError, ValueError):
            d[k] = None
    return d


def _now_mono_us():
    return int(time.clock_gettime(time.CLOCK_MONOTONIC) * 1e6)


# monotonic(µs) → epoch 초 변환 오프셋.  runs.ts 는 epoch 초라 슬롯 구간과 비교하려면 필요하다.
_MONO_OFF_S = round(time.time() - _now_mono_us() / 1e6, 3)


def _slot_window(sysd):
    """유닛의 마지막 슬롯 구간 (start_us, end_us) — 없으면 None.

    `InactiveExitTimestampMonotonic`(시작) ~ `InactiveEnterTimestampMonotonic`(종료).  실행 중이면
    종료가 시작보다 앞서므로 끝을 **지금**으로 둔다.  4시간을 넘는 값은 다른 부팅/무효로 보고 버린다.
    (`ExecMainEndTimestampMonotonic` 은 이 호스트 oneshot 에서 비어 있고 `ExecMainExit…` 도 0 이라 쓸 수 없다.)
    """
    st = sysd.get("InactiveExitTimestampMonotonic")
    en = sysd.get("InactiveEnterTimestampMonotonic") or 0
    if not st:
        return None
    running = (sysd.get("ActiveState") in ("active", "activating", "deactivating", "reloading"))
    if en <= st or running:
        en = _now_mono_us()
    if en - st <= 0 or en - st > 4 * 3600 * 10 ** 6:
        return None
    return int(st), int(en)


def _overlap_s(sysd):
    """두 유닛의 마지막 슬롯 구간이 겹친 초.  겹치지 않으면 0.0, 값이 성립하지 않으면 None."""
    w = {k: _slot_window(v) for k, v in sysd.items()}
    if not all(w.values()):
        return None
    ov = min(w["V1"][1], w["V2"][1]) - max(w["V1"][0], w["V2"][0])
    return round(ov / 1e6, 1) if ov > 0 else 0.0


def _load_state(path):
    s = _json(open(path).read() if os.path.exists(path) else "", {})
    return s if isinstance(s, dict) else {}


def _save_state(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _append(path, rows):
    if not rows:
        return
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def _read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:  # noqa: BLE001
                continue
    return out


def _cycle_rows(db_label, db_path, last_gen, prev_trials, sysd):
    con = _ro(db_path)
    try:
        rows = con.execute(
            "SELECT gen, ts, duration_s, n_generated, n_eval1, n_eval2, n_new_elite, n_gated, "
            "n_promoted, best_fitness, surrogate_rho, n_trials, notes FROM runs "
            "WHERE gen > ? ORDER BY gen", (int(last_gen),)).fetchall()
    finally:
        con.close()
    out, prev = [], prev_trials
    # systemd 는 **마지막 invocation** 값만 남긴다.  그래서 (a) 그 유닛이 지금 돌고 있지 않고
    # (b) 이 행의 cycle_ts 가 그 마지막 슬롯 구간 안에 있을 때만 cpu/wall 을 붙인다.  실행이
    # runs 행을 남기지 못하고 실패하면 (b)에서 걸러져 직전 사이클에 남의 값이 붙지 않는다.
    idle = (sysd.get("ActiveState") or "inactive") not in ("active", "activating", "deactivating", "reloading")
    for i, r in enumerate(rows):
        notes = _json(r["notes"], {})
        dedup = notes.get("dedup") if isinstance(notes.get("dedup"), dict) else {}
        n_trials = _num(r["n_trials"])
        d_n = (n_trials - prev) if (n_trials is not None and prev is not None) else None
        if n_trials is not None:
            prev = n_trials
        win = _slot_window(sysd) if idle else None
        in_slot = bool(win) and (win[0] - 5e6) <= (int(r["ts"] or 0) - _MONO_OFF_S) * 1e6 <= (win[1] + 5e6)
        is_last = idle and i == len(rows) - 1 and in_slot
        cpu_s = round(sysd["CPUUsageNSec"] / 1e9, 1) if (is_last and sysd.get("CPUUsageNSec")) else None
        wall_s = round((win[1] - win[0]) / 1e6, 1) if (is_last and win) else None
        errs = notes.get("errors") if isinstance(notes.get("errors"), list) else None
        out.append({
            "ts": int(time.time()), "db": db_label, "gen": int(r["gen"]), "lane": notes.get("lane"),
            "cycle_ts": int(r["ts"] or 0),
            "dur": _num(r["duration_s"]), "n_gen": _num(r["n_generated"]),
            "res1": _num(r["n_eval1"]), "res2": _num(r["n_eval2"]),
            "n_new": _num(r["n_new_elite"]), "n_prom": _num(r["n_promoted"]),
            "n_gated": _num(r["n_gated"]), "best": _num(r["best_fitness"]),
            "rho": _num(r["surrogate_rho"]), "n_trials": n_trials, "dN": d_n,
            "cpu_s": cpu_s, "wall_s": wall_s, "overlap_s": None,
            "dedup": _num(dedup.get("dup")) if dedup else None,
            "dedup_detail": dedup or None,
            "gate_v3": notes.get("gate_v3"),
            "n_errors": _num(notes.get("n_errors")),
            "errors": (errs[:MAX_ERR_KEEP] if errs else None),
        })
    return out, prev


def _gate_rows(db_label, db_path, last_id, since_ts):
    con = _ro(db_path)
    try:
        rows = con.execute(
            "SELECT g.id, g.key, g.ts, g.stage, g.verdict, g.n_trials_v2, g.dsr_v2, g.null_p, "
            "g.ho_sr, g.btc_corr, g.pos_folds, g.dup_of, g.detail, x.lane "
            "FROM gate_log g LEFT JOIN genomes x ON x.key = g.key "
            "WHERE g.id > ? AND (? = 0 OR g.ts >= ?) ORDER BY g.id",
            (int(last_id), int(since_ts), int(since_ts))).fetchall()
    finally:
        con.close()
    out = []
    for r in rows:
        det = _json(r["detail"], {})
        v3 = det.get("v3") if isinstance(det.get("v3"), dict) else None
        ho_t = None
        if v3 and not v3.get("fail_closed"):
            ho_t = _num(v3.get("ho_t"))
        out.append({
            "ts": int(time.time()), "db": db_label, "id": int(r["id"]), "key": r["key"],
            "lane": r["lane"], "gate_ts": int(r["ts"] or 0), "stage": r["stage"],
            "verdict": r["verdict"], "dsr_v2": _num(r["dsr_v2"]), "null_p": _num(r["null_p"]),
            "ho_sr": _num(r["ho_sr"]), "ho_t": ho_t, "btc_corr": _num(r["btc_corr"]),
            "pos_folds": _num(r["pos_folds"]), "n_trials_v2": _num(r["n_trials_v2"]),
            "dup_of": r["dup_of"], "v3": v3,
        })
    return out, (out[-1]["id"] if out else int(last_id))


def _v3_pass(gates):
    """`detail.v3` 가 있는 행 중 사전등록 §5(DSR≥0.95 & ho_t≥1.0) 통과 수.  전부 fail_closed/미가동이면 None."""
    seen = [g for g in gates if isinstance(g.get("v3"), dict)]
    if not seen:
        return None
    n = 0
    for g in seen:
        v3 = g["v3"]
        if v3.get("fail_closed"):
            continue
        if (_num(v3.get("dsr")) or 0.0) >= V3_DSR_MIN and (_num(v3.get("ho_t")) or 0.0) >= V3_HO_T_MIN:
            n += 1
    return n


def _daily(cycles_path, gates_path, day):
    agg, gates = {}, {}
    for r in _read_jsonl(cycles_path):
        try:
            d0 = datetime.fromtimestamp(int(r.get("cycle_ts") or r.get("ts") or 0), KST).date()
        except Exception:  # noqa: BLE001
            continue
        if d0 != day:
            continue
        d = agg.setdefault(r["db"], {"cycles": 0, "_gens": [], "_dur": [], "_dN": [], "_best": [],
                                     "_rho": [], "n_new": 0, "n_prom": 0, "dedup": 0,
                                     "n_errors": 0, "_gate_v3": []})
        d["cycles"] += 1
        d["_gens"].append(r.get("gen"))
        for k, src in (("_dur", "dur"), ("_dN", "dN"), ("_best", "best"), ("_rho", "rho")):
            v = r.get(src)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                d[k].append(v)
        d["n_new"] += int(r.get("n_new") or 0)
        d["n_prom"] += int(r.get("n_prom") or 0)
        d["dedup"] += int(r.get("dedup") or 0)
        d["n_errors"] += int(r.get("n_errors") or 0)
        gv = r.get("gate_v3")
        if isinstance(gv, (int, float)) and not isinstance(gv, bool):
            d["_gate_v3"].append(int(gv))

    day_gates = []
    for r in _read_jsonl(gates_path):
        try:
            d0 = datetime.fromtimestamp(int(r.get("gate_ts") or r.get("ts") or 0), KST).date()
        except Exception:  # noqa: BLE001
            continue
        if d0 != day:
            continue
        day_gates.append(r)
        g = gates.setdefault(r["db"], {})
        g[r["verdict"]] = g.get(r["verdict"], 0) + 1

    for db, d in agg.items():
        for k in ("_dur", "_dN", "_best", "_rho"):
            v = d.pop(k)
            d[k[1:] + "_mean"] = round(sum(v) / len(v), 4) if v else None
        gens = d.pop("_gens")
        d["gen_lo"], d["gen_hi"] = (min(gens), max(gens)) if gens else (None, None)
        gv = d.pop("_gate_v3")
        d["gate_v3_sum"] = sum(gv) if gv else None
        d["gates"] = sum(gates.get(db, {}).values())
        d["v3_pass"] = _v3_pass([r for r in day_gates if r["db"] == db])
    return {"date": day.isoformat(), "db": agg, "gate_verdicts": gates}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-v1", default=DB_V1)
    ap.add_argument("--db-v2", default=DB_V2)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--hours", type=float, default=48.0,
                    help="게이트 조회 하한(시간).  첫 실행은 최근 48h 만 훑는다.")
    ap.add_argument("--print", dest="show", action="store_true")
    ap.add_argument("--baseline", action="store_true",
                    help="기존 사이클을 기록하지 않고 '지금부터' 기준점만 state 에 심는다. "
                         "V2 DB 를 V1 사본으로 시드한 직후(11-20 08:45) 1회 실행한다 — "
                         "그러지 않으면 V2 첫 실행이 V1 이력 175행을 V2 이름으로 복제한다.")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    cycles_p = os.path.join(a.out, "cycles.jsonl")
    gates_p = os.path.join(a.out, "gates.jsonl")
    state_p = os.path.join(a.out, "state.json")
    state = _load_state(state_p)
    now = _now_kst()
    since_ts = int(time.time() - a.hours * 3600)

    sysd = {k: _systemd(u) for k, u in UNITS.items()}

    if a.baseline:
        # 기준점만 심는다(행 기록 없음).  상태가 이미 있는 DB 는 건드리지 않는다.
        marked = {}
        for label, path in (("V1", a.db_v1), ("V2", a.db_v2)):
            if not os.path.exists(path) or label in state:
                continue
            con = _ro(path)
            try:
                g = con.execute("SELECT MAX(gen) FROM runs").fetchone()[0]
                gi = con.execute("SELECT MAX(id) FROM gate_log").fetchone()[0]
                nt = con.execute("SELECT n_trials FROM runs ORDER BY gen DESC LIMIT 1").fetchone()
            finally:
                con.close()
            state[label] = {"last_gen": int(g or 0), "last_gate_id": int(gi or 0),
                            "n_trials": (_num(nt[0]) if nt else None),
                            "baseline_at": int(time.time())}
            marked[label] = state[label]
        _save_state(state_p, state)
        print(json.dumps({"at": now.isoformat(timespec="seconds"), "baseline": marked},
                         ensure_ascii=False, indent=1))
        return 0

    wrote_cycles, wrote_gates, summary = [], [], {}
    for label, path in (("V1", a.db_v1), ("V2", a.db_v2)):
        if not os.path.exists(path):
            summary[label] = {"present": False}
            continue
        st = state.setdefault(label, {})
        rows, prev_trials = _cycle_rows(label, path, int(st.get("last_gen") or 0),
                                        st.get("n_trials"), sysd.get(label, {}))
        if rows:
            st["last_gen"] = max(r["gen"] for r in rows)
            st["n_trials"] = prev_trials
        last_gid = int(st.get("last_gate_id") or 0)
        # since 는 **첫 실행에만** 건다.  이후에 걸면 기록기가 오래 멈춘 사이의 게이트가 빠진 채
        # last_id 만 앞으로 넘어가 영구 누락된다(2026-11-19 Opus 2차 후속 4).
        gates, last_gate = _gate_rows(label, path, last_gid, (since_ts if last_gid == 0 else 0))
        if gates:
            st["last_gate_id"] = last_gate
        wrote_cycles += rows
        wrote_gates += gates
        summary[label] = {"present": True, "new_cycles": len(rows), "new_gates": len(gates),
                          "last_gen": st.get("last_gen"),
                          "active_state": sysd.get(label, {}).get("ActiveState"),
                          "cpu_s_last": (round(sysd[label]["CPUUsageNSec"] / 1e9, 1)
                                         if sysd.get(label, {}).get("CPUUsageNSec") else None),
                          # 위 cpu_s_last 는 유닛이 **실행 중이면 진행 중인 부분값**이다.
                          "cpu_s_last_partial": sysd.get(label, {}).get("ActiveState") in
                          ("active", "activating", "deactivating", "reloading")}

    # 교대 검증: 두 유닛의 마지막 슬롯 구간이 겹쳤는지 (겹치면 0 이 아니다)
    overlap = _overlap_s(sysd)
    for label in ("V1", "V2"):
        rows = [r for r in wrote_cycles if r["db"] == label]
        if rows:
            rows[-1]["overlap_s"] = overlap

    # 안전망: state 저장 전에 죽어도 중복 행이 쌓이지 않게 (db, gen) / (db, id) 로 한 번 더 거른다
    seen_c = {(r.get("db"), r.get("gen")) for r in _read_jsonl(cycles_p)}
    seen_g = {(r.get("db"), r.get("id")) for r in _read_jsonl(gates_p)}
    wrote_cycles = [r for r in wrote_cycles if (r["db"], r["gen"]) not in seen_c]
    wrote_gates = [r for r in wrote_gates if (r["db"], r["id"]) not in seen_g]

    _append(cycles_p, wrote_cycles)
    _append(gates_p, wrote_gates)
    _save_state(state_p, state)
    daily_p = os.path.join(a.out, "daily_%s.json" % now.strftime("%Y%m%d"))
    for day in (now.date() - timedelta(days=1), now.date()):   # 어제 파일도 마감 후 다시 계산
        dp = os.path.join(a.out, "daily_%s.json" % day.strftime("%Y%m%d"))
        with open(dp + ".tmp", "w") as f:
            json.dump(_daily(cycles_p, gates_p, day), f, indent=1, ensure_ascii=False, sort_keys=True)
        os.replace(dp + ".tmp", dp)

    out = {"at": now.isoformat(timespec="seconds"), "new_cycles": len(wrote_cycles),
           "new_gates": len(wrote_gates), "overlap_s": overlap, "db": summary, "daily": daily_p}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.show and wrote_cycles:
        print("%-3s %5s %8s %7s %6s %6s %8s %7s %8s %6s" %
              ("db", "gen", "dur", "n_gen", "res1", "res2", "n_new", "n_prom", "best", "dN"))
        for r in wrote_cycles:
            print("%-3s %5d %8.1f %7d %6d %6d %8d %7d %8.3f %6s" % (
                r["db"], r["gen"], r["dur"] or 0, r["n_gen"] or 0, r["res1"] or 0, r["res2"] or 0,
                r["n_new"] or 0, r["n_prom"] or 0, r["best"] or 0, r["dN"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
