#!/usr/bin/env python3
"""mh-rr 슬롯 감시 — 벽시계 1,740초 경고 / 1,800초·rc=124 경보를 게시판(→텔레그램)에 남긴다.

`v133-evo-mh-rr.service` 의 **ExecStopPost** 로 돈다(드롭인 `10-rr-watch.conf`).  oneshot 슬롯이
끝날 때마다 systemd 가 `$SERVICE_RESULT`·`$EXIT_CODE`·`$EXIT_STATUS` 를 넘긴다.

왜 필요한가
  슬롯 예산은 1,680초, `TimeoutStartSec=2100` 이다.  사이클 하나가 길어지면 슬롯이 30분
  (:10/:40 격자)을 넘겨 다음 슬롯과 겹치고, 그러면 게이트·패널 빌드가 같은 시간대에 몰린다.
  지금은 그 사실이 로그에만 남고 아무도 보지 않는다.  이 감시는 **알리기만** 한다 —
  유닛·예산·코드를 바꾸지 않는다.

측정
  벽시계 = 지금(CLOCK_MONOTONIC) − 유닛 `ExecMainStartTimestampMonotonic` (oneshot 은
  `ActiveEnterTimestampMonotonic` 이 0 이다 — 2026-11-19 실측).  systemd 가 없거나 값이
  없으면 `state/mh_lane_rr.json` 의 슬롯 시작(`slot.started`)을 쓰고, 그것도 없으면 판정하지
  않는다(거짓 경보보다 침묵이 낫다).

알림
  rc=124(타임아웃 킬) 또는 `SERVICE_RESULT=timeout` → **경보**
  벽시계 >= 1,800초 → **경보**
  벽시계 >= 1,740초 → **경고**
  같은 슬롯(시작 시각 120초 이내)에 같은 단계는 한 번만 올린다.

  python analysis/rr_watch.py                 # systemd ExecStopPost 로 실행
  python analysis/rr_watch.py --dry-run ...   # 테스트: 게시판에 쓰지 않고 출력만
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

BASE = "/opt/v133_evo"
STATE = os.path.join(BASE, "state", "mh_rr_watch.json")
UNIT = "v133-evo-mh-rr.service"
KST = timezone(timedelta(hours=9))
WARN_S = 1740.0
ALARM_S = 1800.0
COMMS = os.path.join(BASE, "src", "comms", "comms.py")


def now_iso():
    return datetime.now(KST).isoformat(timespec="seconds")


def _uptime_us():
    """CLOCK_MONOTONIC in microseconds — the same clock as systemd's *Monotonic properties.

    ``time.monotonic_ns`` is CLOCK_MONOTONIC on Linux, so it matches systemd exactly (a
    /proc/uptime fallback can drift by a few ms, which is irrelevant here but avoidable).
    """
    try:
        return time.monotonic_ns() // 1000
    except Exception:  # noqa: BLE001
        pass
    try:
        with open("/proc/uptime") as f:
            return int(float(f.read().split()[0]) * 1_000_000)
    except Exception:  # noqa: BLE001
        return None


def _start_us(unit=UNIT, prop="ExecMainStartTimestampMonotonic"):
    try:
        r = subprocess.run(["systemctl", "show", "-p", prop, "--value", unit],
                           capture_output=True, text=True, timeout=10)
        return int((r.stdout or "0").strip() or 0)
    except Exception:  # noqa: BLE001
        return 0


START_FILE = os.path.join(BASE, "state", "mh_rr_slot_start")


def slot_wall(unit=UNIT):
    """(seconds, source) of the slot that just ended; (None, reason) when unknowable.

    ``ActiveEnterTimestampMonotonic`` is 0 for a ``Type=oneshot`` unit without
    ``RemainAfterExit`` (measured 2026-11-19 10:13), so the primary source is
    ``ExecMainStartTimestampMonotonic``, then the drop-in's ``ExecStartPre`` marker file, then
    the runner's own ``mh_lane_rr.json`` slot start.
    """
    now_us = _uptime_us()
    st = _start_us(unit, "ExecMainStartTimestampMonotonic")
    if now_us and st and now_us > st:
        return (now_us - st) / 1e6, "systemd_exec_main"
    try:
        started = float(open(START_FILE).read().strip())
        if started and 0 < time.time() - started < 86400:
            return max(0.0, time.time() - started), "exec_start_pre_marker"
    except Exception:  # noqa: BLE001
        pass
    try:
        with open(os.path.join(BASE, "state", "mh_lane_rr.json")) as f:
            started = json.load(f).get("slot", {}).get("started")
        if started and 0 < time.time() - float(started) < 86400:
            return max(0.0, time.time() - float(started)), "mh_lane_rr.json"
    except Exception:  # noqa: BLE001
        pass
    return None, "no clock source"


def load_state(path=STATE):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def save_state(st, path=STATE):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(st, f, indent=1)
        os.replace(tmp, path)
    except Exception as e:  # noqa: BLE001
        print("rr_watch: state write failed: %s" % e, file=sys.stderr)


def post(text, dry_run=False, root=None):
    """게시판(→텔레그램)에 alert 1건.  실패해도 스크립트는 rc=0 으로 끝난다."""
    if dry_run:
        print("[dry-run] comms post --as claude --kind alert:\n" + text)
        return False
    env = dict(os.environ)
    if root:
        env["COMMS_ROOT"] = root
    try:
        r = subprocess.run([sys.executable, COMMS, "post", "--as", "claude", "--kind", "alert", text],
                           capture_output=True, text=True, timeout=60, env=env)
        if r.returncode != 0:
            print("rr_watch: comms post failed rc=%d %s" % (r.returncode, (r.stderr or "")[-400:]),
                  file=sys.stderr)
            return False
        print(r.stdout.strip())
        return True
    except Exception as e:  # noqa: BLE001
        print("rr_watch: comms post error: %s" % e, file=sys.stderr)
        return False


def judge(wall, rc, result):
    if str(rc) == "124" or (result or "") == "timeout":
        return "alarm", "타임아웃"
    if wall is None:
        return None, "벽시계 미상"
    if wall >= ALARM_S:
        return "alarm", "벽시계 %.0fs >= %.0fs" % (wall, ALARM_S)
    if wall >= WARN_S:
        return "warn", "벽시계 %.0fs >= %.0fs" % (wall, WARN_S)
    return None, "정상"


def message(level, wall, rc, result, started, why):
    head = {"alarm": "🚨 [mh-rr 경보]", "warn": "⚠️ [mh-rr 경고]"}[level]
    bits = [head,
            "5-TF rr 슬롯이 정상 예산을 넘겼습니다 (%s)." % why,
            "· 벽시계 %s" % ("%.0f초" % wall if wall is not None else "미상"),
            "· rc=%s · SERVICE_RESULT=%s" % (rc, result or "-")]
    if started:
        bits.append("· 슬롯 시작 %s" % datetime.fromtimestamp(started, KST).strftime("%m-%d %H:%M:%S KST"))
    bits.append("· 확인: journalctl -u %s -n 120 / tail logs/mh_rr.err" % UNIT)
    bits.append("· 이 감시는 알림만 합니다(유닛·예산·코드 변경 없음).")
    return "\n".join(bits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wall", type=float, default=None, help="테스트용: 벽시계(초) 강제")
    ap.add_argument("--rc", default=None, help="테스트용: 종료코드 강제")
    ap.add_argument("--result", default=None, help="테스트용: $SERVICE_RESULT 강제")
    ap.add_argument("--state", default=STATE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--comms-root", default=None, help="에이전트 테스트용 게시판 루트(COMMS_ROOT)")
    a = ap.parse_args()
    rc = a.rc if a.rc is not None else os.environ.get("EXIT_STATUS", os.environ.get("EXIT_CODE", ""))
    result = a.result if a.result is not None else os.environ.get("SERVICE_RESULT", "")
    st = load_state(a.state)
    if a.wall is not None:
        wall, src = float(a.wall), "override"
    else:
        wall, src = slot_wall()
    # the slot start of the run that just ended: systemd's monotonic start, or (tests) now - wall
    started = int(time.time() - wall) if (wall is not None and src in ("systemd_exec_main", "override")) else None
    level, why = judge(wall, rc, result)
    run = {"ts": int(time.time()), "at": now_iso(), "wall_s": (round(wall, 1) if wall is not None else None),
           "wall_src": src, "rc": rc, "service_result": result, "level": level, "why": why,
           "slot_started": started}
    if level is None:
        st.update({"last": run, "last_seen": run["ts"]})
        save_state(st, a.state)
        print("rr_watch: ok (%s, rc=%s, result=%s)" % (why, rc, result or "-"))
        return 0
    prev = st.get("last_alert") or {}
    same_slot = (started and prev.get("slot_started")
                 and abs(int(started) - int(prev["slot_started"])) <= 120)
    if same_slot and prev.get("level") == level:
        st.update({"last": run, "last_seen": run["ts"]})
        save_state(st, a.state)
        print("rr_watch: %s already posted for this slot" % level)
        return 0
    text = message(level, wall, rc, result, started, why)
    ok = post(text, dry_run=a.dry_run, root=a.comms_root)
    st.update({"last": run, "last_alert": {**run, "posted": bool(ok) or a.dry_run},
               "alerts": (st.get("alerts") or 0) + (1 if ok else 0),
               "last_seen": run["ts"]})
    save_state(st, a.state)
    print("rr_watch: %s posted=%s wall=%s rc=%s result=%s" % (level, ok, wall, rc, result or "-"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
