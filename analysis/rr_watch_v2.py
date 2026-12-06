#!/usr/bin/env python3
"""TERMS_V2 러너(v133-evo-mh-rr-v2.service) 감시 — `analysis/rr_watch.py` 얇은 래퍼.

`rr_watch.py` 는 V1 유닛 이름·V1 상태 경로·V1 문턱(1,740/1,800초)을 모듈 상수와
함수 기본값에 **정의 시점 값으로** 고정하고 있다(특히 `slot_wall(unit=UNIT)` 의
`__defaults__`).  그래서 모듈 상수만 바꾸는 것으로는 V1 유닛을 재게 된다.
이 래퍼는 import 후 상수·기본값을 V2 로 재지정하고 `main()` 을 그대로 호출한다.

- `rr_watch.py` 는 25파일 코드 해시 대상이므로 **한 줄도 고치지 않는다**(신규 파일만 추가).
- 하는 일은 알림뿐이다: 유닛·예산·코드·DB 를 바꾸지 않는다.
- 문턱(WARN/ALARM)은 V2 예산 `--slot 1680` 기준: 1,680초 경고 / 1,800초 경보.
  rc=124(timeout) 또는 SERVICE_RESULT=timeout 은 기존 `judge()` 가 즉시 경보로 처리한다.
- 벽시계는 `ExecMainStartTimestampMonotonic` 기준이라 V2 의 `ExecStartPre`(V1 종료 최대 300초 대기)는
  포함되지 않는다. 이 감시는 **러너 예산**을 보는 것이고 30분 격자 겹침은 `v2_cycle_log` 의 `overlap_s` 가 본다.
- 시작 단계 실패로 벽시계를 잴 수 없으면(ExecMain 이 시작조차 못 함) 조용히 넘어가지 않고 경보한다.

사용:
  /opt/v133_evo/venv/bin/python /opt/v133_evo/analysis/rr_watch_v2.py            # ExecStopPost
  ... rr_watch_v2.py --dry-run --wall 1700                                      # 테스트(게시판 미기록)
  ... rr_watch_v2.py --dry-run --wall 1850 --rc 124                             # 테스트(타임아웃 경보 문구)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rr_watch  # noqa: E402  (V1 스크립트를 그대로 재사용한다)

UNIT = "v133-evo-mh-rr-v2.service"
STATE_DIR = os.path.join(rr_watch.BASE, "state", "mh_v2")

# 모듈 상수 — judge()/message() 가 이름으로 읽으므로 여기서 재지정한다.
rr_watch.UNIT = UNIT
rr_watch.STATE = os.path.join(STATE_DIR, "rr_watch.json")
rr_watch.START_FILE = os.path.join(STATE_DIR, "mh_rr_slot_start")
rr_watch.WARN_S = 1680.0
rr_watch.ALARM_S = 1800.0

# 함수 기본값은 정의 시점에 묶여 있다 → V2 유닛으로 다시 묶는다.
rr_watch.slot_wall.__defaults__ = (UNIT,)

_orig_slot_wall = rr_watch.slot_wall


def slot_wall(unit=UNIT):
    """세 번째 폴백(V1 의 state/mh_lane_rr.json)은 쓰지 않는다."""
    wall, src = _orig_slot_wall(unit)
    if src == "mh_lane_rr.json":
        return None, "no clock source"
    return wall, src


rr_watch.slot_wall = slot_wall

_orig_message = rr_watch.message


def message(level, wall, rc, result, started, why):
    """V1 로그 경로(logs/mh_rr.err) 대신 V2 로그를 가리킨다."""
    text = _orig_message(level, wall, rc, result, started, why)
    return text.replace("logs/mh_rr.err", "logs/mh_rr_v2.err").replace(
        "[mh-rr 경보]", "[mh-rr-v2 경보]").replace("[mh-rr 경고]", "[mh-rr-v2 경고]")


rr_watch.message = message


def _start_failure(dry_run):
    """러너가 한 번도 시작하지 못한 회차를 '예산 초과'로 오판하지 않고 따로 경보한다.

    두 경우 모두 `ExecMainStartTimestampMonotonic == 0` 이다(ExecStartPre 실패 등):
      · 표식 파일도 없다  → slot_wall() 이 (None, ...) 을 준다. judge() 는 조용히 지나간다.
      · 표식 파일만 있다  → src == 'exec_start_pre_marker'. 그대로 두면 "방금 시작해서 0.3초"로
        읽혀 정상으로 보이거나, 묵은 표식이면 수천 초로 읽혀 **예산 초과 오탐**이 난다.
    rc=124/timeout 은 judge() 가 이미 경보하므로 건드리지 않는다.
    """
    res = os.environ.get("SERVICE_RESULT", "")
    rc = os.environ.get("EXIT_STATUS", os.environ.get("EXIT_CODE", ""))
    failed = (res and res != "success") or (str(rc) not in ("", "0"))
    if not failed:
        return False
    if str(rc) == "124" or res == "timeout":
        return False              # 타임아웃은 main() 이 이미 경보한다(중복 방지).
    wall, src = slot_wall()
    if wall is not None and src != "exec_start_pre_marker":
        return False              # ExecMain 이 실제로 돈 회차 → main() 의 judge() 가 판정한다.
    text = "\n".join([
        "🚨 [mh-rr-v2 경보]",
        "V2 슬롯이 시작 단계(ExecStartPre/ExecMain)에서 실패했습니다 — 러너가 돌지 않았습니다.",
        "· SERVICE_RESULT=%s · rc=%s" % (res or "-", rc or "-"),
        "· 확인: journalctl -u %s -n 120 / tail logs/mh_rr_v2.err" % UNIT,
        "· 이 감시는 알림만 합니다(유닛·예산·코드 변경 없음).",
    ])
    rr_watch.post(text, dry_run=dry_run)
    return True


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    _start_failure(dry)
    sys.exit(rr_watch.main())
