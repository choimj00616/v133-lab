# TERMS_V2 동결 해제 시점 편차 기록 — 2026-11-20 (KST)

11-20 `TERMS_V2` 단독 활성화에서 **동결 상수(`TERMS_V2_FREEZE_MS`)가 문서·메시지가 말하는
09:00 KST보다 8시간 이른 01:00 KST**로 박혀 있는 사실을 06:45 감사에서 확인했다.  이 문서는
그 편차의 실측값·영향·처리(상수 무수정, 해시 유지)를 남긴다.  **동결 9파일 해시는 9/9 OK 그대로다.**

## 1. 무엇이 어긋나 있었나

| 항목 | 값 | 출처 |
|---|---|---|
| 상수 | `src/mh/mhconfig.py:92` `TERMS_V2_FREEZE_MS = 1795104000000` | 코드 |
| 상수가 가리키는 시각 | **2026-11-19 16:00:00 UTC = 2026-11-20 01:00:00 KST** | `date -d @1795104000` |
| 주석·오류 메시지가 말하는 시각 | `2026-11-20 00:00 UTC (11-20 09:00 KST)` | 같은 파일 92·95행 |
| 어긋남 | **8시간 (01:00 KST ↔ 09:00 KST)** | |

`MH_TERMS=V2` 의 fail-closed 가드는 `int(time.time()*1000) < TERMS_V2_FREEZE_MS` 이므로,
이 상수 기준으로는 **11-20 01:00 KST 이후 V2 import 가 이미 허용**되는 상태였다.

## 2. 왜 그대로 두었나 (상수 무수정)

- `src/mh/mhconfig.py` 는 **동결 9파일** 중 하나이고 `reports/terms_v2_sha256.txt` 에 해시가
  사전등록돼 있다.  상수를 고치면 9/9 가 깨져 **사전등록 위반**이 된다(사전등록의 의미가 우선).
- 11-20 09:00 이전에 V2 가 **실행된 이력은 없다**: V2 유닛 4종(`v133-evo-mh-rr-v2.timer`,
  `v133-evo-mh-paper-v2-{4h,1h,1d}.timer`)은 09:03 기동 직전까지 전부 `disabled`였고,
  `v133-evo-mh-rr-v2.service`·`v133-evo-mh-paper-v2@*.service` 의 과거 invocation 은 0건이었다.
  → 상수가 일찍 열려 있어도 **실제로 새 정보가 새어 나간 사이클은 없다.**
- 운영상 동결은 **타이머 기동 시각(09:03 = 09:00:30 UTC 경과 후)** 으로 지켰다.  즉 실제
  동결 해제 시점은 문서가 말하는 09:00 KST 이고, 상수만 01:00 KST 로 어긋나 있다.

## 3. 활성화 시점 실측 (2026-11-20)

| 시각(KST) | 동작 | 결과 |
|---|---|---|
| 08:33:43 | V1 `v133-evo-mh-rr.timer` 정지 | :40 슬롯 차단 |
| 08:34:04 | 진행 중이던 V1 08:10 슬롯 자연 종료 | `inactive` (강제 종료 없음) |
| 08:45:05 | V2 격리 DB 시드 | `wal_checkpoint busy=0`, `.backup` 681,861,120 B, `quick_check ok` |
| 08:45:14 | `gated_ts` 표식 시각 | 미게이트 엘리트 394행 |
| 08:45:23 | `v2_cycle_log.py --baseline` | V2 last_gen=195 · last_gate_id=1641 고정 |
| 08:45:30 | V1 드롭인 `20-alt.conf` | `OnCalendar=*-*-* *:10:00 Asia/Seoul`, 다음 09:10 |
| 09:00:30 이후 | V2 타이머 4종 start | 첫 V2 4h 슬롯 09:40 |

## 4. 사전 준비 편차(11-19 기록) 요약

`reports/terms_v2_prep_deviation_20261119.md` 가 남긴 사전등록 코드 스냅샷 편차:

- `reports/code_sha256_20261119.txt` **23/25 OK** + 의도된 FAILED 2건
  - `src/mh/report.py` — N1: V2 리포트 접미사(`mh_latest_v2*`, `overlay_*_v2_latest.json`)
  - `/etc/systemd/system/v133-evo-mh-kline-refresh.service` — `is-active` 가 `activating` 에도
    rc=3 을 주던 가드를 `ActiveState` 판정으로 교체
- 25종 밖 변경: `src/mh/overlay.py`(같은 N1 이름 분리), 신규 `src/mh/test_report_split.py`·
  `analysis/v2_cycle_log.py`·V2 유닛 6종·`deploy/20-alt.conf`
- 게이트 문턱·피처 정의·패널·창 상수·동결 시각 상수는 **전부 그대로** → 사전등록 의미 변화 없음

08:30 재확인 결과도 동일: `terms_v2_sha256.txt` **9/9 OK**, `code_sha256_20261119.txt` **23/25**.

## 5. 결론

- 동결 9파일 **무변경(9/9 OK)**, 상수는 손대지 않는다.  편차는 이 문서로만 남긴다.
- 실제 V2 데이터 생성은 **09:40 첫 슬롯**부터이며, 그 이전 실행 이력은 0건이다.
- 향후 같은 문제를 없애려면 **다음 사전등록 스냅샷에서** `TERMS_V2_FREEZE_MS` 를
  `1795132800000`(2026-11-20 00:00 UTC)으로 고쳐 해시와 함께 다시 등록해야 한다(이번 동결
  구간에서는 금지).

기록 시각: 2026-11-20 (KST) · 작성: assistant (서브에이전트)
