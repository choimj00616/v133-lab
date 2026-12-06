# TERMS_V2 활성화 기록 — 2026-11-20

`v133-evo-mh-rr-v2.service` · `v133-evo-mh-paper-v2@.service` 의 `Documentation=` 이 가리키는
활성화 기록이다.  (게이트 V3 는 이 활성화에 포함되지 않는다 — 11-21 08:30 별도 예약에서 조건부.)

## 무엇이 켜졌나

| 항목 | 값 |
|---|---|
| 조건 | `MH_TERMS=V2` (동결 해제 2026-11-20 09:00 KST 이후) |
| DB | `/opt/v133_evo/db/mh_v2.sqlite` (V1 `db/mh.sqlite` 의 시드 사본, 이후 독립) |
| 상태 디렉터리 | `/opt/v133_evo/state/mh_v2` (공유 3종은 심볼릭 링크) |
| 유닛 | `v133-evo-mh-rr-v2.timer`(:40) · `v133-evo-mh-paper-v2-4h`(:17) · `-1h` · `-1d` |
| V1 교대 | V1 `v133-evo-mh-rr.timer` 는 `:10` 전용(`deploy/20-alt.conf` 드롭인) |
| 게이트 V3 | **꺼짐**(`gate_v3: None`) |

## 시드 (2026-11-20 08:45 KST)

- V1 `PRAGMA wal_checkpoint(TRUNCATE)` — busy=0
- `.backup` → `db/mh_v2.sqlite` 681,861,120 B, 백업 시점 sha256 `3fde2994fa30d139…`
- `PRAGMA quick_check` → `ok`
- 단일 트랜잭션: `paper` 2,529 → 0, `paper_pos` 557 → 0, `genomes.paper` 102행 → 0,
  미게이트 엘리트 394행에 `gated_ts=1795131914`(2026-11-20 08:45:14 KST) 표식
  → 엘리트 776 중 `gated_ts IS NULL` 0
- `N_seed(genomes)` = **922,634** — 1d 463,743 / 4h 342,596 / 1h 115,349 / 15m 513 / 5m 433
- 시드 후 sha256 `1a721f40d1bcd38ab89e28bae60523f4c0428b3b195ae46b7288c572178ad5e2`
  (`reports/terms_v2_seed_20261120.json`)
- `analysis/v2_cycle_log.py --baseline` 1회: V2 `last_gen=195`, `last_gate_id=1641` 고정
  (V1 이력이 V2 이름으로 복제되지 않게)

`gated_ts` 표식은 **홀드아웃을 읽지 않은 엘리트를 V2 가 다시 게이트하지 않게** 하는 표식이다.
`dsr` 은 비워 두었으므로 dedup 참조 집합(`gated_ts IS NOT NULL AND dsr IS NOT NULL`)에는 들어가지
않는다(`src/mh/test_dedup.py` 가 이 경계를 검사한다).

## 리포트 이름 (N1)

V2 는 V1 리포트를 덮지 않는다.  V2 실행은 `reports/mh_latest_v2[_<lane>].md` 와
`reports/overlay_<lane>_v2_latest.json` 에만 쓴다(`src/mh/report.py:_base_name()`).

## 첫 슬롯 실측 (2026-11-20)

| 시각(KST) | 유닛 | 결과 |
|---|---|---|
| 09:10 → 09:33:55 | V1 `mh-rr` (`:10` 드롭인 후 첫 슬롯) | 정상 종료, gen 196, CPU 2h22m / 23m55s |
| 09:40:02 → 10:03:27 | V2 `mh-rr-v2` (4h 레인) | **rc=0**, 1사이클, `lane 4h rc=0 1398.6s`, CPU 2h27m / 23m24s, 10.8G peak |
| 10:17:00 → 10:18:10 | V2 `mh-paper-v2@4h` | **rc=0**, tracked 20, bars_added 87, fake_tail 0 |

- V2 `runs`: gen 196, `n_trials` 922,634 → 926,164, `genomes` 926,164, gated 2,050
- `analysis/v2_cycle_log.py --print` → **V2 행 1개 신규**(gen 196, dur 1395.6s, n_gen 19,200, n_new 13, n_prom 0)
- V1 리포트 보존: V2 슬롯 전후 `reports/mh_latest*.md`·`overlay_*_latest.json` 해시 4/4 동일
  (`reports/v1_reports_sha_pre0940.txt`).  V1 자신의 10:07 paper 가 `mh_latest.md` 를 갱신한 것은 종전과 같은 V1 동작.
- V2 리포트 신규: `reports/mh_latest_v2.md`(10:03:26) · `mh_latest_v2.json` · 10:18:09 paper 갱신
- `overlay_*_v2_latest.json` 은 이 슬롯에 15m/5m 오버레이 job 이 안 걸려 아직 없음(걸리는 슬롯에 생성)
- `v133-evo-arena.service` 재시작 0회(오늘 restart 이벤트 0, 마지막 기동 11-19 04:11:04)
- 동결 9파일 해시 **9/9 OK** 유지

## 되돌리기

1. `systemctl stop v133-evo-mh-rr-v2.timer v133-evo-mh-paper-v2-4h.timer v133-evo-mh-paper-v2-1h.timer v133-evo-mh-paper-v2-1d.timer`
2. `rm /etc/systemd/system/v133-evo-mh-rr.timer.d/20-alt.conf && systemctl daemon-reload && systemctl start v133-evo-mh-rr.timer` (V1 :10/:40 복귀)
3. V2 DB·상태는 남겨 두어도 V1 에 영향 없음(`db/mh_v2.sqlite`, `state/mh_v2`).

기록 시각: 2026-11-20 (KST) · 작성: assistant (서브에이전트)
