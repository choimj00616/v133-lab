---
title: "게이트 V3 조건부 활성화 — 2026-11-21 09:01 KST (V2 격리 레인)"
kind: report
---

# 게이트 V3 조건부 활성화 실행 기록 (2026-11-21)

근거
- `reports/prereg_gate_v3.md` §11 (동결 11-19 04:38, sha `f76f0359…`)
- `reports/prereg_gate_v3_appendix_20261119.md` §A·§C (동결 11-19 11:06)
- 2026-11-19 21:00 Opus 토론 합의 + 사용자 승인(11-19 09:40 추천안, 22:25 08:30 앞당김)

## 1. §C 조건 4개 — 충족

| # | 조건 | 실측 (2026-11-21) | 판정 |
|---|---|---|---|
| 1 | 사용자 승인 | 11-19 09:40 선택 카드(11-20 V2 단독 → 11-21 V3), 11-19 22:25 08:30 예약 | 충족 |
| 2 | dedup 24h 무사고 | `gate_log` 24h: `skipped_dup` 399 · `gated_out` 36, **`demoted_dup` 0 · `stage='cycle'` 예외 0 · 승격 0**, `mh-paper-v2` 리포트 실패 0, `quick_check` ok | 충족 |
| 3 | 골든 동치 MISMATCH 0 | 픽스처 sha `5b480e68a6885664964b16b34be1c492a956224b848b769908e5dc55dd6932c2` → `cases 15 MISMATCH 0` (RC=0) | 충족 |
| 4 | 08:50 N_eff 스냅샷 동결 + 08:55 재확인 | 아래 §2 (08:50:29 생성, 08:55 해시 동일) | 충족 |

추가 불변: 08:40 rr 슬롯 미실행(08:32 V2 타이머 정지) · 08:58 시점 V1/V2 모두 `inactive` · V1 타이머 드롭인 `20-alt.conf`(`:10` 전용) · `terms_v2_sha256.txt` **9/9 OK**(적용 후 재확인).

## 2. N_eff 스냅샷 (동결)

파일 `reports/v3_neff_snapshot_20261121.json` · 생성 **2026-11-21 08:50:29 KST** · `db=/opt/v133_evo/db/mh_v2.sqlite` · `kind=gate_v3_neff_snapshot`
**sha256 `4bbf3f5b8e8020d96d4faf9dbb85e95fb59d68917e124820164d2609647106b2`** (08:55 재확인 동일)

| 레인 | S | S_used | K | N | N_eff | mean\|ρ\| | SR0(연) | thr_ann |
|---|---|---|---|---|---|---|---|---|
| 4h | 160 | 160 | 17 | 1,037,091 | **110,190.92** | 0.5169 | 2.0834 | **2.8602** |
| 1h | 160 | 160 | 24 | 1,037,091 | **155,563.65** | 0.3598 | 2.1183 | **2.8952** |
| 1d | 160 | 160 | 10 | 1,037,091 | **64,818.19** | 0.5175 | 2.0290 | **2.8061** |

N = `SUM(n_trials) FROM trial_ledger` (단일 읽기 트랜잭션). 11-19 동결본(N 636,235) 대비 4h K 18→17, 1h K 18→24, 1d K 18→10.

## 3. 골든·회귀 (08:35~08:38)

- `analysis/v3_operating_dump.py` → `analysis/v3_spec_ref.py --verify-operating`: 15케이스 **MISMATCH 0**
- `mh/test_gate_v3.py` 실패 0 · `mh/test_dedup.py` 실패 0 · `mh/test_terms_v2.py` 9 passed · `mh/test_lanes.py` 실패 0(5 skip) · `mh/test_mh.py` 실패 0

## 4. Opus 검증

`claude --model opus -p` (읽기 전용, 08:53): **VERDICT: APPROVE** — 드롭인 env 3종, sha/kind/db(`abspath`) 검사, K≤N_eff≤N 불변식, 실패 시 V2 fail closed, 5m/15m 미해당(`weight=0`·`roundrobin.ORDER` 4h/1h/1d) 확인. 코드 변경 0건.

## 5. 적용

- 드롭인 `/etc/systemd/system/v133-evo-mh-rr-v2.service.d/30-gate-v3.conf` (스테이징 `deploy/30-gate-v3.conf`)
  `MH_GATE_V3=1` · `MH_V3_SNAPSHOT=/opt/v133_evo/reports/v3_neff_snapshot_20261121.json` · `MH_V3_SNAPSHOT_SHA256=4bbf3f5b…06b2`
- `systemctl daemon-reload` → `systemctl start v133-evo-mh-rr-v2.timer` (09:03)
- `systemctl show -p Environment` 로 3개 변수 적용 확인, 실행 중 프로세스 `/proc/<pid>/environ` 에서도 확인
- 유닛 본문·`mhconfig.py` 등 TERMS_V2 해시 대상 무수정, `v133-evo-arena.service` 무재시작(NRestarts 0)

## 6. 실측 슬롯

### gen 219 — 1h 레인, 09:03:48~09:27:17 (예정보다 앞당겨 트리거)
- `rc=0`, 1,400.1초, 슬롯 1,409초(83.9% busy), `n_eval2` 560, 신규 엘리트 16
- `runs.notes.gate_v3`: `status=ok`, `n_eff=155,563.65`, `K=24`, `S/S_used=160/160`, 스냅샷 sha 일치
- `gate_log`: `skipped_dup` 14 · `gated_out` 2 · 오류 0 · **승격 0**
- V3 판정 근거(2건): `dsr` 0.9982 / 0.9712 (DSR 0.95 통과) 이나 **`ho_t` 0.2609 / 0.3938 < 1.0** → 홀드아웃 탈락. `thr_ann` 2.8961, `sr_ann` 3.4270, `t_eff` 1636
- `state/mh_v2/rr_watch.json`: `wall_s 1409`, `rc 0`, `level null`, `why 정상`

### gen 220 — 4h 레인, 09:40:02~10:03:59 (예정대로 발화한 첫 정규 V3 슬롯)
- `rc=0`, 1,427.7초, 슬롯 1,437초(85.5% busy), `n_eval2` 1,345, 신규 엘리트 9
- `runs.notes.gate_v3`: `status=ok`, `n_eff=110,190.92`, `K=17`, `S/S_used=160/160`, 스냅샷 sha 일치
- `gate_log`: `skipped_dup` 8 · `gated_out` 1 · 오류 0 · **승격 0**
- V3 판정(1건 `4bba88d618c590b6`): `dsr` 0.9967(통과), `ho_sr` **-0.0823 → `ho_t` -0.0474 < 1.0** → 홀드아웃 탈락. `thr_ann` 2.8809, `sr_ann` 3.4308, `t_eff` 9680, `h2_bars` 30
- `state/mh_v2/rr_watch.json`: `wall_s 1437.1`, `rc 0`, `level null`, `why 정상`
- **첫 4h 슬롯 승격 0건은 사전 기대치**(11-20 21:00 토론: 통과는 주로 1d 레인) — V3 실패 아님

### 트립와이어
- 두 슬롯 합계 승격 **0건** → 「레인당 고유 승격 20/일 초과」 미발동
- 같은 ρ≥0.85 군집 2건 이상 승격 **0건**
- `demoted_dup` 0 · V3 `fail_closed` 0 · `errors` 0 → **트립와이어 발화 0건**

## 7. 편차·조치 (2026-11-21)

| 시각 | 내용 |
|---|---|
| 09:03:48 | `systemctl start v133-evo-mh-rr-v2.timer` 가 09:40 슬롯을 기다리지 않고 **즉시 1회 트리거**(관측된 systemd 동작). 결과적으로 gen 219(1h)가 09:03:48 에 시작 → V3 첫 실측이 37분 앞당겨짐 |
| 09:06:54 | 09:10 V1 슬롯이 위 슬롯과 22분 겹쳐 `rr_watch_v2` 1,680초 WARN 오탐이 날 수 있어 **V1 타이머 정지**(09:10 슬롯 skip) |
| 09:30:59 | V1 타이머 재기동 시에도 **즉시 1회 트리거**되어 의도치 않은 V1 슬롯이 시작 → 09:40 V2 슬롯의 `ExecStartPre`(V1 종료 대기 최대 300초)가 실패할 위험 때문에 09:31:08 에 해당 V1 유닛을 **정지**(30초분 손실, 고아 프로세스 0 확인). `reset-failed` 로 상태 정리 |
| 09:40:02 | V2 타이머 정상 발화 → 4h 레인 V3 슬롯 시작(예정대로). V1 타이머는 살아 있고 다음 발화 10:10 |

복구: `systemctl start <timer>` 는 즉시 1회 실행을 유발하므로, 이후 타이머 재기동은 **슬롯 경계 직후**(예: :45, :05)에 할 것.

## 8. 활성 후 상태 (10:07 KST)

- `reports/terms_v2_sha256.txt` **9/9 OK** (적용 후 재확인)
- `v133-evo-arena.service`: pid 2337380 (Thu Nov 19 04:11:03 기동) 그대로 — **금일 재시작 0회**, `state/arena_status.json` `uptime_s 194,183`, `lag_s 0.61`
- 실계좌 주문 0건 (전 경로 페이퍼)
- 타이머: V1 다음 `10:10`, V2 다음 `10:40`

## 9. 되돌리기

`rm /etc/systemd/system/v133-evo-mh-rr-v2.service.d/30-gate-v3.conf` → `systemctl daemon-reload` → (다음 슬롯부터 V2 게이트로 복귀). V2 경로는 플래그 off 에서 비트동일.
