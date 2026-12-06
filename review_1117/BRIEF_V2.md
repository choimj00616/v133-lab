# 2차 검증 요청 — 1차 지적 반영본 (2026-11-17)

1차 답변(`review_1117/opus_review.md`)의 지적을 아래처럼 반영했다. 패치 전문은 같은 폴더
`full_v2.patch`(수정 7 + 신규 9 = 16개 파일). 서버에는 **아직 반영 전**이다(스테이징
`/opt/v133_evo/staging/fix1117`에서만 검증).

## 반영 내역

- **C1 (`sr_n`)**: `trial_ledger.sr_n` 컬럼 추가 · `migrate()`가 시드 행을 `sr_n=n2`로 심고 나머지는
  `sr_n=n1`로 백필 · `ledger_add`가 `len(sr)`를 누적 · `trial_stats`가
  `SUM(COALESCE(NULLIF(sr_n,0), n1))`로 나눈다. 기존 DB는 **새 코드가 붙기 전에** 원시 sqlite3로
  도는 `analysis/ledger_sr_n_seed_20261117.py`가 시드 행만 `sr_n=n2`로 고친다(레인별 최소 gen 행 +
  `sum_sr/n2`가 그 레인의 median `sum_sr/n1`의 ±40% 안에 있을 때만).
  - 스테이징 실측: 4h만 지문이 맞아(0.04530 vs 0.05031) `sr_n=n2`. 1h(-0.176 vs +0.109)·1d
    (-0.026 vs +0.089)는 정상 사이클로 판정되어 `sr_n=n1`. 15m/5m은 행이 하나뿐이라 `sr_n=n1`.
  - 결과: 4h var **4.113e-04**(수정 전 7.95e-04), 1h 7.934e-03, 1d 4.292e-03, 15m 8.333e-03,
    5m 9.343e-03 — **다섯 레인 모두 양수**, 4h는 리뷰가 예상한 4.11e-04와 일치.
  - 회귀 테스트를 두 겹으로 확장: (i) `SUM(n2)` 규칙이 음수가 되는 모양, (ii) 시드 행 모양
    (`n1` 1만 / 실제 합산 500)을 넣어 `sr_n` 규칙과 참조값이 일치하고 `n1`로 나누면 15% 이상
    벌어지는지 확인.
- **C2**: `gate_log.ts`를 `int(time.time())`(초)로. `dsr_v2`는 NULL로 두고 저장값(1.0)과 보정값을
  `detail.stored_dsr_broken`/`corrected_dsr`에 남긴다.
- **M1**: 적용 순서에 "rr 타이머 정지 → 실행 중 서비스 종료 대기 → 반영"(BRIEF §순서)를 넣었다.
- **M2**: demote 백업을 `sqlite3.backup()`(온라인)으로. 되돌리기는 UPDATE로.
- **M3**: 1h 타이머를 `02,06,10,14,18,22:12`로 바꿔 :07 갱신 직후에만 돌린다(`--skip-refresh` 유지).
  `paper.py`는 마지막 실행 이후 마감된 모든 1h 봉을 채우므로 4시간에 한 번 돌아도 기록에 구멍이 없다
  (스테이징 실행: 22키 × 4봉 = 118행).
- **M4**: `prune()`의 fidelity-2 삭제에 `AND key NOT IN (SELECT key FROM paper)`.
- **M5**: 픽스처가 샌드박스에서 `DELETE FROM trades WHERE strategy=COMBO` 후 자기 26거래를 넣고,
  조합 부모 경쟁 계열을 `v133_ext`·`v133_ext_src`·`pair_arb`·`v133_hybrid`·`v133_swing`·`v133_swing_mtf`
  전부로 확장.
- **M6**: `panel.py`의 5tf 상태 파일 무효화 조건을 `BAR_HOURS < 1.0`(5m/15m만)으로. 1h 패널 캐시가
  4시간마다 날아가 5.4GB를 다시 쓰는 일을 막는다.
- **M7**: 유닛 설치 절차는 코드가 아니라 실행 단계다. 적용 시 `/etc/systemd/system` 복사 →
  `v133-evo-mh-paper@1h.service.d/args.conf` → `daemon-reload` → 기존 `v133-evo-mh-paper.timer`
  `disable --now` → 신규 타이머 enable 순서로 하고, :07/:12/:20/:40 슬롯을 피해 수동 실행한다.
- **M8**: 4h 리포트는 `mh_paper_status_4h.json`이 없으면 기존 `mh_paper_status.json`을 읽는다.
  패널 정보도 레인 파일만 읽는다(다른 레인 파일로 대체하지 않음).
- **N**: 5tf 유닛 주석의 상태 파일 이름 정정, 은퇴 스크립트는 `--apply`일 때만 restore JSON을 쓰고
  복원 이벤트 kind는 `restore`.
- **(i) 1d 타이머**: 이번에 넣지 않는다(승인 범위 밖). 1h가 24시간 정상 동작한 뒤 별도 승인.
- **(iii) revert_z**: 이번엔 지시대로 3건 모두 은퇴하되, 스크립트가 `WARN ... 72h n=230 < 300
  (explicit-list exception)`을 남기고 JSON의 `criteria.exception`과 `warnings`에 근거 부족을 기록한다.
  사용자가 `--restore` 한 줄로 되돌릴 수 있다.
- **(iv) validate.py**: 이번에 막지 않는다. `5ffee1b317943d9f`(carry 섬 · kind=gp · descr 전부
  `fund_*` 터미널 · gate_log `null_method=shift_v1`)가 실례라는 사실도 확인했다. 리포트 문구는
  그대로 두되(섬 이름과 `kind`를 따로 표기), 캐리 전략으로 읽히는 서술은 넣지 않았다.

## 추가 확인 요청

1. 위 반영이 1차 지적을 정확히 닫았는지(특히 C1의 시드 판정 규칙과 `migrate()` 순서 — 새 코드가
   붙기 전에 시드 스크립트가 돌아야 한다는 전제가 안전한지).
2. `sr_n`이 `NULLIF(sr_n,0)`로 처리되는데, `ledger_add`가 `sr_n=0`인 행을 만들 수 있는 경로
   (예: 유한한 sr_bar가 하나도 없는 사이클)가 문제가 되는지.
3. 1h 타이머를 4시간 주기로 바꾼 것이 "1h 레인 전진 페이퍼 추적"이라는 승인 취지에 맞는지.
4. 남은 치명/중대가 있는지. 없으면 "적용 가능"으로 판정해 달라.
