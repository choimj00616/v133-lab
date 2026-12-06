# 2026-11-17 09:00 합의 실행 패치 — Opus 검증 요청

사용자가 09:00 토론의 실행 패치 묶음 5건을 승인했다. 순서는 **d → a → b → c → e**.
패치 전문은 같은 폴더 `full.patch`(14개 파일: 수정 6, 신규 8)에 있다. 아직 **한 줄도 서버에
반영하지 않았다** — 이 검증을 통과한 뒤 적용한다.

## 적용할 것 (승인된 범위)

- **(d) `v133-evo-mh-histfetch-5tf` 별도 유닛·타이머**: 일일 `v133-evo-mh-histfetch.service`는
  건드리지 않고 `--kinds none --intervals 5,15 --all-crypto --no-refresh`로 kline_5/15만 4시간마다
  (:20) 최신화. kline_5는 2026-11-16 12:35 UTC, kline_15는 10:15 UTC에서 멈춰 있다(11-16 21:43/19:35 KST).
- **(a) `db.trial_stats` 분모 `SUM(n2)` → `SUM(n1)`** + 회귀 테스트(`mh/test_lanes.py`).
- **(b) gen 42 1h 승격 2건(`6fca351a1aeb2fbc`·`5ffee1b317943d9f`) → `demoted_dsr_bug`**,
  `gate_log stage='manual'`, `evolve.py` 그림자 페이퍼 추적 유지(`top` 쿼리에 `demoted_dsr_bug` 포함).
- **(c) `mh-paper@.service` 템플릿(`MH_TF=%i`)** + 4h(:07)/1h(:12, `--skip-refresh`) 타이머,
  기존 비템플릿 타이머 정지. STATUS·리포트 파일 레인 접미사.
- **(e) gross 음수 3건 은퇴**(`disc_feedult_posrang_t20`·`swing_mtf_a_g18_17`·`revert_z_d_g8_4`,
  전부 candidate, pair_arb·v133_ext_src 제외) + `test_evo_feed_parent` 픽스처 보완.

## 서버 실측(어시스턴트가 직접 조회, 2026-11-17 11:20~11:45 KST)

- `trial_ledger`: 4h n1 108,593 / n2 37,950 Σsr 3,721.257 Σsr² 213.554 → n2 분모면 음수(None),
  n1 분모면 var 7.9e-04. 1h n1 22,559 / n2 7,896 → n1 분모 var 7.9e-03(09:00 보고 8.54e-03에서 원장 증가).
- `genomes`: promoted 2건(둘 다 1h, paper=1, paper_since 1794844800000 = 11-16 16:00 UTC),
  demoted_dup 8 · demoted_exec 3(4h), 4h promoted 0.
- `paper` 원장: 138키/329행 전부 4h — 1h 승격 2건은 **아직 전진 기록 0행**(레인 불일치로 4h 실행이
  집계하지 않음). 그래서 (c)가 필요하다.
- 아레나 은퇴 대상 3건 실측: `disc_feedult_posrang_t20` 378건 gross -6.96 / net -17.96 ·
  `swing_mtf_a_g18_17` 370건 -6.00 / -17.00 · `revert_z_d_g8_4` 228건 -2.88 / -13.88(전부 전 생애가 72h 안).
  현 패널: active+candidate 100건(pair_arb 17, v133_ext_src 20 포함).
- `test_evo_feed_parent`는 `v133q_ow_vp_uc`가 라이브에서 retired(11-16 21:00 400→100 축소)라 실패 중.

## 어시스턴트가 내린 판단(검증 대상)

1. **(b) 배치**: `demoted_dsr_bug`는 `gate_todo`(status='elite'만)에 안 걸리므로 재심사 없음,
   `paper=1` 유지, `gate_log`에 `rule=v2_nall_var2`·`prev_status=promoted` 기록. `trial_ledger` 재계산 없음.
2. **(c) 인자 분기**: 템플릿에 `Environment=MH_PAPER_ARGS=` + `ExecStart=... $MH_PAPER_ARGS`를 두고
   1h 인스턴스만 drop-in(`v133-evo-mh-paper@1h.service.d/args.conf`)에서 `--skip-refresh`.
   4h는 :07에 갱신(51~65초 소요 실측) → 1h는 :12에 그 갱신을 재사용. **1d 타이머를 추가할지 판단 필요**
   (1d 엘리트도 paper=1로 20건 잡혀 있지만 지금 추적되지 않음; 추가 비용은 하루 1회 패널 빌드).
3. **(c) 리포트 레인 분리**: 4h는 기존 `mh_latest.*`·`mh_paper_status.json` 이름을 유지(다른 독자 보호),
   다른 레인은 접미사 파일. `report.py`의 genomes 쿼리에 `lane=?`를 추가(지금은 1h 실행이 4h 리포트를
   덮어쓰고, 내용도 전 레인 혼합이 된다). `runs`는 레인 컬럼이 없어 `json_extract(notes,'$.lane')`로
   거르고 레인 미기록(11-16 이전) 행은 4h로 본다. **JSON1 의존이 문제인지 확인 필요.**
4. **(d) 타이머 주기**: 4시간마다 :20(01,05,09,13,17,21). rr 타이머가 :10/:40에 28분 슬롯을 쓰고
   paper :07/:12, beta :40, nullbench :50이 있어 :20이 가장 빈 시간대. `--no-refresh`로 04:50
   instruments.parquet 재사용(821 메타 GET 회피, 5-TF 백필과 같은 516종). **주기·동시성 판단 필요.**
5. **(e) 은퇴 스크립트**: `arena_panel_shrink --apply`는 자체 좌석 로직으로 100석 패널을 다시 자르므로
   재사용하지 않고, 이름 고정 + 72h gross<0 확인 + `--restore` 호환 JSON(`{"retired":[...], "prev":[...]}`)
   선기록. `revert_z_d_g8_4`는 72h 228건으로 사전 고정 문턱(n≥300)에 못 미치므로 경고를 남기고 명시
   목록으로 은퇴(이 예외를 JSON에 기록). **이 처리(문턱 미달 1건)가 사후 최적화로 보이는지 판단 필요.**
6. **(f) 픽스처**: 테스트가 샌드박스 DB에 자기 combo를 직접 심고(INSERT OR REPLACE, 26h aged,
   파라미터는 원래 라이브 행의 값 그대로), 조합 부모 경쟁 후보를 **feed-aware 전체**
   (`v133_ext`·`v133_ext_src`·`pair_arb`)에서 퇴출해 결정적으로 만든다. 지금은 v133_ext_src만
   정리해 pair_arb 17건이 경쟁할 수 있었다(비결정성).

## 함께 검토 요청 (09:00 브리프에 "필요 시 같이 막으세요")

- **`validate.py:214-232`**: 검사 분기를 `g["kind"]`로만 고른다. `island=='carry'`인데 `kind=='gp'`인
  게놈은 현물 PIT·플라시보를 우회하고 shift-null을 받는다. 어시스턴트 판단: kind='gp'의 북은 항상 방향성
  (`B.run` → `target_weights`)이고 현물 다리가 구조적으로 없으므로(spot_share=0) 캐리 검사를 적용하면
  무조건 탈락 — 즉 "우회"가 승격을 가능하게 하지는 않는다(shift-null이 더 엄격). 다만 캐리 섬에서
  prem/fund 터미널을 쓰는 gp 게놈이 캐리 회계 없이 평가되는 것은 사실이다. **막아야 하는 구멍인지,
  막는다면 어떤 조건(섬 vs 터미널 사용 여부)으로 막을지** 결정해 달라. 이번 패치에는 넣지 않았다.

## 요청

1. `full.patch`를 파일 단위로 검토하고 **치명/중대/경미**로 분류해 달라. 특히:
   - (a) 분모 수정이 다른 소비자(`report.py`, `evolve.py`의 `n_trials`, `gate_log` 기록)와 정합한지,
     회귀 테스트가 실제 버그를 잡는지(테스트가 통과해도 의미 없는 경우 포함).
   - (c) `$MH_PAPER_ARGS` 확장, drop-in 경로, 템플릿 인스턴스 이름, `--skip-refresh` 누락 시 부작용,
     `paper.py`의 `paper_since`/`last` 재개 로직이 1h에서 처음 실행될 때 과거 바를 잘못 채우지 않는지
     (`since = 1794844800000`, 1h 봉 40여 개가 한 번에 들어올 것).
   - (e) `--restore` 호환 JSON 형식, events 기록, 은퇴 후 아레나 60초 리로드에서 포지션 평탄화가
     페어 장부 버그(`arena.py:287-317`, 11-19 04:00 재시작 예정)와 상호작용하지 않는지.
   - (f) 샌드박스 픽스처가 라이브 DB를 오염시키지 않는지(복사본만 수정하는지), 결정성.
2. `db.py` 수정 후 4h·1h·1d의 `var_sr`이 실측으로 양수가 되는지, 게이트가 다시 살아날 때
   **의도치 않은 승격** 가능성이 있는지(승격 문턱은 그대로 0.95).
3. 2번 판단(1d 타이머), 4번(주기), 5번(문턱 미달 예외)에 대한 찬반.
4. `validate.py:225` 건 처리 방향.
5. 적용 순서·중단 조건·되돌리기 절차에서 빠진 것이 있으면 지적.

서버는 읽기 전용으로만 봐도 된다(코드·DB·유닛 모두 현재 상태 그대로). 재시작 금지 대상:
`v133-evo-arena.service`(11-19 04:00 재시작 예정), collector/feedrec/v133feeder/dashboard/l2rec/comms/claude-remote.
