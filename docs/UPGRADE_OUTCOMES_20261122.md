# 업그레이드 결과표 — 감사 항목별 처리 결과 (2026-11-22)

대상: 브랜치 `upgrade/2026-11-21` (기준 커밋 `987fa95`, 감사 `AUDIT_2026-11-21.md`의 항목 149개 전부).
출처: WP-A~WP-I 각 작업 보고서의 최신 절(후속·리뷰 수정 절이 앞 절을 대체). 이 문서가 새로 만든 판단은 없다.
작업 보고서에 없던 항목 12개는 처음에 "미처리 (no owner report)"였고, 2026-11-22 코디네이터 결정으로 결과를 정했다(요약 참고).

읽는 법
- **결정 D1~D13**은 코디네이터 결정(`DECISIONS.md`), **감사 D1~D14**는 감사 보고서의 단타 진화 항목이다. 둘은 별개다. 이 문서는 항상 "결정 D2", "감사 D2"처럼 구분해 적는다. 같은 방식으로 "감사 H2"(전진 모의 체결 비용 모델)와 "봉인 H2 구간"(2026-11-16~12-15)도 다르다.
- 결과 표기: FIXED / NOT REPRODUCED / PARTIAL / DEFERRED / DESIGN ONLY / OUT OF SCOPE. 보고서가 쓴 비표준 표기(예: "DOC ONLY", "NOT IN MY FILES")는 그대로 인용하고 승격하지 않았다.
- 테스트 위치: WP-A `src/test_upg_a.py` · WP-B `src/test_upg_b.py` · WP-C `src/test_upg_c.py` · WP-D `src/test_upg_d.py` · WP-E `src/mh/test_upg_e.py` · WP-F `src/mh/test_upg_f.py` · WP-G `src/mh/test_upg_g.py`, `src/v3ind/test_upg_g.py` · WP-H2 `src/test_upg_h2.py`, `src/comms/test_upg_h2.py`. WP-H1(운영 파일)과 WP-I(설계 문서)는 테스트 파일이 없다.
- WP-C(단타 진화) 행은 WP-C의 리뷰 수정(2026-11-22) 완료 뒤 최종 보고서 기준이다.

## 요약

- 처음 보고서에 소유자가 없던 항목 12개(G17, G18, H17, H18, I23, J2~J7, J9)는 코디네이터 결정(2026-11-22)으로 결과를 정했다: G17·G18·H17 PARTIAL, H18 INFO(결함 아님), I23 USER ACTION(소유자가 root 비밀번호 교체), J2·J3·J9 FIXED, J4~J7 RECORDED(알려진 오류). 현재 "미처리"는 없다.
- WP-DOC이 직접 처리한 항목: J1(README 수치 정정), J2, J3, J4~J7(기록), J8(README 서비스 표, 일부), J9.
- 보고서가 "내 파일이 아님"으로 닫은 항목: H10 (WP-G, 그대로 유지). 관련 변경은 WP-E의 결정 D11 쪽에 있으나 H10으로 보고되지는 않았다.
- 12-15 판정: 페어 17개·보유 반사실은 무효, V3 기준선은 에폭 1로 대체(`docs/PREREG_AMENDMENT_20261122.md` §3).
- 결과 집계는 이 문서 끝에 있다.

## 결과표

### A. 목표와 직접 충돌하는 구조 문제

| ID | 제목 | 결과 | 파일·테스트 | WP |
|---|---|---|---|---|
| A1 | 실거래 단계 없음 | DESIGN ONLY | `docs/PROMOTION_TO_LIVE_DESIGN.md` §1.2·§3·§4·§8. 코드 없음, 테스트 없음. 결정 D13으로 단계 설계가 프로젝트 정책으로 채택됨(`CLAUDE.md`에 기록), 실행은 별도 저장소 | WP-I |
| A2 | 단타 승격에 통계 검정 없음 | FIXED | `src/evolve.py` `judge_promotions`·`cluster_stats`·`bh_select`; `test_upg_c.py` test_noise_not_promoted 외 최종: 군집 폭 ≥ 4시간(또는 보유 중앙값 ×2), 두 번째 구속 Newey-West(지연 max(12시간, 기록/6)), BH는 두 p 중 큰 값. 순수 잡음 승격 확률 최악 1.3%(검토 전 12.7%). test_regime_persistence_nulls, test_planted_edge_promotable | WP-C |
| A3 | 학습 구간 고정(2026-07-18) | FIXED (장치) | `validate.py` 에폭 로직, `db.py` `epoch-open`. 에폭 0은 `epoch-open`을 실행하기 전까지 기존 상수 그대로. `test_upg_f.py` test_default_epoch_reproduces_constants, test_epoch_open_rules_dry_run_and_apply | WP-F |
| A4 | 홀드아웃이 선별 도구가 됨 | FIXED (회계·거부) | 열람 선(先)청구, 모든 DB 공용 카운터, 에폭 0의 열람은 `one_shot=False` 표기, 새 에폭은 읽기 예산 B=10·전부 α/10 보정. `db.py` `claim_reads`; `test_upg_f.py` test_legacy_reads_counted_and_labelled_reread, test_claim_at_touch_selection_exit_and_b10_review1. 에폭 0의 홀드아웃은 "다시 읽을 수 없는 상태"로 되돌릴 수 없음 | WP-F |
| A5 | 리플레이 점수 ≠ 실제 모의 성과 | FIXED | `evolve.py` 마지막 1/3 창에서 자식 채점, 라이브 한도 적용(`apply_live_caps`), `mark_open`. WP-B 쪽은 `strategies.simulate_series`(지연 체결·슬리피지·펀딩). `test_upg_c.py` test_plan_holdout, test_live_caps; `test_upg_b.py` C4 | WP-C, WP-B |
| A6 | 풀이 비면 진화 재시작 불가 | FIXED | `evolve.py` `fallback_parents`·`reseed_genomes`; 풀 스모크 3종 | WP-C |
| A7 | 검증이 한 국면에 의존 | DESIGN ONLY | `docs/PROMOTION_TO_LIVE_DESIGN.md` §2 R4 | WP-I |
| A8 | 같은 계열 AI끼리 검토 | DESIGN ONLY | `docs/PROMOTION_TO_LIVE_DESIGN.md` §5(사람 서명, 같은 계열 검토는 불인정) | WP-I |

### B. 단타 아레나 체결 경로

| ID | 제목 | 결과 | 파일·테스트 | WP |
|---|---|---|---|---|
| B1 | 끊긴 호가를 신선한 것처럼 발행 | FIXED | `features.py` `book_fresh`·롤링 창 리셋, `collector.py` `snapshot_rows`(10초 초과 호가 보류). `test_upg_a.py` B1 stale book, B1 rolling gap | WP-A |
| B2 | 호가 무결성 검사 없음 | FIXED | `features.py` `on_orderbook`(u 갭·역전·빈 쪽 → 무효화·재구독). `test_upg_a.py` B2 book integrity | WP-A |
| B3 | 신호 스냅샷에서 지연 없이 체결 | FIXED (진입). 청산은 지연 없음 | `arena.py` `_open`·`_fill_pending`·`_expire_pending`(다음 유효 행에서 체결). `test_upg_a.py` B3/B6 delayed fill 외 | WP-A |
| B4 | 페어 양다리 중간가 체결 | FIXED | arena 쪽 `_fresh_quotes`·`_runner_tick`(WP-A), 러너 쪽 `PairRunner.on_tick(quotes=)`(WP-B). `test_upg_a.py` B4/B8 pair seam; `test_upg_b.py` C2, B4 | WP-A, WP-B |
| B5 | 재시작 시 열린 포지션 소실 | FIXED | `arena.py` `snapshot_positions`·`restore_positions`(`state/arena_positions.json`). 첫 배포의 재시작은 스냅샷이 없어 1회 소실. `test_upg_a.py` B5 restart persistence | WP-A |
| B6 | 청산 슬리피지 미적용 | FIXED | `arena.py` `exit_price()`. `test_upg_a.py` B3/B6, B4/B8 | WP-A |
| B7 | 펀딩비 미반영 | FIXED (잔여 있음) | 결정 D4: 지급분은 항상 차감, 수취분은 피드 정산 시각(`next_funding_ms`)일 때만 크레딧. 00/08/16 대체 격자에서는 지급분만 반영. 페어 다리 펀딩 포함. `arena.py` `accrue_funding`; `test_upg_a.py` B7 funding, D4 pair funding. 최초 보고는 PARTIAL이었고 2차 파동에서 닫힘 | WP-A |
| B8 | 한도 도달 페어 전략의 청산 판정 생략 | FIXED | `arena.py` `_pair_step`(`allow_entry=False`). `test_upg_a.py` B4/B8 | WP-A |
| B9 | 슬리피지 1 bp 고정 | PARTIAL | 결정 D9: 단일 다리는 고정 슬립을 하한으로 두고 깊이 영향·비용표 하한 추가(`arena.fill_slip_bps`, `test_upg_a.py` D9 slippage). 페어 다리의 크기 영향은 미적용 | WP-A |
| B10 | 전략 간 노출 한도·유효 N | PARTIAL | WP-A: DEFERRED (설계, 진화 채점 쪽 몫). WP-C: 전략별 t를 진입 시각으로 군집해 같은 시각의 동시 진입을 한 군집으로 묶음(`cluster_stats`, 전략 간 합산 t는 없음) | WP-A, WP-C |
| B11 | 루프 안 동기 SQLite | PARTIAL | `ledger.py` 삽입 대기 15초 → 3초, 미기록 행 보존·재시도. 재적재는 여전히 동기, DB 스레드는 DEFERRED. `test_upg_a.py` B16 unbooked trades | WP-A |
| B12 | 파일 읽기 실패 무시·오래된 배치·예외 전파 | FIXED | `arena.py` `run()` 읽기 오류 계수, `feed_too_old`, 전략별 예외 격리. `test_upg_a.py` B12 isolation | WP-A |
| B13 | 종목 들락거림·빈 목록이 상태 삭제 | PARTIAL | 히스테리시스(`bybit.rank_universe`), 빈/25개 미만 목록 거부(`collector.refresh_universe`), 결정 D8: 포지션 보유 종목은 시세 유지(최대 20종목·종목당 13시간). 한도를 넘으면 기존 180초 후 청산. `test_upg_a.py` B13/B14 universe, D8 keep held | WP-A |
| B14 | 페어 후보 수작업·상태/상장기간 필터 없음 | PARTIAL | `bybit._tradable`(status·상장 7일), 전략명 키 사전 정리(`_prune_name_dicts`). `PAIR_CANDIDATES`는 그대로(DESIGN ONLY). 결정 D7로 `pair_ver` 2 유전자는 시점 기준 자동 페어(`scope "auto"`)를 쓸 수 있음(WP-B). `test_upg_a.py` B13/B14; `test_upg_b.py` d7 | WP-A, WP-B |
| B15 | 스냅샷 주기·2초 봉 ATR·oi_d60 단위 | PARTIAL | 주기: `collector.next_deadline` 2.0초 고정 격자(FIXED). 2초 중간가 ATR은 DEFERRED(유전자 의미가 바뀜). "oi_d60만 퍼센트 단위": NOT REPRODUCED(`oi_d60`·`oi_d300` 모두 ×100). `test_upg_a.py` B15 cadence | WP-A |
| B16 | 자정 폴더·2,000건 폐기·구독 거부 | FIXED | `collector.flush_buffer`(UTC 일자별 파일), `arena._flush_trades`(미기록 행 보존·스필 파일), 구독 `req_id`·재시도. `test_upg_a.py` B16 3종 | WP-A |

### C. 전략 로직과 지표 브리지

| ID | 제목 | 결과 | 파일·테스트 | WP |
|---|---|---|---|---|
| C1 | 페어 비용이 유전자 | FIXED | `strategies.py` `FROZEN_KEYS`, `PairRunner` 비용 = max(유전자, `PAIR_COST_BPS`). `test_upg_b.py` C1 | WP-B |
| C2 | 페어 신호 ≠ 페어 거래 | FIXED (`pair_ver` 2) | `PairWindow.stats_v2`(1:1 스프레드), 양의 상관 필수, 엣지 = (\|z\|−z_exit)·std − 호가 스프레드. v1 통계는 비트 동일 유지. `test_upg_b.py` C2, B4 | WP-B |
| C3 | 청산 정책이 자식의 tp/sl/hold 덮어씀 | FIXED | `apply_exit_policy`는 누락 키만 채움, 불변식 적용. `test_upg_b.py` C3/C5 | WP-B |
| C4 | 리플레이 ≠ 실시간 | FIXED (WP-B 쪽) | `simulate_series(slip_bps, mark_open, fill_delay_rows)`. 포지션·거래 수 한도는 WP-C. `test_upg_b.py` C4, rv_single(아레나와 0건 불일치) | WP-B, WP-C |
| C5 | 비용을 못 넘는 파라미터 범위 | FIXED | `TP_FLOOR_SINGLE`=20·`TP_FLOOR_PAIR`=36, `enforce_exit_invariants`, 시드 `tight_spread_c` 수정, 추적 손절 활성화 기준(`trail_act`). 아레나 `_trail_hit`로 후속 연결(WP-A). `test_upg_b.py` C3/C5; `test_upg_a.py` follow-up trail_hit | WP-B, WP-A |
| C6 | `atr_3600s` 스케일 | FIXED (`atr_ver` 2 표식으로 한정) | `mtf.py` `atr_1h_bps`(새 이름), `atr_3600s`는 그대로. `test_upg_b.py` C6; `test_mtf_parity.py` | WP-B |
| C7 | 벡터 ≠ 스칼라 신호 | FIXED | `vecsig.py` 10곳 정정. `test_upg_b.py` C7 parity(59k 셀) | WP-B |
| C8 | sequence 창 + TTL | FIXED | `v133_bridge.py` `_sequence_plan`·`_eval_sequence`. `test_upg_b.py` C8 | WP-B |
| C9 | 오래된 투표 재진입·죽은 `max_spread`·ATR≤0 | FIXED (잔여 있음) | 재진입 가드(리플레이·브리지 `stale_reentry`, 아레나 `stale_reentry` 후속 연결), `max_spread`는 `feed_ver`≥2에서 동작, ATR≤0 차단. `vt` 1 이력에서는 가드가 약함. `test_upg_b.py` C9/E4; `test_upg_a.py` follow-up stale re-entry | WP-B, WP-A |
| C10 | 교배가 `v133_swing_mtf` 핵심 파라미터 삭제 | FIXED | `_crossover_feedctx`, `_keep_family_keys`. `test_upg_b.py` C10/C11 | WP-B |
| C11 | `disc_rule` 교배·NaN | FIXED | `_RULE_BLOCK`, NaN 피처는 신호 없음, `rule_ver` 2. `test_upg_b.py` C10/C11 | WP-B |
| C12 | 12시간 리플레이에서 열린 포지션 버려짐 | FIXED | `mark_open=True` → `window_end`. `test_upg_b.py` C4, B4 | WP-B |
| C13 | 최고 z 페어 하나만·A-B/B-A | FIXED | 후보를 \|z\| 순으로 시도, `resolve_pairs` 방향 중복 제거. `test_upg_b.py` C13 | WP-B |

### D. 단타 진화 루프 (감사 D1~D14)

| ID | 제목 | 결과 | 파일·테스트 | WP |
|---|---|---|---|---|
| D1 | 승격에 t·다중검정 없음, 퇴출 비대칭 | FIXED | `evolve.py` `judge_promotions`, 강등 `active_keeps_evidence`·`plan_pool_ops`. test_noise_not_promoted, test_demotion_symmetric 외 최종: 강등은 자기 증거만(승격 후 군집 t < 0 & 거래 ≥ 20, 또는 자기 축소 평균 < 0이 2회 연속), 새 표 `evo_strategy_state`. test_m2_hysteresis, test_m2_strong_active_not_demoted | WP-C |
| D2 | 챔피언 "3일"이 달력 날짜 | FIXED | `select_champions`, `span_days`. test_span_not_calendar_days | WP-C |
| D3 | 축소 강도 약함 | FIXED | `estimate_shrinkage`·`apply_shrinkage`(경험적 베이즈, K 상한은 `SHRINK_K_MAX`=1000). test_eb_shrinkage 최종: K는 복제를 합쳐 추정, 상한 1000. test_eb_shrinkage | WP-C |
| D4 | 리플레이 선발의 승자의 저주 | FIXED | `plan_holdout`·`backtest_child`. test_backtest_child_holdout_and_mark_open, test_plan_holdout 최종: 스윙 홀드아웃 max(4시간, 8×중앙값 스윙 보유), 기록의 75% 상한. 자식 채택 최소 거래 max(3, min(10, ceil(2×홀드아웃/보유))) | WP-C |
| D5 | 청산 정책 표본 내 튜닝 | FIXED | `exittune.py` `tune_window`·`tune_genome`(60/40 분할, `data_end_ms` 표식 없는 정책은 거부). test_exittune_time_split 최종: 분할 이후에 청산되는 학습 거래는 제외(purge) | WP-C |
| D6 | 보호 중 후보 승격·퇴출 상한이 승격 건너뜀 | FIXED | 승격을 별도 패스로 분리. test_protection_applies_to_promotion, test_retire_cap_does_not_starve_promotion 최종: 72시간 기록으로 자격이 안 되는 후보만 최대 336시간 기록으로 판정(`promotion_window_stats`). test_m3_long_hold_null | WP-C |
| D7 | 풀이 비면 재시작 불가 | FIXED | `fallback_parents`·`reseed_genomes` | WP-C |
| D8 | 자식 이름이 퇴출 전략과 겹치면 되살림 | FIXED | `commit_cycle`·`all_strategy_names`. test_name_collision_never_revives, test_commit_is_atomic | WP-C |
| D9 | 메타 필터 입력에 방향·청산·전략 종류 없음 | FIXED | 학습 쪽 `train_meta_filter`·`meta_context_features`(WP-C), 아레나 쪽 `MetaFilter` schema 2·sha256 검증(WP-A, 후속). 여전히 그림자 전용. test_meta_filter; `test_upg_a.py` WP-C meta filter 최종: 메타 피처의 옛 청산 열은 `fv` < 2 행에서 교환(`test_meta_legacy_liq_and_exittune_purge`) | WP-C, WP-A |
| D10 | 메타 모델 파일 비원자적 쓰기 | FIXED | `_write_model_atomic`. test_meta_filter | WP-C |
| D11 | 알파 발굴 표본 외 구간 오염 | FIXED | `discover.py` train/validation/test 3분할, 테스트 구간 1회 재생·BH. 이후 청산 슬리피지·결정 D9 슬리피지 차감 추가. test_discover_ranks_on_train 외 최종: 정확 리플레이가 지연 체결을 반영하고 군집·HAC 통계로 BH p를 쓰며(`test_discover_fill_delay_and_cluster_p`), `load_ticks`가 열별 타입 널로 서로 다른 스키마 파일을 합침(`test_discover_typed_null_columns`) | WP-C |
| D12 | 엘리트 가중치 평평·교배 비중 약 11% | DESIGN ONLY / PARTIAL | 재현됨(가중치 거의 평평, 교배는 총 예산의 약 11%). 가중치·비중은 바꾸지 않고(잡음 적합도를 증폭하지 않으려고) 리포트에 실효 교배 비중을 표시. README 정정은 WP-DOC 최종: 합성 실행에서 계획된 실효 교배 비중 10~13% | WP-C |
| D13 | 거의 같은 전략이 수를 부풀림 | FIXED | `trade_fingerprint`·`param_signature`·`dedup_child_jobs`. test_clones_one_hypothesis, test_dedup_children | WP-C |
| D14 | 메타 학습 제곱 시간·퇴출 선(先)커밋 | FIXED | `commit_cycle`(한 트랜잭션), 설계 행렬 1회 구축. test_commit_is_atomic, test_meta_filter | WP-C |

### E. 데이터 수집과 지표 피드

| ID | 제목 | 결과 | 파일·테스트 | WP |
|---|---|---|---|---|
| E1 | 투표 시각이 감지 시각 | FIXED | `v133_feeder.py` `stamp_votes`·`merge_votes`. `vt` 2 표식. `test_upg_d.py` E1 9종 | WP-D |
| E2 | 청산 방향 해석이 두 파일에서 반대 | FIXED | `features.py` Buy = 롱 청산, `FEATURE_SCHEMA_VERSION`·`fv` 열, 옛 행은 `fix_legacy_liq`로 두 열을 교환(부호 반전 아님). 소비 전략 검증(WP-B), 로더 교환(WP-C). `test_upg_a.py` E2 liquidation side; `test_upg_b.py` C10/C11(E2 checks); `test_upg_c.py` test_liq_fix | WP-A, WP-B, WP-C |
| E3 | 기록기가 시작 시점 종목만 구독 | FIXED | `feedrec.py` `sync_universe`·`universe_loop`. `test_upg_d.py` E3 6종 | WP-D |
| E4 | 신호 시각 = 계산 시작 시점, −5초 허용 | FIXED | 피더 쪽 발행 시각(WP-D), 브리지 쪽 `vt` 분기(WP-B), 옛 이력 지연 `V133_HISTORY_PUBLISH_LAG_MS`=30000(결정 D5, WP-A 설정). `test_upg_d.py` E4; `test_upg_b.py` C9/E4, d5d6 | WP-D, WP-B, WP-A |
| E5 | 닫힌 봉 마지막 0~60초 체결 누락 | FIXED (대기). 아카이브와의 일치는 미검증 | `feedrec.py` 분 정렬 flush + `flow_flushed_through_ms`, 피더 `_plan_bar`. `test_upg_d.py` E5 5종 | WP-D |
| E6 | 현재 거래 중 종목만 과거 데이터 수신 | FIXED (코드). API 동작은 미검증 | `histfetch.py` `update_inst_hist`·`closed_symbols`·`pit_union`, `flowhist.py --pit-union`. `test_upg_e.py` test_e6_* | WP-E |
| E7 | 빈 응답 뒤 영구 공백 | FIXED | `histfetch.py` `find_gaps`·`refill_gaps`. `test_upg_e.py` test_e7_* | WP-E |
| E8 | 봉 마감을 서버 시계로 판단 | FIXED | `v133_feeder.py` `bar_ready`·`closed_rows`·`note_server_time`. `test_upg_d.py` E8 4종 | WP-D |
| E9 | 72시간 정리가 시작 때만 | FIXED | `prune_history` 매시, 기록 실패 WARNING. `test_upg_d.py` E9 | WP-D |
| E10 | 이벤트 루프 안 동기 parquet 쓰기 | FIXED | `feedrec.py` `asyncio.to_thread(write_many)`, `rec_gaps.jsonl`. `test_upg_d.py` E10 | WP-D |
| E11 | 청산 기록 실패 시 버퍼 삭제 | FIXED | `LiqRec` 일자별 버퍼 유지. `test_upg_d.py` E11 | WP-D |
| E12 | 호가 기록기 한 시간 단위 쓰기 | FIXED | `mh/l2rec.py` 5분 부분 flush. `test_upg_d.py` E12; `mh.test_l2rec` 37/37 | WP-D |
| E13 | 매물대 행 상한이 기존 키까지 건너뜀 | FIXED | `feedrec.py` `on_trade`. `test_upg_d.py` E13 | WP-D |
| E14 | 주봉·목요일 경계·빈 해상도 | PARTIAL | 주 경계 월요일, 모든 SRC 해상도 서빙은 FIXED. "주봉이 형성 중인 주를 포함": NOT REPRODUCED(`g1_common.resample`이 완전한 버킷만 유지). `test_upg_d.py` E14 | WP-D |
| E15 | 외부 저장소 강한 의존·버전 확인 없음 | FIXED | 피더 `check_dependency`·`assert_dependency`, `g3_adapter._require`(재바인딩 전 속성 검사)·`make_exact_cover`. `test_upg_d.py` E15, R7; `test_upg_b.py` g3 | WP-D, WP-B |
| E16 | 지표 하나만 성공해도 봉 완료 | FIXED | 실패 지표 단독 재시도, `degraded` 상태 노출. `test_upg_d.py` E16, R8 | WP-D |
| E17 | 재시도 불가 오류 재시도·전역 차단기 없음 | FIXED | `bybit.py` `_get`(4xx 즉시 실패, 403 차단기 600초). `test_upg_a.py` E17 bybit retries | WP-A |
| E18 | 오래된 날짜 정리 시작 때만·삭제/백필 간극 | FIXED | `prune_loop`(6시간), 아카이브에 있을 때만 5일 삭제, `flowbackfill --catchup-days`. `test_upg_d.py` E18 | WP-D |

### F. 중장기(mh) 패널과 백테스트

| ID | 제목 | 결과 | 파일·테스트 | WP |
|---|---|---|---|---|
| F1 | 순위 동점이 배열 순서로 갈림 | FIXED | `feats.py` `cs_rank` 평균 순위, `panel.py` 열 이름순 정렬, 캐리 동점은 시점 기준 순위로. `test_upg_e.py` test_f1_* 3종 | WP-E |
| F2 | 압축 레인 종목을 전체 기간 정보로 선택 | FIXED (결정 D10). 실데이터 적합성 미확인 | 열 선택에서 전체 기간 정보 제거("PIT 유니버스에 든 적 있음"만), 메모리에 안 맞으면 해당 레인 fail closed. `panel.py` `cs_mask`; `test_upg_e.py` test_f2_*, test_d10_* | WP-E |
| F3 | 생존 편향 | FIXED (코드). 데이터 미검증 | 상장폐지 종목 포함, 시점 기준 동결·종결 손실(`DELIST_LOSS`=0.5·`GONE_TOL_DAYS`=7). `backtest.py` `gone_plan`·`apply_gone`. `test_upg_e.py` test_f3_*, test_item4_* | WP-E |
| F4 | 정산 후 펀딩이 신호에 보임 | FIXED | `panel.py` `fund_sig`, `feats.fund_signal()`. `test_upg_e.py` test_f4_f10_f6_* | WP-E |
| F5 | 비용 일률·규모 제한 없음·무료 리밸런싱 | FIXED | 유동성 순위별 비용(상한 아래로 내려가지 않음), 참여율 상한, 드리프트 비용. 결정 D11로 체결 모델 하한·최소 주문 필터 추가. `test_upg_e.py` test_f5_*, test_d11_* | WP-E |
| F6 | 캐리 현물 다리가 프리미엄 대용값 | PARTIAL | 현물 데이터(`spot_60`)가 있으면 양 다리를 실제 가격으로 계산, 없으면 `proxy` 표시. 실서버에는 아직 `spot_60`이 없어 캐리 북은 첫 histfetch 전까지 `proxy_share` 1.0. `test_upg_e.py` test_f6_* | WP-E |
| F7 | 같은 의미 유전자가 다른 해시 | FIXED | `genome.py` `canon_tree`·`key`(정규형)·`legacy_key`. `trial_ledger`는 건드리지 않음. `test_upg_e.py` test_f7_*; `test_upg_f.py` is_known(구 키 차단) | WP-E, WP-F |
| F8 | ML 라벨 누락 봉 0 처리·재학습 시점 | FIXED | `backtest.py` `fwd_label`·`retrain_rows`. `test_upg_e.py` test_f8_* | WP-E |
| F9 | 총 노출 1 아님·증거금 모형 없음 | PARTIAL | 처음엔 DESIGN ONLY(문서 정정). 결정 D11로 총노출 1x 상한(`MH_MAX_GROSS`) 적용. 증거금·강제청산 모형은 없음. `test_upg_e.py` test_d11_gross_leverage_capped_at_1x | WP-E |
| F10 | OI 시각이 구간 시작일 수 있음 | PARTIAL | 안전 쪽 1시간 지연(`OI_TS_SHIFT_MS`). API 규약은 미확인. `test_upg_e.py` test_f4_f10_f6_* | WP-E |
| F11 | 표준편차 ≈ 0에서 z 폭증 | FIXED | `feats.py` `cs_z`·`ts_zs` 상대 하한(`Z_REL_FLOOR`). `test_upg_e.py` test_f11_* | WP-E |
| F12 | 종목 포함 조건이 다음 가격 요구 | FIXED | `panel.py` `universe()`는 종가만 요구, 사라지는 종목은 F3 규칙으로. `test_upg_e.py` test_f12_* | WP-E |

### G. 중장기 검증·승격 게이트·진화

| ID | 제목 | 결과 | 파일·테스트 | WP |
|---|---|---|---|---|
| G1 | 고정 홀드아웃 반복 열람 | FIXED (회계·거부) | A4와 같음. 새 에폭은 읽기 예산 B=10, 전 열람 α/10 보정, 열람은 후보가 홀드아웃을 건드리는 시점에 청구(`claim_at_touch`). `test_upg_f.py` test_claim_at_touch_selection_exit_and_b10_review1, test_burned_read_probe_review1 | WP-F |
| G2 | V3 게이트가 V2보다 느슨·근거 미검증 | PARTIAL | V3 통계 자체와 기준 Sharpe는 불변(처음엔 DESIGN ONLY, 측정값만 기록). 결정 D3a/D3b로 V3에 합집합 N(`n_eff_at`)과 장기분산 DSR(`dsr_v3_lr`, AND 결합) 추가. `gate_v3.py`는 추가만(기존 함수 바이트 불변). `test_upg_f.py` test_long_run_dsr_is_binding_d3b, test_long_run_dsr_binding_at_gate_level_review6 | WP-F |
| G3 | 학습 구간 고정 | FIXED | 명시 에폭이면 선택 구간이 에폭의 `sel_end`에서 끝남. `test_upg_f.py` test_explicit_epoch_* | WP-F |
| G4 | 캐리가 지연·귀무 검사 건너뜀 | PARTIAL | 캐리에 lag-2와 스트레스(비용 ×2 + 첫 정산 부호 반전) 적용, 플라시보 유지. 100권 플라시보의 시행 수 보정은 설계만. 에폭 시도 다중성 보정(결정 D3c)과 R=999는 적용. `test_upg_f.py` test_carry_gets_lag2_and_stress, test_carry_flip_hits_the_first_settlement_review9 | WP-F |
| G5 | 인프라 오류가 심사 도장 찍음 | FIXED | 열람 못 한 결과는 `not_read`, `gated_ts` NULL, 재대기. `test_upg_f.py` test_unread_attempt_is_not_stamped. 11-20 TERMS_V2 시드 도장 394건은 의도된 것이라 그대로 | WP-F |
| G6 | 시행 원장이 DB별 | FIXED | 공유 저장소 `db/mh_shared.sqlite`의 `trial_union`, V2는 합집합 N 필수(저장소 없으면 게이트 없음), V3는 결정 D3a로 스냅샷·실시간 모두 합집합. 갈라진 DB의 앞부분 중복은 파일 사본으로만 검증(실 DB 아님). `test_upg_f.py` test_union_ledger_counts_forked_prefix_once, test_union_accumulates_on_same_gen_review7 | WP-F |
| G7 | 시행 수와 분산이 다른 모집단 | PARTIAL | 기록만 추가(`n_screened`, 2단계 6폴드 합). `var_sr`·N은 완화하지 않음. `test_upg_f.py` test_screened_and_stage2_recorded_without_touching_var_sr | WP-F |
| G8 | 대리 모델 상관 부풀림 | FIXED (리포트로) | `runs.notes.surrogate.rho_time`·`rho_lineage` 추가. 기존 `surrogate_rho`는 옛 값 유지. `test_upg_f.py` test_surrogate_splits_are_time_forward_and_lineage_clean | WP-F |
| G9 | 시간 이동 귀무 약함 | FIXED (잔여 있음) | `shift_null_p2`(`B.pnl`로 같은 창·같은 회계), 유전자 해시 시드, 모든 레인 fail closed, 게이트는 옛 값과 새 값 중 큰 p. 100만 중 최고에 대한 보정은 설계만. `test_upg_f.py` test_shift_null_same_window_seeded_fail_closed | WP-F |
| G10 | 4시간 수익 계열이 행 번호로 저장 | FIXED | `elite_anchor` 표와 절대 시각 비교. `test_upg_f.py` test_streams_keyed_by_absolute_time | WP-F |
| G11 | 심사 대기열 굶음 | FIXED | `gate_attempts` 계수, 3회 실패 시 주차(park), `gate-unpark` 도구. `test_upg_f.py` test_gate_errors_park_after_n | WP-F |
| G12 | V2 경로가 H2 경계 이상하면 끝까지 읽음 | FIXED | 경계가 이상하면 `holdout_read=False`로 읽기 전에 반환. `test_upg_f.py` test_v2_fails_closed_on_bad_h2_bound, test_v3_unbounded_seal_is_not_read | WP-F |
| G13 | 분석 스크립트가 봉인 구간을 읽음 | FIXED | `dsr_rereview.py`·`carry_check.py`는 활성 에폭의 `h2_index`에서 멈춤, 예산 에폭에서는 읽지 않음. `test_upg_f.py` test_analysis_scripts_never_read_past_the_seal, test_diagnostics_never_claim_a_budgeted_read_review4 | WP-F |
| G14 | 라운드로빈 슬롯 넘침 | FIXED | 사이클 상한 1395초, 리포트는 슬롯 안에서만. `test_upg_f.py` test_roundrobin_report_inside_slot_and_skip_recorded | WP-F |
| G15 | BTC 상관을 학습 구간에서만 | PARTIAL | 홀드아웃 구간 \|BTC 상관\| ≤ 0.30 추가(FIXED). 전진 구간 상관은 기록·리포트만(`paper_btc`), 어떤 게이트도 쓰지 않음. `test_upg_f.py` e2e; `test_upg_g.py` test_w2_btc_corr_forward_and_report_columns | WP-F, WP-G |
| G16 | 게이트 종단 테스트·강등 재심사 경로 없음 | PARTIAL | 종단 테스트, 전체 사이클 테스트, 널 보정(결정 D3d) 추가, 강등 책의 재심사는 새 에폭에서만(결정 D3e, `rereview_todo`). V3 기준의 독립 검증은 범위 밖. `test_upg_f.py` test_e2e_noise_never_passes_planted_effect_can, test_calibration_required_d3d, test_rereview_only_under_a_newer_epoch_d3e | WP-F |
| G17 | 4시간 라인 적합도-홀드아웃 상관 −0.52 | PARTIAL | 정규형 노드 벌점(`genome.canonical_nodes`, WP-E/F), 결정 D3의 합집합 N·널 보정, 단타 4시간 군집(WP-C). 과적합 자체는 서버 데이터로만 다시 잴 수 있음 최종: 단타 군집 폭·HAC 규칙 확정 | WP-E, WP-F, WP-C |
| G18 | 심사 시도의 92%가 복제본 | PARTIAL | 정규형 `key()`/`legacy_key()` 중복 제거(WP-E), BH에서 복제 전략을 한 가설로 합침(WP-C) | WP-E, WP-C |

### H. 전진 모의·체결 모델·V3 지표 라인

| ID | 제목 | 결과 | 파일·테스트 | WP |
|---|---|---|---|---|
| H1 | 전진 모의가 쓰기 잠금을 계속 잡음 | FIXED | `paper.py` 전부 계산 후 `BEGIN IMMEDIATE` 한 트랜잭션. `test_upg_g.py` test_h1_commit_is_atomic_and_plan_has_no_db | WP-G |
| H2 | 체결 비용 모델이 점수에 미연결(감사 H2) | PARTIAL | 유동성 구간별 비용 API(WP-G `fillmodel`), 점수 연결(`backtest` 체결 모델 하한, 결정 D11, WP-E), 아레나 비용표 내보내기(`export-arena-table`)와 paper의 체결 상태 설치(WP-G). 현재 모든 종목이 `usable=False`라 L2 7일 데이터가 쌓이기 전에는 하한이 비활성. `test_upg_g.py` test_h2_*, test_w3_*; `test_upg_e.py` test_d11_fill_model_floor_never_below_rank_cost | WP-G, WP-E |
| H3 | V3 지표 선별 t값 부풀림 | FIXED | `v3ind/select.py` Newey-West 지연 확대, Holm 보정. `v3ind.test_upg_g` test_h3_* | WP-G |
| H4 | V3 지표 추출이 거꾸로 덩어리 계산 | PARTIAL | `verify_chunked`(덩어리 vs 단일 호출 비교), 불일치 시 실행 무효. 실제 `ind_local`이 리페인트하는지는 미검증. `v3ind.test_upg_g` test_h4_* | WP-G |
| H5 | PIT4 검사가 격자 정렬만 | FIXED (코드) | `v3ind/pit.py` 6종목 × 3개 시점, 단일 위반 시 거부. `v3ind.test_upg_g` test_h5_* | WP-G |
| H6 | 지표 선별이 열 위치로 맞춤 | FIXED | `select.py` `align_to_panel`(시각·종목명). `v3ind.test_upg_g` test_h6_* | WP-G |
| H7 | 선별 구간·폴드를 평가에 재사용 | FIXED (잔여 있음) | 처음엔 PARTIAL(선별 검정 수만 기록). 이후 결정 D12(선별은 GP 폴드보다 이른 구간에서만, 90일 미만이면 fail closed)와 `screen_trials`의 N 반영(WP-F `_record_screen_trials`)으로 닫힘. 실데이터에서 선별 구간이 부족하면 fail closed. `v3ind.test_upg_g` test_d12_*; `test_upg_f.py` test_v3ind_selection_start_split_d12 | WP-G, WP-F |
| H8 | 데이터 갱신 실패가 실행을 막지 않음 | FIXED | `paper.py` `refresh_gate`(실패율 10% 초과·패널 N<50·N이 직전 70% 미만이면 기록 안 함), 마지막으로 수락된 N 기준 유지. `test_upg_g.py` test_h8_* | WP-G |
| H9 | 전진 기록 감사 불가 | FIXED | `paper_audit` 표(봉별 가중치·패널 버전·갱신 시각·late/gap). `test_upg_g.py` test_h9_* | WP-G |
| H10 | 포지션 단위 시뮬레이션 아님 | WP-G 보고: "NOT IN MY FILES" (유지) | `backtest.py`는 WP-G 소유가 아님. 관련 변경은 WP-E의 결정 D11(최소 주문 필터·1x 총노출 상한·드리프트 비용)에 있으나 H10으로 보고되지 않았고, 증거금·강제청산·수량 표류 모형은 없음 | — |
| H11 | 영구 흐름 공백 시 기록 영영 정지 | FIXED | 72시간 넘은 공백 바는 손실을 숨기지 않고 기록(`gap`/`gap_zero`). `test_upg_g.py` test_h11_* | WP-G |
| H12 | 리포트 통계에 CI·t 없음 | FIXED | `report.py` `paper_stats`(NW t, 블록 부트스트랩 CI, 30바 미만은 SR 보류, 결과순 정렬 제거). `test_upg_g.py` test_h12_report_stats; `mh.test_report_split` | WP-G |
| H13 | 체결 모델이 공백 구간 제외 | FIXED | `fillmodel.py` 공백 창 포함(편향 보고), 표본 게이트 강화. `test_upg_g.py` test_h13_* | WP-G |
| H14 | 페어 지정가 평가 청산 시각 불일치 | FIXED (잔여 있음) | `analysis/pair_maker_eval.py` `own_path_exit_ts`(지정가 진입은 자기 경로에서 청산). 원장에 전략별 tp/sl이 없어 원장의 청산 총수익을 트리거로 씀(약간 보수적). 동결 파일. `test_upg_g.py` test_w2_h14_* | WP-G |
| H15 | 분석 스크립트 통계 흠 | FIXED | `edge_mid.py`(시간 버킷 군집 SE), `rr_hold_cf.py`(일 블록 t·MDE), `v3ind_islands.py`, `e3_rebal_cost.py`(홀드아웃 읽기 제거). `degradation_report.py`: NOT REPRODUCED(변경 없음). 분석 스크립트는 py_compile만 | WP-G |
| H16 | 진입 비용 이중 부과·`paper_since` 빈 값 | FIXED (`paper_since`) / 진입 이중 부과는 의도적으로 유지 | `paper.py` `resolve_since`. 진입 이중 부과는 비용을 더 엄격하게만 한다는 규칙으로 변경 안 함. `test_upg_g.py` test_h16_* | WP-G |
| H17 | 지정가가 시장가보다 비쌈 | PARTIAL | 체결 모델 구간 비용을 비용 하한으로 사용(결정 D11, WP-G/WP-E). 지정가 경로를 더 싸다고 승격하지 않음. 페어 다리는 호가 체결과 체결 지연 적용 | WP-G, WP-E, WP-B |
| H18 | 전진 모의 결과(V1 4시간 316개 중 양수 120 등) | INFO | 관측된 결과이지 결함이 아님. 새 게이트는 이 전략들을 승격시키지 않을 것(코디네이터 판단) | — |

### I. 운영·보안·프로세스

| ID | 제목 | 결과 | 파일·테스트 | WP |
|---|---|---|---|---|
| I1 | 채팅→root 코드 실행 경로 | FIXED (설계+파일, 서버 미설치) | `systemd/v133-evo-claude-remote.service`(일반 사용자·복제본만 쓰기·재시작 제한), `ops/AGENT_WORKFLOW.md`, `ops/apply_agent_branch.sh`. 테스트 없음(bash -n·정적 검사만) | WP-H1 |
| I2 | 버전 관리·외부 백업 없음 | FIXED (도구) | `ops/backup.sh`·`restore_test.sh`·`git_snapshot.sh`·`freeze_requirements.sh`, 해당 타이머. 서버 미실행 | WP-H1 |
| I3 | 텔레그램 허용 목록이 선택 사항 | FIXED | `tgrelay.py` `startup_refusal`(빈 목록이면 시작 거부, exit 78), 발신자별 속도 제한. `comms/test_upg_h2.py` empty_allowlist_* 외 | WP-H2 |
| I4 | 게시판 작성자가 자기 신고 | FIXED (한계 있음) | `comms.py` `relay_key`(`comms/relay.key`)로 `author=user`·`origin=telegram` 기록 보호, CLI `--as user` 거부. 키 파일이 중계 OS 사용자만 읽을 수 있을 때만 실제 경계. `comms/test_upg_h2.py` user_post_without_key_denied 외 | WP-H2 |
| I5 | 대시보드 인증 없이 인터넷에 개방 | FIXED (TLS는 미제공) | `dashboard.py` `configure_auth`(비루프백 바인드면 자격 증명 없이 시작 거부), GET 외 405, IP 제거(WP-H2). 유닛은 `127.0.0.1:8080` 바인드(WP-H1). `test_upg_h2.py` nonloopback_without_creds_refused 외 | WP-H2, WP-H1 |
| I6 | 모든 서비스 root·보호 설정 없음 | FIXED | 전용 사용자(v133evo/v133web/v133comms/v133agent)·`NoNewPrivileges`·`ProtectSystem=strict` 등을 모든 유닛에 적용. 서버 미설치, `systemd-analyze verify` 미실행 | WP-H1 |
| I7 | 메모리 상한 합 32GB 초과 | DESIGN ONLY | WP-H1 라벨 "DESIGN": `ops/MEMORY_BUDGET.md`, `systemd/v133-batch.slice`(22G 제안). 상시 서비스 상한 합 31.25G는 그대로 | WP-H1 |
| I8 | 재부팅 시 타이머 한꺼번에 실행 | PARTIAL | `RandomizedDelaySec`·`After=` 드롭인·배치 슬라이스로 완화. rr 타이머는 `Persistent=false`라 완전 직렬화는 아님 | WP-H1 |
| I9 | 정체 감시·알림 없음 | FIXED | `ops/healthcheck.py` + 5분 타이머 + 모든 유닛 `OnFailure`. 서버 미실행 | WP-H1 |
| I10 | `deploy/` 초안이 설치본과 다름 | FIXED | `deploy/*.service|timer` → old unit drafts (not in this public snapshot), `ops/units_drift.sh` | WP-H1 |
| I11 | v3ind 유닛 `Type=` 없음 | FIXED | `Type=oneshot`, flowbackfill에 `TimeoutStartSec`·`RuntimeMaxSec` | WP-H1 |
| I12 | 슬롯 겹치면 조용히 건너뜀 | FIXED | 코드: 건너뛴 슬롯 기록(`state/mh_lane_rr_skips.json`)·종료 코드 75, 레인 실패는 종료 코드 2(WP-F `roundrobin.py`). 유닛·헬스체크: 75/2를 `SuccessExitStatus`에 넣지 않고 알림으로 분리(WP-H1). `test_upg_f.py` test_roundrobin_* | WP-F, WP-H1 |
| I13 | 패널 캐시 고정 임시 파일 이름 | FIXED | `panel.py` `save`(고유 임시 이름 + 원자적 교체). `test_upg_e.py` test_i13_unique_temp_and_panel_version | WP-E |
| I14 | 일회성 DB 수정 스크립트 보호 없음 | FIXED (보고서 표기: "3 of 4 audit-named + demote_dsr_bug") | `arena_retire_grossneg.py`·`arena_panel_shrink.py`·`demote_dsr_bug_20261117.py`·`spot_fix_20261116.py`: 기본 드라이런, 온라인 백업, 트랜잭션, 복원 파일. `test_upg_h2.py` gn_/ps_/dm_/sf_* | WP-H2 |
| I15 | 대시보드 캐시 없음 | FIXED | `dashboard.py` `TTLCache`(기본 15초). `test_upg_h2.py` index_queries_cached_across_requests 외 | WP-H2 |
| I16 | WAL 체크포인트·스키마 버전 | FIXED | 아레나 원장: `ledger.py` `checkpoint`·`_migrate`·`user_version`(WP-A). mh DB: `db.py` `user_version`·`migrate`·`checkpoint`(WP-F). `test_upg_a.py` I16 ledger; `test_upg_f.py` test_sqlite_user_version_* | WP-A, WP-F |
| I17 | 잠금 키·에이전트 식별 | FIXED | `comms.py` 경로 정규화, 소유자 = (작성자, `--agent`/`COMMS_AGENT_ID`), TTL 최대 8시간, 손상된 `locks.json` fail closed. `comms/test_upg_h2.py` canon_* 외 | WP-H2 |
| I18 | 코드 무결성 기록이 한 번뿐 | PARTIAL | `ops/verify_hashes.sh`(+ 일일 타이머, 기본 비활성), `--record-accepted`. 대상 밖 사본(off-box)이 없으면 신뢰할 수 없다고 보고서가 명시. 이 브랜치의 동결 파일 변경은 `docs/PREREG_AMENDMENT_20261122.md` | WP-H1 |
| I19 | 영구 오류 메시지 하나가 중계를 막음 | FIXED | `tgrelay.py` `send_record`·`_dead_letter`(메시지 특정 오류 5회 후 `relay_deadletter.jsonl`). `comms/test_upg_h2.py` bad_record_dead_lettered_and_queue_moves 외 | WP-H2 |
| I20 | 로그 순환 설정 없음 | FIXED | `ops/logrotate.conf`(copytruncate). 리포트 자동 삭제는 없음 | WP-H1 |
| I21 | 일부 타이머에 시간대 없음 | FIXED | 모든 `OnCalendar`에 `Asia/Seoul` 명시. 서버 시간대가 다르면 옛 타이머 시각이 바뀜(`timedatectl` 선확인) | WP-H1 |
| I22 | 업데이트 밀림·자동 백업 꺼짐 | DOC ONLY | `ops/README.md`에 절차만(WP-H1 라벨). 서버 작업은 하지 않음 | WP-H1 |
| I23 | root 비밀번호가 작업 기록에 노출 | USER ACTION | 소유자가 root 비밀번호를 교체해야 함(서버 작업, 이 브랜치 범위 밖) | — |

### J. 문서 불일치

| ID | 제목 | 결과 | 파일·테스트 | WP |
|---|---|---|---|---|
| J1 | README는 6,000 풀·2시간 진화를 설명하나 실제는 다름 | FIXED (README, 수치·구조 정정) | `README.md` 「2026-11-22 업그레이드 이후 시스템」절과 구성·설정·진화 요약 절의 수치 정정. 테스트 없음 | WP-DOC |
| J2 | CLAUDE.md "캐리 3개 승격" vs 이후 리포트 승격 0 | FIXED (문서) | `CLAUDE.md` 11-15 스냅샷 줄에 감사 시점 상태(`mh` 승격 0, `mh_v2` 승격 3, 개별 승격은 증거 아님)를 덧붙임 | WP-DOC |
| J3 | CLAUDE.md "게이트를 느슨하게 하지 않는다" vs V3 사전등록 | FIXED | 결정 D3와 `docs/PREREG_AMENDMENT_20261122.md`가 V3 변경을 명시. 새 조건은 모두 기존 조건에 AND로만 얹혀 게이트가 쉬워진 곳이 없음(WP-F) | WP-F, WP-DOC |
| J4 | 같은 심사 슬롯 수치가 두 문서에서 다름 | RECORDED | 불일치가 `reports/` 아래 파일에 있어 수정하지 않음. 알려진 오류(errata)로 기록 | WP-DOC |
| J5 | `edge_mid_latest.md` 6시간 표 vs 24시간 표 인용 | RECORDED | 불일치가 `reports/` 아래 파일에 있어 수정하지 않음. 알려진 오류(errata)로 기록 | WP-DOC |
| J6 | 페어 지정가 리포트 안 같은 9,769건 순수익 불일치 | RECORDED | 불일치가 `reports/` 아래 파일에 있어 수정하지 않음. 알려진 오류(errata)로 기록 | WP-DOC |
| J7 | `TERMS_V2_FREEZE_MS`가 문서보다 8시간 이름 | RECORDED | 동결 상수라 수정하지 않음. 개정 문서가 8시간 차이를 기록하고 후속 사전등록은 명시적 타임스탬프를 씀 | WP-DOC |
| J8 | CLAUDE.md 서비스 표 누락·12-15 개봉 계획 없음 | PARTIAL (README 서비스 표 갱신, 12-15 계획은 개정 문서에 기록) | `README.md` 서비스 표, `docs/PREREG_AMENDMENT_20261122.md`. CLAUDE.md의 기존 서비스 표는 규칙상 수정하지 않음 | WP-DOC |
| J9 | 페어 판정 통과 기준이 손익분기보다 낮음 | FIXED (A항 결정) | 12-15 페어 판정은 무효, 후속 사전등록은 순수익 기준(`sim_ver == 2`, 배포 시각 시작). `docs/PREREG_AMENDMENT_20261122.md` §3 | WP-DOC |

## 배포 시 영향

각 항목은 보고서의 "동작 변경"·"운영 메모"·"요청" 절에서 모은 것이다. 출처 WP를 괄호로 적었다. 순서는 배포 순서(`ops/DEPLOY_PROCEDURES.md` A절)와 무관하다.

**승격·홀드아웃·게이트(mh)**
- mh 승격이 한동안 멈춘다. 게이트 단계는 (에폭, 레인, 패널 버전, 게이트 코드 해시)에 맞는 널 보정 기록이 있어야 열린다. 기록이 없으면 `not_calibrated`로 fail closed 되고, 홀드아웃 열람도 청구하지 않으며 우회 플래그는 없다. 보정은 레인마다 별도로, 최소 5회 복제(`circ_shift_v1`)로 해야 하고, 게이트·백테스트·패널 등 게이트 해시 대상 파일이나 패널 버전이 바뀔 때마다 다시 해야 한다(WP-F). 보정 실행 시간은 실제 예산에서 측정되지 않았다.
- 에폭 0은 `python -m mh.db epoch-open`을 실행하기 전까지 바뀌지 않는다(WP-F). 에폭 0의 열람은 재열람으로 표시되고, 시도 다중성 보정(m(m+1))으로 에폭 0의 승격은 사실상 끝난다. 결정 D2에 따라 에폭 1은 배포 시점에 앞으로 열린다(선택 구간은 그 시각에 끝나고 홀드아웃은 이후 121일, 읽기 예산 B=10). 봉인 H2 구간(11-16~12-15)은 선택 데이터가 된다(WP-F).
- 강등된 책의 재심사는 새 에폭에서만 가능하다(결정 D3e, WP-F).
- 공유 저장소 `db/mh_shared.sqlite`를 잃으면 게이트가 막히고 `python -m mh.db store-rebuild`로 복구해야 한다. 이 파일은 `v133evo`가 쓸 수 있어야 한다(WP-F, WP-H1).
- 라운드로빈 슬롯의 첫 사이클 상한이 1620초에서 1395초로 줄어 슬롯당 진화 시간이 약 14% 감소한다. 건너뛴 슬롯은 종료 코드 75, 레인 실패는 2로 끝난다(WP-F). `MH_CELL_BUDGET`이 부족한 압축 레인(1h/15m/5m)은 fail closed 되고 슬롯이 2로 끝난다. 값은 rr 유닛 환경변수로 올린다(WP-F, WP-E).
- 1시간 레인은 변동성 목표 유전자의 비용 때문에 평가 수가 줄 수 있다. WP-F의 추정으로 슬롯당 약 55~60% 감소이며 서버에서 측정된 값이 아니다.

**패널·데이터(mh)**
- `PANEL_VERSION` 4. 옛 캐시는 거부되고 첫 사용 때 다시 만든다(첫 슬롯이 평소보다 오래 걸린다). 모든 유전자의 백테스트 값이 움직이므로 패널 버전 경계를 넘는 적합도·SR 비교는 분리해야 한다(WP-E).
- 배포 후 첫 일일 histfetch가 크다: PIT 합집합의 OI·프리미엄, `spot_60` 첫 백필, 폐지 종목, 구멍 재채움. 보고서 추정은 초당 18요청에서 수 시간이다(WP-E, WP-H1).
- 실서버에는 `spot_60`이 아직 없어 모든 캐리 북이 첫 histfetch 전까지 `proxy_share` 1.0이다(WP-E). 체결 모델 비용 하한은 L2 7일 데이터가 쌓이기 전에는 비활성이다(WP-E).
- 전진 모의(paper)는 필요한 이력 창(GP·캐리 240일, 장세 게이트 400일, ML 900일)을 채우지 못한 북은 기록하지 않는다(fail closed, WP-G). 갱신 실패가 많거나 패널 종목 수가 작으면 해당 실행 전체가 기록되지 않는다(WP-G). 72시간 넘은 흐름 공백 바는 `gap`으로 표시되어 기록된다(WP-G).
- V3 지표 라인: 선별 구간이 GP 폴드보다 앞서야 하므로 `python -m mh.db lane-selection-start --tag v3ind --panel ... --apply`를 먼저 실행해야 한다(`deploy/v3ind_refresh.sh`가 실행). 90일 미만이면 fail closed. PIT 검사 기본값이 바뀌어 기존 `v3ind_selection.json`은 PIT 재실행 전까지 `pass_all`이 막힌다(WP-G, WP-F, WP-H1).

**단타 아레나·수집**
- 첫 아레나 재시작은 열린 페이퍼 포지션을 한 번 잃는다. 옛 프로세스에는 스냅샷이 없다. 두 번째 재시작부터는 복원된다(WP-A, WP-H1).
- 원장이 처음 열릴 때 스키마가 이관된다(`sim_ver`·`funding_bps`·`funding_src` 열, `idx_trades_open` 인덱스 생성은 약 220MB 표에서 쓰기 잠금 아래 수 초, WP-A). 옛 행은 `sim_ver` 1. 새 체결은 `sim_ver` 2이며 합산하지 않는다(WP-A).
- `state/exit_policy.json`은 `exittune`이 새 형식으로 다시 쓰기 전까지 무시된다(`data_end_ms` 표식이 없으면 거부). exittune 타이머는 꺼져 있으므로 그동안 아레나는 유전자 자체의 청산을 쓴다(WP-C, WP-H1).
- 성과 판단(승격·강등·퇴출·성과 정리·챔피언)은 `sim_ver` ≥ 2 거래만 쓴다. 배포 직후에는 v2 거래가 쌓일 때까지 성과 퇴출·정리가 늦어진다. 무신호 정리는 늦춰지지 않는다(WP-C).
- 자식 채택은 홀드아웃 거래로만 판정한다. 스윙 자식은 홀드아웃을 max(4시간, 8×중앙값 보유)로 늘리고 채택 최소 거래를 보유에 맞춰 낮췄지만(최소 3건), 보유가 긴 자식의 채택은 여전히 줄 수 있다(WP-C).
- 보유가 짧은 전략은 72시간 기록에서 승격 검출력이 낮다(+60 bps 엣지: 72시간 0.20, 144시간 0.70~0.95, +90 bps는 144시간에서 항상 검출). 더 엄격해진 가짜 승격률(잡음 최악 1.3%, 이전 12.7%)의 대가다. 72시간 기록으로 자격이 안 되는 후보만 최대 336시간 기록으로 판정한다(WP-C).
- 단타 진화가 `arena.sqlite`에 새 표 `evo_strategy_state`를 직접 만든다. 활성 40개 유지 하한은 없어졌다(WP-C).
- 틱 parquet에 `fv`(3)와 새 열(`next_funding_ms`·`bid1_usd`·`ask1_usd`·`in_universe`·`*_v2` 6열)이 생긴다. `fv`가 없는 옛 행은 청산 두 열이 뒤바뀐 상태이므로 로더가 교환한다. 청산 유전자는 배포 뒤 다르게 동작한다(WP-A, WP-B).
- 지표 피드는 `vt` 2로 바뀐다. 옛 이력(`vt` 없음)과 새 이력이 72시간 공존한다. 투표 시각·나이·alt_hexagon 가중이 바뀌어 `v133_ext` 계열의 신호 빈도가 줄 수 있다(측정값 없음). 피더는 외부 `ind_local` 의존성 검사를 시작 시 하고, 필수 속성이 없으면 시작하지 않는다(WP-D).
- feedrec를 피더보다 먼저(또는 함께) 올려야 한다. 아니면 흐름 지표 투표가 180초 대체 지연으로 늦어진다(WP-D, WP-H1).
- 호가 정체·무결성 규칙으로 일부 종목의 행이 보류되고, 분봉 사이에 구멍이 생길 수 있다. 종목 유니버스는 히스테리시스·상태·상장 기간 필터로 달라진다(WP-A).
- 교정된 정의의 새 시드(`seed_new_strategies.py --corrected`, 후보로 등록)는 아직 실행되지 않았고 배포자가 실행한다(WP-B, WP-H1).
- `discover.service`의 `--hours 14` 인자는 제거했다(`discover.py`가 설정값 `DISCOVER_HOURS`=21을 기본으로 읽는다). 4시간 지평도 검증·테스트 구간을 갖는다(WP-A 설정, WP-H1 유닛, 코디네이터 정정).

**운영·보안**
- 서비스를 전용 사용자로 옮기고 코드는 root 소유 읽기 전용이 된다. 순서는 `ops/MIGRATION.md`(사용자·그룹 → 유닛 설치 → `systemd-analyze verify`)이며, 이 파일들은 서버에서 한 번도 실행되지 않았다(WP-H1).
- 타이머에 `Asia/Seoul`이 명시된다. 서버 시간대가 다르면 beta·discover·evolve·exittune·flowbackfill 시각이 바뀐다(WP-H1).
- 대시보드는 `127.0.0.1:8080`에 바인드되고 자격 증명 없이 비루프백 바인드를 하면 시작을 거부한다. 접근은 SSH 터널이나 TLS 프록시이고, 그 뒤에 `ufw delete allow 8080`(WP-H1, WP-H2).
- 게시판: `lock`/`unlock`에 `--agent`(또는 `COMMS_AGENT_ID`)가 필수이고, TTL은 8시간 상한이며, `--as user`는 거부된다. 허용 목록이 비면 `tgrelay`가 시작을 거부한다(종료 코드 78). 배포 전에 `TG_ALLOWED_USER_IDS`와 `TG_CHAT_ID`를 설정해야 한다. 옛 잠금(`agent` 필드 없음)은 만료될 때까지 새 잠금과 충돌한다(WP-H2, WP-H1).
- `verify-hashes` 타이머는 비활성으로 출하된다. 사전등록 개정과 `ops/verify_hashes.sh --record-accepted --apply`를 마친 뒤 켠다(WP-H1).
- 일회성 DB 수정 스크립트 4개는 기본이 드라이런이다(WP-H2). 작업 트리는 CRLF이고 스크립트는 LF·실행 권한이 필요하다(WP-H1).

## 서버 데이터 없이 검증 못한 것

**WP-A (아레나)**
- Bybit `orderbook.50`의 `u`가 델타마다 정확히 +1인지(`mh/l2rec.py`의 규칙을 따름), 실제 갭·역전·재동기 빈도.
- WS `tickers`가 `nextFundingTime`을 주는지와 정산 직후 갱신 속도.
- `BOOK_STALE_SEC`=10이 조용하지만 건강한 상위 50종목 호가를 보류하는지.
- 지연·슬리피지·펀딩이 순 bps에 주는 실제 크기. 깊이 영향 계수(1× 깊이당 10 bps)는 판단값이지 보정값이 아니다.
- 전략 2만 개에서의 포지션 스냅샷 크기·쓰기 시간, 틱 시간(`bench_*`는 라이브 풀 필요), Bybit 403 차단 동작과 알 수 없는 종목의 retCode.
- 보유 종목이 얼마나 자주 유니버스 밖으로 밀리는지와 20종목·13시간 한도의 충분성.

**WP-B (전략)**
- 양의 상관 규칙·30초 수익률 상관 문턱이 실제 페어 진입에 주는 영향, 자동 페어가 실데이터에서 몇 쌍이 나오는지.
- 옛 `vt` 1 이력에서 재진입 가드가 얼마나 막는지, 실제 틱의 벡터-스칼라 일치(`test_vecsig_parity`는 서버 데이터 필요), 실제 `fv` 3 행.
- `g3_adapter`를 서버의 `ind_local` 버전으로 돌린 결과(대역 모듈로 시험함).
- 위 "교정 후 거래 수" 수치는 합성 데이터 측정이고 실거래 추정이 아니다.

**WP-C (단타 진화)**
- 실풀에서의 실제 가짜 승격률·검출력(합성 귀무는 시간 충격·체제 지속 모형이며 실제 국면은 다를 수 있음), 실풀의 EB K와 사전 평균(합성 풀은 ≈780을 줬고 감사는 100~300 예상, 상한 1000), 4시간 홀드아웃을 통과하는 자식 수, 메타 필터의 실제 AUC, exittune·discover의 실제 실행 시간과 결과.

**WP-D (피더·기록기)**
- 실제 지표 모듈은 한 번도 실행되지 않았다(정적 읽기와 대역 시험). E5가 "라이브 = 아카이브"인지는 하루치 나란히 비교가 필요. Bybit REST가 봉 마감 2초 안에 최종 OHLCV를 주는지, 서버 시계 편차, 600k행 상한에서의 스냅샷 비용, 실제 WS에서의 공백 기록·유니버스 추적, 24시간 이상의 `ult_cloud` c5 NaN 추정.

**WP-E (mh 패널·백테스트)**
- Bybit의 `instruments-info?status=Closed`와 kline이 폐지 종목을 돌려주는지, OI 타임스탬프 의미, 실제 펀딩 신호에서의 F1 동점 효과 크기.
- `DELIST_LOSS`·1.5 bps 기울기·$1M 장부·1% 참여율은 가정(비용을 더 엄격하게만 만든다). 서버 `panel_4h.npz`와의 비트 일치 테스트는 로컬에서 건너뜀. 서버 RSS. `test_evolution_cycle_smoke`는 fork가 필요해 못 돌림.
- 1h/15m/5m 레인이 모든 ever-in 종목으로 예산 안에 들어가는지, 실제 L2 비용.

**WP-F (게이트)**
- 세 DB의 실제 시드 열람 수와 합집합 N, 레거시 4h/1d 스트림이 이미 어긋나 있었는지, 실제 fork 풀의 `run_cycle`, 리포트 소요 시간 대 180초 예약, `B.pnl`·LightGBM 추가 비용, 현재 승격된 mh_v2 책 3개에 새 조건이 미치는 영향, 세 프로세스의 `BEGIN IMMEDIATE` 경합.
- 보정 스크립트의 실제 소요 시간, 실패 판정 패널이 `circ_shift_v1`에 충분히 긴지(레인마다 약 3.2년 필요), 실제 `dsr_lr` 통과율, 체결 하한 구축 시간.

**WP-G (전진 모의·V3 지표)**
- 실제 `ind_local`이 리페인트하는지(H4)·새 PIT4(H5)의 실종목 결과·실행 시간, 라이브 DB에서의 H8/H9/H11 동작과 `paper_audit` 증가, H13의 공백 편향 크기, 분석 스크립트(H15)는 py_compile만, Holm·긴 NW 지연 뒤 남는 V3 터미널 수, 실제 레인 패널 빌드, 실제 L2로 비용표 내보내기.

**WP-H1 (운영)**
- systemd 문법·샌드박스 동작(`ProtectSystem=strict`의 정확한 쓰기 집합, `OOMScoreAdjust`, kline-refresh ExecCondition 등)은 `systemd-analyze verify`와 첫 기동 점검이 필요. 설치된 드롭인 중 저장소에 없는 것(`l2rec.service.d/symbols.conf`, 위치가 추정인 `30-gate-v3.conf`, 재구성한 `10-skip-refresh.conf`)은 서버의 `systemctl cat`이 기준이다.
- 동결 목록의 `/etc/systemd/system/` 항목 3개(`v133-evo-mh-kline-refresh.service`·`.timer`, `v133-evo-mh-rr.service.d/10-rr-watch.conf`)는 서버 파일이다. 저장소의 kline-refresh 유닛은 강화로 바뀌었으므로 설치하면 기록 해시와 달라지고, `10-rr-watch.conf`는 저장소에 없어 확인할 수 없다.
- 대시보드의 WAL 읽기 권한, 배치 슬라이스 22G·랜덤 지연 값(미조정), 헬스체크 임계값(추정), 롤 계정 기반 검증 명령들.

**WP-H2 (게시판·대시보드)**
- 서버 DB·gunicorn·systemd·실제 텔레그램 API·POSIX 파일시스템(키 파일 모드 검사는 Windows에서 건너뜀)은 하나도 실행되지 않았다. 실제 `agg_sql` 시간, `spot_fix --measure` 경로(미시험).

**WP-I (설계)**
- 주문당 슬리피지 산포(σ_slip), 실제 후보의 Newey-West 인플레이션, 거래소 최소 주문 크기와 소액 실거래에서의 영향, 레인별 전진 모의 합계. 문서의 모든 수치 한도는 [제안]이다.

## 집계

결과표 첫 칸의 표기를 센 값이다(괄호 안 단서는 구분하지 않았다).

| 결과 | 항목 수 |
|---|---|
| FIXED | 113 |
| PARTIAL | 23 |
| DESIGN ONLY | 5 (A1, A7, A8, D12(DESIGN ONLY / PARTIAL), I7) |
| RECORDED (알려진 오류) | 4 (J4, J5, J6, J7) |
| DOC ONLY (WP-H1 표기) | 1 (I22) |
| 보고서 표기 "NOT IN MY FILES" | 1 (H10) |
| INFO | 1 (H18) |
| USER ACTION | 1 (I23) |
| 합계 | 149 |

NOT REPRODUCED와 DEFERRED는 항목 전체의 결과로는 나오지 않았고 하위 항목으로만 있다: B15의 `oi_d60` 단위(NOT REPRODUCED), E14의 "형성 중인 주 포함"(NOT REPRODUCED), H15의 `degradation_report.py`(NOT REPRODUCED), B11의 DB 스레드·B15의 2초 봉 ATR(DEFERRED).

일치 검사: 감사 보고서에서 정규식으로 뽑은 항목 ID 149개와 이 표의 첫 칸 ID 집합이 같다(차집합 없음).
