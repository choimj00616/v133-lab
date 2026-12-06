# 아레나 범위 결정 (2026-11-22): 단타 계열 종료, 스윙 + pair_arb 재측정

## 결정

아레나(단기 페이퍼)의 **짧은 보유 패밀리는 더 개발하지 않는다.** 스윙 보유 패밀리와 `pair_arb`만 교정된 시뮬레이터(원장 `sim_ver` 2)로 **최소 14일** 재측정하고, 그 뒤에 다음 결정을 한다. "재측정"이지 "승격"이 아니다.
사용자는 2026-11-15에 이미 "단타는 더 개발하지 않는다"고 지시했다(CLAUDE.md 작업 습관). 이 결정은 그 지시를 코드 스위치로 고정한 것이다.

## 근거 (시스템 자체 보고서)

- 풀 전체 gross는 거래당 +0.96 bps(29.5만 거래)인데 왕복 비용은 12-13 bps다 (`reports/night_report_20261117.md:9,32`).
- 귀무 벤치마크: BH 발견 0건(경험적 p값), 풀의 무작위 타이밍 대비 초과는 약 +1.2 bps (`reports/null_bench_latest.md`).
- 지정가(maker) 체결은 상위 3종목 밖에서 시장가(taker)보다 비싸다: 9.01 대 6.19 bps/체결 (`night_report:13-26`).
- 아레나 진입의 보유 연장은 사전등록 검정에서 기각됐다 (`reports/hold_cf_20261120.md`).
- 시간이동 귀무 대비 초과가 가장 큰 패밀리: `swing_atr` +7.03, `pair_arb` +6.98, `v133_swing` +3.37 bps. 모두 비용 아래이므로 승격이 아니라 재측정이다.

## 구현

`src/config.py`의 `ARENA_SCOPE` (환경변수 `ARENA_SCOPE`로 덮어씀, 기본 `swing_pair`).

| 값 | 동작 |
|---|---|
| `all` | 이전 동작과 완전히 동일 |
| `swing_pair` | 아래 범위 규칙 적용 |

범위 규칙 (`config.arena_family_in_scope(family, params)`):

- 스윙 패밀리 `SWING_FAMILIES` = `v133_swing`, `v133_swing_mtf`, `swing_atr`, `swing_mtf`, `swing_flow`, `swing_break`, `disc_rule`, 그리고 `pair_arb`.
- 보유 기간 무관 피드 패밀리(`v133_ext`, `v133_ext_src`, `v133_hybrid`)는 게놈의 `hold >= 1800 s`일 때만.
- 그 외(단타 패밀리와 `funding_*`, `imb_fade`, `liq_fade`, `cvd_absorb`, `vpin_tox`, `wall_pressure`, `whale_burst`, `gated_mode` 등)는 범위 밖.

적용 지점:

1. `seed_new_strategies.py` (기본·`--corrected` 모두), `seed_swing_strategies.py`: 범위 안 시드만 등록.
2. `evolve.py` `reseed_genomes()` / `fallback_parents()`: reseed 시드와 후보 부모 모두 범위 안만.
3. `evolve.py` `plan_horizon_allocation()`: 범위 밖 부모는 자식 0, 유효 `SCALP_CHILD_CAP` = 0 (스윙 그룹이 전체 예산을 받음). `main()`의 부모 목록과 최종 자식 job 목록에도 같은 필터(이중 방어).
4. `evolve.py` `plan_pool_ops()`: BH 검정 뒤 승격 목록에서 범위 밖 전략 제거. BH 분모는 그대로이므로 더 엄격해지기만 한다. 퇴출·강등·정리는 범위와 무관하게 자동으로 유지된다.

바꾸지 않은 것: DB의 기존 전략(삭제·상태 변경 없음, 자식만 못 낳는다), 비용 상수, TP/SL 한도, 승격 문턱, 버전 표식.

## 범위 안 시드 수 (`swing_pair`)

| 시드 목록 | 전체 | 범위 안 |
|---|---|---|
| `default_genomes()` (`seed_new_strategies.py`) | 166 | 57 |
| `corrected_genomes()` (`--corrected`) | 110 | 51 |
| `swing_genomes()` (`seed_swing_strategies.py`) | 46 | 46 |
| `new_family_genomes()` (reseed에서만) | 41 | 11 |

`default` 57 = pair_arb 5, swing_atr 7, swing_break 8, swing_flow 10, swing_mtf 10, v133_swing 3, v133_swing_mtf 6, v133_ext_src(hold>=1800) 8.
`corrected` 51 = pair_arb 5, swing_atr 4, swing_break 8, swing_flow 10, swing_mtf 10, v133_swing_mtf 6, v133_ext_src(hold>=1800) 8.

## 운영 메모

- 아레나 evolve / discover / exittune 타이머는 **계속 비활성**이다(2026-11-15 18:40). 이 스위치는 사용자가 시드를 직접 돌리거나 수동 진화 1사이클을 돌릴 때만 의미가 있다.
- 되돌리기: `ARENA_SCOPE=all`.
- 새 테스트는 `src/test_upg_m.py`. 기존 `test_swing_allocation.py::test_no_swing_parents_keeps_breeding`는 "스윙 부모가 없으면 단타 부모가 번식한다"는 이전 동작을 검사하므로 기본값(`swing_pair`)에서는 실패한다. 그 테스트는 `ARENA_SCOPE=all`로 돌린다(그 값에서 통과).
