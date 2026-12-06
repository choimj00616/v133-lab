# TERMS_V2 말단 가짜 봉 가드 패치 — 변경·검증 보고 (2026-11-18)

작성 2026-11-18 19:50 KST · 서버 `/opt/v133_evo` · 배포 경로 `src/mh/`, `deploy/`
근거: 2026-11-18 18:45 상시점검 결함 2건(패널 말단 가짜 봉 → v3ind 꼬리 NaN, 페이퍼 원장 가드 누락) +
**Opus 코드 검증 2턴**(1차 APPROVE WITH FIXES → 중요 4건 수정 → 2차)
사전등록: `reports/terms_v2_prereg_20261116.md` §1-b (11-20 00:00 UTC 동결 대상), 해시 목록 `reports/terms_v2_sha256.txt`

## 1. 왜

`src/mh/panel.py` `build()` 의 말단 trim 센티널이 BTC `xpx` 의 **유한값만** 보았다. `_symbol_arrays`
는 종가 결측을 `ffill(limit=3)`(3시간)으로 메우므로, 말단 봉의 원천 1h 봉이 없어도 `xpx` 는 유한값이
되어 trim 을 통과한다. 실측(2026-11-18 19:14 KST, `data/hist/panel_1h.npz` T=51,537):

- 마지막 행(09:00 UTC): `turnover` 합 1.99e8(본체 봉은 있었음), 유한 `xret` 69종목이 **전부 정확히 0**
  — 체결가(10:00 UTC 봉)가 아직 없어 직전 종가가 복제된 행.
- 18:45 상시점검이 본 12:10 패널은 마지막 행 `turnover` 가 전 종목 0(더 깊은 결측)이었다.
- 피해 경로: (a) `mh.paper` 가 0수익 가짜 봉을 `INSERT OR IGNORE` 로 **영구 기록**할 수 있고
  (원장 1,419행 재확인 결과 오염 **0건** — `gross=0` 0, `all_zero` 0, `pos_ahead` 0),
  (b) 1h 패널을 그대로 받는 `v3ind.extract` 산출물의 마지막 행이 174×14 전부 NaN(14:00 산출물 실측).

## 2. 바꾼 것

| 파일 | 변경 |
|---|---|
| `src/mh/panel.py` | `_symbol_arrays` 가 **ffill 전** 격자 마스크(`have` = 원천행 마스크를 `ii[ok]` 로 격자화)에서 `_xsrc`(체결가 원천 봉 실재)를 계산해 반환. `build` 는 이를 `exec_real`(T×N)로 모아 `trim_last()` 로 꼬리를 세고 **저장 필드에는 넣지 않는다**(npz 형식·4h 비트동일 유지). 판정 = `real_lane_rows(turnover, xpx_finite, exec_src)`(본체 봉 × 센티널 × 체결가 실재). 실봉 판정 전멸 시 종전 센티널(`okx`)로 **폴백**(퇴행 방지). 절단 시 행 수·마지막 실봉 시각을 stdout 에 남김. `real_rows()`(저장 배열 근사)는 보조 가드로 유지 |
| `src/mh/paper.py` | `FAKE_TAIL_BARS = max(2, ceil(8h/봉))`(1h 8 · 4h 2 · 1d 2). 봉 루프에서 꼬리 가짜 봉이면 **그 봉에서 보류**(연속성 유지, 다음 실행 재시도), `paper_pos` 도 덮지 않음. 상태에 `real_bars`·`fake_tail_bars`·`fake_skipped`(봉 수) 추가, `nan_skipped` 와 분리 집계 |
| `deploy/v3ind_refresh.sh` | ① 꼬리 경고 임계 `fin == 0.0` → **`fin < 1.0`**(최근 3행 평균·마지막 행 평균 분리 출력, 14:00 산출물을 67% 로 통과시키던 구멍) ② 추출 **전** kline_60 신선도 진단(패널 종목 한정·parquet 마지막 봉 기준, `V3IND_PROBE fake/lag/stale`) ③ **교체 게이트**: 새 산출물이 기존보다 나쁘고 더 새롭지도 않으면 보류(`exit 3` → 쉘 `exit 0` + 경고, 유닛 failed 소음 없음), 더 새 격자면 교체 |
| `src/mh/test_mh.py` | 회귀 5건 추가: `real_rows` ①② 판정 · `trim_last` 폴백 · **결정적 4h 픽스처**(원천이 체결 봉 직전까지) 절단 · 실데이터 마지막 행 불변식 · paper 꼬리 보류/중간 행 기록/`paper_pos` 불변 |
| `reports/terms_v2_prereg_20261116.md` | §1-b 해시 표 2행 갱신(panel·paper) + 개정 사유 링크 |
| `reports/terms_v2_sha256.txt` | `panel.py`·`paper.py` 두 줄 갱신 (9/9 OK) |

`TERMS_V2` 활성화 상태는 건드리지 않았다(fail-closed 유지).

## 3. 검증 (실측)

- 단위·회귀: `mh.test_mh` **failures 0**(26건, 신규 5건 포함) · `mh.test_lanes` MH_TF=4h **failures 0**
  (`test_panel_4h_bitexact_against_cache` ok, 전 종목·전 기간 공통 prefix 비트동일) · MH_TF=1h failures 0
  · `mh.test_terms_v2` **9/9** (4h·1h).
  `MH_TF=1h` 의 `test_mh` 4건 실패는 **패치 전 라이브 코드에서도 값까지 동일하게 재현**(4h 상수로 설계된
  테스트를 1h 레인에서 돌린 선행 결함) — 이번 변경과 무관.
- 4h 비트동일 A/B(경량, BTC+40종목): 12,884행 × 6필드 **bit-identical**, trim 미발생(현재 4h 꼬리는 실봉).
- 결정적 픽스처: 임시 `HIST_DIR` 에 BTC `kline_60` 400행을 쓰고 `end_ms` 를 원천보다 4행 뒤로 두면
  꼬리가 절단된다(수정 전 코드는 `untrimmed` 행까지 남아 실패).
- v3ind 진단 실측(현 `panel_1h.npz`): 마지막 봉 09:00 UTC·1.7시간 전·**실봉 없는 꼬리 1행**,
  패널 174종목 중 **105종목** kline_60 지연, BTC lag 0행 → `stale=1` (4.6초).
- 게이트 4케이스(동률→교체 · 나쁘고 더 새롭지 않음→보류 rc=3 · 나쁘지만 더 새로움→교체 · 더 좋음→교체)와
  쉘 분기(rc=3 → exit 0) 확인. 보류 시 `trap` 이 임시 산출물(약 150 MB)을 지운다.
- 원장 재확인(1,419행·390키): `gross=0` 0건 · `all_zero` 0건 · `gross=0 and expo>0.1` 0건 ·
  `paper_pos.ts > paper.max(ts)` 0건 → **가짜 봉 오염 없음**.
- Opus 검증: 1차 APPROVE WITH FIXES(중요 4: ② 규칙이 G>1 에서 미작동 · `ok.any()` 퇴행 ·
  게이트 방향 · 진단 소음) → 전부 수정 → 2차: 2차 **APPROVE** (치명·중요 0, 경미 6건 문서화)
- 서비스: 8개 상시 서비스 `NRestarts=0`·active 유지(재시작 0회), 실주문 0건.

## 4. 변경 파일 해시

| 파일 | sha256 |
|---|---|
| `src/mh/panel.py` | `12f7d2efed73dbe52648ba3075e8b572fe1f53ec478641e636d7972be1b431cc` |
| `src/mh/paper.py` | `5ad0c6926cf2b76a18a496c0b03b11c2ae95cf3117a532486a3abeebca120643` |
| `deploy/v3ind_refresh.sh` (매니페스트 밖) | `cfbf040831084a5bbd0b43a7aa3f5ad090323898f1508487e6dc63dd7163fa67` |
| `src/mh/test_mh.py` (매니페스트 밖) | `89502354a3b696dc7d7ba3fbe6c9b04fcca33c889976f86f2f8c4a2f08ea8291` |

## 5. 남은 후속(경미)

- 실데이터 불변식 테스트는 원천이 신선하면 항상 통과한다 → 결정적 픽스처 버전을 함께 두었다.
- 배포 직후 최대 6시간은 옛 패널 캐시(가짜 꼬리 포함)가 남는다(수동 삭제하지 않음, 다음 rr 빌드가 교체).
- v3ind 게이트가 보류한 경우는 `logs/v3ind_refresh.out` 의 `V3IND_PROBE`·게이트 줄로만 남는다(유닛은 정상).
