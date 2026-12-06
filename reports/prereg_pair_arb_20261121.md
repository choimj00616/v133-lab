---
title: "페어 17전략 maker 오프라인 재현 사전등록 (2026-11-21 동결)"
kind: report
---

# 사전등록 — 페어 17전략 maker 오프라인 재현 판정 (2026-12-15 단 1회)

작성·동결 **2026-11-21 10:14 KST** · 대상 `db/arena.sqlite` 의 `family='pair_arb'` 17전략
근거: 2026-11-21 09:00 Opus 토론(아레나 클론 손실 규명, 페어 북이 12-15 전 유일한 정산 후보) · 사용자 승인 B′
· Opus 1차 코드 검증(2026-11-21, `VERDICT: CHANGES`)의 3개 지적 반영: 최종 판정 시각 가드, `ts_open >= T0`,
퍼센타일 CI → t 보정 CI, "다리" → "페어 거래" 용어 정정.

> 동결 시점은 **판정 결과 산출 이전**이다. 이 문서의 sha256 은 `reports/prereg_pair_arb_20261121.md.sha256` 에,
> 판정기 sha256 과 함께 AI 소통 게시판(`comms.py post`)에 남겨 외부 타임스탬프로 쓴다. 본문에는 자기 해시를 넣지 않는다.

## 0. 한 줄 요지

페어 북은 원장 비용(테이커 왕복 24 bps)에서 `net` −19 ~ −23 bps 로 죽어 있지만 **거래별 `gross` 는 +1 ~ +5 bps** 다
(11-21 09:30 실측 24시간 1,214거래 gross +4.19 / net −19.62). 질문은 하나다: 그 gross 가 12-15 까지
**하한 4.0 bps 를 넘는가**. 넘으면 maker 실행이 오프라인에서 재현된다는 뜻이므로 maker 전환을 별도 안건으로 올리고,
못 넘으면 17전략을 전부 은퇴한다. 판정은 12-15 **한 번**이다.

## 1. 대상 (동결 목록 — 17행)

| # | strategy | family | status@freeze | created_at | note |
|---|---|---|---|---|---|
| 1 | `cx_pair_arb_l1_x_pair_arb_l1_g17_11` | pair_arb | candidate | 2026-11-15 00:06:31 | crossover gen17 replay exp -0.56 bps |
| 2 | `cx_pair_arb_l1_x_pair_arb_l1_g17_8` | pair_arb | candidate | 2026-11-15 00:06:31 | crossover gen17 replay exp -3.01 bps |
| 3 | `cx_pair_arb_l1_x_pair_arb_l1_g18_14` | pair_arb | candidate | 2026-11-15 01:16:26 | crossover gen18 replay exp -6.65 bps |
| 4 | `cx_pair_arb_l1_x_pair_arb_l1_g18_2` | pair_arb | candidate | 2026-11-15 01:16:26 | crossover gen18 replay exp -6.14 bps |
| 5 | `cx_pair_arb_l1_x_pair_arb_l1_g18_5` | pair_arb | candidate | 2026-11-15 01:16:26 | crossover gen18 replay exp -3.79 bps |
| 6 | `cx_pair_arb_l1_x_pair_arb_l1_g18_6` | pair_arb | candidate | 2026-11-15 01:16:26 | crossover gen18 replay exp -6.57 bps |
| 7 | `pair_arb_l1_burst_burst_g16_19` | pair_arb | candidate | 2026-11-14 23:04:53 | mutated gen16 replay exp -1.83 bps |
| 8 | `pair_arb_l1_burst_burst_g16_6` | pair_arb | candidate | 2026-11-14 23:04:53 | mutated gen16 replay exp 1.81 bps |
| 9 | `pair_arb_l1_burst_g15_24` | pair_arb | candidate | 2026-11-14 21:04:53 | mutated gen15 replay exp 1.31 bps |
| 10 | `pair_arb_l1_burst_g17_18` | pair_arb | candidate | 2026-11-15 00:06:31 | mutated gen17 replay exp -2.70 bps |
| 11 | `pair_arb_l1_burst_g17_19` | pair_arb | candidate | 2026-11-15 00:06:31 | mutated gen17 replay exp -3.04 bps |
| 12 | `pair_arb_l1_burst_g17_29` | pair_arb | candidate | 2026-11-15 00:06:31 | mutated gen17 replay exp -3.30 bps |
| 13 | `pair_arb_l1_g14_3` | pair_arb | candidate | 2026-11-14 19:05:20 | mutated gen14 replay exp -7.21 bps |
| 14 | `pair_arb_l1_g14_7` | pair_arb | candidate | 2026-11-14 19:05:20 | mutated gen14 replay exp -6.12 bps |
| 15 | `pair_arb_l1_g15` | pair_arb | candidate | 2026-11-14 21:04:53 | mutated gen15 replay exp 5.63 bps |
| 16 | `pair_arb_l1_g18_37` | pair_arb | candidate | 2026-11-15 01:16:25 | mutated gen18 replay exp -3.43 bps |
| 17 | `pair_arb_l1_g20_8` | pair_arb | candidate | 2026-11-15 05:11:47 | mutated gen20 replay exp -6.16 bps |

- 접두 `pair_arb_l1_*` 은 11개, 나머지 6개는 `cx_pair_arb_l1_x_pair_arb_l1_*`(crossover 클론)다. 대상은 **이름이 아니라
  `family='pair_arb'`** 로 정의한다. 17행 `params` 는 17종 모두 다르다(11-21 09:34 실측 — 중복 클론 없음).
- 같은 시각 `family != 'pair_arb'` 64전략을 은퇴시켜 아레나 풀은 81 → 17 이 된다
  (백업 `reports/arena_retire64_20261121.json`, sha256 `e6313dac388b100427ea4ccb98c2588917c3f650d650bb2399cdec99c83662bf`).

## 2. 기간 · 표본

- T0 = **2026-11-21 09:00 KST** (`ts_open >= 1795219200000` 그리고 `ts_close >= 1795219200000`), UTC 00:00Z 경계
- T1 = **2026-12-15 09:00 KST** (`ts_close < 1797292800000`), 판정 시각은 T1 + 10분 이후로 고정
- 표본 단위 = **페어 거래 1건 = `trades` 1행** (`symbol='A|B'`, `gross_bps` 는 두 레그 합 —
  레그마다 행이 따로 있지 않다)
- 최소 표본 = 거래가 있는 UTC 일 **14개 이상** 그리고 거래 **5,000건 이상**. 하나라도 못 채우면
  **INSUFFICIENT → 미달로 간주해 17전략 전부 은퇴**한다(판정 연장·재관측 없음).
- 참고(동결 전 관측, 판정식과 무관): 최근 24시간 페어 1,214거래 → 14일이면 약 1.3만 건으로 문턱의 2.6배.

## 3. 지표

- 거래별 `gross_bps` — 원장 정의(`net_bps = gross_bps − fee_bps − slip_bps`)의 **비용 차감 전** 값.
- 4.0 bps 의 자리: 메이커 2 bps/레그/사이드 체제에서 테이커(5.5+1) 대비 확보되는 여유를 넘는지를 묻는 문턱이다.
  `analysis/pair_maker_eval.py` 의 보수 경계(터치 관통만 체결)와 같은 비용 가정을 쓴다.
- 보조 보고(판정에 쓰지 않음): `net_bps` 평균, `exit_reason` 구성, 전략별 거래 수·gross 평균, 중앙값.

## 4. 검정

- **UTC 일 블록 부트스트랩**: `day = ts_close // 86_400_000` 로 묶고, 날을 날 수만큼 복원추출 →
  뽑힌 날들의 거래를 **모두 합쳐 거래 가중 평균**을 통계량으로 쓴다. 10,000회, seed `20261121`.
- **95% CI = 평균 ± t(df = 일수−1, 0.975) × SE_boot**, `SE_boot` 는 위 부트스트랩 통계량의 표준편차.
  블록이 14~24개뿐일 때 퍼센타일 CI 는 좁게 나와 판정이 PASS 쪽으로 기운다(Opus 1차 지적) → t 보정으로
  그 방향을 제거한다. 퍼센타일 구간은 참고로만 병기한다.
- 판정: **95% CI 하한 > 4.0 bps → PASS**, 그 외 → FAIL.
- 다중검정: 판정은 단 1회·단일 통계량이므로 보정하지 않는다. 그 대신 창·문턱·표본 규칙·seed 를 동결한다.

## 5. 판정 실행

```
python analysis/prereg_pair_gate_20261121.py                                  # T1 + 10분 이후 최종 판정
python analysis/prereg_pair_gate_20261121.py --asof 2026-11-22T09:00:00+09:00 --no-write   # 배관 점검(판정 아님)
```

- 기본 동작은 `asof = min(지금, T1)` 이고, 최종 판정 파일은 지금이 **T1 + 10분 이후**일 때만 쓰며 한 번 쓰면 덮어쓰지 않는다.
- **PASS**: 17전략 유지. maker 실행이 오프라인에서 재현된 것으로 기록하고, maker 전환(주문 방식·비용 가정 변경)은
  별도 승인 안건으로 올린다. 이 문서는 주문 방식을 바꾸지 않는다.
- **FAIL / INSUFFICIENT**: 17전략 전부 `status='retired'` (아레나 재시작 없이 60 s reload, 잔여 포지션은
  `exit_reason='retired'` 로 원장 기록).

## 6. 금지

- 결과를 본 뒤 창·문턱·표본 규칙·seed·통계량·CI 방식을 바꾸지 않는다. T1 이후 데이터로 재계산하지 않는다.
  중간 관측(`--asof`)으로 판정하지 않는다.
- **12-15(T1) 이전에 대상 17전략의 `status` 를 은퇴·수정·재배포하지 않는다**(그러면 표본이 사라진다).

## 7. 동결 해시

| 대상 | sha256 / 상태 |
|---|---|
| 판정기 `analysis/prereg_pair_gate_20261121.py` | `df160c8bfe13cd56531e89cea9d1fc4f850766af696858b91ff9fcc196c5d026` |
| 은퇴 백업 `reports/arena_retire64_20261121.json` | `e6313dac388b100427ea4ccb98c2588917c3f650d650bb2399cdec99c83662bf` |
| `reports/terms_v2_sha256.txt` (TERMS_V2 9파일) | 2026-11-21 10:14 `sha256sum -c` **9/9 OK** |
| 아레나 풀 @freeze `db/arena.sqlite` | active/candidate **17** (`pair_arb` 17), retired 3443 |
