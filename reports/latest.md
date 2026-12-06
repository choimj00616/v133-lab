# V133 Evo — 진화 리포트 (gen 23)

- 실행 시각: 2026-11-15 18:08:02 KST
- 모드: 정규 진화 (전략 풀 변경 적용)
- 소요: 480.8초 / 평가 전략 3270개
- 비용 모델: 왕복 수수료 11.00 bps + 슬리피지 1.0 bps/체결
- 특징 이력: 56종목 1017339행 (12시간)
- 전략 풀: live 3022 / 상한 20000 (활성 329, 후보 2693)
- V133 피드 리플레이: 1526사이클 · 26817샘플 · 25.6시간 · 55종목
- 실계좌 실행: 꺼짐 (paper only)
- 신규 후보 보호: 24시간·20거래 전까지 성과(t≤-2) 퇴출 제외 (보호 중 2569개)

## 메타 필터 (LightGBM, 2시간 블록 워크포워드 · 그림자)

- 워크포워드: 2시간 블록 15개 / 엠바고 1시간 / 제외 특징: hour, dow
- 학습 표본 170893건 / 2일, 폴드 평균 AUC: 0.534
- OOS 원시 기대값: -14.492 bps → 필터 통과 시: 3.521 bps (통과율 0.027)
  - 11-15 00:00Z: AUC 0.5872, 원시 -0.694 bps → 필터 31.674 bps
  - 11-15 02:00Z: AUC 0.4324, 원시 -70.503 bps → 필터 -68.706 bps
  - 11-15 04:00Z: AUC 0.5408, 원시 -29.462 bps → 필터 20.359 bps
  - 11-15 06:00Z: AUC 0.4204, 원시 -9.845 bps → 필터 -15.29 bps
  - 11-15 08:00Z: AUC 0.5149, 원시 24.986 bps → 필터 -0.689 bps
- 주요 특징: vol_300s(18895), funding_bps(17805), spread_bps(15299), depth_usd_25(11798), btc_ret_60s(10269), btc_ret_30s(10112)

## 전략 순위 (축소 기대값 순, 수수료 차감 후)

| # | 전략 | 최근72h 거래 | 최근 기대(bps) | 축소(bps) | 전체 거래 | 전체 기대(bps) | 승률 | PF | MDD | t |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | v133_swing_mid_g13_67 | 13 | 357.42 | 100.38 | 13 | 357.42 | 61.5% | 8.88 | 256 | 1.52 |
| 2 | v133_swing_mid_g16_53 | 12 | 284.51 | 73.43 | 12 | 284.51 | 58.3% | 4.11 | 823 | 1.19 |
| 3 | swing_atr_c_g18_46 | 19 | 182.06 | 63.86 | 19 | 182.06 | 26.3% | 2.11 | 887 | 0.98 |
| 4 | cx_v133_swing_cvd_x_v133_swing_mid_g15_2 | 13 | 231.61 | 62.35 | 13 | 231.61 | 53.8% | 3.95 | 728 | 1.18 |
| 5 | v133_swing_mid_g12_32 | 21 | 155.98 | 57.76 | 21 | 155.98 | 61.9% | 2.95 | 1394 | 1.16 |
| 6 | v133_swing_mid_g12_13 | 18 | 168.18 | 56.19 | 18 | 168.18 | 55.6% | 3.06 | 678 | 1.55 |
| 7 | v133_swing_mid_g14_45 | 17 | 173.65 | 55.79 | 17 | 173.65 | 58.8% | 2.69 | 1476 | 1.13 |
| 8 | swing_mtf_f_g22_11 | 8 | 305.33 | 55.59 | 8 | 305.33 | 50.0% | 5.09 | 169 | 1.20 |
| 9 | v133_swing_mid_g15_47 | 14 | 189.12 | 52.67 | 14 | 189.12 | 50.0% | 2.69 | 814 | 1.04 |
| 10 | v133_swing_mid_g12_8 | 18 | 153.70 | 50.76 | 18 | 153.70 | 77.8% | 4.34 | 553 | 1.44 |
| 11 | v133_swing_mid_g13_16 | 16 | 163.88 | 49.83 | 16 | 163.88 | 50.0% | 3.25 | 468 | 1.22 |
| 12 | v133_swing_mid_g14_47 | 14 | 170.88 | 46.87 | 14 | 170.88 | 57.1% | 3.21 | 472 | 1.22 |
| 13 | v133_swing_mid_g13_6 | 17 | 143.65 | 44.94 | 17 | 143.65 | 47.1% | 2.39 | 1339 | 0.93 |
| 14 | v133_swing_mid_g17_69 | 6 | 315.55 | 43.42 | 6 | 315.55 | 33.3% | 3.51 | 452 | 0.71 |
| 15 | v133_swing_mid_g13_52 | 17 | 132.12 | 40.77 | 17 | 132.12 | 47.1% | 2.60 | 939 | 1.00 |

## 패밀리별 성적 (수수료 차감 후, 신규 축 포함)

| 패밀리 | 전략 | 거래 | 기대(bps) |
|---|---|---|---|
| v133_ext_src | 599 | 70027 | -14.66 |
| v133_swing | 1248 | 46947 | -11.24 |
| whale_burst | 216 | 10104 | -11.25 |
| v133_ext | 111 | 6340 | -12.87 |
| swing_atr | 200 | 5106 | -19.60 |
| v133_swing_mtf | 81 | 4839 | -20.43 |
| liq_fade | 102 | 4570 | -8.95 |
| pair_arb | 147 | 4107 | -23.55 |
| funding_settle | 139 | 2177 | -19.80 |
| swing_flow | 192 | 1904 | -18.96 |
| range_break | 9 | 1716 | -13.49 |
| momo_1m | 8 | 1564 | -20.50 |
| oi_thrust | 9 | 1517 | -21.58 |
| swing_mtf | 62 | 1312 | -34.84 |
| swing_break | 89 | 1299 | -21.96 |
| imb_fade | 6 | 914 | -12.45 |
| squeeze_break | 6 | 885 | -15.38 |
| v133_hybrid | 11 | 831 | -11.09 |
| tight_spread | 4 | 734 | -13.90 |
| imb_momo | 4 | 647 | -15.62 |

## 퇴출

- cx_v133_zone_b_x_v133and4_dl_ow_k_g15 (72h 기대 -15.37 bps, 81거래)
- v133q2of_ltz_ow_kl_vp_burst_burst_g14_2 (72h 기대 -14.85 bps, 104거래)
- v133q2of_ltz_ow_kl_vp_burst_g13_14 (72h 기대 -14.45 bps, 119거래)
- v133q2of_ltz_ow_kl_vp_burst_burst_g14_10 (72h 기대 -14.44 bps, 105거래)
- v133q2of_ltz_ow_kl_vp_burst_burst_g14_14 (72h 기대 -14.02 bps, 101거래)
- v133q2of_ltz_ow_kl_vp_burst_burst_g14_11 (72h 기대 -13.86 bps, 111거래)
- v133q2of_ltz_ow_kl_vp_burst_burst_g14_13 (72h 기대 -13.86 bps, 111거래)
- v133q2of_ltz_ow_kl_vp_burst_burst_g14_6 (72h 기대 -13.86 bps, 111거래)
- v133q2of_ltz_ow_kl_vp_burst_burst_g14_18 (72h 기대 -13.50 bps, 108거래)
- cx_v133q2of_ltz_ow__x_v133_zone_b_g14_3 (72h 기대 -13.36 bps, 105거래)
- v133q2of_ltz_ow_kl_vp_burst_burst_g14_8 (72h 기대 -13.35 bps, 109거래)
- v133q2of_ltz_ow_kl_vp_burst_burst_g14 (72h 기대 -13.28 bps, 110거래)
- v133q2of_ltz_ow_kl_vp_burst_g13_12 (72h 기대 -13.12 bps, 112거래)
- v133q2of_ltz_ow_kl_vp_burst_g13_18 (72h 기대 -13.11 bps, 113거래)
- v133q2of_ltz_ow_kl_vp_burst_g12_11 (72h 기대 -13.07 bps, 124거래)
- v133q2of_ltz_ow_kl_vp_burst_g13_23 (72h 기대 -12.70 bps, 119거래)
- v133q2of_ltz_ow_kl_vp_burst_g13_7 (72h 기대 -12.56 bps, 115거래)
- v133_zone_b_g14_8 (72h 기대 -12.45 bps, 115거래)
- v133q2of_ltz_ow_kl_vp_burst_g12_9 (72h 기대 -12.37 bps, 129거래)
- v133q2of_ltz_ow_kl_vp_burst_g13_20 (72h 기대 -12.34 bps, 120거래)
- v133q2of_ltz_ow_kl_vp_burst_g13_5 (72h 기대 -12.26 bps, 119거래)
- v133q2of_ltz_ow_kl_vp_burst_g12_7 (72h 기대 -12.11 bps, 131거래)
- v133q2of_ltz_ow_kl_vp_burst_burst_g14_16 (72h 기대 -11.82 bps, 98거래)
- cx_v133_seq_liq_fli_x_v133q2of_ltz_ow__g14 (72h 기대 -11.81 bps, 86거래)
- v133q2of_ltz_ow_kl_vp_burst_g12_5 (72h 기대 -11.81 bps, 124거래)
- v133q2of_ltz_ow_kl_vp_burst_g12_10 (72h 기대 -11.81 bps, 117거래)
- v133q2of_ltz_ow_kl_vp_burst_g13_16 (72h 기대 -11.59 bps, 114거래)
- v133q2of_ltz_ow_kl_vp_burst_g12_24 (72h 기대 -11.58 bps, 123거래)
- cx_v133q2of_ltz_ow__x_v133_all_c_g12_5 (72h 기대 -10.46 bps, 137거래)
- v133_zone_b_g14 (72h 기대 -8.38 bps, 127거래)
- swing_mtf_f (72h 기대 -27.34 bps, 83거래)
- v133_swing_mid_g14_5 (72h 기대 -18.77 bps, 97거래)
- v133_swing_mid_g13_43 (72h 기대 -16.73 bps, 144거래)
- v133swmtf_uc_kl (72h 기대 -16.19 bps, 83거래)
- v133_swing_cvd_g14_2 (72h 기대 -15.45 bps, 87거래)
- v133_swing_mid_g14_4 (72h 기대 -13.19 bps, 123거래)
- v133_swing_cvd_g13_13 (72h 기대 -12.26 bps, 191거래)
- v133_swing_mid_g13_59 (72h 기대 -11.79 bps, 178거래)
- v133and3_ucl_ec_kl (72h 기대 -23.97 bps, 38거래)
- v133and2_ltz_vp (72h 기대 -23.20 bps, 149거래)
- v133and2_liq_cvd (72h 기대 -20.76 bps, 38거래)
- v133and3_cvd_dl_uc (72h 기대 -16.26 bps, 32거래)
- v133and4_cvd_dl_kl_vp (72h 기대 -16.24 bps, 218거래)
- v133and3_ow_kl_ltz (72h 기대 -13.58 bps, 161거래)
- v133q_ow_kl_uc (72h 기대 -13.49 bps, 251거래)
- v133and2b_dl_vp (72h 기대 -11.78 bps, 251거래)
- v133and3_ltz_ow_kl (72h 기대 -11.46 bps, 64거래)
- v133and2b_ow_vp (72h 기대 -10.84 bps, 250거래)
- v133q_dl_vp_kl_uc_bb (72h 기대 -10.18 bps, 251거래)
- v133and2_cvd_vp (72h 기대 -10.03 bps, 63거래)
- v133q_ec_uc_vp (72h 기대 -9.33 bps, 153거래)
- v133sum_cvd_bb_kl_vp (72h 기대 -9.23 bps, 199거래)
- v133and4_kl_uc_ow_vp (72h 기대 -9.13 bps, 250거래)
- v133and3_bub_dl_vp (72h 기대 -6.95 bps, 114거래)
- v133q_ow_vp_uc (72h 기대 -5.77 bps, 251거래)

## 후보→활성 승격

- swing_atr_c_g14_86 (72h 기대 8.59 bps, 43거래)
- v133_swing_mid_g13_71 (72h 기대 14.49 bps, 23거래)
- cx_v133_swing_mid_x_v133_swing_cvd_g14_2 (72h 기대 15.65 bps, 24거래)
- v133_swing_mid_g14_25 (72h 기대 16.21 bps, 21거래)
- v133_swing_mid_g12_73 (72h 기대 16.88 bps, 23거래)
- swing_atr_c_g18_30 (72h 기대 17.48 bps, 28거래)
- cx_v133_swing_cvd_x_v133_swing_cvd_g19 (72h 기대 17.74 bps, 22거래)
- cx_v133_swing_mid_x_v133_swing_cvd_g15_7 (72h 기대 17.81 bps, 38거래)
- cx_v133_swing_mid_x_v133_swing_cvd_g14_7 (72h 기대 19.22 bps, 29거래)
- v133_swing_mid_g12_77 (72h 기대 19.82 bps, 20거래)
- v133_swing_mid_g12_2 (72h 기대 20.19 bps, 25거래)
- cx_swing_atr_c_x_swing_atr_c_g17_4 (72h 기대 20.33 bps, 20거래)
- cx_v133_swing_mid_x_v133_swing_cvd_g12_6 (72h 기대 24.97 bps, 34거래)
- v133_swing_cvd_g22_42 (72h 기대 25.00 bps, 20거래)
- v133_swing_mid_burst_g13_14 (72h 기대 26.96 bps, 21거래)
- swing_atr_c_g19_18 (72h 기대 27.60 bps, 21거래)
- cx_swing_atr_c_x_swing_atr_c_g17_10 (72h 기대 27.76 bps, 27거래)
- cx_swing_atr_c_x_swing_atr_c_g17_14 (72h 기대 28.58 bps, 27거래)
- swing_atr_c_burst_g18 (72h 기대 30.32 bps, 21거래)
- v133_swing_mid_g13_41 (72h 기대 30.73 bps, 22거래)
- cx_v133_swing_mid_x_v133_swing_cvd_g17_2 (72h 기대 35.30 bps, 23거래)
- v133_swing_mid_burst_g13_16 (72h 기대 36.90 bps, 20거래)
- v133_swing_mid_g13_54 (72h 기대 38.33 bps, 22거래)
- v133_swing_mid_g12_33 (72h 기대 40.16 bps, 20거래)
- v133_swing_mid_g13_18 (72h 기대 41.27 bps, 20거래)
- v133_swing_mid_g12_52 (72h 기대 41.88 bps, 21거래)
- v133_swing_mid_burst_g12_24 (72h 기대 44.83 bps, 22거래)
- v133_swing_mid_g12_23 (72h 기대 48.13 bps, 20거래)
- v133_swing_mid_g13_3 (72h 기대 51.60 bps, 20거래)
- v133_swing_mid_g12_76 (72h 기대 52.51 bps, 21거래)
- v133_swing_mid_burst_g12_20 (72h 기대 52.86 bps, 22거래)
- v133_swing_mid_g12_71 (72h 기대 53.23 bps, 22거래)
- cx_v133_swing_cvd_x_v133_swing_mid_g15_8 (72h 기대 56.18 bps, 24거래)
- swing_atr_c_g18_17 (72h 기대 57.38 bps, 23거래)
- swing_atr_c_g18_18 (72h 기대 57.56 bps, 23거래)
- cx_v133_swing_cvd_x_v133_swing_mid_g14 (72h 기대 58.44 bps, 26거래)
- cx_v133_swing_cvd_x_v133_swing_mid_g14_10 (72h 기대 64.38 bps, 22거래)
- v133_swing_mid_g13_12 (72h 기대 70.20 bps, 23거래)
- swing_atr_c_g15_8 (72h 기대 78.12 bps, 23거래)
- swing_atr_c_g18_23 (72h 기대 78.91 bps, 25거래)
- cx_v133_swing_mid_x_v133_swing_cvd_g13_15 (72h 기대 81.97 bps, 32거래)
- v133_swing_mid_g12_15 (72h 기대 84.15 bps, 20거래)
- cx_swing_atr_c_x_swing_atr_c_g17_7 (72h 기대 84.72 bps, 28거래)
- cx_v133_swing_cvd_x_v133_swing_mid_g14_3 (72h 기대 85.00 bps, 28거래)
- v133_swing_mid_g12_6 (72h 기대 87.60 bps, 20거래)
- cx_v133_swing_mid_x_v133_swing_cvd_g14_15 (72h 기대 90.89 bps, 28거래)
- cx_v133_swing_mid_x_v133_swing_cvd_g15_13 (72h 기대 109.66 bps, 20거래)
- v133_swing_mid_g12_32 (72h 기대 155.98 bps, 21거래)

## 자식 예산 배분 (성적 비례 집중 번식)

- 예산 500개 = elite 337개(68%) + 탐색 163개
- elite 부모 6개 (축소 기대값 플러스 또는 상위 25%): v133_swing_mid_g12_32[57.756] 27개 · cx_v133_swing_mid_x_v133_swing_cvd_g14_15[38.19] 27개 · cx_swing_atr_c_x_swing_atr_c_g17_7[35.122] 27개 · swing_atr_c_g18_23[27.828] 27개 · v133_swing_cvd_g12_41[17.793] 43개 · v133_zone_b_g14_9[-3.49] 40개
- 탐색 부모 17개 (신규 축·다른 패밀리 포함): pair_arb_l1_g12_7 66개 · swing_mtf_f_g22_11 66개 · v133swmtf_uc_kl_g19_23 50개 · swing_flow_a_g18_22 12개 · swing_flow_a 12개 · swing_break_a 12개 · funding_settle_a 12개 · swing_break_e 12개
- 생성 내역: 국소 격자 버스트 144개 / 무작위 변이 299개 / 교배 57개
- 보유 기간 배분: 스윙·중기 **440개 (88%)** / 단타 60개 (12%) — 단타 상한 12%, 스윙 하한 80%
- 계보 상한: 스윙 예산의 15% (계보당 최대 66개) — 계보 10개, 초과분 재분배 146개

## 변이/신규 후보

- 부모: v133_swing_mid_g12_32, cx_v133_swing_mid_x_v133_swing_cvd_g14_15, cx_swing_atr_c_x_swing_atr_c_g17_7, swing_atr_c_g18_23, swing_flow_a_g18_22, v133_zone_b_g14_9, swing_flow_a, swing_break_a, funding_settle_a, swing_break_e, v133and3_ec_bb_kl, v133_hyb_liq, pair_arb_l1_g12_7, cx_whale_burst_c_x_whale_burst_b_g20_16, swing_mtf_f_g22_11, v133swmtf_uc_kl_g19_23, v133q2of_ltz_ow_kl_vp_burst_burst_g19_20, v133_swing_cvd_g12_40, swing_atr_c_g18_3, v133_swing_mid_g16_53, cx_whale_burst_b_x_whale_burst_c_g12_4, v133_swing_cvd_g12_31, v133_swing_cvd_g12_41
- 신규 축 부모: v133_hyb_liq(-13.392) · pair_arb_l1_g12_7(-9.17) · cx_whale_burst_c_x_whale_burst_b_g20_16(27.256) · swing_mtf_f_g22_11(305.326) · v133swmtf_uc_kl_g19_23(338.796) · v133q2of_ltz_ow_kl_vp_burst_burst_g19_20(5.463)
- 생성: swing_break_a_g23_14, swing_break_a_g23_11, swing_break_a_g23_7, swing_break_e_g23_9, swing_break_e_g23_5, swing_break_a_g23_10, v133_swing_mid_g23_6, v133_swing_cvd_g23_11, swing_break_e_g23_4, swing_flow_a_g23_9, swing_break_e_g23_10, swing_break_a_g23_8, v133and3_ec_bb_kl_g23_7, swing_flow_a_g23_13, v133_hyb_liq_g23_14, cx_whale_burst_c_x_whale_burst_b_g23, cx_swing_break_e_x_swing_break_a_g23_3, cx_whale_burst_c_x_whale_burst_b_g23_5, swing_flow_a_g23_7, v133q2of_ltz_ow_kl_vp_burst_burst_g23_14, cx_whale_burst_b_x_whale_burst_c_g23_11, swing_break_a_g23_6, cx_cx_whale_burst_c_x_cx_whale_burst_b_g23_3, swing_flow_a_g23_5, cx_cx_whale_burst_c_x_cx_whale_burst_b_g23_5, cx_whale_burst_c_x_whale_burst_b_g23_13, v133q2of_ltz_ow_kl_vp_burst_burst_g23_10, cx_whale_burst_b_x_whale_burst_c_g23_9, swing_flow_a_g23_26, cx_cx_whale_burst_c_x_cx_whale_burst_b_g23, cx_whale_burst_c_x_whale_burst_b_g23_11, cx_cx_whale_burst_b_x_cx_whale_burst_c_g23_4, cx_whale_burst_c_x_whale_burst_b_g23_7, cx_swing_flow_a_x_swing_flow_a_g23_7, cx_whale_burst_b_x_whale_burst_c_g23_8, v133and3_ec_bb_kl_g23_2, cx_whale_burst_b_x_whale_burst_c_g23_2, v133_hyb_liq_g23_3, swing_flow_a_g23_14, swing_flow_a_g23, swing_flow_a_g23_12, swing_break_a_g23_9, cx_whale_burst_c_x_whale_burst_b_g23_8, cx_whale_burst_b_x_whale_burst_c_g23_12, cx_whale_burst_c_x_whale_burst_b_g23_12, cx_cx_whale_burst_b_x_cx_whale_burst_c_g23_2, cx_whale_burst_c_x_whale_burst_b_g23_6, swing_flow_a_g23_30, cx_whale_burst_b_x_whale_burst_c_g23_7, cx_whale_burst_b_x_whale_burst_c_g23_6, cx_cx_swing_atr_c_x_x_swing_atr_c_g23_4, swing_break_a_g23_4, v133q2of_ltz_ow_kl_vp_burst_burst_g23, cx_swing_flow_a_x_swing_flow_a_g23_10, swing_flow_a_g23_21, swing_flow_a_g23_4, cx_cx_whale_burst_b_x_cx_whale_burst_c_g23_3, swing_break_a_g23_5, swing_flow_a_g23_16, v133_zone_b_g23_2, cx_cx_whale_burst_b_x_cx_whale_burst_c_g23, cx_whale_burst_b_x_whale_burst_c_g23_13, cx_whale_burst_c_x_whale_burst_b_g23_9, swing_break_e_g23_8, cx_whale_burst_b_x_whale_burst_c_g23_4, swing_flow_a_g23_22, cx_swing_atr_c_x_swing_atr_c_burst_g23_6, cx_whale_burst_b_x_whale_burst_c_g23_10, cx_swing_break_a_x_swing_break_e_g23_6, cx_whale_burst_b_x_whale_burst_c_g23_14, v133_swing_mid_g23_17, pair_arb_l1_g23_3, v133_swing_cvd_g23_30, cx_swing_atr_c_x_swing_atr_c_burst_g23_8, cx_swing_atr_c_x_swing_atr_c_burst_g23_20, v133_hyb_liq_g23_9, swing_flow_a_g23_20, swing_break_a_g23_12, swing_flow_a_g23_27, cx_swing_atr_c_x_swing_atr_c_burst_g23_10, v133q2of_ltz_ow_kl_vp_burst_burst_g23_6, swing_break_e_g23_6, cx_whale_burst_c_x_whale_burst_b_g23_4, cx_swing_atr_c_x_swing_atr_c_burst_g23_7, cx_swing_atr_c_x_swing_atr_c_burst_g23_24, cx_swing_atr_c_x_swing_atr_c_burst_g23_4, cx_swing_atr_c_x_swing_atr_c_burst_g23_5, cx_swing_atr_c_x_swing_atr_c_burst_g23_9, cx_swing_atr_c_x_swing_atr_c_burst_g23_11, cx_swing_atr_c_x_swing_atr_c_burst_g23_12, cx_swing_atr_c_x_swing_atr_c_burst_g23_13, cx_swing_atr_c_x_swing_atr_c_burst_g23_14, cx_swing_atr_c_x_swing_atr_c_burst_g23_16, cx_swing_atr_c_x_swing_atr_c_burst_g23_17, cx_swing_atr_c_x_swing_atr_c_burst_g23_21, cx_swing_atr_c_x_swing_atr_c_burst_g23_23, cx_swing_atr_c_x_swing_atr_c_burst_g23_3, cx_swing_atr_c_x_swing_atr_c_burst_g23_2, v133q2of_ltz_ow_kl_vp_burst_burst_g23_4, cx_swing_atr_c_x_swing_atr_c_burst_g23, swing_break_e_g23_2, cx_whale_burst_c_x_whale_burst_b_g23_3, cx_swing_atr_c_x_swing_atr_c_burst_g23_18, cx_swing_flow_a_x_swing_flow_a_g23_3, funding_settle_a_g23_11, cx_swing_flow_a_x_swing_flow_a_g23_5, swing_flow_a_g23_11, cx_whale_burst_b_x_whale_burst_c_g23_3, cx_whale_burst_b_x_whale_burst_c_g23_5, swing_atr_c_g23_18, cx_swing_flow_a_x_swing_flow_a_g23_9, pair_arb_l1_g23_5, v133_swing_mid_g23_5, cx_swing_atr_c_x_swing_atr_c_burst_g23_19, swing_flow_a_g23_2, cx_swing_break_e_x_swing_break_a_g23_2, swing_break_e_g23_11, cx_swing_flow_a_x_swing_flow_a_g23_8, swing_mtf_f_g23_8, cx_swing_flow_a_x_swing_flow_a_g23_2, cx_swing_break_a_x_swing_break_e_g23_3, swing_break_e_g23_3, swing_break_e_g23_12, v133q2of_ltz_ow_kl_vp_burst_burst_g23_9, funding_settle_a_g23_7, v133_zone_b_g23_3, cx_swing_atr_c_x_swing_atr_c_burst_g23_15, cx_cx_swing_atr_c_x_x_swing_atr_c_g23_2, v133q2of_ltz_ow_kl_vp_burst_burst_g23_5, cx_whale_burst_c_x_whale_burst_b_g23_10, v133_hyb_liq_g23_2, v133_zone_b_g23_10, swing_flow_a_g23_3, funding_settle_a_g23_15, cx_swing_flow_a_x_swing_flow_a_g23_4, v133_swing_cvd_g23_19, pair_arb_l1_g23_15, swing_mtf_f_g23_10, swing_atr_c_g23_5, cx_swing_break_a_x_swing_break_e_g23_4, v133and3_ec_bb_kl_g23_4, swing_break_a_g23_3, cx_swing_atr_c_x_cx_swing_atr_c_x_g23, funding_settle_a_g23_3, swing_flow_a_g23_8, cx_v133_swing_mid_x_v133_swing_cvd_g23_6, cx_v133_swing_mid_x_v133_swing_mid_g23, v133_zone_b_g23_8, cx_swing_flow_a_x_swing_flow_a_g23, cx_swing_break_a_x_swing_break_e_g23_5, swing_atr_c_g23_8, cx_v133q2of_ltz_ow__x_v133and3_ec_bb_k_g23_2, swing_flow_a_g23_25, swing_flow_a_g23_29, cx_swing_atr_c_x_swing_atr_c_burst_g23_22, v133_hyb_liq_g23_8, swing_break_a_g23_15, swing_flow_a_g23_31, cx_swing_break_e_x_swing_break_a_g23, pair_arb_l1_g23_10, swing_flow_a_g23_15
- 2부모 교배(크로스오버): 57개 재생 / 54개 거래 / 28개 채택 (사이클 예산 57개, 교배 가능 가족 6개, 불가쌍 0)
- V133 피드 조합 자식: 273개 재생 / 255개 거래 발생
  - 교배 cx_v133_swing_mid_x_v133_swing_cvd_g23 = v133_swing_mid_g12_32 × v133_swing_cvd_g12_41
  - 교배 cx_cx_swing_atr_c_x_x_swing_atr_c_g23 = cx_swing_atr_c_x_swing_atr_c_g17_7 × swing_atr_c_g18_23
  - 교배 cx_swing_flow_a_x_swing_flow_a_g23 = swing_flow_a_g18_22 × swing_flow_a
  - 교배 cx_v133_zone_b_x_v133and3_ec_bb_k_g23 = v133_zone_b_g14_9 × v133and3_ec_bb_kl
  - 교배 cx_swing_break_a_x_swing_break_e_g23 = swing_break_a × swing_break_e
  - 교배 cx_cx_whale_burst_c_x_cx_whale_burst_b_g23 = cx_whale_burst_c_x_whale_burst_b_g20_16 × cx_whale_burst_b_x_whale_burst_c_g12_4
  - swing_break_a_g23_14 ← swing_break_a : 재생 기대 102.877 bps, 46거래
  - swing_break_a_g23_11 ← swing_break_a : 재생 기대 60.573 bps, 84거래
  - swing_break_a_g23_7 ← swing_break_a : 재생 기대 42.066 bps, 69거래
  - v133_swing_cvd_g23_8 ← v133_swing_cvd_g12_41 : 재생 기대 34.319 bps, 2거래
  - swing_break_e_g23_9 ← swing_break_e : 재생 기대 32.3 bps, 91거래
  - v133_hyb_liq_g23_11 ← v133_hyb_liq : 재생 기대 29.32 bps, 6거래
  - swing_break_e_g23_5 ← swing_break_e : 재생 기대 26.793 bps, 103거래
  - cx_v133q2of_ltz_ow__x_v133and3_ec_bb_k_g23 ← v133q2of_ltz_ow_kl_vp_burst_burst_g19_20 x v133and3_ec_bb_kl (교배) : 재생 기대 18.342 bps, 1거래
