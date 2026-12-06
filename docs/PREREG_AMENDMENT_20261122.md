# 사전등록 개정 — 해시 동결 파일 변경 기록 (2026-11-22)

브랜치 `upgrade/2026-11-21`, 기준 커밋 `987fa95`. 작성 시점에 이 브랜치의 변경은 아직 커밋되지 않았다.
근거: `DECISIONS.md`의 결정 D1~D13, 이후 개정, WP-A~WP-I 보고서, `reports/code_sha256_20261119.txt`·`reports/terms_v2_sha256.txt`와 작업 트리의 대조.

이 문서는 사전등록이 동결한 파일을 감사 대응으로 수정했음을 기록하는 개정 문서다. 사전등록 본문(`reports/`)은 수정하지 않았다.
`reports/terms_v2_prereg_20261116.md` §1은 "동결 후 이 파일들이 바뀌면 V2 결과는 **새 사전등록 없이는 인정하지 않는다**"고 적고 있다. 따라서 이 문서가 그 새 사전등록의 근거 자료이고, 변경 전 파일이 만든 mh_v2 결과(승격 3개 포함)는 이 개정 뒤에도 TERMS_V2 결과로 인용하지 않는다.

표기: **결정 D1~D13**은 코디네이터 결정, **감사 D1~D14**는 감사 보고서 항목이다. "봉인 H2 구간"은 2026-11-16~12-15 구간, "감사 H2"는 전진 모의 체결 비용 모델 항목이다.
WP-C(단타 진화) 내용은 WP-C 리뷰 수정 완료 뒤의 최종 보고서 기준이다.

## 1. 결정 D1~D13과 이후 개정

| 결정 | 내용 | 개정·후속 |
|---|---|---|
| D1 사전등록 | 먼저 고치고 사전등록을 개정한다. 12-15의 일회성 판정은 옛 파이프라인에서 돌리지 않는다. 동결 파일은 결정서가 허용한 곳에서만 수정하고 모든 수정을 개정 문서에 적는다 | 이 문서가 그 기록이다 |
| D2 홀드아웃 | 현재 홀드아웃(2026-07-18~)은 소진된 것으로 본다. 에폭 1은 배포 시점에 앞으로 연다: 선택은 배포 시각에 끝나고, 홀드아웃은 그 뒤 121일(아직 없는 데이터). 봉인 H2 구간(11-16~12-15)은 29일이라 검정력이 부족해(진짜 SR 3에서 t ≈ 0.85) 일회성 검정에 쓰지 않고 에폭 1의 선택 데이터가 된다 | **개정**: 읽기 예산은 "1"이 아니라 고정 **B=10**(`mhconfig.EPOCH_READ_BUDGET`, 바꾸려면 코드 수정이고 게이트 해시 대상이라 새 보정이 필요). 모든 열람은 첫 열람부터 전체 본페로니 계수 B로 보정(α/10), 널은 R=999(`NULL_REPS_BUDGETED`). 근거: 공유 카운터가 11번째 열람을 거부하므로 에폭당 검정은 최대 B개이고, 합집합 한계로 에폭 단위 FWER ≤ α. 보정 범위는 게이트 시도 다중성뿐이며 탐색 다중성은 DSR(합집합 N)과 널 보정이 맡는다(WP-F R0) |
| D3 게이트 | V3는 유지. (a) N은 어디서나 공유 합집합 원장에서, (b) 장기분산 보정 DSR이 V3 DSR과 함께 구속(둘 다 통과), (c) 시간 이동 널·캐리 플라시보에 에폭 시도 다중성 보정, (d) 현재 에폭·패널 버전에서 게이트 전체의 가짜 통과율 ≤ 5%를 측정한 널 보정 없이는 승격 금지(fail closed, 우회 플래그 없음), (e) 강등된 책은 새 에폭에서만 재심사 | 구현은 WP-F 2차 파동. 보정의 구속 널은 `circ_shift_v1`(시간 블록 순환 이동), 최소 5회 복제, 이전 `xsec_perm_v1`은 보고용 보조치로만 남음. 보정 키 = 에폭·레인·레인 태그·패널 버전·게이트 해시·게이트 모드·`MH_TERMS`·db_id. 가짜 통과 상한은 클로퍼-피어슨 단측 95% 상한 ≤ 5%(`CALIBRATION_MAX_FP_UB`) |
| D4 펀딩 | 아레나·리플레이에서 펀딩 지급분은 항상 차감하고 수취분은 요율과 정산 시각이 피드(`next_funding_ms`)에서 올 때만 크레딧. 대체 격자는 지급분만 | 1차 보고의 "수취분 미반영"을 대체 |
| D5 옛 신호 이력 | `V133_HISTORY_PUBLISH_LAG_MS` 기본 30000 | — |
| D6 disc_rule | 기존 규칙은 옛 공식 유지, 새 규칙은 `fv`와 `rule_ver` 2로 기록 | 현재 `fv`는 3(2는 청산 방향 정정, 3은 호가 `*_v2` 열) |
| D7 페어 유니버스 | 새 페어 유전자는 손으로 고른 목록 없이 `scope "auto"`로 시점 기준 상관에서 후보 선택(`pair_ver` 2) | — |
| D8 유니버스에서 밀려난 종목 | 열린 포지션이 있는 종목은 청산될 때까지 시세 유지 | 한도: 20종목·종목당 13시간 |
| D9 슬리피지 | 고정 슬립은 하한으로 유지하고 크기/깊이 영향과 L2 보정 구간 비용 하한을 더함. 오늘보다 싸지지 않음 | 단일 다리만 적용, 페어 다리 크기 영향은 미적용 |
| D10 mh 패널 | 어떤 열 선택도 전체 기간 정보를 쓰지 않음. 메모리에 안 맞으면 룩어헤드 없는 다른 방식 또는 해당 레인 fail closed | `PANEL_VERSION`은 **4**(2차 파동의 3을 리뷰 수정에서 올림) |
| D11 mh 체결 현실성 | 기본 총노출 1x 이하, 최소 주문 필터, 체결 모델 구간 비용을 점수의 하한으로 | 체결 모델 하한은 L2 7일 데이터 전까지 비활성 |
| D12 v3ind 선별 | 터미널 선별을 GP 선택 폴드보다 앞서는 분리된 구간에서 | 분리 시점 = 첫 점수화 가능 봉 + `V3IND_SCREEN_FRAC`(0.4) × (에폭 선택 끝 − 첫 점수화 가능 봉). 90일 미만이면 fail closed |
| D13 실거래 단계 | `docs/PROMOTION_TO_LIVE_DESIGN.md`의 단계 파이프라인을 프로젝트 정책으로 채택. `CLAUDE.md` 규칙 1은 그대로이고 실행은 별도 저장소 | `CLAUDE.md`에 기록 |

결정서 이후 확정된 사항(코디네이터):
- 단타 승격(WP-C 최종): 군집 t검정의 군집 폭은 최소 `PROMOTE_CLUSTER_MIN_HOURS` = 4시간(또는 중앙값 보유의 2배 중 큰 쪽), 두 번째 구속 검사로 Newey-West(HAC) 확인(지연 = max(12시간, 기록 길이/6)), BH에는 두 p 중 큰 값·t 문턱에는 작은 t, `SHRINK_K_MAX` = 1000(K는 복제를 합쳐 추정), 강등은 그 전략 자신의 증거(승격 후 군집 t < 0이고 거래 ≥ 20, 또는 자기 고정 K 축소 평균 < 0이 2회 연속)로만 판정. 72시간 기록으로 자격이 안 되는 후보만 최대 336시간 기록으로 판정. 새 설정 상수: `PROMOTE_HAC_LAG_HOURS`=12, `PROMOTE_HAC_LAG_FRAC`=1/6, `PROMOTE_MAX_WINDOW_HOURS`=336, `ACTIVE_DEMOTE_POST_TSTAT`=0, `ACTIVE_DEMOTE_STREAK`=2, `EVOLVE_SWING_HOLDOUT_MULT`=8, `EVOLVE_HOLDOUT_MAX_FRAC`=0.75. `arena.sqlite`에 evolve가 만드는 새 표 `evo_strategy_state`(승격 시각·연속 횟수)가 생긴다.
- 기존 유전자의 동작을 바꾸는 버그 수정은 버전 표식으로 막지 않는다. 대신 원장의 `sim_ver` 2로 구분한다. 배포 후 거래는 모두 `sim_ver` 2이고 옛 기록과 합산하지 않는다(WP-B). 버전 표식(`pair_ver`·`atr_ver`·`feed_ver`·`rule_ver`·`book_ver`, 피드의 `vt`)은 새 정의를 쓰는 유전자·행에만 붙는다.

## 2. 해시 동결 파일 변경표

작업 트리의 현재 sha256(줄 끝 CR 제거 후)을 동결 목록의 기록값과 대조하고 `git diff --stat 987fa95`와 교차 확인한 결과다. 변경된 동결 파일은 저장소 내 파일 18개다.
"조항" 칸은 WP 보고서나 사전등록 본문에 적힌 것만 옮겼다. 보고서가 조항을 적지 않은 곳은 "조항 미명시"로 두었다.

### 2.1 `reports/code_sha256_20261119.txt` (25줄: 저장소 파일 22 + `/etc/systemd` 3)

| 파일 | 기록 해시(앞 12자) | 개정되는 사전등록·조항 | 변경 내용과 사유 | WP |
|---|---|---|---|---|
| `src/mh/gate_v3.py` | dc47e61963cb | `prereg_gate_v3.md` §3/§5(장기분산 DSR을 AND로 추가), §4/§11-7(`n_eff_at`: 고정 N 대신 현재 합집합 N) | 기존 함수는 바이트 불변(추가만), 골든 픽스처 15케이스 불변. 감사 G2, 결정 D3a·D3b | WP-F |
| `src/mh/validate.py` | 63daeee2f951 | §5(V3 조건에 `dsr_lr` 추가, `null_p`를 에폭 시도 다중성으로 보정), §6/§9(홀드아웃을 마지막에 접촉하고 내구 마커 기록, 에폭 하의 V3 허용), §11-3(플래그 off 회귀: `dsr`는 같은 N에서 불변, `null_p`는 보정값) | 감사 A3, A4, G1, G3, G4, G9, G12, G15. 결정 D2, D3. 기존 조건에 AND로만 추가했고 `test_new_gate_never_passes_what_the_old_gate_failed`가 987fa95의 `validate.py`와 비교해 새 통과 ⇒ 옛 통과를 확인 | WP-F |
| `src/mh/db.py` | caa96e9d7d27 | §4(N 출처), §6과 결정 D2 개정(읽기 예산 B=10 고정, 저장소 소실 거부·재구축), §11-11(보정 키·최신 기록) | 에폭·읽기 카운터·`trial_union`·`elite_anchor`·`gate_attempts`·`user_version`. 감사 A3, A4, G5, G6, G10, G11, I16(mh 쪽) | WP-F |
| `src/mh/report.py` | a9cad0b0975f | 조항 미명시. **기록 해시는 987fa95 시점에 이미 불일치**: 그 시점 파일 해시가 751f6f3f2a25…이다(`reports/terms_v2_prep_deviation_20261119.md`의 N1 "V2 리포트 접미사" 의도된 편차, 감사 I18도 지적). 따라서 이 파일의 이번 변경은 기록된 해시를 새로 깨는 것이 아니라 이미 어긋난 값에서 더 움직인 것 | 감사 H12(CI·t·정렬), H9(감사 가능 표시), WP-F 요청(N 표기·에폭/게이트 블록 표시), G8 | WP-G |
| `src/mh/evolve.py` | 4e18ff0f7ec6 | §11-5/7(N_eff를 현재 합집합 N으로), §11-11(보정 없이는 게이트 없음, 열람 청구 시점), 부록(재심사 경로) | 감사 A4, G5, G6, G7, G8, G11, G16, F7(구 키 중복 차단). 결정 D3d·D3e. 노드 벌점을 정규형으로(WP-E 요청) | WP-F |
| `src/mh/backtest.py` | 587e2705a2c6 | 조항 미명시 | 유동성 비용·참여율 상한·드리프트 비용, 동결·종결 손실, 두 다리 캐리와 `proxy` 표시, 체결 모델 하한, 총노출 1x·최소 주문, ML 라벨 정정. 감사 F1, F3, F5, F6, F8, F9. 결정 D10, D11 | WP-E |
| `src/mh/genome.py` | 9835964fa26f | 조항 미명시 | 정규형 `key()`·`legacy_key()`·`canonical_nodes()`. 감사 F7. `trial_ledger`는 건드리지 않아 N은 줄지 않음 | WP-E |
| `src/mh/roundrobin.py` | 13ccd1fa47d9 | 슬롯 타이밍 외 사전등록 조항 없음(WP-F 보고) | 감사 G14, I12. 레인 실패는 종료 코드 2, 건너뛴 슬롯은 75 | WP-F |
| `src/mh/panel.py` | 12f7d2efed73 | `code_sha256`와 `terms_v2_sha256` 양쪽 대상. 조항 미명시 | `PANEL_VERSION` 4, `fund_sig`·`spx`, OI +1시간, 열 이름순 정렬, 압축 레인 열 선택 정정(결정 D10), 고유 임시 파일. 감사 F1, F2, F3, F4, F10, F12, I13 | WP-E |
| `src/mh/feats.py` | 288b015c2857 | 양쪽 대상. 조항 미명시 | `cs_rank` 평균 순위, `cs_z`·`ts_zs` 상대 하한, `fund_signal()`. 감사 F1, F4, F11 | WP-E |
| `src/mh/mhconfig.py` | 90c94c322d69 | 양쪽 대상(TERMS_V2 해시). WP-F 보고: 기존 값은 하나도 바꾸지 않음 | 상수 추가(에폭·널 해상도·보정·WP-E 비용 상수 등). `CELL_BUDGET`에 환경변수 오버라이드(값을 올리기만 가능) | WP-F (WP-E 요청 상수 포함) |
| `src/mh/histfetch.py` | 0374a93dc938 | 조항 미명시 | 폐지 종목·종결 종목 수집, `spot_60`, 구멍 재채움, 펀딩 연속성 검사, PIT 합집합 OI·프리미엄, 확정 오류 재시도 없음. 감사 E6, E7 | WP-E |
| `src/mh/paper.py` | 5ad0c6926cf2 | 양쪽 대상. 조항 미명시 | 한 트랜잭션 기록, 갱신 게이트, `paper_audit`·`paper_btc`, 필요 이력 창 fail closed, 체결 상태 설치, `paper_since` 영속화. 감사 H1, H8, H9, H11, H16, G15(전진 쪽) | WP-G |
| `analysis/v3_neff_snapshot.py` | 0874ebe4121a | §4("N = SUM(n_trials) FROM trial_ledger" → 합집합), §11-5(저장소 없으면 fail closed) | 결정 D3a | WP-F |
| `analysis/v2_gate_baseline.py` | 94bfce3e05ec | §11-3 | N 기준과 새 널 필드 기록. `--n-basis local`로 옛 N 재현 | WP-F |

### 2.2 `reports/terms_v2_sha256.txt` (9줄)에만 있는 변경

| 파일 | 기록 해시(앞 12자) | 개정되는 사전등록·조항 | 변경 내용과 사유 | WP |
|---|---|---|---|---|
| `src/mh/flowhist.py` | 1ff6b1e66b35 | `terms_v2_prereg_20261116.md` §1-b 해시표 대상(§3은 이 파일이 만드는 7피처). 변경 조항은 보고서에 미명시 | `--pit-union` 모드, 동점을 최근 평균 순위로 정리. 감사 E6 | WP-E |
| `analysis/pair_maker_eval.py` | 3cf8af4a0342 | `terms_v2_sha256.txt` 대상이다(WP-G 보고서는 `code_sha256` 목록이라고 적었으나 작업 트리 대조 결과 `terms_v2_sha256.txt`에 있고 `code_sha256_20261119.txt`에는 없다). 판정서 `prereg_pair_arb_20261121.md`는 이 스크립트의 "보수 경계"를 비용 가정으로 참조 | 감사 H14: 지정가 진입은 자기 경로에서 청산하고 원장 청산 뒤 체결도 거래로 센다. 판정 규칙 문자열(RULES)에 `exit_path` 항목이 추가되어 해시가 바뀜 | WP-G |
| `deploy/mh_flowhist_run.sh` | 60b481346676 | 동결 해시표(§1-b 데이터 파이프라인 고정 입력). WP-H1 보고서는 "동결 파일 변경 없음"이라 했으나 이 파일이 목록에 있고 변경됨 | 잠금 디렉터리를 `${V133_LOCK_DIR:-/var/lock}`로. 환경변수가 없으면 동작 불변. 강화된 유닛(`ProtectSystem=strict`, 일반 사용자)이 `/var/lock`에 쓸 수 없어서. 감사 I6 | WP-H1 |

(`panel.py`·`feats.py`·`mhconfig.py`·`paper.py`는 두 목록에 모두 있으므로 2.1 표에 한 번만 적었다.)

### 2.3 변경되지 않은 동결 파일

`src/mh/test_dedup.py`, `src/mh/test_gate_v3.py`, `src/mh/test_terms_v2.py`, `analysis/rr_watch.py`, `analysis/v3_operating_dump.py`, `analysis/rr_replay_dedup.py`, `analysis/v3_spec_ref.py`, `reports/prereg_gate_v3_appendix_20261119.md`, `deploy/mh_flow_symbols.txt`는 기록 해시와 같다(작업 트리가 CRLF라 줄 끝을 정규화해 대조). 12-15 판정기 `analysis/prereg_pair_gate_20261121.py`와 `reports/` 전체도 `987fa95` 대비 변경이 없고, 판정기의 LF 기준 해시는 `prereg_pair_arb_20261121.md` §7의 기록값(`df160c8b…`)과 같다.

### 2.4 `/etc/systemd/system/` 항목 3개

`code_sha256_20261119.txt`는 서버 설치본 3개의 해시를 기록한다. 저장소 쪽 사정:
- `v133-evo-mh-kline-refresh.service`·`.timer`: 저장소의 `systemd/` 사본이 이 브랜치에서 강화로 바뀌었다(각각 +34줄, +2줄). 이 사본으로 설치하면 기록 해시와 달라진다. 이 서비스는 이미 11-19 사전 준비에서 `ExecCondition` 수정으로 한 번 바뀌었다(`terms_v2_prep_deviation_20261119.md`).
- `v133-evo-mh-rr.service.d/10-rr-watch.conf`: 저장소에 사본이 없다. 서버 파일이므로 이 브랜치와 무관하며 대조할 수 없다.

### 2.5 사전등록의 직접 구현 스크립트 중 동결 목록 밖이지만 바뀐 것

`analysis/rr_hold_cf.py`(`prereg_hold_cf_20261120.md`의 구현)는 해시 목록에 없다. 일 블록 t·MDE 키를 추가하는 방식(옛 키는 그대로)으로만 바뀌었다(감사 H15, WP-G).

## 3. 12-15 일회성 판정의 대체

감사 §16은 12-15에 예정된 판정 세 가지와 V3 첫 주 기준선을 적었다. 결정 D1에 따라 옛 파이프라인에서는 돌리지 않는다. 코디네이터 결정(2026-11-22):

| 판정 | 사전등록 | 처리 |
|---|---|---|
| 봉인 H2 구간 1회 개봉 | `prereg_gate_v3.md` §6 | **대체됨(결정 D2).** 봉인 H2 구간은 선택 데이터가 된다. 에폭 1은 배포 시점에 앞으로 열린다(`python -m mh.db epoch-open`): 선택은 그 시각에 끝나고 홀드아웃은 이후 121일, 읽기 예산 B=10(전부 α/10, 널 R=999). 성숙 전에는 읽지 않는다 |
| 페어 17개 판정 | `prereg_pair_arb_20261121.md`(판정기 `analysis/prereg_pair_gate_20261121.py`) | **무효(VOID), 실행하지 않는다.** 사유: ① 판정 창이 배포를 가로질러 `gross_bps`의 의미가 도중에 바뀐다(페어 다리가 호가 체결로 바뀜, 감사 B4), ② 판정기가 `sim_ver`를 구분하지 않는다, ③ 통과 기준(수수료 전 4.0 bps)이 손익분기보다 낮다(감사 J9). 판정기는 수정하지 않는다 |
| 보유 반사실 재검증 | `prereg_hold_cf_20261120.md`(구현 `analysis/rr_hold_cf.py`) | **무효(VOID), 실행하지 않는다.** 사유는 위와 같다(창이 배포를 가로지르고 `sim_ver` 미구분) |
| V3 첫 주 기준선(11-28까지 보존) | 감사 §16 | **에폭 1로 대체됨**(배포 시점부터 앞으로, B=10) |

후속 판정은 배포 뒤 **새 사전등록 파일**로 등록한다. 조건: `sim_ver == 2` 거래만 사용, 창은 배포 시각에서 시작하고 원래 창과 같은 길이, 통과 기준은 **비용 차감 후(순) 기준**(결정 D9 비용 모델 이후 순수익 > 0과 군집 t검정). 시각은 명시적 타임스탬프로 적는다(아래 `TERMS_V2_FREEZE_MS` 참고). 이 후속 사전등록은 아직 작성되지 않았다.

기록된 오류(수정하지 않음): `TERMS_V2_FREEZE_MS`가 문서보다 8시간 이르다(감사 J7). 해시로 동결된 상수라 고치지 않았다. 후속 사전등록은 이 상수에 기대지 않고 명시적 타임스탬프를 쓴다.

## 4. 기존 유전자의 동작 변화

### 4.1 WP-B의 측정값 (합성 데이터 리플레이, 실거래 추정이 아님)

같은 데이터를 각 수정을 켜고 끄거나 옛 트리와 새 트리로 돌린 거래 수다(`scratchpad/measure_b.py`). 실데이터 효과는 서버 원장으로 따로 측정해야 한다.

| 변경 | 측정 대상 | 거래 수 이전 → 이후 |
|---|---|---|
| C9 오래된 투표 재진입 가드 | 피드 쪽 유전자 256개(기본 + V133 조합), 종목 2개, 합성 피드 80분 | 3,071 → 1,416 (−54%) |
| C8 sequence 창을 행 시각으로 | sequence 시드 6개, 같은 데이터 | 3 → 3 (합성 피드에서 거의 발화하지 않아 효과 측정 불가) |
| E2 청산 열 정정(데이터 수정, 소비 코드 불변) | liq_fade 시드, 합성 시장 11시간, 정정 전후 열 | 915 → 909 (거래 쪽이 뒤집히고 수는 거의 불변) |
| 페어 변경 묶음 | 페어 시드 5개, 합성 동조 유니버스 12시간, 옛 트리 대 새 트리 | 557 → 551 |
| C11 NaN disc 피처 | 측정 안 함(`rule_ver` 1 규칙은 전부 퇴출 상태) | — |

보고서는 C9에 대해 코디네이터 메모의 다른 수치(13,029 → 5,305)도 인용하는데, 이는 WP-B 자신의 측정이 아니라 메모의 값이다.

### 4.2 측정값이 없는 변화 (표식 없이 기존 유전자에 적용됨, 모두 비용·엄격도 방향)

WP-B (`strategies`/`vecsig`/`v133_bridge`):
- 페어: 양의 상관 필수, 엣지는 z_exit와 호가 스프레드를 뺀 값(z_exit<0이면 0으로 고정), 비용 하한 24 bps, 다리는 호가 체결, 진입 체결 지연, 한 틱에 통과하는 최선 후보 하나, A-B/B-A 중복 제거.
- 피드 유전자는 이미 거래한 투표에 재진입하지 않음. `v133_swing`은 ATR ≤ 0이면 `atr_min > 0`일 때 진입하지 않음. NaN 피처를 가진 disc 규칙은 신호가 없음.
- 단일 다리 리플레이(전 유전자): 지연 체결, 청산 슬리피지, 깊이 슬리피지, 펀딩(지급분 항상·수취분은 피드 정산일 때만), 10초 후 취소, 유니버스 밖 행은 청산만.
- 벡터 경로 = 스칼라 경로(`vol_ratio` NaN 기본값, `wall_pressure` both 우선순위, `min_agree` 절사 등).
- 피드 `vt` 없는 항목은 옛 해석(−5초 허용) 유지, 옛 이력 줄은 30초 지연 후 읽힘(결정 D5).

WP-A (`arena`): 진입은 신호 다음 유효 행에서 체결, 청산 슬리피지·깊이 영향·펀딩 반영(`net = gross − fee − funding`), 청산 방향 정정으로 청산 유전자 입력의 의미가 뒤집힘(코드는 불변, 입력이 바뀜), 호가 정체·무결성 행 보류, 재시작 시 포지션 복원.

WP-C: 승격·강등·퇴출·챔피언 판단을 `sim_ver` ≥ 2 거래로만 수행(옛 거래는 별도 표시, 합산 안 함), 단타 승격 규칙 전체(§1의 결정서 이후 확정 사항 참고). 합성 측정에서 순수 잡음의 승격 확률은 최악 1.3%(검토 전 12.7%), +60 bps 엣지의 검출력은 72시간 기록 0.20·144시간 기록 0.70~0.95이며 +90 bps는 144시간에서 항상 검출된다. 보유가 짧은 전략은 72시간 기록에서 검출력이 낮아지고, 이는 더 엄격한 가짜 승격률의 대가다. 자식 채택 최소 거래 수와 스윙 홀드아웃 길이도 바뀌었다(max(3, min(10, ceil(2 × 홀드아웃/보유))), 스윙 홀드아웃은 max(4시간, 8 × 중앙값 스윙 보유)이고 기록의 75% 이하). 활성 40개 유지 하한은 제거되었다. 실효 교배 비중은 10~13%.

WP-E (mh, `PANEL_VERSION` 4): 모든 유전자의 백테스트가 움직인다. 원인은 저유동 종목의 더 높은 비용, 드리프트 비용, 참여율 상한, 동결·종결 손실, 평균 순위 동점 처리, F4 펀딩 신호, 현물 데이터가 생기면 두 다리 캐리, 총노출 1x 상한, 최소 주문 필터, 그리고 내부 단면 연산(`rank`/`z`/`lin`/`absorb_1d`)이 시점 기준으로 알려진 집합에서 계산되는 것이다. 패널 버전 1~3의 적합도·SR은 버전 4와 비교하지 않는다. 유전자 키는 정규형으로 계산되며(이미 정규형이면 키 불변), 정규형이 같은 유전자는 같은 키를 받는다.

WP-F (mh 게이트): 승격은 엄격해지기만 한다(`null_p`는 옛 값과 새 값 중 큰 값에 다중성 보정, 홀드아웃 BTC 상관 ≤ 0.30, 캐리 lag-2·스트레스, 장기분산 DSR AND, 합집합 N, 널 보정 필수). 측정치는 보고서에 실데이터 값이 없다.

## 5. 새 sha256 자리표

코디네이터가 커밋 시 채운다. 이 문서는 `reports/`에 해시를 계산해 넣지 않았다.
새 sha256 값은 **커밋된 LF 바이트**에 대해 계산한다. 주의: 작업 트리는 CRLF이고 기록된 해시는 LF 내용에 대한 값이다(작업 트리의 LF 정규화 후 값이 옛 기록과 맞았다). `.gitattributes`가 `eol=lf`를 강제하므로 **커밋되는 LF 바이트**를 기준으로 계산해야 한다.

| 파일 | 목록 | 옛 sha256 (앞 12자) | 새 sha256 |
|---|---|---|---|
| `src/mh/gate_v3.py` | code | dc47e61963cb | `aa9709d33f8b2fd716247105535776184d2fddbe03a10185dddb3ae236a03471` (커밋 de88d82) |
| `src/mh/validate.py` | code | 63daeee2f951 | `c9e09985799581a5857f51d23abac86ccbd7737c4a94b9783002f6c43482f0eb` (커밋 de88d82) |
| `src/mh/db.py` | code | caa96e9d7d27 | `d1710b868fc34b19d7b1002fed60a1e1004c77a8e3de55376743fa14a311501d` (커밋 de88d82) |
| `src/mh/report.py` | code | a9cad0b0975f (기록값. 987fa95의 실제 값은 751f6f3f2a25) | `f0389a47208cc63c0f6d2ee883950feba0894178e21e8322f7ac70df9a97aa9b` (커밋 de88d82) |
| `src/mh/evolve.py` | code | 4e18ff0f7ec6 | `aef85338f146caae79dadbff59487e9ff2269bea46093da4680108a066bda524` (커밋 de88d82) |
| `src/mh/backtest.py` | code | 587e2705a2c6 | `52c9b8788f5bd450e39416510eb387fadcf089418ed753ae69f8714694127dc3` (커밋 de88d82) |
| `src/mh/genome.py` | code | 9835964fa26f | `498ab9862c86ef45ea9f89bc9e62fe819dc2bbf43096ce2bb1e66a7e2cce0e73` (커밋 de88d82) |
| `src/mh/roundrobin.py` | code | 13ccd1fa47d9 | `6c181484c115fbb57ff7f09969e036672a1d99e2a6fd3ec2dbb4623c8f5980d4` (커밋 de88d82) |
| `src/mh/panel.py` | code, terms_v2 | 12f7d2efed73 | `615bc825398903d6bab3d6de3626697a994d74e38ae6e47aa481d122d1669416` (커밋 de88d82) |
| `src/mh/feats.py` | code, terms_v2 | 288b015c2857 | `cf31afb85589c3ddd00c36c45a24342e73fa8bacb0f8fe8c1af57db4e2da46cc` (커밋 de88d82) |
| `src/mh/mhconfig.py` | code, terms_v2 | 90c94c322d69 | `9ddb46813491cbaff69adaa910b2c6fc1ad25c6205735979fcff19cc815c334f` (커밋 de88d82) |
| `src/mh/histfetch.py` | code | 0374a93dc938 | `23e50e26fd79bc5b209d05e901126117da9b8327c02c67a7b7dba6f6770fba8e` (커밋 de88d82) |
| `src/mh/paper.py` | code, terms_v2 | 5ad0c6926cf2 | `a832214f2f503e50ad4376a35abc6ee60bad508b0eba71e53c54dce644c0dbb5` (커밋 de88d82) |
| `analysis/v3_neff_snapshot.py` | code | 0874ebe4121a | `a07a4bc0c6ef3d6c61d2636b3a3c29f7a68b09a52ef0ebfdd031d1a6a761dfe8` (커밋 de88d82) |
| `analysis/v2_gate_baseline.py` | code | 94bfce3e05ec | `cd48be265dcadee2fc7d41a7fb84581088c0568b4583ebc2bb469c891f264cc5` (커밋 de88d82) |
| `src/mh/flowhist.py` | terms_v2 | 1ff6b1e66b35 | `913c00eba1349d73fa93fa7dac1bbfe339e558be59b0b304ae1844ab8373cee4` (커밋 de88d82) |
| `analysis/pair_maker_eval.py` | terms_v2 | 3cf8af4a0342 | `3a484f12dacad50b1d3bdc517bc856bd0db3424a0fd5fea3cf88babe733bf4ae` (커밋 de88d82) |
| `deploy/mh_flowhist_run.sh` | terms_v2 | 60b481346676 | `2fb45dd4b8aa813cb8ba5715bc0e4f5cb3babe474958e74569be3f378f739946` (커밋 de88d82) |
| `/etc/systemd/system/v133-evo-mh-kline-refresh.service` | code | 080cf8b38cd0 (11-19 편차 뒤 서버 값은 5e201b91b09c) | 설치 시 기입 |
| `/etc/systemd/system/v133-evo-mh-kline-refresh.timer` | code | a3366916f47e | 설치 시 기입 |

기입이 끝나면 `ops/verify_hashes.sh --record-accepted --apply`로 승인 기준선을 남기고, 그 뒤에 `v133-evo-verify-hashes.timer`를 켠다(`ops/MIGRATION.md`, `ops/README.md`).

## 6. 변경 이후 관측 기간

- mh: 에폭 1(배포 시각에 열림)이 새 관측 기간의 시작이다. 게이트는 (에폭, 레인, 패널 버전, 게이트 코드 해시)에 맞는 널 보정 기록이 있을 때만 열린다. 그 전에는 승격이 없다.
- 이 문서에 적힌 파일을 다시 수정하면 게이트 해시가 바뀌므로 널 보정을 다시 해야 한다.
- 단타·mh 모두 `sim_ver` 2(또는 `PANEL_VERSION` 4) 이전 기록과 합산하지 않는다.
