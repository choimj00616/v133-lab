# 5-TF 대규모 연구실 1단계 구축 보고 (2026-11-16)

- 작업: `handoffs/🚀-5-tf-대규모-연구실-1단계-구축-백필` (설계서 `5tf_research_lab_design.md` 기반)
- 서버: Vultr 32GB `research-host` (`/opt/v133_evo`)
- 원칙: 상시 서비스(arena/collector/feedrec/v133feeder/dashboard/l2rec/comms/claude-remote) 무재시작, 실계좌 주문 없음, 공개 API만 사용

## 1. 무엇이 배포됐나

| 항목 | 내용 |
|---|---|
| 레인 | `1d · 4h · 1h · 15m · 5m` (환경변수 `MH_TF`, 미지정 = 4h) |
| 스케줄 | `v133-evo-mh-rr.timer` (매시 :10·:40, 30분 슬롯) → `mh.roundrobin --slot 1680` |
| 러너 | 슬롯 안에서 레인 사이클을 연속 실행(서브프로세스, `flock` 1개 제한, 슬롯 초과 시 프로세스그룹 킬) |
| 가중 배분 | 4h 14 · 1h 14 · 15m 10 · 1d 5 · 5m 5 (48슬롯/일) |
| 메모리 | 유닛 `MemoryHigh=19G`, `MemoryMax=21G`, `MemorySwapMax=1G`, `Nice=10` |
| 백필 | `kline_5`·`kline_15` (전체 크립토 무기한 516종, 전 기간, 공개 kline API) |
| 아카이브 | `trial_ledger`(N 보존) · `keys_seen`(키 영구) · 슬림 f1 행 · 7일 프루닝 · 레인 컬럼 |
| 검증 | 4h 상수 동결(비트동일성), 1h 이하 일별 SR/DSR, `exec_lag=2` 강건성, 귀무 fail-closed, H2 ms 봉인 |

## 2. 코드 변경 요약

- `mhconfig.py`: `LANES` 표(봉 길이·평가창·유니버스·워커·예산·캐시·캐리/ML 허용), 모든 창을 `bars(시간)`/`bars_days(일)`로 유도. 4h는 `bars(1680)=420`, `bars(2160)=540`, `SHIFT_LO/HI=540/3285`, `NOVELTY_MIN_OVERLAP=1000`, `HOLD_BARS=720`으로 종전 정수와 완전 일치.
- `panel.py`: 레인 그리드 일반화(소스 = `kline_5`/`kline_15`/`kline_60`, 상위 TF는 집계), 실행 지연 `EXEC_MS`(봉 ≥1h → 1시간, 5m/15m → 1봉), 월 단위 앵커 창, 2패스 빌드(턴오버로 랭크 → 컬럼 선택 → 필드 생성)로 5m 피크 메모리 절감.
- `feats.py`: 터미널 이름은 유지하되 창을 시간 기반으로 변환(`ret_180` = 모든 레인에서 30일).
- `backtest.py`: `ret_unit`(1h 이하 일별 합), `exec_lag`, 레인별 볼타깃/게이트 창, ML 재학습 하한(4h=360봉 동결).
- `validate.py`: `WARM`/`HOLD_BARS`/shift-null(일 단위, 부족 시 fail-closed), `h2_index`(ms 기준·실행지연 반영), 게이트에 `exec_lag=2` 감쇠 조건 추가, `var_sr` 없으면 fail-closed.
- `genome.py`: `BOOK_SPACE`(rebal 4h·8h·1d·3d)·`HOLD_SPACE`·ML 창을 레인 봉으로, 15m/5m은 캐리·ML 금지, 키에 레인 접두(4h 제외) → 기존 4h 키 불변.
- `db.py`: `trial_ledger`/`keys_seen`/`lane` 컬럼 마이그레이션(기존 51,034키·N 백필), `trial_stats(N 전역, var_sr 레인별)`.
- `evolve.py`: 레인별 부모·서로게이트·게이트·논문 플래그 격리, 일별 시리즈는 **UTC 절대일** 인덱스, 슬림 f1 저장, 프루닝.
- `roundrobin.py`(신규): 가중 휠, 슬롯 예산, `flock`, 서브프로세스 타임아웃/킬.
- `histfetch.py`: `--intervals 5,15`, `--pit-union`, `--no-refresh`, `MH_RL_PER_SEC`.

## 3. Opus 검증 (`claude --model opus`, 29개 지적)

전체 diff(1,797줄)를 Opus에 제출해 29개 지적을 받았고, 아래를 **배포 전에 수정**했습니다.

| # | 지적 | 조치 |
|---|---|---|
| A1 | `D.elites()` 레인 미필터 → 다른 레인 부모 교배 | `lane=C.LANE` 필터 |
| A2 | 서로게이트 학습행 레인 미필터 | `AND lane=?` |
| A3 | paper 플래그 초기화가 전 레인 대상 | `AND lane=?` |
| A4 | `paper.py`가 전 레인 추적을 4h 패널에 재생 | `lane=?` 필터(4h 전용, 다른 레인은 추후 유닛 분리) |
| A5 | ledger N이 f2를 중복 계수 | `n_trials = n1`(평가된 키 수) |
| A6 | var_sr을 다른 레인에서 차용(단위 불일치) | 차용 제거, 부족 시 게이트 fail-closed |
| A7 | `keys_seen` 미백필 → 프루닝 후 키 부활 | 마이그레이션에서 전량 백필 |
| A8 | var_sr이 7일 생존 행에서만 추정 | `trial_ledger`에 n2·Σsr·Σsr² 누적 |
| A10 | ML 재학습 하한이 4h 거동 변경 | 4h 360봉 동결, 타 레인 15일 |
| B11 | 창 이동으로 패널 인덱스가 매번 달라짐 | 월 단위 앵커 + 시리즈를 UTC 절대일로 저장 |
| B13 | 5m 유니버스 상한이 패널과 불일치 | `univ` 상한을 `UNIVERSE_TOP`으로, 5m 50 |
| B16 | H2 경계에서 1시간 누출 | `h2_index`가 `H2_START - EXEC_MS` 이전 봉까지만 |
| C17 | 5m 패널 빌드 피크 9GB | 2패스 + 상주율 25% 컬럼 압축(설계 §12-3 C안) |
| C18 | 5m 워커 메모리 | 5m 워커 6·캐시 0.4GB, 유닛 `MemoryHigh=19G` |
| C19 | `keys_seen`에 미평가 키까지 저장 | 평가된 키(res1)만 기록 |
| D21 | 첫 실행이 데이터 삭제 | DB 백업(`db/mh_<ts>.sqlite`) + keys_seen 백필 후 가동 |
| D22 | 타이머 교체 중 코드 혼합 | 타이머 정지 → 사이클 종료 대기 → 백업 → 복사 → 테스트 → 기동 |
| D23 | 러너 중복 실행/무제한 | `flock` + 서브프로세스 타임아웃·프로세스그룹 킬 |
| D24 | 상태/리포트 레인 혼동 | `mh_status_<lane>.json` 병행 기록, 리포트 연율화 분리 |
| E26 | 캐리 ts_ewm·rebal 공간이 4h에서 변경 | 원래 집합으로 복원 |
| E27 | 캐리 시드 univ 150→100 | 복원 |
| 29 | 소스 파일 끝에 붙은 `RC= 0` | 전량 제거 |

남긴 지적(설계상 의도): `GATE_LIMIT=3`(하루 144건)은 귀무 p를 시도 수로 보정하지 않는 대신 시도율을 상한으로 고정하는 설계 결정이며, 4h 아카이브 연속성을 위해 4h 상수는 동결했습니다.

## 4. 실측 (2026-11-16)

| 레인 | 패널 | 1사이클 실적(2026-11-16 저녁) | 빌드 | 피크 메모리 |
|---|---|---|---|---|
| 4h | T=12,872 · N=496 (동결) | stage1 3,917 + stage2 1,370 · 엘리트 92 · 1,132초 | (캐시) | 10.2GB(슬롯 피크) |
| 1h | T=51,490 · N=174 (상주율 25% 압축) | stage1 366 + stage2 130 · 엘리트 123 · 416초(단축 슬롯) | 58초/1.8GB | 10.3GB |
| 15m | T=106,699 · N=116 (상주율 10% 압축) | stage1 예산 500 · 20:40 슬롯 | 107초/3.2GB | 관측 중 |
| 1d | T≈2,144 · N≈? | 21:10 슬롯 | 수 초 | — |
| 5m | T=214,712 · N=67 (상주율 15% 압축) | 첫 사이클(부분 데이터 N=70): stage1 433 + stage2 159 · 엘리트 147 · 740초 | 207초/6.0GB | 슬롯 피크 9.9GB |

- 슬롯 1(20:10): 4h 1,134초 + 1h 416초 = **가동률 92.3%**, cgroup 피크 10.2GB
- 슬롯 2(20:40): 15m 443초 + 1d 352초 + 5m 740초 = **가동률 91.5%**, cgroup 피크 9.9GB
- 슬롯 3(21:10): 4h 1,343초 = 가동률 80.0%(다음 사이클 최소 길이 700초 미달로 종료)
- 슬롯 4(21:40): 1h 1,445초(eval1 1,393 · eval2 486 · 엘리트 148 · 게이트 3) = 가동률 86.1%, cgroup 피크 12.4GB
- mh-paper(22:07, 신코드 첫 실행): 추적 20(4h 레인만) · 20봉 추가 · 55초 · 오류 0 (레인 필터 정상)
- 전 슬롯 `memory.events`: `high 0`, `max 0`, `oom_kill 0` — 스로틀·OOM 없음

### 백필 결과 (완료 21:43)

| TF | 종목 | 행수 | 디스크 | 소요 | 검증 |
|---|---:|---:|---:|---|---|
| 5m | 515 파일(516종) | **134,934,869봉** | 3.8GB | 157분 | 5m→1h 재집계: open 오차 0, high/low/close 최대상대 5.4e-4, 거래량 1.3e-5 |
| 15m | 516 | **29,691,649봉** | 1.6GB | 26분 | 15m→1h 동일 감사 통과 |

- 실패 0, `state=ok`, 전역 18 req/s 스로틀(레이트리밋 276회 재시도 흡수).
- 백필 중 `MemoryMax` 6G→12G 상향(재시작 없음, OOM 이벤트 0).

- 4h 비트동일성: 재빌드 패널이 기존 `panel_4h.npz`와 **ts·close·xpx·xret·fund·turnover·rv 전부 배열 동일**(테스트 통과).
- 백필: 15m 완료(전 종목), 5m 진행 중. 상세는 아래 절.
- 아카이브: 마이그레이션 시점 N=51,034(레인 4h), var_sr=1.995e-4, keys_seen=51,034.

## 5. 운영

```
systemctl status v133-evo-mh-rr.timer          # 30분 슬롯
tail -f /opt/v133_evo/logs/mh_rr.err           # 슬롯 로그
cat state/mh_lane_rr.json                      # 휠 위치·레인별 실행 수
cat state/mh_status_<lane>.json                # 레인별 마지막 사이클
systemctl show -p MemoryPeak v133-evo-mh-rr.service
```

- 백필은 `histfetch --intervals 15,5 --all-crypto --no-refresh`(재개 가능). 5m 완료 후 `kline_5` 전 종목 수집.
- 5m/15m 레인 첫 사이클에서 패널이 자동 생성되며(`panel_<tf>.npz`), 창은 `MH_WINDOW_MONTHS_15M`(기본 36)·`MH_WINDOW_MONTHS_5M`(기본 24)로 재수집 없이 넓힐 수 있음.
- 축소 게이트(설계 §9): `memory.peak > 16GB` → 레인 워커 2개 감축, stage1 < 600(5m)/1,000(15m) → 해당 레인 정지.

## 6. 남은 작업 (2단계)

1. **5m 레인 전 패널 사이클**: 백필 완료 후 `panel_5m.npz`를 67컬럼으로 재생성함(완료). 자연 스케줄상 다음 5m 슬롯은 휠 pos=14.
2. **레인별 paper 유닛**: 현재 `mh-paper`는 4h 레인만 추적(레인 필터). 1h/15m/5m 섀도우는 `MH_TF`별 유닛 분리 필요.
3. **오버레이 레인**: 설계 §5-1의 `mh/overlay.py`(타이밍 플라시보 R=200)는 1단계 범위 밖. 15m/5m은 현재 GP 단타 논리로만 진화.
4. **메모리·격자 재조정**: 현재 병목은 메모리가 아니라 **CPU 8코어**다(슬롯 피크 9.9~12.4GB / 한도 19GB, `memory.events` 스로틀 0). 따라서 RAM 한도를 더 올려도 처리량은 늘지 않는다. 처리량을 더 올리려면 ①워커를 늘릴 코어 ②5m/15m 평가창 확대(비용 선형 증가) 중 선택이 필요하다.
5. **mh_status.json**: 대시보드 호환을 위해 마지막 사이클 값을 유지 중(레인 구분은 `lane` 필드와 `mh_status_<lane>.json`).

## 7. 산출물

| 경로 | 내용 |
|---|---|
| `reports/5tf_stage1_report.md` | 이 문서 |
| `reports/opus_5tf_review_20261116.md` | Opus 리뷰 29건 처분 표 |
| `staging/5tf/src/mh/` | 배포본과 동일한 스테이징(테스트 실행 경로) |
| `staging/5tf/deploy_5tf.sh` | 배포 스크립트(백업→복사→컴파일→테스트→마이그레이션→유닛) |
| `staging/5tf/units/` | `v133-evo-mh-rr.service`·`.timer` |
| `backup/5tf_20261116_1958/mh_src` | 교체 전 코드 스냅샷 |
| `db/mh_20261116_1958.sqlite` | 교체 전 DB 백업 |

## 8. 동시 진행된 다른 세션의 변경 (2026-11-16 21:57)

같은 서버에서 21:00 Opus 토론 라운드(Claude 세션, comms 잠금 22:02 해제)가 이 1단계 위에 **2단계 성격의 확장**을 21:57에 배포했습니다. 충돌이 아니라 상위 호환이며, 1단계 불변식은 그대로 유지됩니다.

- **레인 재편**: 15m/5m의 GP 슬롯을 가중 0으로 내리고(설계 §2의 "15m/5m은 오버레이 전용" 원칙), `mh/overlay.py`가 **4h 북의 실행 타이밍 오버레이**로 5m/15m을 사용(가중 2+2). 새 가중: 4h 20 · 1h 20 · 1d 8 · ovl15m 2 · ovl5m 2.
- **TERMS_V2**: kline_60 보조 5필드 + 공식 체결 아카이브 7필드(11-20 00:00 UTC 동결, 그 전 `MH_TERMS=V2` 거부). 체결 아카이브 백필 `mh.flowhist`(60종·2023~, 450GB/3.5h 예산) 가동 중.
- 확인: 이 문서의 1단계 산출물(LANES 예산·CELL_BUDGET·DAILY_SR·GATE_LIMIT=3·ledger·백필 데이터)은 **모두 그대로**이며, 재검증에서 `test_lanes`(4h·1h) 0 failures, `test_mh` 0 failures, 4h 비트동일성 통과.
- ⚠️ `staging/5tf/src/mh/`는 1단계 스냅샷으로 **더 이상 최신이 아니다**. 이 스테이징으로 재배포하면 오버레이·TERMS_V2 작업이 되돌아가므로, 운영 기준은 항상 `/opt/v133_evo/src/mh`(현재 21:57 버전)다.
