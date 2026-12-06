# TERMS_V2 flow 7피처 26h 공개 지연 패치 — 변경·검증 보고 (2026-11-17)

작성 2026-11-17 22:40 KST · 서버 `/opt/v133_evo` · 배포 경로 `src/mh/`, `deploy/`
근거: 2026-11-17 21:00 Opus 토론 §7 + 사용자 승인(21:31) + **Opus 코드 검증 2턴**(1차 조건부 승인 → 치명 3건 수정 → 2차 조건부 승인 → N1·N2 수정)
사전등록: `reports/terms_v2_prereg_20261116.md` §1-b·§3-1 (11-20 00:00 UTC 동결 대상), 해시 목록 `reports/terms_v2_sha256.txt`

## 1. 왜

`data/hist/flow_60/*.parquet`(1h 집계)의 원자료는 `public.bybit.com` **일별** 파일이고, 그 파일은
**다음 날 01:09~01:10 UTC** 에 올라온다. 이전 `panel.py:_flow_arrays` 는 flow 를 봉 종료 시각에 그대로 붙여
백테스트가 25시간 뒤 정보를 쓰고(낙관), 전진 퍼이퍼는 결정 시점에 그 값이 없어 피처가 빈 채 계산됐다.

## 2. 바꾼 것 (최종 배포본)

| 파일 | 변경 |
|---|---|
| `src/mh/mhconfig.py` | `FLOW_PUBLIC_LAG_HOURS = 26.0`, `FLOW_LAG_BARS = ceil(26h / 봉 길이)` (1h 26 · 4h 7 · 1d 2) |
| `src/mh/panel.py` | `_flow_arrays`: 창 기준점을 `bar_pos` → `bar_pos − FLOW_LAG_BARS·G`. 창 길이·합산·`f_vpin` 분모는 그대로. **꼬리(최신 바)는 NaN 이 아니라 "공개된 가장 최근 창" 값**. `kyle` ffill 은 `limit=24`(1일) |
| `src/mh/feats.py` | `absorb_1d`: 수익률 창도 `shift(..., FLOW_LAG_BARS)` — 흐름과 같은 시점 |
| `src/mh/paper.py` | flow 커버리지 게이트: **고정 60종 기준 0.95**(절대), 미달·비유한 봉에서 **원장 쓰기 중단**(연속성 유지 → 다음 실행 재개), flow 터미널을 안 쓰는 게놈(캐리)은 면제, V2 인데 `f_ntr` 이 없으면 fail-closed. 상태에 `flow_cover_ref`(V1 null)·`flow_bars_ok`·`stalled_since` |
| `src/mh/flowhist.py` | parquet 을 `tmp` + `os.replace` 로 원자적 교체 |
| `src/mh/test_terms_v2.py` | 지연·창 합산·커버리지·꼬리 비-NaN·kyle 한도·**레인별 지연 서브프로세스 검사**·**게이트**·**absorb 정렬** = 9개 |
| `deploy/mh_flowhist_run.sh/.txt` | 고정 60종 러너(flock·`--since` 10일·`--workers 4 --budget-gb 20 --max-seconds 1500`) |
| `/etc/systemd/system/v133-evo-mh-flowhist.{service,timer}` | `OnCalendar=11,19:25 Asia/Seoul`, Nice 19, CPUWeight 25, MemoryMax 6G, TimeoutStartSec 1800 |
| `reports/terms_v2_prereg_20261116.md` | §1-b(해시 7+2), §3-1(지연 규약·게이트), §6(해시 대조·꼬리 점검·V2 별도 유닛 필수) |

`TERMS_V2` 는 **활성화하지 않았다**(fail-closed 유지, 11-20 09:00 예약 그대로).

## 3. 검증

- 단위테스트: `mh.test_terms_v2` **9/9** × (MH_TF=4h·1h·1d) · `mh.test_mh` **21/21 failures 0** · `mh.test_lanes` **13 ok / 0 fail**(skips 5).
  (`MH_TF=1h` 의 test_mh 4건 실패는 **패치 전 백업 코드에서도 동일 재현** → 선행 결함, 이번 변경과 무관.)
- 실데이터: BTCUSDT 4h 12,878바에서 마지막 바(2026-11-17 08:00 UTC) `f_ntr` 382,854 = 원자료
  2026-11-16 00:00~04:00 UTC 창 합과 **완전 일치**. 꼬리 6바 전부 유한. 원자료를 11-16 / 11-14 / 11-07
  01:00 UTC 까지로 잘라 재계산해도 `자른 시점 − 28h` 이전 값 **전부 동일**.
- `paper.flow_coverage`: V1 면제(ref null) · 정상 1.0 통과 · 60종 중 2종 결측(0.90) → 전부 차단 ·
  flow 전멸 → fail-closed · V2 인데 필드 없음 → 차단 · 캐리 게놈 면제 (모두 테스트에 포함).
- Opus 1차(조건부 승인) 지적 → 수정: C1(papaer 가드 실효성)→커버리지 게이트, C2(`absorb_1d` 시점)→shift, C3(`kyle` 무제한 ffill)→limit=24.
- Opus 2차(조건부 승인) 지적 → 수정: **N1** V2 paper/게놈 TERMS 혼선 → §6 에 "V2 는 별도 유닛·DB·상태·paper 인스턴스 필수" 명시,
  **N2** 커버리지가 부분 결측을 통과하고 장애가 길면 스스로 열림 → 고정 60종·절대 0.95·fail-closed. 권고(테스트 보강·V1 ref null·§6 1)단계 `cd src`)도 반영.
- 서비스: 8개 상시 서비스 전부 `NRestarts=0`·active, `v133-evo-arena` ActiveEnterTimestamp **2026-11-15 14:33** 유지(재시작 0회). 실주문 0건.
- flowhist: 타이머 enabled+active(다음 11-18 11:25 KST), 유닛 수동 1회 `Result=success`, 공백(11-16 UTC) 60종 0.55GB 12초 errors 0 → **60파일 최신 봉 2026-11-17 00:00 UTC**.

## 4. 남은 선행조건 (11-20 동결 전)

1. flowhist 가 **jobs>0 으로 2회 이상 실수신**(11-18·11-19 11:25 KST) + `.tmp` 잔여물 0 확인.
2. 60종 × 여러 날 아카이브 공개 시각 재확인(25.4h 가정) — 현재 BTC 2일치 근거.
3. `stalled_since`·`flow_cover_ref` 를 mh 리포트가 표시하도록 소비처 연결(현재 상태 파일에만 기록).
4. 11-19 03:00~05:30 금지 구간 회피, 11-19 04:00 아레나 재시작 예약과 충돌 없음.
