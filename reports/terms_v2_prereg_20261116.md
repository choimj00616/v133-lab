# TERMS_V2 사전등록 (2026-11-20 00:00 UTC 동결)

작성 2026-11-16 22:05 KST · 구현 커밋 없음(파일 해시로 고정) · 배포 경로 `/opt/v133_evo/src/mh/`
근거: 2026-11-16 21:00 Opus 토론 합의안 ②, Opus 코드 리뷰(치명 8건 수정 완료).

## 0. 왜 한 번만 동결하는가

V2 는 "정보를 늘리는" 유일한 경로다. 두 번에 나눠 공개하면 분기 경로(forking path)가 두 번
생기고, 같은 예산 비교가 성립하지 않는다. 그래서 정의·코드 해시·평가 규약을 **11-20 이전에**
고정하고, `MH_TERMS=V2` 는 그 시각 이전에 import 되면 **거부**한다(fail closed).

## 1. 고정 해시 (sha256)

### 1-a. 2026-11-16 22:05 KST 최초 배포본 (참고 — 폐기)

| 파일 | sha256 |
|---|---|
| `src/mh/panel.py` | `b9f7c159f94807471fed32abd0deb112656a5de8…` |
| `src/mh/feats.py` | `9c9916a2368b64066becaa1fc819ed68351b0d23…` |
| `src/mh/mhconfig.py` | `bb352390e24e0b15b3fb56da6ab5a0de6c35ed49…` |
| `src/mh/flowhist.py` | `e7e0a6d46462115e8ad69e877881e795ade3c303…` |
| `analysis/pair_maker_eval.py` | `3cf8af4a0342efcfb2f9fe617a5a358ca4edb865…` |

### 1-b. 2026-11-18 개정 = **11-20 동결 대상** (11-17 flow 26h 지연 + 11-18 말단 가짜 봉 가드)

flow 7피처의 공개 지연 결함(§3-1)을 고친 배포본이다. 아래 해시가 11-20 00:00 UTC 동결본이다.

| 파일 | sha256 (전체) | 11-16 대비 |
|---|---|---|
| `src/mh/panel.py` | `12f7d2efed73dbe52648ba3075e8b572fe1f53ec478641e636d7972be1b431cc` | `_flow_arrays` 26h 지연 · `kyle` ffill 한도 24h · **11-18 말단 가짜 봉 trim**(`real_lane_rows`/`_xsrc`) |
| `src/mh/feats.py` | `288b015c2857a4966841c258d16a7c3e6fd80cfd98dc0070bd55fe4b60dfe9fe` | `absorb_1d` 수익률도 같은 지연으로 |
| `src/mh/mhconfig.py` | `90c94c322d69c35b0e753cc0c2b96d8fbeca1975ad00272e5a5a2b1e4bd2b842` | `FLOW_PUBLIC_LAG_HOURS`·`FLOW_LAG_BARS` |
| `src/mh/flowhist.py` | `1ff6b1e66b35214d9b37a93546c1ced474c5f912343d74b75708018da2440ea9` | parquet 원자적 쓰기 |
| `src/mh/paper.py` | `5ad0c6926cf2b76a18a496c0b03b11c2ae95cf3117a532486a3abeebca120643` | flow 커버리지 게이트(고정 60종·절대 0.95)·게놈별 면제·연속성 보류 · **11-18 말단 가짜 봉 이중 가드** |
| `src/mh/test_terms_v2.py` | `985380802393b2c4b26456d668892b811407ebcb369b6dc7d15d6f3fed236700` | 지연·kyle한도·레인별 지연·게이트·absorb 정렬 테스트(9개) |
| `analysis/pair_maker_eval.py` | `3cf8af4a0342efcfb2f9fe617a5a358ca4edb865a34f7fc23d470516984165d8` | 변경 없음 |

데이터 파이프라인 고정 입력(같이 해시를 남긴다):

| 파일 | sha256 |
|---|---|
| `deploy/mh_flow_symbols.txt` (고정 60종, 518B) | `cd9b76fc9fd057c9ad06843cccd126b7ecae66b79745ea3b1cc58af6ed5c9d2a` |
| `deploy/mh_flowhist_run.sh` (러너: flock·--since 10일) | `60b4813466763a1e6f503f195d60b2c4eb48b06483a8011af6411627f735f9ff` |

전체 해시는 서버에서 아래로 재확인한다(§6 활성화 절차에도 같은 명령이 있다).

```bash
cd /opt/v133_evo && sha256sum src/mh/{panel,feats,mhconfig,flowhist,paper,test_terms_v2}.py \
  analysis/pair_maker_eval.py deploy/mh_flow_symbols.txt deploy/mh_flowhist_run.sh
```
동결 후 이 파일들이 바뀌면 V2 결과는 **새 사전등록 없이는 인정하지 않는다.**
(개정 사유·검증: `reports/terms_v2_lag_patch_20261117.md` · `reports/terms_v2_paper_guard_patch_20261118.md`)

## 2. kline_60 보조 5필드 (panel → terminal)

모두 1시간 소스(`kline_60`)에서 레인 바로 집계하며, `bar_end` 까지의 정보만 쓴다.
4h 레인은 G=4 이므로 4h 미만 정보가 처음으로 들어온다. 1h 레인은 G=1(같은 정보, 새 터미널).

| 필드 | 정의 | 비고 |
|---|---|---|
| `clv` | `(close − low) / (high − low) − 0.5` (레인 바의 고저 기준) | 종가 위치값 |
| `ret_1h` → 터미널 `ret_1h_resid` | `ret_1h − β_lane · ret_1h_btc` (β는 레인 바 수익률의 30일 추정) | 마지막 1h 수익률의 BTC 잔차 |
| `turn_hhi` | 직전 24개 1h 회전율의 허핀달 `Σt²/(Σt)²` | 거래 집중도 |
| `prefund_drift` | 직전 3회 펀딩 정산의 "정산 직전 1시간" 로그수익률 평균 (정산 시각은 `searchsorted(grid, ts, "left")`) | PIT, 정산 전 NaN |
| `rsj` | 직전 168개 1h 수익률의 실현 왜도 `(RV₊ − RV₋)/RV` | 점프 비대칭 |

`seas_hod_30d`(같은 시각대 30일 평균)는 **제외**했다. 횡단면 연산이 공통 시각 성분을 지워
거의 0 이 되고, 1d 이상 리밸런싱 북은 보유 중 모든 시각을 거쳐 평균으로 사라진다.

## 3. 공식 체결 아카이브 7피처 (`flowhist` → `data/hist/flow_60/`)

소스: `public.bybit.com/trading/<SYM>/<SYM>YYYY-MM-DD.csv.gz` (공식 체결 프린트).
대상: panel_4h 의 **최근 60일** 유동성 상위 60종(합집합). 원본은 하루치 집계 후 즉시 삭제.

| 필드 | 정의 (1h 봉 단위) |
|---|---|
| `tflow_imb` | `Σ(매수−매도)명목 / Σ명목` |
| `big_imb` | 큰손(그 날 expanding p99 초과) 체결의 `Σ(매수−매도)명목 / Σ명목` |
| `ntr_shock` | `log(체결 수) − 직전 30일 평균` (레인 바 합산 후) |
| `avg_size` | `log(명목/체결 수) − 직전 30일 평균` |
| `vpin_5m` | 봉 안 5분 구간별 `|Σ부호명목| / Σ명목` 의 평균 |
| `kyle_1d` | 그 날 5분 수익률을 5분 부호흐름에 회귀한 기울기 (그 날 마지막 봉에만, 이후 ffill) |
| `absorb_1d` | `cs_rank(1일 순흐름 **비율**) − cs_rank(1일 수익률)` |

**큰손 임계값 PIT 규약(고정)**: 그 날 안에서만 expanding p99. 6시간 버킷 4개로 나눠
버킷 0 은 그 날 첫 30분 p99, 버킷 k≥1 은 앞 버킷들의 p99. 날짜 처리 순서와 무관하게 같은 값이
나오고, 첫 30분 프린트가 없으면 큰손으로 세지 않는다(누출 0, in-sample 최대 30분).

주의: `grossValue` 는 1e8 배 스케일의 정수(비율 피처라 영향 없음). `kyle` 의 ffill 은 그 날
마지막 봉부터 다음 날 마지막 봉까지로 한정된다.

## 3-1. 공개 지연 26시간 규약 (2026-11-17 개정 · 동결 대상)

위 표의 값 정의는 **봉 기준** 그대로이고, 실제 사용 시점만 26시간 뒤로 민다.

**실측 근거**(2026-11-16·17 `public.bybit.com` HEAD):

| 파일 | last-modified |
|---|---|
| `BTCUSDT2026-11-15.csv.gz` | 2026-11-16 01:10 UTC |
| `BTCUSDT2026-11-16.csv.gz` | 2026-11-17 01:09 UTC |

하루치 파일이 **다음 날 01:09~01:10 UTC** 에 올라온다. `flowhist` 타이머는 02:25 UTC 에 그 파일을 받으므로,
그 날 **첫 1h 봉(01:00 UTC 종료)** 의 값은 **25.4시간** 뒤에야 쓸 수 있다(01:00 → 다음날 02:25). 이것이 최악값이다.
(4h 레인은 같은 파일이라 창의 첫 봉 기준 22.4h, 1d 레인은 2.4h 면 충분하다 — 아래 올림 규칙은 그보다 보수적이다.)

**규약**
- flow 7필드는 **봉 종료 + 26시간** 이후에만 사용한다(25.4h 실측 + 여유).
- 구현: `panel._flow_arrays` 는 바 t 의 값을 **'봉 종료 − LAG' 에 끝나는 같은 G봉 창**으로 계산한다
  (정의·창 길이 불변, 기준 시점만 과거로). `FLOW_LAG_BARS = ceil(26h / 봉 길이)`:
  **1h 26봉 · 4h 7봉(=28h) · 1d 2봉(=48h)**. 창은 언제나 G개 소스봉이라 "반쪽 창"은 생기지 않고,
  올림의 실제 효과는 **창을 레인 바 경계에 정렬**시키는 것이다(1d 는 24h 면 충분하지만 계약을 한 값으로
  유지하려고 2봉=48h 로 둔다 — 보수적이며 누출 위험이 없다).
- `flowhist` 타이머는 `11:25/19:25 KST`(= `02:25/10:25 UTC`)에 **전일 파일**을 받는다 → 26h 는 항상 충족.
- **꼬리(최신 바)는 NaN 이 아니라 "공개된 가장 최근 창"의 값**(스테일)이다. 백테스트와 전진 페이퍼가
  같은 값을 본다(수정 전에는 백테스트가 25h 뒤 정보를 쓰고 페이퍼는 NaN 을 `INSERT OR IGNORE` 로 굳혔다).
- `paper.py` 는 flow 커버리지가 **사전등록 고정 60종 기준 0.95 미만**인 봉, 또는 net/cost/turn 이
  비유한인 봉에서 **원장 쓰기를 멈춘다**(그 뒤 봉도 쓰지 않아 `MAX(ts)` 가 넘어가지 않게 한다 →
  다음 실행에서 재개). 커버리지를 패널 전체 N 대비로 재면 정상값이 0.16 이라 결측을 통과시키고,
  장애가 길면 기준값이 내려가 게이트가 스스로 열리므로(2026-11-17 Opus 2차 N2) **절대 기준**을 쓴다.
  flow 7터미널을 참조하지 않는 게놈(캐리 등)은 게이트를 면제한다. V2 인데 `f_ntr` 이 없으면 전부 막는다.
  `backtest.target_weights` 가 NaN 을 `nan_to_num` 으로 지우기 때문에 "NaN 행"이 아니라
  "피처가 빈 채 계산된 정상값 행"이 굳는 것이 실제 위험이고, 그래서 isfinite 가 아니라 커버리지로 본다.
  상태 파일에 `flow_cover_ref`(V1 은 null)·`flow_bars_ok`·`stalled_since` 를 남긴다.
- `kyle` 의 ffill 은 **24봉(1일) 한도**다(`kyle_1d` 는 그 날 마지막 봉에서 다음 날 마지막 봉까지만 유효).

**검증**(2026-11-17 22:40 KST)
- `mh.test_terms_v2` **9/9** (MH_TF=4h·1h·1d 각각) — 4h 레인 모형에서 ①창 합산 정의 유지 ②미공개 구간 NaN ③꼬리 비-NaN
  ④최신 원자료 행을 바꿔도 패널 값 불변(PIT).
- 실데이터: BTCUSDT 1h 51,513봉 → 4h 12,878바. 마지막 바(2026-11-17 08:00 UTC) `f_ntr` 382,854 =
  원자료 2026-11-16 00:00~04:00 UTC 창 합과 완전 일치. 꼬리 6바 전부 유한.
  원자료를 11-16 01:00 / 11-14 01:00 / 11-07 01:00 까지로 잘라 재계산했을 때 `자른 시점 − 28h` 이전
  패널 값 **전부 동일**(달라진 첫 바는 각각 11-17 08:00 / 11-15 08:00 / 11-08 08:00).

## 4. 비교 프로토콜 (동결 후 집행)

1. **11-20 09:00 KST**(= 11-20 00:00 UTC)에 `MH_TERMS=V2` 로 4h·1h 레인을 가동한다.
   V1 결과는 그대로 보존하고, 두 버전을 **같은 평가 예산**(EVAL_BUDGET·시간·유니버스)으로 돌린다.
2. 판정 지표: 선택 SR(`sr`), 홀드아웃 SR(`ho_sr`), DSR, 홀드아웃 수익률. **음성도 결과로 인정한다.**
3. 전역 N(`trial_ledger`)은 리셋하지 않는다. `gate_log.detail.terms` 에 버전이 남는다.
4. 게이트 상수(`PROMOTE_*`)와 원장·승격의 공식 비용(테커 기준)은 **바꾸지 않는다**.
5. V1 프로세스(mh-paper, report)가 V2 게놈을 만나면 터미널 KeyError 가 날 수 있으므로,
   버전은 유닛 환경변수로 분리하고 패널 캐시도 `panel_<lane>_v2.npz` 로 분리한다.
6. IC 감쇠(1h·4h·1d·3d)는 선택 구간에서 한 번만 계산하고, 용도는 레인 배정 결정뿐이다
   (터미널 탈락에 쓰지 않는다).

## 5. 배제·한계 (미리 적는다)

- 체결 아카이브 커버리지: 백필은 최신일부터 역순으로 진행하며 예산(450GB·3.5시간)까지 받는다.
  2023-01 까지 못 미치면 **커버된 구간만** V2 평가에 쓴다(구간은 리포트에 명시).
- 종목 선택은 최근 60일 유동성 기준이라 과거 시점에는 선택 편향이 있다(패널의 survivorship
  caveat 과 같은 성격).
- 4h 패널 소스는 `kline_60` 을 유지한다(`kline_5` 는 424종 vs 821종 → 커버리지·생존편향).
  5m 해상도가 필요한 `jump/BV` 계열은 PIT 유니버스의 95% 이상이 5m 를 가질 때까지 미룬다.
- 5m·15m 는 **GP 레인에서 제외**하고 실행 타이밍 오버레이로만 쓴다(`mh/overlay.py`).
  사전 등록 IC 감쇠에서 `IC(1h)/IC(4h) > 2` 이고 `IC(4h) ≈ 0` 인 정보가 확인되면, 그때만
  5m 를 진입 타이밍 오버레이로 확장한다(GP 레인으로 되살리지는 않는다).

## 6. 활성화 (11-20)

```bash
# 0) 해시 대조 (동결본과 일치해야 한다) — 불일치면 중단
cd /opt/v133_evo && sha256sum -c /opt/v133_evo/reports/terms_v2_sha256.txt
# 1) 사전 점검 (동결 확인)
MH_TERMS=V2 /opt/v133_evo/venv/bin/python -c "import mh.mhconfig as C; print(C.TERMS_VERSION)"
# 2) 패널 1회 빌드 (4h / 1h)  — V1 캐시는 건드리지 않는다
cd /opt/v133_evo/src && MH_TF=4h MH_TERMS=V2 ../venv/bin/python -m mh.panel
cd /opt/v133_evo/src && MH_TF=1h MH_TERMS=V2 ../venv/bin/python -m mh.panel
# 3) flow 꼬리 점검 (V2 패널을 만든 직후): 고정 60종 인덱스에서 최신 바 f_ntr 유한 비율 = 1.0
cd /opt/v133_evo/src && MH_TERMS=V2 MH_TF=4h /opt/v133_evo/venv/bin/python -c "import numpy as np, mh.panel as P; p=P.load(); w={x.strip() for x in open('/opt/v133_evo/deploy/mh_flow_symbols.txt').read().replace(chr(10),',').split(',') if x.strip()}; i=[j for j,s in enumerate(p.symbols) if s in w]; print('flow symbols', len(i), 'tail finite', float(np.isfinite(p.a['f_ntr'][-1][i]).mean()))"
# 4) V2 는 **반드시 별도 유닛·MH_DB·MH_STATE_DIR·paper 인스턴스**로 띄운다 (선택 아님)
```
**4)단계가 필수인 이유**: `genomes` 테이블에는 terms 컬럼이 없고 paper 는 레인으로만 게놈을 고른다.
그래서 V2 엘리트가 `paper=1` 이 되면 **V1 paper 프로세스가 그 게놈을 계산**하게 되고, V2 터미널이 V1
레지스트리에 없어 `KeyError` → `log.error` 만 남기고 건너뛰어 **V2 전진 기록이 조용히 0건**이 된다.
V1·V2 유닛이 같은 원장을 쓰면 이 혼선이 반드시 생긴다.
주의: 11-17 개정 이후 `panel_<lane>_v2.npz` 캐시가 이미 있으면 **지우고 다시 만든다**(현재 없음).
지연 패치 전에 만든 V2 패널은 flow 7필드가 26h 앞당겨져 있다.
