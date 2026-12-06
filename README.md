# V133 Lab — automated strategy research on crypto and US equities (100% paper)

## Overview (English)

V133 Lab automates the part of quantitative research that is usually done by hand and then quietly over-fitted: candidate
generation, walk-forward validation, promotion and retirement, and the bookkeeping that keeps an honest record of how
many hypotheses were actually tried.

- **Paper only.** There is no order code and no exchange credential anywhere in this repository. Prices come from public
  sources (Bybit public WebSocket/REST and official trade archives, Yahoo/SEC data) and every fill is simulated at a
  modelled cost (fees, slippage, funding).
- **Look-ahead is tested, not promised.** Point-in-time universes (a delisted name stays in history until its last bar),
  shift tests on every signal and on the backtest core, and cost models fixed before a run starts.
- **Windows are enforced by code.** Research code can reach validation or sealed data only through `lab/ledger.py`,
  which charges each read against a pre-registered budget, refuses when the budget is spent, and hash-chains the record
  so the count cannot be rewritten afterwards.
- **Multiple testing is priced in.** Newey–West t statistics over time clusters, BH-FDR across the whole candidate
  population, deflated Sharpe, time-shift null benchmarks, and promotion/retirement rules written down before results.
- **Size.** ~111k lines of Python in 279 modules, 80 offline test modules (`unittest`, no pytest needed), and the research
  reports under `reports/` (332 entries, about 260 distinct run outputs), failures included.

Nothing here is financial advice, and nothing here trades. The useful output is the method: a reproducible record of
what was tried, what failed, and what survived a gate that was fixed in advance.

> **Snapshot note.** This repository is a sanitized export of the author's private working repository (exported
> 2026-12-07). Server addresses, personal identifiers and deployment scripts were removed; the reports under `reports/`
> are kept as originally written (a few were edited where they contained a server address or the author's name).
> Two limits are worth knowing: some modules import `ind_local` from a private live-engine repository that is not
> published here, so those code paths will not run on their own; and the `reports/*_sha256.txt` pin lists were taken at
> earlier commits, so `sha256sum -c` fails for files that changed afterwards (the seven per-report `.sha256` sidecars
> verify). Korean is the author's working language, so most documents below are in Korean.

---

## V133 EVO — 자동진화 페이퍼 트레이딩 연구 환경 (한국어)

대시보드는 `127.0.0.1:8080`(서버 안쪽만)에서 뜨고, 비루프백 바인드는 자격 증명(`DASHBOARD_USER`/`DASHBOARD_PASSWORD`) 없이는 시작을 거부합니다.

**실계좌 주문은 어디에도 없습니다.** Bybit API 키를 쓰지 않고 공개 WebSocket/REST 시세만 사용하며,
모든 매매는 가상 체결(paper)입니다. 이 시스템은 "실행"이 아니라 "연구"를 자동화합니다.

## 구조 (2026-11-14 확장: 50종목 · 전략 풀 · V133 동시진입 조합 — 현재 값은 아래 「2026-11-22 업그레이드 이후 시스템」이 기준)

| 계층 | 파일 | systemd 유닛 | 하는 일 |
|---|---|---|---|
| L1 수집 | `src/collector.py` | `v133-evo-collector.service` | **50개** USDT 무기한 2초 스냅샷. 호가불균형(L1/L5/L25), 테이커 델타, OI 변화, 펀딩, 청산, BTC 리드-래그. parquet |
| L2 아레나 | `src/arena.py` | `v133-evo-arena.service` | **최대 20,000개**(`config.MAX_LIVE_STRATEGIES`) 전략 동시 페이퍼 매매(기본 시드 120 + V133 조합 시드 197 + 신규 5대 축 시드 41 + 진화 후보. 2026-11-21 감사 시점의 실제 풀은 후보 17·활성 0). 단일 종목은 왕복 수수료 11 bps + 슬리피지(진입·청산 각 최소 1 bps, 깊이 영향 가산), 페어는 양다리 24 bps 차감. 진입은 신호 다음 유효 행에서 체결(지연 체결), 열린 포지션은 `state/arena_positions.json`으로 재시작 후 복원. SQLite 기록(`trades.sim_ver` 2) |
| L3 진화 | `src/evolve.py` | `v133-evo-evolve.timer` (원래 **2시간마다 00/02/…/22 KST**, 2026-11-15 이후 비활성) | 8코어 병렬 채점·LightGBM 메타필터(그림자)·승격/강등/퇴출/풀 정리·변이·교배·챔피언 판정, JSON/MD 리포트. 회당 자식 최대 `MAX_CHILDREN_PER_CYCLE`(1,500, 타이머 인자 `--children 500`이면 500), 채택 최대 900. 승격 규칙은 아래 「단타 승격 규칙」 |
| 감시 | `src/dashboard.py` | `v133-evo-dashboard.service` | Flask/gunicorn `127.0.0.1:8080`(읽기 전용, 기본 인증·15초 페이지 캐시), 30초 자동 갱신 |
| L1.5 V133 지표 | `src/v133_feeder.py` | `v133-evo-v133feeder.service` | V133 `d159026` `server/ind_local` 지표 **19종**을 공개 데이터로 60초마다 계산 → `state/v133_signals.json`. 구조 9종(prism·pandora·ult_beam·ult_cluster·ult_ltzone·liner·bb_multi·ult_cloud·key_levels·echo·ob_walls) + 데이터형 5종(**liq·bubble·vp·delta·cvd**) + 별/게이트 3종(**atropos·panterra·alt_hexagon**) |
| L1.4 공개 기록기 | `src/feedrec.py` | `v133-evo-feedrec.service` | `publicTrade`·`allLiquidation` WS만 구독해 오늘의 청산 이벤트(`engine/liq/data/liq_*.jsonl`)와 테이커 흐름·대형 체결·가격별 거래량(`engine/flow/data/floww_*.parquet`)을 기록. 청산 지표·버블·매물대·델타의 원천 |
| L1.4b 아카이브 백필 | `src/flowbackfill.py` | `v133-evo-flowbackfill.timer` (**매시 :20**) | `public.bybit.com` 공식 체결 아카이브에서 지난 UTC 일자를 내려받아 같은 집계로 저장(기록기 파일을 공식 데이터로 교체) |
| 신호 브리지 | `src/v133_bridge.py` | 없음 (플러그인) | 피드 JSON을 `v133_ext`/`v133_ext_src`/`v133_hybrid`/`v133_swing` 전략군으로 등록. 피드 엔트리에 `ages`(투표 경과 초)를 함께 읽어 `sequence` 모드의 시간차 진입을 판정 |

기존 V133 코드는 `/opt/v133/v133_repo`에 그대로 두었고 **기동하지 않았습니다**(실계좌 엔진 포함, 의도적).

## 2026-11-22 업그레이드 이후 시스템 (브랜치 `upgrade/2026-11-21`)

2026-11-21 전체 점검(`AUDIT_2026-11-21.md`)의 측정 도구 결함을 고치고 승격 규칙을 다시 세운 뒤의 구조다. 아래 이전 절들(2026-11-14·15 배포 실측 등)은 **당시 기록**이라 숫자가 지금과 다를 수 있다. 항목별 처리 결과는 `docs/UPGRADE_OUTCOMES_20261122.md`, 해시 동결 파일 변경과 12-15 판정 처리는 `docs/PREREG_AMENDMENT_20261122.md`, 배포 절차는 `ops/MIGRATION.md`(권한·유닛 이관)와 `ops/DEPLOY_PROCEDURES.md`(배포 순서·에폭 개설·보정), 실거래 단계 정책은 `docs/PROMOTION_TO_LIVE_DESIGN.md`에 있다. 이 저장소에는 여전히 주문 코드도 API 키도 없고, 실행은 별도 저장소의 몫이다.

### 서비스·타이머 (`systemd/`)

시각은 모두 `Asia/Seoul`(KST)로 명시되어 있다. 활성 여부의 기준은 서버의 `systemctl list-timers`이며, 단타 진화·청산 튜닝·알파 발굴·mh 진화 타이머는 2026-11-15 이후 꺼져 있다. 서비스는 전용 사용자로, 배치성은 `v133-batch.slice`(메모리 상한 22G 제안)에서 돈다. 모든 유닛은 실패 시 `OnFailure`로 `v133-evo-alert@`를 부른다.

| 유닛 | 역할 | 일정·비고 |
|---|---|---|
| `v133-evo-collector.service` | 상위 50종목 2초 스냅샷(호가 신선도·무결성 검사, 보유 종목 시세 유지) | 상시. 재시작 시 arena 동반 재기동 |
| `v133-evo-arena.service` | 단타 페이퍼 아레나(지연 체결·청산 슬리피지·펀딩·포지션 복원) | 상시. 재시작해도 열린 포지션은 복원됨(첫 배포 재시작만 1회 소실) |
| `v133-evo-feedrec.service` | 공개 체결·청산 기록기 | 상시. 피더보다 먼저 올린다 |
| `v133-evo-v133feeder.service` | V133 지표 19종 → `state/v133_signals.json`(`vt` 2) | 상시, 60초 주기 |
| `v133-evo-l2rec.service` | 주요 20종 L2 호가·체결 1초 기록 | 상시, 5분마다 부분 flush |
| `v133-evo-dashboard.service` | 대시보드 `127.0.0.1:8080` | 상시 |
| `v133-evo-comms.service` | AI 게시판 ↔ 텔레그램 중계 | 상시. 허용 목록이 비면 시작 거부(종료 코드 78) |
| `v133-evo-claude-remote.service` | 원격 제어 에이전트 | 상시. 일반 사용자 `v133agent`, 저장소 복제본에서만 작업(`ops/AGENT_WORKFLOW.md`) |
| `v133-evo-flowbackfill.timer` | 공식 체결 아카이브 백필 | 매시 :20 |
| `v133-evo-evolve.timer` / `exittune.timer` / `discover.timer` | 단타 진화·청산 튜닝·알파 발굴 | 짝수시 :00 / 홀수시 :05 / 홀수시 :30 (비활성) |
| `v133-evo-beta.timer` · `nullbench.timer` | 베타 귀속 분석 · 무작위 진입 벤치마크(읽기 전용) | 짝수시 :40 · 02/08/14/20:50 |
| `v133-evo-mh-rr.timer` · `mh-rr-v2.timer` | mh 5-TF 라운드로빈 진화(V1 / TERMS_V2) | V1 :10(드롭인 `20-alt.conf`), V2 :40. 슬롯 종료 코드: 건너뜀 75, 레인 실패 2 |
| `v133-evo-mh-evolve.timer` | mh 진화 1사이클 | 홀수시 :40 (비활성) |
| `v133-evo-mh-paper-{4h,1h,1d}.timer` · `mh-paper-v2-{4h,1h,1d}.timer` | 레인별 전진 페이퍼(V1 / V2) | V1 02/06/10/14/18/22:07 · :12 · 10:32, V2 :17 · :22 · 10:27. 구 `mh-paper.timer`는 mask |
| `v133-evo-mh-histfetch.timer` · `histfetch-5tf.timer` · `kline-refresh.timer` | mh 과거 데이터 백필(일일 / 5·15분봉 / 1시간봉) | 04:50 · 01/05/09/13/17/21:20 · 02/06/10/14/18/22:02 |
| `v133-evo-mh-flowhist.timer` | 공식 체결 아카이브 → 1시간 흐름 집계 | 11:25, 19:25 |
| `v133-evo-mh-v3ind.timer` · `v3ind-refresh.timer` | V3 지표 GP 레인 · 지표 재추출 | 02:30, 14:30 · 01:55, 13:55 |
| `v133-evo-healthcheck.timer` | 상태 파일 신선도·유닛 실패·`rr` 건너뜀 점검 → 게시판·텔레그램 | 5분마다 |
| `v133-evo-backup.timer` · `git-snapshot.timer` | SQLite `.backup`·상태 tar 외부 복사 · 코드 일일 스냅샷 커밋 | 03:35 · 04:20 |
| `v133-evo-verify-hashes.timer` | 기록된 코드 해시 검증 | 05:25 (비활성으로 출하, 사전등록 개정 뒤에 켠다) |

### 단타 승격 규칙

- 후보가 활성으로 올라가려면: 자격(나이·거래 수·실제 경과 시간·군집 수, 결과를 보지 않음) → 같은 파라미터·같은 거래의 복제는 하나의 가설로 → **시간 군집 t검정**: 군집 폭은 최소 `PROMOTE_CLUSTER_MIN_HOURS` = **4시간**(또는 중앙값 보유 시간의 2배 중 큰 쪽) → 두 번째로 구속하는 **Newey-West(HAC) 확인**: 시간별 잔차합 시계열에서 지연 = max(`PROMOTE_HAC_LAG_HOURS` 12시간, 기록 길이/6)(`PROMOTE_HAC_LAG_FRAC` = 1/6). BH에는 두 p 중 큰 값을, t 문턱(≥ 2)에는 두 t 중 작은 값을 쓴다 → 후보 전체에 **BH-FDR**(q = 0.05) → **경험적 베이즈 축소** 뒤에도 기대값 > 0. 경험적 베이즈 K는 복제를 하나로 합쳐 추정하고 `SHRINK_K_MAX` = **1000**으로 상한을 둔다. 챔피언도 같은 규칙을 쓴다.
- 기본 판정 창은 72시간이다. 72시간 기록으로는 자격이 안 되는 후보(보유가 길거나 군집이 모자란 후보)만 최대 `PROMOTE_MAX_WINDOW_HOURS` = **336시간** 기록으로 판정한다. 창 선택은 거래 수만 보고 수익은 보지 않으며, 72시간에서 자격이 되는 후보가 긴 창으로 갈아타는 경로는 없다(통과를 쉽게 만드는 두 번째 경로 금지).
- **강등**은 그 전략 자신의 증거로만 한다: 승격 뒤 거래의 군집 t가 `ACTIVE_DEMOTE_POST_TSTAT`(0) 미만이고 거래가 20건 이상이거나, 자기 기록의 고정 K 축소 평균이 2회 연속 사이클(`ACTIVE_DEMOTE_STREAK` = 2)에서 0 미만. 풀 전체 K의 흔들림으로는 강등하지 않는다. 승격 시각과 연속 횟수는 `arena.sqlite`의 새 표 `evo_strategy_state`에 evolve가 직접 만들어 같은 트랜잭션에 쓴다. 강등된 전략은 같은 전체 게이트를 다시 통과해야만 승격된다.
- 성과 판단은 `sim_ver` ≥ 2 거래만 쓴다. 배포 직후에는 v2 거래가 쌓일 때까지 성과 퇴출·정리가 늦어진다(무신호 정리는 제외). 활성 40개를 맞추려고 잡음 활성을 붙잡아 두는 하한은 없앴고, 활성이 `MIN_ACTIVE_STRATEGIES` 미만이고 승자가 10개 미만이면 후보·교정 시드로 다시 심는다.
- 자식은 리플레이 창의 마지막 구간(홀드아웃)에서 채점하고, 부모·적합도·청산 튜닝은 그 앞 구간에서만 고른다. 스윙 자식의 홀드아웃은 max(4시간, 풀의 중앙값 스윙 보유 × `EVOLVE_SWING_HOLDOUT_MULT` 8)이고 기록의 `EVOLVE_HOLDOUT_MAX_FRAC` 0.75를 넘지 않는다. 자식 채택 최소 거래 수는 max(3, min(10, ceil(2 × 홀드아웃/보유)))이다(페이퍼 풀 진입 기준이지 승격 게이트가 아님).
- 측정(WP-C 합성 데이터, 활성 후보 149개 + 진짜 엣지 1개): 순수 잡음에서 어떤 후보라도 승격될 확률은 최악 1.3%(검토 전 12.7%). **검출력은 낮다**: +60 bps/거래 엣지는 72시간 기록에서 0.20, 144시간 기록에서 0.70~0.95이고, +90 bps는 144시간에서 항상 잡힌다. 예전 규칙 설정의 0.80(72시간)은 더 이상 맞지 않는다. 보유가 짧은 전략은 72시간 기록에서 검출력이 떨어지며, 이것이 더 엄격한 가짜 승격률의 대가다. 작은 엣지는 승격되지 않는 것이 정상이다.

### 중장기(mh) 승격 규칙과 에폭

- 게이트는 V2/V3 기존 조건에 **AND로만** 조건이 더해졌다. N(시행 수)은 모든 DB가 공유하는 합집합 원장(`db/mh_shared.sqlite`의 `trial_union`)에서 센다. V3는 합집합 N으로 N_eff를 다시 환산한다. **장기분산 보정 DSR**(`dsr_v3_lr`)이 V3 DSR과 함께 구속한다(둘 다 통과). 홀드아웃 구간의 |BTC 상관| ≤ 0.30, 캐리는 lag-2·스트레스 검사가 추가된다. 시간 이동 널은 같은 회계(`B.pnl`)로 계산하고 옛 값과 새 값 중 큰 p를 쓴다.
- **에폭**: 선택 끝·홀드아웃 시작·봉인이 한 묶음이고 `db/mh_shared.sqlite`에 버전으로 저장된다. 에폭 0은 옛 상수 그대로이며 `epoch-open`을 실행하기 전까지 바뀌지 않는다(그 홀드아웃은 소진된 것으로 보고 열람은 재열람으로 표시, 시도 다중성 보정 m(m+1)로 사실상 승격이 끝난다). 새 에폭의 홀드아웃은 배포 시각 이후 365일(`mhconfig.EPOCH_FORWARD_HOLDOUT_DAYS`, `--days N`으로 N ≥ 121 지정 가능)이고 **읽기 예산은 고정 B = 10**(레인별 배분 `EPOCH_READ_ALLOC`: 1h 4 · 4h 3 · 1d 3)이며, 모든 열람을 α/10(전체 본페로니)로 보정하고 널은 R = 999로 돌린다. 11번째 열람은 거부된다. 홀드아웃이 성숙하기 전에는 읽지 않는다.
- **널 보정은 필수다.** 현재 (에폭, 레인, 패널 버전, 게이트 코드 해시) 조합에 대해 게이트 전체의 가짜 통과율 상한이 5% 이하로 측정된 기록이 있어야 승격이 열린다. 없으면 `not_calibrated`로 fail closed이며 우회 플래그는 없다. 보정은 시간 블록 순환 이동 널(`circ_shift_v1`)로 레인마다 최소 5회 복제한다.
- 강등된 책은 **새 에폭에서만** 다시 심사한다. 예산이 있는 에폭에서는 홀드아웃 열람이 후보가 홀드아웃을 건드리는 시점에 청구되고, 선택 구간에서 이미 떨어진 후보는 읽기를 쓰지 않는다.

```
cd /opt/v133_evo/src
/opt/v133_evo/venv/bin/python -m mh.db epoch-list
/opt/v133_evo/venv/bin/python -m mh.db epoch-open                 # 드라이런(배포 시각에 선택 끝, 이후 365일이 홀드아웃; --days N, N ≥ 121)
/opt/v133_evo/venv/bin/python -m mh.db epoch-open --apply
/opt/v133_evo/venv/bin/python -m mh.db store-rebuild --db <레인 DB들> [--apply]   # 공유 저장소 소실 시 복구(기본 드라이런)
/opt/v133_evo/venv/bin/python -m mh.db gate-unpark [--key K] [--lane L] --apply   # 오류로 주차된 심사 키 풀기
/opt/v133_evo/venv/bin/python -m mh.db lane-selection-start --tag v3ind --panel <panel_1h.npz> --apply
ops/procedures.sh gate-calibration <4h|1h|1d> <v1|v2> [--key] [--apply]   # 널 보정(레인·DB마다, 기본 계획만 출력), 절차는 ops/DEPLOY_PROCEDURES.md E
```

### 게시판 (`src/comms/`)

- `lock`·`unlock`은 `--agent <id>`(또는 환경변수 `COMMS_AGENT_ID`)가 필수다. 잠금 소유자는 (작성자, 에이전트 id)이고 TTL은 최대 8시간이다. 경로는 정규화되어 `src/a.py`와 `./src//a.py`가 같은 키로 잡히고, 디렉터리 잠금은 그 아래 파일을 막는다. `locks.json`이 손상되면 fail closed(종료 코드 3)다.
- `post --as user`는 CLI에서 거부된다. 사용자 글(`author=user`)과 텔레그램 출처 표시는 `relay_key`(`COMMS_RELAY_KEY_PATH`, 기본 `comms/relay.key`, 중계 OS 사용자만 읽을 수 있어야 함)가 있어야 쓸 수 있다.
- 텔레그램 허용 목록(`TG_ALLOWED_USER_IDS`)은 필수다. 비면 중계가 시작을 거부한다. 자동 등록된 chat id는 env 파일이 아니라 `state/comms_chat_id.json`에 저장된다. 영구 오류 메시지는 5회 뒤 `comms/relay_deadletter.jsonl`로 빠지고 큐는 계속 진행한다.

### 버전 표식

의미가 바뀐 수정은 표식을 올려 옛 기록과 구분한다. 다른 버전의 기록은 합산하지 않는다.

| 표식 | 현재 값 | 어디에 | 무엇을 구분하나 |
|---|---|---|---|
| `sim_ver` | 2 | 아레나 원장 `trades`, 리플레이 거래, 단타 점수 | 교정된 시뮬레이터(지연 체결·청산 슬리피지·펀딩·페어 호가 체결). 옛 행은 1 |
| `fv` | 3 | 틱 parquet의 모든 행 | 2: 청산 방향 정정, 3: 호가 정정 열(`*_v2`). `fv` 없는 옛 행은 청산 두 열이 뒤바뀐 값 |
| `PANEL_VERSION` | 4 | mh 패널 캐시, `runs.notes`, `gate_log.detail`, `paper_audit` | 패널 내용·신호가 바뀐 버전. 옛 캐시는 거부·재생성 |
| `pair_ver` | 2 | 페어 유전자 | 1:1 로그 스프레드 통계, 양의 상관, 자동 페어 유니버스 |
| `atr_ver` | 2 | 스윙 계열 유전자 | `atr_1h_bps`(올바른 1시간 ATR). `atr_3600s`는 그대로 |
| `feed_ver` | 2 | V133 피드 유전자 | `max_spread` 동작 |
| `rule_ver` | 2 | `disc_rule` 유전자 | 알파 발굴 점수(z 클립·1/√n) |
| `book_ver` | 2 | 호가 피처를 읽는 유전자 | 정정된 `*_v2` 호가 열 |
| `vt` | 2 | 피드 JSON·신호 항목·`v133_signal_history.jsonl` | 투표 시각 = 마커 봉 마감, 신호 `ts` = 발행 시각 |

서로 다른 표식 값의 유전자는 교배하지 않는다. 표식이 없는 유전자는 옛 정의 그대로 동작한다. 기존 유전자의 동작을 바꾸는 버그 수정은 표식 없이 적용되고 원장의 `sim_ver` 2로 구분한다.

## 데이터

- 원본: `/opt/v133_evo/data/ticks/YYYY-MM-DD/HHMMSS.parquet` (5분 단위 조각, zstd)
  컬럼 정의는 `src/features.py`의 `FEATURE_COLUMNS`
- 실시간 최신 배치: `/opt/v133_evo/state/live_snapshot.json`
- 거래 원장: `/opt/v133_evo/db/arena.sqlite` (trades, strategies, champions, strategy_scores, evolution_runs, events)
- 리포트: `/opt/v133_evo/reports/latest.md`, `latest.json`, `evolution_YYYYmmdd_HHMMSS.*`
- V133 지표 피드: `/opt/v133_evo/state/v133_signals.json`, `v133_signal_history.jsonl`(72h, **진화 리플레이의 원천**), `v133_feeder_status.json`
- V133 kline 캐시: `/opt/v133_evo/data/v133_klines/<tf>/<SYM>.parquet` (1m 포함 50종목 6해상도)
- 청산·체결 기록기: `/opt/v133_evo/data/v133_local/live_monitor/engine/liq/data/liq_YYYYMMDD.jsonl`(이벤트 단위, append-only),
  `.../engine/flow/data/floww_{m,b,p}_<SYM>_<YYYYMMDD>.parquet`(오늘 기록, 5일 뒤 자동 정리), 상태 `state/feedrec_status.json`
- 체결 아카이브 캐시: `/opt/v133_evo/data/v133_local/cache_g3/flow/{fm,fb,fp}_<BASE>_<YYYYMMDD>.parquet` (3일 ≈ 46 MB),
  상태 `state/flowbackfill_status.json`
- 로그: `/opt/v133_evo/logs/`
- 용량: 50종목 기준 약 **400~500 MB/일** (2초 × 50종목 = 2.16M행/일). 640 GB 중 562 GB 여유 → 약 3년치. 필요하면 `data/ticks/` 오래된 날짜를 지우면 됩니다.

## 비용 모델

- Bybit linear taker 0.055 % × 2 = **11 bps 왕복**
- 슬리피지: 진입/청산 각 최소 1 bps(고정 하한) + 스프레드 통과(매수는 ask, 매도는 bid 체결로 모델링). 주문 크기가 같은 쪽 최우선 호가 금액에 비해 클 때의 깊이 영향과 L2 보정 구간 비용표 하한이 그 위에 더해집니다(오늘보다 싸지지 않음, `arena.fill_slip_bps`).
- 펀딩: 정산을 넘겨 보유하면 지급분은 항상 차감하고, 수취분은 정산 시각이 피드(`next_funding_ms`)에서 온 경우에만 크레딧합니다(`trades.funding_bps`, `funding_src`). 00/08/16 UTC 대체 격자에서는 지급분만 반영합니다.
- 모의 명목 $100/거래. 즉 **순 +가 나오려면 11 bps + 스프레드를 넘는 엣지**가 필요합니다.
  초기 기대값이 마이너스로 나오는 것이 정상이며, 2시간 진화가 그런 전략을 퇴출합니다.

## 50종목 유니버스 선정 방식

`bybit.rank_universe()`가 `/v5/market/tickers` 24시간 턴오버 상위에서 고르되,

1. `symbolType`이 `stock` / `ETF` / `commodity`인 토큰화 주식·ETF·금은 제외 (거래소 세션·갭 때문에 크립토 미시구조가 아님),
2. `config.STOCK_LIKE`에 남은 심볼도 이중으로 제외,
3. `MIN_TURNOVER_24H = 10e6` USDT 이상, 최대 `MAX_SYMBOLS = 50`개,
4. `PREFER`의 대형주(BTC·ETH·SOL·XRP·DOGE·BNB·SUI)는 자격이 있으면 유지.

유니버스는 15분마다 재선정되며, 바뀐 종목은 **연결을 끊지 않고** subscribe/unsubscribe diff로
교체됩니다(구독 topic은 `state/collector_status.json`의 `topics`에서 확인).

## 진화 로직 요약 (2시간 주기)

1. 72시간/전체 거래를 전략별로 채점: 기대값(bps), 승률, Sharpe, PF, MDD, t값
2. LightGBM 메타필터: 진입 시점 특징으로 "수수료 차감 후 순양수" 확률 예측, 날짜 단위 워크포워드 AUC 기록.
   현재는 **그림자 필터**(거래를 막지 않고 확률만 기록).
3. 퇴출: 72시간 기대값 < -1 bps 이고 t ≤ -2(통계적으로 음수)인 활성 전략 (활성 40개 밑으로는 내리지 않고, 회당 최대 `MAX_RETIRE_PER_CYCLE`). 업그레이드 이후에는 성과 판단(승격·강등·퇴출·챔피언)이 `sim_ver` ≥ 2 거래만 쓰고, 활성 전략이 자기 증거(승격 후 군집 t < 0, 또는 자기 축소 평균 < 0이 2회 연속)로 유지 조건을 못 채우면 후보로 강등됩니다(활성 40개 하한은 없어짐).
   2시간 주기로 자주 평가하므로 t 조건을 두어 잡음 한 번에 퇴출되지 않게 했습니다.
4. 후보 정리: 신호가 30시간 동안 5건 미만인 후보는 퇴출(죽은 후보 청소).
   **성과 퇴출은 신규 후보 보호 규칙 뒤에 있습니다**: 생성 후 **24시간 미만이거나 거래 20건 미만**인 후보는 72시간 기대값이 -1 bps 미만이고 t ≤ -2여도 퇴출하지 않습니다 (2시간 주기에서 소표본 잡음으로 새 후보가 죽는 것을 막음).
   **승격**은 더 이상 "72시간 20건 이상·기대값 > 0"이 아닙니다(그 규칙은 순수 잡음 후보의 43.5%를 승격시켰다고 WP-C가 합성 데이터로 재현). 새 규칙은 아래 「단타 승격 규칙」을 보세요.
5. 풀 정리: `활성+후보`가 500개에 차면 회당 최대 20개까지 최하위 후보를 정리해 새 변이 자리를 만듦 — 단 24시간·20거래 보호가 끝난 후보만 대상.
6. 변이: 가족별 상위 2개(최대 10 부모) → 파라미터 ±35 % 변이 → **12시간** 특징 이력으로 8코어 병렬 재생
   → 수수료 차감 후 기대값이 -10 bps 이상(브레이크이븐 근처)이고 거래 10건 이상인 자식을 기대값 순으로 `candidate` 등록 (회당 최대 30개, 500개 상한 준수).
   11 bps 왕복 수수료 때문에 대부분의 변이가 음수로 나오므로, 순양수만 받으면 풀이 비어 500칸을 못 채웁니다. 그래서 '브레이크이븐 -10 bps 이내'를 문턱으로 두고 아레나 실측으로 옥석을 가립니다.
   부모는 라운드로빈으로 배분해 모든 부모(맨 끝에 추가되는 **V133 조합 부모** 포함)가 매 사이클 자식을 얻습니다.
   V133 조합(`v133_ext`/`v133_ext_src`) 자식은 `state/v133_signal_history.jsonl`을 재생해 채점합니다(아래 4절 참고).
   (2026-11-14 측정: 12시간 이력·변이 30개의 최고 재생 기대값이 -6.8 bps여서 -5 bps 문턱에서는 30개 중 0개가 채택되어 풀이 늘지 않았습니다. -10 bps로 낮춰 사이클당 5~15개가 모의 시험대에 오르게 했습니다.)
6b. **2부모 교배(크로스오버)**: `CROSSOVER_SHARE`(0.35)는 **탐색 몫**(`1 − CHILD_ELITE_SHARE` = 0.325) 안에서의 비율이므로 실효 교배 비중은 회당 자식 전체의 약 **11 %**(0.325 × 0.35)입니다(예전 문구 "35 %"는 틀렸음, 감사 D12). 나머지는 위 6번의 단일 부모 변이·엘리트 격자 버스트입니다. WP-C의 합성 실행에서 계획된 실효 비중은 10~13%였습니다. 진화 리포트도 실효 교배 비중을 표시합니다.
   - **미시구조 전략(같은 가족)**: 수치 파라미터를 블렌딩(부모 중간값 60 %, 한쪽 값 40 %)하고, 지평(`hold`/`tp`/`sl`/`cool`/`trail_give`)은 **한 부모의 프리셋을 통째로** 가져옵니다. 파라미터별로 따로 섞으면 "900초 보유 + 20 bps 익절"처럼 어느 부모도 제안하지 않은 유전체가 나오기 때문입니다. 25 %는 지평 전체를 다른 부모 쪽으로 비율을 유지한 채 스케일합니다. 마지막에 가벼운 변이(1~3개 파라미터 ±12 %, 지평 제외).
   - **V133 조합 전략(`v133_ext`/`v133_ext_src`)**: `sources`를 재조합(양쪽에서 각 1~2개, 중복 제거, 최대 5개, 절대 비지 않음)하고 `mode`/`min_conf`/`min_agree`/`min_vote`와 지평을 섞습니다. 결과는 `v133_bridge.resolve`가 그대로 해석하는 유효한 조합입니다(소스 중복 없음, 1개면 `sum`).
   - **부모**: 활성 상위 부모(가족별 최대 2, 최대 10+조합 부모) 중 **같은 가족끼리만** 짝짓습니다(자식은 한 가족의 유효 유전체여야 하므로. `v133_ext`와 `v133_ext_src`는 같은 신호·그리드라 한 그룹). 가족에 활성 부모가 하나뿐이면 **24시간·20거래를 넘긴 그 가족 최선의 후보 1개**가 두 번째 부모로 합류합니다 — 유전자만 제공하고, 그 자식도 아래 재생 문턱을 통과해야 채택됩니다. 한 사이클 안에서 같은 부모쌍은 가능한 한 반복하지 않습니다.
   - **재생·채택은 변이와 완전히 동일**: 12시간 이력 8워커 재생 → 거래 10건 이상·기대값 > -10 bps → 회당 30개 상한. 이름 `cx_<부모A>_x_<부모B>_g<세대>`, `parent` 컬럼에 두 부모, `note`에 `crossover genN`.
   (2026-11-14 샌드박스 검증: 운영과 같은 12시간·50자식 사이클에서 교배 자식 18개 생성 / 15개 거래 / 1개 채택, 같은 사이클 변이 4개 채택과 동일한 문턱 적용.)
7. 챔피언: 첫 진입~마지막 청산이 실제로 3일 이상(달력 날짜 수가 아님), 40거래 이상, 기대값 > 0, 거래별 t와 군집 t(HAC 확인 포함) 모두 ≥ 2, 축소 기대값 > 0, 다중검정(BH) 통과, 아직 퇴출되지 않은 전략만 표시. **실계좌 배포는 자동으로 하지 않음**

## 자주 쓰는 명령

```bash
systemctl status v133-evo-collector v133-evo-arena v133-evo-dashboard --no-pager
systemctl list-timers v133-evo-evolve.timer --no-pager
journalctl -u v133-evo-collector -n 50 --no-pager
tail -f /opt/v133_evo/logs/arena.log

# 수동 진화 1회 (타이머와 동일)
cd /opt/v133_evo/src && /opt/v133_evo/venv/bin/python evolve.py --hours 12 --children 500 --workers 8
# 채점/리포트만 (전략 DB 변경 없음)
cd /opt/v133_evo/src && /opt/v133_evo/venv/bin/python evolve.py --dry-run

# V133 동시진입 조합 시드 (DB에 없는 것만 candidate로 insert, 아레나 재시작 불필요)
cd /opt/v133_evo/src && /opt/v133_evo/venv/bin/python seed_v133_combos.py --dry-run
cd /opt/v133_evo/src && /opt/v133_evo/venv/bin/python seed_v133_combos.py

# 현재 유니버스 / 전략 풀
python3 -c "import json;print(json.load(open('/opt/v133_evo/state/universe.json'))['symbols'])"
sqlite3 /opt/v133_evo/db/arena.sqlite "select status,count(*) from strategies group by status;"
sqlite3 /opt/v133_evo/db/arena.sqlite "select name,status,generation from strategies order by status,name;"

# 수동 퇴출
sqlite3 /opt/v133_evo/db/arena.sqlite "update strategies set status='retired' where name='...';"

# V133 기록기 / 아카이브 백필
systemctl status v133-evo-feedrec --no-pager
tail -f /opt/v133_evo/logs/feedrec.log
systemctl start v133-evo-flowbackfill.service   # 지금 한 번 백필
cat /opt/v133_evo/state/flowbackfill_status.json
```

## 설정 변경 지점 (`src/config.py`)

- `MAX_SYMBOLS`(50), `MIN_TURNOVER_24H`(10e6), `EXCLUDE_SYMBOL_TYPES`, `STOCK_LIKE`
- `SNAPSHOT_SEC`(2.0), `FLUSH_SEC`(300), `UNIVERSE_REFRESH_SEC`(900)
- `MAX_LIVE_STRATEGIES`(**20,000**), `MAX_CHILDREN_PER_CYCLE`(**1,500**, 타이머가 `--children 500`을 넘기면 실효 500), `CROSSOVER_SHARE`(0.35 — **탐색 몫** 중 2부모 교배 비율, 전체 자식의 약 11 %), `CHILD_ADMIT_MAX_PER_CYCLE`(**900**), `CHILD_MIN_EXPECTANCY_BPS`(-10), `MAX_RETIRE_PER_CYCLE`(**900**), `MIN_ACTIVE_STRATEGIES`(40), `CHILD_ELITE_SHARE`(0.675), `ELITE_TOP_FRACTION`(0.25), `ELITE_BURST_PER_PARENT`(24)
- 페어 진입 필터: `MIN_EDGE_COST_MULT`(1.5) · `MIN_EDGE_BPS`(36.0 = 24 bps 비용 × 1.5)
- `CANDIDATE_PROTECT_HOURS`(24), `CANDIDATE_PROTECT_MIN_TRADES`(20) — 신규 후보 성과 퇴출 보호. `CANDIDATE_MAX_IDLE_HOURS`(30) 무신호 청소는 그대로.
- `MAX_OPEN_PER_STRATEGY`(2), `MAX_TRADES_PER_STRATEGY_DAY`(250) — **롤링 24시간** 예산(UTC 자정 리셋 아님). 50종목으로 늘면 신호가 2.5배 자주 나므로, 자정 리셋 방식이면 오전에 예산을 다 써버리고 하루 종일 유휴가 됩니다. 아레나는 재시작 시 원장에서 최근 24시간 거래 수를 복원합니다.
- `EVOLVE_HOURS`(12) — 자식 재생에 쓰는 특징 이력. 50종목 기준 12시간 ≈ 108만행 ≈ 1.3 GB라 8워커 fork에도 24 GB 안에 들어옵니다. 늘리면 메모리도 비례해 늘어납니다.
- 시뮬레이터·승격 상수(업그레이드 이후): `SIM_VERSION`(2), `FILL_DELAY_ROWS`(1), `FILL_MAX_WAIT_SEC`(10), `FUNDING_CREDIT_MODE`("feed"), `BOOK_STALE_SEC`(10), `V133_HISTORY_PUBLISH_LAG_MS`(30000), `PROMOTE_*`·`SHRINK_K_*`·`ACTIVE_*`(단타 승격, 아래 절)
- `FEE_BPS_ROUND_TRIP`(11), `SLIP_BPS_FIXED`(1), `PAPER_NOTIONAL_USD`(100), `PAIR_FEE_BPS`(22)·`PAIR_SLIP_BPS`(2)·`PAIR_COST_BPS`(**24** — 페어 양다리 왕복 총비용)
- `WHALE_MIN_USD`(50,000 — 단일 체결 고래 기준), `VPIN_BUCKET_MIN_USD`(20,000 — VPIN 거래량 버킷 하한)
- `V133_DIR_SOURCES`(방향 게이트 6종), `HYBRID_ENTRY_FAMILIES`(하이브리드 타점 8종), `PAIR_CANDIDATES`(페어 후보 22쌍)
- `V133_SOURCES`(19개 지표), `V133_CONTEXT_SOURCES`(문맥 4종), `V133_REPLAY_MIN_HOURS`(6) — V133 조합 시드/변이/리플레이 범위
- `META_PROB_THRESHOLD`, 챔피언 조건(`CHAMPION_*`)

## V133 지표 연동 (`v133_ext` · `v133_ext_src` 전략군)

V133 저장소(`/opt/v133/v133_repo`, `main` = `d159026`)의 `server/ind_local` 지표를
**읽기 전용으로 import** 해서 아레나 신호로 씁니다. V133 엔진·자동매매·주문 코드는 실행하지 않습니다.

### 0) 공개 데이터 기록기 (`feedrec.py`, `flowbackfill.py`)

V133 그룹-3(데이터형) 지표는 틱 단위 청산·체결 기록이 필요한데, 2초 스냅샷 수집기는
그 원본을 남기지 않습니다. 그래서 두 프로세스를 더 둡니다(둘 다 공개 엔드포인트만 사용).

| 프로세스 | 유닛 | 하는 일 |
|---|---|---|
| `feedrec.py` | `v133-evo-feedrec.service` | `publicTrade.{SYM}`·`allLiquidation.{SYM}` 50종목 구독 → 오늘의 청산 이벤트와 ① 분당 테이커 흐름 ② 5만 USDT 이상 동일방향 체결 클러스터(0.25초 이내 병합) ③ 5분×가격 거래량 표를 60초마다 parquet로 기록 |
| `flowbackfill.py` | `v133-evo-flowbackfill.timer` (매시 :20) | `public.bybit.com/trading` 공식 아카이브에서 지난 UTC 일자를 받아 같은 집계로 저장(기록기 파일을 공식 데이터로 교체). 50종목 3일 ≈ 55초/46 MB |

`g3_adapter.py`가 V133 모듈의 경로만 런타임에 바꿔 끼웁니다(저장소 파일은 수정하지 않음):
`engine/liq/data`, `engine/flow/data` → `/opt/v133_evo/data/v133_local/live_monitor/...`,
`_cache/g3` → `data/v133_local/cache_g3`, `load_bars` → 피더의 kline 캐시,
`spawn_worker`는 끄고(Windows 전용 `_alive` 판정) 무거운 백필은 위 타이머가 맡습니다.

### 1) 피더 (`v133_feeder.py`, `v133-evo-v133feeder.service`)

- **입력**: Bybit 공개 `/v5/market/kline` (1·5·15·60·240·D). 캐시 `data/v133_klines/<tf>/<SYM>.parquet`
  에 종목별 5m·15m 8,000봉, 1h 4,000봉, 4h 2,000봉, D 1,500봉, 1m 3,000봉을 유지하고 매 주기 마지막 봉만 증분 수집.
- **지표 스케줄**: 봉이 마감될 때만 해당 해상도를 재계산(5m→5분마다, D→하루 1회). 60초 주기.
  첫 사이클은 전 지표 재계산으로 ~70초, 이후 5분 경계에서 20~30초.
- **추출기**: 지표 payload(마커·박스·선·라벨·시리즈)를 방향 투표로 변환.
  prism 존 터치(z*_sup/z*_res), pandora buy/sell, ult_beam blue/yellow, ult_cluster fs/ss(지지)/fr/sr(저항),
  ult_ltzone z*(lane 0=고점존→저항, 1=저점존→지지), liner hit_s/hit_r, bb_multi 밴드 이탈·크로스,
  ult_cloud c3/c5 구름 상·하단, key_levels 근접 지지·저항 + "고가/저가 깨짐" 라벨, echo 유사과거 전방경로,
  ob_walls 호가벽(bid=지지/ask=저항). `echo`·`ult_cloud`·`key_levels`는 **문맥(context)**,
  나머지는 **트리거(trigger)** 로 집계합니다.
- **데이터형 추출기(2026-11-14 추가)**:
  | 지표 | 투표 규칙 | TTL |
  |---|---|---|
  | `liq` | 5m 청산 합계가 평소(1일 중간값)의 2배 이상인 캐스케이드 → 강제청산 방향을 **페이드**(롱청산→매수) | 10분 |
  | `bubble` | 최근 2봉 안의 최대 테이커 클러스터 방향 추종, 크기로 가중 | 10분 |
  | `vp` | 종가가 70 % 값영역(VAH/VAL) 밖 → 이탈 방향 추종 (캔들 추정 구간은 `~` 표시) | 10~30분 |
  | `delta` | 마감봉 테이커 델타 / 봉 턴오버 ≥ 8 % → 방향 추종 (추정봉은 가중 0.55) | 10분 |
  | `cvd` | 6봉 누적 델타와 가격 괴리 ≥ 4 % → 흡수(반대) 방향 | 20분 |
  | `atropos` | 5m 새 별(150봉 신고/신저가 게이트) → 별 방향 추종 | 12분 |
  | `panterra` | BTC 1m 파란/노란 별 게이트 → 방향 추종 | 5분 |
  | `alt_hexagon` | 일봉 VWAP 이탈(-3.5 %/+4.5 %) 게이트 → 반대(평균회귀) 방향 | 15분 |
- **출력**: `/opt/v133_evo/state/v133_signals.json` (원자적 교체) + `state/v133_signal_history.jsonl`
  (72시간 보존, 재생/감사용) + `state/v133_feeder_status.json` (사이클·소스별 이벤트·지표 소요·오류).

```json
{"ts": 1794641653506, "cycle": 4,
 "signals": {"BTCUSDT": {"side": -1, "ttl_sec": 900.0, "conf": 0.52, "ts": 1794641653506,
                         "source": "V133-d159026",
                         "votes": {"echo": 0.21, "key_levels": -0.66, "ult_cloud": -0.7}}},
 "detail": {"BTCUSDT": [{"src": "echo", "res": "D", "side": 1, "w": 0.66, "kind": "context",
                         "why": "fwd+353bps sim92 4/5@D"}]}}
```

집계: 소스·해상도별 최신 투표만 사용 → 소스별 합을 ±0.7로 자른 뒤 가중합(context ×0.6).
`|net| ≥ 0.45`, 2개 이상 소스, 문맥만일 때는 `|net| ≥ 0.9` 이면 엔트리 생성. `conf = tanh(|net|/2)`, `ttl ≤ 900초`.

### 2) 전략 (`v133_ext` 12개 + `v133_ext_src` 19개 시드)

`strategies.default_genomes()`에 31개가 들어 있어 아레나가 자동 시드합니다.
`sources` 파라미터로 피드의 특정 지표만 구독할 수 있습니다(`v133_bridge.resolve`).

| 전략 | 범위 | min_conf | sources |
|---|---|---|---|
| `v133_all_a/b/c` | all | 0 / 0.30 / 0.45 | (전체) |
| `v133_maj_a` / `v133_alts_a` | majors / alts | 0.25 | (전체) |
| `v133_conf50` / `v133_conf70` | all | 0.50 / 0.70 | (전체) |
| `v133_zone_a` / `v133_zone_b` | all / majors | 0.15 | prism, ult_cluster, ult_ltzone, key_levels |
| `v133_echo_a` | all | 0.10 | echo |
| `v133_flow_a` | all | 0.10 | ult_beam, pandora, liner, ob_walls |
| `v133_cloud_a` | all | 0.10 | ult_cloud, bb_multi |
| `v133_liq_a` / `v133_liq_maj` | all / majors | 0.05 | liq |
| `v133_bubble_a` / `v133_bubble_alts` | all / alts | 0.08 / 0.05 | bubble |
| `v133_vp_a` | all | 0.10 | vp |
| `v133_delta_a` | all | 0.05 | delta |
| `v133_cvd_a` | all | 0.08 | cvd |
| `v133_liq_vp_a` | all | 0.12 | liq, vp |
| `v133_bubble_vp_a` | all | 0.12 | bubble, vp |
| `v133_liq_delta_a` | all | 0.10 | liq, delta |
| `v133_flow3_a` | all | 0.10 | bubble, delta, cvd |
| `v133_new5_a` / `v133_new5_maj` | all / majors | 0.12 / 0.10 | liq, bubble, vp, delta, cvd |
| `v133_atropos_a` / `v133_atropos_maj` | all / majors | 0.10 / 0.08 | atropos |
| `v133_hex_a` | all | 0.08 | alt_hexagon |
| `v133_panterra_a` | all | 0.10 | panterra |
| `v133_star_a` | all | 0.10 | atropos, panterra, alt_hexagon |
| `v133_starflow_a` | all | 0.12 | atropos, delta, vp |

새 시드를 아레나 재시작 없이 넣으려면 `src/seed_new_strategies.py`(DB에 없는 시드만 insert)를 쓰면 됩니다.
아레나는 60초마다 `reload()`하며 열린 포지션을 유지합니다.

### 2b) 동시진입(AND / QUORUM / SUM) 조합 — `mode` 파라미터

`v133_ext_src` 전략은 `sources`에 나열한 지표들을 `mode`로 합칩니다 (`v133_bridge.resolve`).

| `mode` | 진입 조건 | conf |
|---|---|---|
| `sum` (기본, 하위호환) | 나열한 지표 투표의 **순합**의 부호 | `tanh(|net|/2)` |
| `all` (엄격 AND) | 나열한 지표가 **모두** `votes`에 있고, 0이 아니고, **부호가 같아야** 함 (`min_vote` 설정 시 각 \|v\| ≥ min_vote). 하나라도 빠지거나 반대면 진입 없음 | `tanh(Σ\|v\|/2)` |
| `quorum` (N-of-M) | `min_agree`(기본 `max(2, len(sources)-1)`)개 이상이 같은 부호로 동의하고, 그 진영이 반대 진영보다 크고, 나열한 지표 중 **강한 반대**(\|v\| ≥ `oppose_vote`, 기본 0.4)가 없어야 함 | `tanh(Σ 동의\|v\|/2)` |

`mode`가 없으면 `sum`이라 기존 전략 행은 그대로 동작합니다. `min_vote`(all), `min_agree`·`oppose_vote`(quorum)도
파라미터로 조정할 수 있습니다. 피드 엔트리의 `ttl_sec`이 남아 있는 동안 유효하고, 아레나는 최대 5초의 시계 오차를 허용합니다.

**시드 세트**: `strategies.v133_combo_genomes()`가 197개를 결정적으로 생성합니다 (`seed_v133_combos.py`로
`candidate` 등록, 24시간·20거래 보호 적용). 구성: **AND 128** — 2-way 35 + rare-trigger 쌍 15 +
같은 쌍의 다른 지평 18 + 3-way 50 + 4-way 10 · **QUORUM 53** — 2-of-3/3-of-4/3-of-5 35 +
명시 2-of-4·2-of-5 10 + 2지표 6 + 3-of-6 2 · **SUM 16** (다지표 순합 기준선).
2-way 쌍은 피더의 실제 동시투표 빈도(1.5시간 91사이클 기준)를 보고 골랐습니다:
`key_levels`·`echo`·`ult_cloud`는 거의 매 사이클, `delta`·`vp`·`ob_walls`·`bb_multi`·`cvd`·`ult_cluster`·
`ult_ltzone`은 간헐적, `prism`·`pandora`·`ult_beam`·`liner`·`bubble`·`atropos`·`panterra`·`alt_hexagon`은
**패턴이 뜰 때만** 투표합니다. 그래서 브리프에 이름이 있던 `atropos+ult_beam` 같은 쌍은 그대로 넣었지만
해당 지표가 침묵하는 동안에는 거래가 없고, 30시간 무신호 청소가 풀에서 회수합니다.

**진화(조합 자체가 변이 대상)**: `strategies.mutate(..., family="v133_ext_src")`가 `sources`에서 지표를
추가/삭제/교체하고, `mode`를 all/quorum/sum 사이에서 토글하고, `min_agree`·`min_vote`·`min_conf`·`tp/sl/hold/
scope`를 함께 바꿉니다. 자식은 `state/v133_signal_history.jsonl`을 재생해 채점하므로(엔트리별 resolve 결과를
캐시, 미래 엔트리는 참조하지 않음) 진화가 피드 전략에도 실제 성적을 줄 수 있습니다. 이력이 6시간 미만이면
경고와 함께 커버 구간만 재생하고(`v133_feed_replay.short_history`), 이력이 아예 없으면 피드 자식은 0거래로
채택되지 않습니다 — 보호 중인 24시간/20거래 후보를 가짜 점수로 퇴출시키지 않습니다.
추가로, 후보는 24시간/20거래 보호가 끝나야 부모가 될 수 있는데(그 전에 순양수여야 승격) 페이퍼 풀이
수수료 때문에 대부분 음수라서, **보호가 끝난 피드 후보 중 72시간 기대값이 가장 좋은 1개**를 매 사이클
추가 부모로 넣습니다(자식은 여전히 리플레이 문턱을 통과해야 채택). 이게 없으면 197개 조합은 영원히
부모가 되지 못해 조합 진화가 멈춥니다.

**2026-11-14 실측**: 197개 중 161개가 1.5시간 피드 이력에서 최소 1회 발생(AND 93/128, QUORUM 52/53, SUM 16/16),
침묵 36개는 전부 rare-trigger AND 쌍입니다. 라이브 아레나에서 조합 시드 등록 직후 280전략 틱 평균 34 ms,
500전략 벤치마크 평균 28.6 ms / p95 44 ms (2초 예산의 1.4%).

### 3) 운영

```bash
systemctl status v133-evo-feedrec v133-evo-v133feeder
systemctl list-timers v133-evo-flowbackfill.timer v133-evo-evolve.timer --no-pager
tail -f /opt/v133_evo/logs/v133_feeder.log /opt/v133_evo/logs/feedrec.log
cat /opt/v133_evo/state/v133_feeder_status.json | /opt/v133_evo/venv/bin/python -m json.tool
cat /opt/v133_evo/state/feedrec_status.json | /opt/v133_evo/venv/bin/python -m json.tool
# 수동 1회 계산(라이브 피드 건드리지 않음)
cd /opt/v133_evo/src && /opt/v133_evo/venv/bin/python v133_feeder.py --selftest BTCUSDT,ETHUSDT
# 지표 payload·투표 확인(네트워크 없음)
/opt/v133_evo/venv/bin/python probe_g3_inds.py --symbols BTCUSDT,ETHUSDT --inds liq,bubble,vp,delta,cvd
/opt/v133_evo/venv/bin/python test_g3_votes.py
# 아카이브 백필 수동 실행(지난 3일)
/opt/v133_evo/venv/bin/python flowbackfill.py --days 3 --workers 4
```

**알려진 데이터 한계** (V133 모듈 자체가 payload에 `notice`로 표시):
- 청산 이벤트는 Bybit이 과거 내역을 주지 않으므로 **기록기를 켠 시점(2026-11-14 08:12 UTC)부터**만 존재합니다.
- 체결 아카이브는 하루 늦게 공개되므로, **오늘** 구간은 기록기가 담당합니다(기록기 재시작 시 수십 초 손실 가능).
  다음 날 공식 아카이브가 같은 파일을 덮어씁니다(`flowbackfill.timer`).
- 따라서 매물대(`vp`)는 값영역이 캔들 추정으로 표시되는 구간이 있을 수 있고, 버블은 기록 구간에서만 나옵니다.
- `funding`·`oi`·`liq_map`·`vprof`는 켜지 않았습니다: 펀딩/OI는 수집기 특징값과 아레나 기존 전략군이 이미 쓰고,
  `liq_map`은 측정이 아닌 모형, `vprof`는 `vp`와 같은 데이터로 중복입니다.
- `ath_oracle`도 켜지 않았습니다: 입력에 **차트에서 찍는 수동 포인트**(`ctx.point`)가 필요해
  "차트에서 포인트를 찍어 주세요" 안내만 돌려줍니다. 자동 신호원으로 쓸 수 없습니다.

새 지표를 붙이려면 `v133_feeder.EXTRACTORS`에 추출기를 추가하고 `SCHEDULE`의 해상도 목록에 넣으면 됩니다.
임계값은 파일 상단 상수(`MIN_NET`, `CONTEXT_W`, `MAX_TTL_FEED`, `DEPTH`, `WALLS_SEC`)에 모여 있습니다.

## 다른 전략군을 붙이는 방법 (플러그인 훅)

**(B) 새 전략군을 코드로 추가** — `strategies.register_signal("family", fn, grid)` 호출만 하면
아레나·리플레이가 자동으로 인식합니다(`arena.py`/`evolve.py` 수정 불필요).
`config.PLUGIN_MODULES`에 모듈명을 추가하면 부팅 시 import 됩니다(현재 `v133_bridge`).

## 안전장치

- Bybit 주문 API 호출 코드 없음, API 키 미보관, `PAPER_NOTIONAL_USD` 가상 체결만
- dashboard는 읽기 전용 SQLite 연결(`mode=ro`)
- UFW: 22/tcp만 인바운드 허용(업그레이드 배포 후 대시보드가 루프백이면 8080 규칙은 삭제 — `ops/DEPLOY_PROCEDURES.md` I)
- 서비스는 전용 사용자(`v133evo`/`v133web`/`v133comms`/`v133agent`)와 `ProtectSystem=strict` 등으로 실행하고 코드는 root 소유 읽기 전용(`ops/MIGRATION.md`)
- 각 서비스 `MemoryMax` 제한(수집 8G / 아레나 6G / 대시보드 1G / 진화 24G / V133 피더 8G / 기록기 6G / 백필 10G), 실패 시 자동 재시작

## 신규 5대 전략·로직 축 (2026-11-14 추가)

사용자가 고른 5개 축을 모두 구현·배포했습니다. **실계좌 실행은 여전히 없습니다**(API 키 0개, 공개 시세와
`state/v133_signals.json`/`state/v133_signal_history.jsonl`만 읽음). 기존 12종 미시구조 · 19종 V133 지표 ·
AND/QUORUM/SUM 조합 · 2부모 교배 · `ml_shadow` 기록은 그대로 동작합니다.

| 축 | 패밀리 | 시드 | 핵심 파라미터 |
|---|---|---|---|
| 1 🧬 V133×미시구조 하이브리드 | `v133_hybrid` | 8 | `entry`(타점 패밀리) · `dir_sources` · `dir_mode` · `dir_min_conf` |
| 2 ⏱️ 순차 진입 / 거부권 | `v133_ext_src` `mode="sequence"` / `"veto"` | 11 | `seq_first`·`seq_confirm`·`seq_window_sec`·`seq_flip` / `veto_sources`·`veto_thr`·`veto_sum` |
| 3 ⚖️ 50종목 페어 트레이딩 | `pair_arb` | 5 | `pairs`·`window_sec`·`z_entry`·`z_exit`·`tp/sl/hold`·`min_corr`·`cost_bps`(24) |
| 4 🐋 고래 체결 · VPIN · 호가벽 | `whale_burst` / `vpin_tox` / `wall_pressure` | 9 | `burst_min`·`w_net_min` / `vpin_min`·`vpin_ratio`·`delta_min`·`fade` / `wall_thr`·`surge_min`·`wall_flip`·`mode` |
| 5 🌊 중기 스윙 + ATR 동적 손익절 + 펀딩 정산 | `v133_swing` / `swing_atr` / `funding_settle` | 8 | `sources`·`mode`·`atr_src`·`tp_atr`·`sl_atr`·`hold`(1800~43200) / `fund_thr`·`pre_min`·`post_min` |

`default_genomes()`에 위 41개가 들어 있어 아레나가 `reload()` 때 자동 시드합니다(2026-11-14 22:46 KST에 41개 등록,
풀 302개). 이름·설정은 `strategies.new_family_genomes()` 참고.

### 축 1 — `v133_hybrid` (방향 게이트 × 미시구조 타점)

* 방향은 V133 상위 지표(`dir_sources` 기본 `ult_cloud, prism, key_levels, ult_ltzone, ult_beam, echo`)를
  `dir_mode`(sum/all/quorum)로 합쳐 정합니다. `dir_min_conf` 미만이면 진입하지 않습니다.
* 타점은 내장 미시구조 패밀리 하나(`entry` = `revert_z`·`liq_fade`·`imb_momo`·`cvd_absorb`·`squeeze_break`·
  `tight_spread`·`range_break`·`momo_1m`)가 냅니다. **타점 방향이 게이트와 같을 때만** 진입합니다.
* 최신 피드 엔트리만 사용하고 `ttl_sec`을 지키므로, 피드가 끊기면 조용히 멈춥니다.

### 축 2 — `sequence` / `veto` 게이팅 모드 (`v133_bridge.resolve`)

* `mode="sequence"`: `seq_first`(예 `liq`·`bubble`·`atropos`·`ult_cluster`)가 **먼저** 뜨고,
  `seq_confirm`(또는 `sources`)이 `seq_window_sec`(30~600초) 안에 같은 방향으로 확인해야 진입합니다.
  `seq_flip=1`이면 선행 트리거가 **반대** 방향이어도 됩니다(청산 카스케이드 후 확인된 반전).
* `mode="veto"`: `sources`가 방향을 잡아도, `veto_sources` 중 하나가 `veto_thr`(기본 0.4) 이상 **반대로**
  투표하면 차단합니다. `veto_sum`을 주면 다른 지표의 반대 투표 **강도 합**으로도 차단합니다.
* 시간차 판정을 위해 피더가 피드 엔트리에 `ages`(지표별 투표 경과 초)를 함께 발행하고, 그 값이
  `state/v133_signal_history.jsonl`에도 그대로 남습니다. `ages`가 없는 과거 라인은 시간차를 확인할 수 없으므로
  sequence 재생은 **거래를 만들지 않습니다**(추정하지 않음). 2026-11-14 22:47 KST 이후 사이클부터 유효합니다.

### 축 3 — `pair_arb` (시장 중립 스프레드)

* `pairs="BTCUSDT-ETHUSDT,ETHUSDT-SOLUSDT,…"` 또는 후보 22쌍(`config.PAIR_CANDIDATES`) 중 유니버스에 있는 쌍만
  사용합니다(`ARBUSDT-OPUSDT`는 OPUSDT가 유니버스에 없어 현재 휴면).
* `PairWindow`가 `window_sec`(600~3600초) 로그가격 회귀 β와 스프레드 Z-score·상관을 계산합니다.
  |Z| ≥ `z_entry`이고 상관 ≥ `min_corr`이면 **A가 비싸면 A숏+B롱**, 반대면 A롱+B숏으로 동시 진입합니다.
* 청산: |Z| ≤ `z_exit`(수렴) · 스프레드 손익 `tp`/`sl` · `hold`(최대 4시간) 중 먼저 닿는 것.
* **비용**: 두 다리 왕복 `fee 22 bps + slip 2 bps = 24 bps`를 합산 손익에서 정확히 차감합니다
  (`gross_bps = (ret_A - ret_B) × side`, `net = gross - 24`).
* 아레나는 틱마다 1회(`_pair_step`)만 페어를 평가하고, 원장에는 `symbol="A|B"` 한 행(전략·체결가·보유·청산사유 포함)으로
  남겨 대시보드·진화·메트릭이 그대로 읽습니다. 파라미터가 바뀌면 러너를 새로 만들고 열린 페어는 마지막 가격으로
  `retired` 청산해 기록합니다.

### 축 4 — 체결·주문흐름·호가벽 피처 (features.py)

`FEATURE_COLUMNS`에 15개가 추가됐고 parquet에도 저장됩니다(구 파일과 스키마가 달라 `evolve.load_history`가
컬럼셋별로 묶어 읽고 없는 컬럼은 0.0으로 채웁니다).

| 피처 | 계산 |
|---|---|
| `whale_buy_60s` · `whale_sell_60s` · `whale_net_60s` · `whale_cnt_60s` · `whale_burst` | 공개 `publicTrade` 중 단일 체결 ≥ 50,000 USD를 고래로 보고 60초 합계·순불균형·횟수를 계산. `whale_burst` = 60초 횟수 ÷ 직전 5분의 시간당 평균(심볼 자기 기준) |
| `vpin_60s` · `vpin_300s` · `vpin_trend` | **거래량 버킷** VPIN. 버킷 크기는 최근 5분 회전율/12(≈5초 체결량, 2만~200만 USD)로 자동 조정, 닫힌 버킷의 \|매수−매도\|/총량 평균(최근 12개=60초, 60개=5분) |
| `wall_bid_usd` · `wall_ask_usd` · `wall_imb` · `wall_imb_d60` · `depth_surge` | 25호가에서 각 방향 최대 단일 호가 금액, 그 불균형, 60초 전 대비 변화, 25호가 총깊이 ÷ 자기 5분 평균 |
| `atr_60s` · `atr_300s` | 2초 체결로 만든 1분봉/5분봉의 ATR(14)을 bps로. 스윙 손익절의 기준 변동성 |

* `whale_burst`(🐋): 고래 연타 + `whale_net_60s` 방향 + 30초 가격 확인.
* `vpin_tox`(🧪): `vpin_60s`가 절대 하한 이상이고 자기 5분 수준의 `vpin_ratio`배 이상일 때 테이커 방향 추종,
  `fade=1`이면 과열 후 되돌림.
* `wall_pressure`(🧱): `mode="absorb"`(벽이 받쳐주는 쪽 진입) / `"pull"`(벽이 1분 내 사라지면 돌파 추종) / `"both"`.

### 축 5 — 스윙(1~12시간)과 펀딩 정산

* `v133_swing`: V133 중장기 지표(`sources` = `ult_cloud`·`prism`·`key_levels`·`ult_ltzone`·`bb_multi`·`vp`·`cvd` 등)를
  `mode`로 합쳐 방향을 정하고, 행 피처로 스프레드·ATR 하한·변동성 레짐을 걸러 진입합니다.
* `swing_atr`: V133 피드 없이 3~5분 추세 + OI + 델타로 방향을 정하는 행 전용 변형(피드 장애 시 대체).
* **동적 손익절**: `strategies.exit_levels()`가 진입 시점에 `tp = tp_atr × ATR(보유기간 스케일)`,
  `sl = sl_atr × ATR`을 계산해 **포지션에 고정**합니다(이후 변동성이 커져도 이미 열린 손절은 움직이지 않음).
  `hold`는 1800~43200초, `tp/sl`은 15~3000 bps까지 열어 두었습니다(`strategies.timing_limits`).
* `funding_settle`: Bybit 펀딩 정산(00/08/16 UTC) 전 `pre_min`분 안에서 |펀딩| ≥ `fund_thr`이면 과밀한 쪽을
  역매매, 정산 후 `post_min`분 안에서는 되돌림을 매매합니다.

### 진화·재생·대시보드 연결

* **변이**: `mutate()`가 패밀리별 그리드를 쓰고, 하이브리드는 방향 게이트(`dir_sources`/`dir_mode`/`dir_min_conf`)와
  타점 임계값을, `sequence`/`veto`는 `seq_*`/`veto_*`를, 페어는 `pairs`(후보 풀에서 교체·추가·삭제)를 변이합니다.
* **교배**: 하이브리드는 방향 게이트를 양쪽에서 섞고 **타점은 한 부모의 `entry`와 그 임계값을 그대로** 물려받아
  항상 유효한 게놈이 됩니다. 페어는 양 부모의 쌍 목록을 합쳐 최대 8쌍, 스윙은 ATR 배수를 섞습니다.
  서로 다른 일반 패밀리끼리는 여전히 `None`.
* **재생**: `simulate_series`가 컨텍스트 패밀리(하이브리드·`v133_swing`)에 피드 이력을 TTL 그대로 밀어 넣어
  라이브와 같은 투표를 보게 하고, `simulate_pairs`가 두 종목 체결을 시간축으로 정렬해 페어 수익을 재생합니다.
* **부모 보장**: 새 패밀리는 72시간 성적이 없어 top-10 부모에 못 들기 때문에, `evolve.py`가
  `strategies.NEW_AXIS_FAMILIES`와 sequence/veto 모드에서 각각 거래 2건 이상인 최선 전략을 **추가 부모**로 넣습니다
  (자식은 동일한 재생 문턱·채택 상한을 통과해야 함).
* **대시보드**: `신규 5대 축 — 패밀리별 성적` 섹션(패밀리 롤업 + 전략별 설정·상태·거래·기대·24h)과
  조합 표의 `SEQ`/`VETO` 배지, 페어 체결(`A|B`) 표시가 추가됐습니다. 진화 리포트에도 패밀리별 성적 표가 들어갑니다.

### 2026-11-14 배포 실측

* 아레나 상한 500 → **800**. 2초 틱 벤치마크(DB 사본, 페어 러너 포함, `src/bench_evo_live800.py`):

| 전략 수 | 페어 | 평균 틱 | p50 | p95 | 2초 예산 | RSS |
|---|---|---|---|---|---|---|
| 302 (라이브) | 5 | 27.1 ms | 14.2 ms | 32.4 ms | 1.4 % | 243 MB |
| 500 | 10 | 29.8 ms | 23.3 ms | 45.4 ms | 1.5 % | 261 MB |
| 800 | 15 | 39.9 ms | 35.9 ms | 55.3 ms | 2.0 % | 262 MB |

* 테스트: `test_new_axes.py` 48항목(피처·신호·시퀀스/거부권·하이브리드·페어·변이/교배·아레나 실체결) 전부 통과,
  `test_crossover.py` 17,070항목, `test_v133_modes.py`, `test_evo_new_axes.py`(실 DB 사본 12시간 재생 1회,
  24자식 재생·오류 0, `v133_swing_cvd_g11_1` 재생 +8.40 bps/312거래로 채택) 통과.
* 서비스 재시작: `collector`(새 피처) → `v133feeder`(`ages` 발행) → `arena`(신규 패밀리·페어 엔진) →
  `dashboard`(신규 섹션). `v133-evo-arena.service`는 `Requires=v133-evo-collector.service`라 collector 재시작 때
  함께 재기동됩니다.
* **재시작으로 사라진 페이퍼 포지션**: 1차(collector 재시작에 따른 아레나 자동 재기동) 시점 263개,
  코드 반영을 확정하려고 한 2차 아레나 재시작 시점 274개. 둘 다 메모리에만 있던 미청산 포지션으로 원장에는
  기록되지 않았고, DB의 기존 체결·전략·보호 규칙은 그대로입니다.

### 2026-11-15 대확장 배포 실측 (풀 6,000 · 사이클 500자식 · 페어 36 bps 필터)

**1. 페어 트레이딩 기대 수익 필터 (36 bps)**

* 규칙: 진입 시점 기대 수렴폭 `|z| x spread_std(bps)` 가 `min_edge_bps`(= 비용 24 bps x
  `MIN_EDGE_COST_MULT` 1.5 = **36 bps**) 이상일 때만 진입. `PairRunner` 가 게놈 값과
  무관하게 하한을 강제하므로 변이·교배·시드 어느 경로도 36 bps 밑으로 내려갈 수 없습니다.
* 스프레드 기준: 페어 손익이 양다리 동일 notional(`ret_a - ret_b`)로 실현되므로 z-score 의
  베타 잔차가 아니라 **1:1 로그 스프레드**의 표준편차를 씁니다(`PairWindow.spread_bps`).
* 필터가 막은 진입은 `PairRunner.blocked`(쌍별 분당 1회 에피소드)로 세고,
  `state/arena_status.json` 의 `pair_entries_blocked` / `pair_last_edges_bps` 로,
  대시보드 "페어 진입 필터" 줄로 보입니다. 통과한 체결은 `features.pair_edge_bps` 에
  그 시점 기대 수렴폭을 남깁니다.
* 단위테스트 `test_pair_edge_filter.py` 20항목: 좁은 스프레드(z 커도) 차단 / 36 bps 이상 허용 /
  변이·교배 240+ 자식 하한 유지 / 리플레이·아레나 실체결 동일 필터.
* 실데이터 12시간 리플레이 비교(`compare_pair_filter.py`, 풀의 페어 게놈 8개, 88만 행):
  **OFF 364건 총 -7,315 bps (평균 기대 수렴폭 28.3 bps) → ON 212건 총 -2,815 bps
  (평균 48.0 bps)** — 옛 진입의 **73 %(267/364)가 36 bps 미만**이었습니다.
  게놈별로 `pair_arb_l1` 46→28건/-17.5→-11.3 bps, `pair_arb_l1_g1` -11.8→**+3.9** bps,
  `pair_arb_majors` 34→4건(남은 4건은 z 4.7 수준), `pair_arb_tight` -22.1→-18.4 bps.
  남은 체결도 이 12시간 창에서는 평균 마이너스이므로, 필터는 "가장 확실한 손실군(1~20 bps)"을
  걷어내는 1단계이지 수익 전환을 보장하지 않습니다.

**2. 아레나 풀 상한 6,000 (실측 벤치마크)**

`bench_evo_live_pool.py` (DB 사본 + 라이브 스냅샷 50종목, 2초 틱 120회):

| 전략 수 | 페어 | 평균 틱 | p50 | p95 | 최대 | 2초 예산 | RSS |
|---|---|---|---|---|---|---|---|
| 800 | 15 | 29.9 ms | 26.4 ms | 40.1 ms | 222 ms | 1.5 % | 246 MB |
| 2,000 | 35 | 74.1 ms | 67.3 ms | 97.9 ms | 384 ms | 3.7 % | 264 MB |
| 4,000 | 70 | 172.3 ms | 151.2 ms | 217.6 ms | 2,390 ms | 8.6 % | 272 MB |
| **6,000 (채택)** | 100 | **248.7 ms** | 220.1 ms | **324.1 ms** | 2,654 ms | 12.4 % | 280 MB |
| 8,000 | 135 | 449.5 ms | 452.1 ms | 512.1 ms | 533 ms | 22.5 % | 286 MB |

* 8,000 도 p95 512 ms 로 상한 600 ms 안이지만, 2시간마다 8워커 리플레이가 같이 도는
  시간을 감안해 **6,000** 을 채택(p95 324 ms, 예산의 16 %). 최대값 스파이크는 대량 청산
  틱의 배치 INSERT 1회로, p95 에는 영향 없음.
* 500자식 실주기 중 라이브 아레나: 전략 302개에서 틱 평균 36.7 ms / 최대 153 ms,
  583개에서 평균 46.6 ms / 최대 392 ms (같은 시간 evolve 8워커 가동).
* RAM 30 GB 중 아레나 280 MB, 6,000 전략에서도 여유.

**3. 사이클 생성·채택량 10배 확장**

* `MAX_CHILDREN_PER_CYCLE` 50 → **500**, `CHILD_ADMIT_MAX_PER_CYCLE` 30 → **300**,
  `MAX_RETIRE_PER_CYCLE` 20 → **300**. systemd 유닛도 `--children 500`.
* 풀이 상한에 닿으면 매 사이클 보호 규칙(24 h·20거래)을 지키는 후보 중 최하위를 퇴출해
  자리를 만든 뒤 자식을 채택합니다(`need = 무료 슬롯 + 이번 사이클에 만들 수 있는 자리`).
* 실주기 1회(gen12, 라이브): 총 **252.4초**, 그중 500자식 12시간 재생 **217.7초**
  → 2시간 타이머·`TimeoutStartSec=5400` 대비 충분. 300개 채택, 19개 퇴출,
  풀 302 → **583** (활성 43 / 후보 540).

**4. 성적 비례 집중 번식 + 엘리트 국소 격자 버스트**

* `CHILD_ELITE_SHARE` 0.675: 자식 예산의 67.5 %를 elite(72 h 기대값 > 0 또는 상위 25 %)에
  (기대값+30) 비례로, 나머지 32.5 %를 탐색(신규 축·다른 패밀리, 부모 라운드로빈)에 배분.
  교배(`CROSSOVER_SHARE` 0.35)는 **탐색 몫 안에서** 돌아 elite 집중을 깨지 않습니다.
  신규 축·피드 조합 부모는 탐색 몫의 앞자리를 먼저 받아 예산이 작아도 압력이 걸립니다.
* `strategies.grid_burst`: elite 부모의 핵심 파라미터(`tp`·`sl`·`tp_atr`·`sl_atr`·`hold`·
  `min_conf`·진입 임계치·`sources` 조합)를 ±4/8/14 % 로 훑어 **전략당 24개**(`ELITE_BURST_PER_PARENT`)
  국소 후보 생성. 실주기 분포: 버스트 168 / 무작위 변이 275 / 교배 57 = 500.
  채택 300 중 버스트 **138**(버스트 82 % 채택 vs 무작위 변이 51 %) — 국소 정련이 실제로 살아남습니다.
* 실주기 elite: `v133_swing_mid`(102) · `v133_swing_cvd`(82) · `v133_atropos_maj`(43) ·
  `funding_settle_a`(29) · `v133q2of_ltz_ow_kl_vp`(28) · `liq_fade_b`(28) · `whale_burst_b`(26).

**5. 이번 배포에서 돈 테스트**

`test_pair_edge_filter.py` 20 / `test_new_axes.py` 48 / `test_crossover.py` 17,070 /
`test_v133_modes.py` / `test_evo_new_axes.py` 7 / `test_evo_crossover.py` VERDICT OK /
`test_evo_feed_parent.py` OK / `test_evo_allocation.py` 14 (6,000 만원 풀에서 자리 만들기·채택) /
`test_evo_cull.py` · `test_evo_sandbox.py`(진단 출력) / `test_g3_votes.py` 전부 통과.

**6. 재시작으로 사라진 페이퍼 포지션**

아레나 재시작 직전(00:47:55 KST) `open_positions 280`(페어 다리 14 = 페어 포지션 7),
정지 로그 "arena stopping (268 open)" — 12초 사이 청산된 것을 빼면 **268개**가 메모리에서만
있던 미청산 포지션으로 원장에 기록되지 않고 사라졌습니다. 재시작 후 아레나는 같은 신호로
즉시 재진입해 24초 만에 244개까지 회복했고, 페어는 스프레드 창(30샘플)을 다시 채운 뒤
필터를 통과한 넓은 스프레드에서만 새로 열립니다.

**7. 관찰: 원장 증가 속도**

583 전략 기준 약 1,800건/20분(≈5천 건/시간)으로 기록되어 6,000 전략 규모에서는
하루 100만 건(≈1.2 GB/일)까지 늘 수 있습니다. 디스크 561 GB 여유라 즉시 문제는 아니지만,
`MAX_TRADES_PER_STRATEGY_DAY`(250) 조정 또는 오래된 체결 정리 정책이 다음 결정거리입니다.

## 중장기(mh) 레인 — 2026-11-15 추가 (`src/mh/`, `db/mh.sqlite`)

단타·초단타 매매는 비용(왕복 12~13 bps) 앞에서 엣지가 없다는 실측(아래 무작위 벤치마크)을 근거로,
**4시간 이상 보유하는 시장중립 단면(cross-sectional) 전략**을 자동 진화로 찾는 별도 레인을 추가했다. 기존 아레나·진화 코드는 수정하지 않았다.

| 구성 | 파일 | 역할 |
|---|---|---|
| 데이터 | `mh/histfetch.py` | Bybit 공개 REST로 **암호화폐** USDT 무기한 516종 1시간봉·펀딩비(2021-01~), 거래대금 상위 250종 OI·프리미엄 지수. `data/hist/` 증분 저장. Bybit가 같은 형식으로 상장한 주식·ETF·원자재·외환 무기한(`symbolType` stock/ETF/commodity/forex, 2026-11-15 기준 305종)은 `CRYPTO_SYMBOL_TYPES`로 제외 |
| 패널 | `mh/panel.py` | (`PANEL_VERSION` 4) 4시간 격자, **시점 기준 유동성 유니버스**(후행 30일 거래대금 순위·상장 30일 이상), 신호 후 **1시간 뒤 체결**, 펀딩 정산 시각 기준 부과. 캐시 `data/hist/panel_4h.npz` |
| 언어 | `mh/feats.py` | 터미널 ~50종(모멘텀·잔차모멘텀·변동성·HAR 변동성 예측·베타·펀딩·베이시스·OI·거래대금 충격·디레버리징·왜도 등) + 연산자(단면 rank/z, ts_mean/std/delta/max/min/ewm/zscore, 사칙·max/min·gate·lin) |
| 게놈 | `mh/genome.py` | ① GP 수식 트리 + 포트폴리오 북(리밸런싱 4h~3d·위상·분위·가중·달러/베타 중립·역변동성·평활·유니버스·변동성 타게팅·장세 게이트) ② 델타중립 펀딩 캐리 ③ LightGBM 패널 모델(워크포워드 재학습). 변이 8종·서브트리 교배·북 균일교배·정규형 해시 중복 제거 |
| 백테스트 | `mh/backtest.py` | 비용: 선물 6.5 bps/측(=아레나 왕복 11 + 슬리피지 1에서 파생, 약화 불가 assert), 캐리 현물 11 bps/측. 펀딩비 실부과. 리밸런싱 일정은 절대 시각 기준 |
| 검증 | `mh/validate.py` | 6폴드 워크포워드(평균−0.5·표준편차−복잡도 벌점) · **마지막 120일 잠금 홀드아웃**(승격 게이트에서만 열람; 업그레이드 이후에는 에폭 단위로 봉인, 위 「중장기(mh) 승격 규칙과 에폭」) · **DSR**(누적 전체 시행 수 N으로 다중검정 보정) · **시간이동 귀무**(같은 가중치를 90일~1.5년 밀어 적용) · \|BTC 상관\| ≤ 0.3 |
| 진화 | `mh/evolve.py` | 섬 4개(free/trend/carry/flow) · 무작위 15%/변이 45%/교배 35%/ML 5% · 3세대마다 섬 간 이주 · 예산의 4배 후보 생성 → **LightGBM 대리모델**로 유망 후보 선별(+10~20% 탐색) · 1단계(최근 3폴드) → 상위 35% 2단계(6폴드) · 수익 흐름 상관 0.9 초과 중복 제거 · 섬별 엘리트 40 |
| 페이퍼 | `mh/paper.py` | 승격 + 상위 엘리트 20개를 **전진 페이퍼** 추적. 매 실행 공개 데이터 갱신 → 같은 코드로 재계산 → 추적 시작 이후 새로 마감된 바만 원장에 추가(**메모리 상태 없음 — 재시작해도 포지션 소실 없음**) |
| 리포트 | `mh/report.py` | `reports/mh_latest.md/json` |
| L2 | `mh/l2rec.py`, `mh/fillmodel.py` | 주요 20종 orderbook.50·체결 1초 샘플(`data/l2/`, 약 0.23 GB/일). 메이커 체결 비용 모델 — **7일 데이터 전에는 `usable=False`, 채점에 쓰지 않음** |
| 진단 | `analysis/null_bench.py` | 단타 아레나 전략의 무작위 진입 귀무·BH-FDR·DSR (읽기 전용) |

타이머(KST): `mh-paper@4h` 02/06/10/14/18/22:07(4시간 바 마감 67분 뒤) · `mh-paper@1h` 02/06/10/14/18/22:12(1시간 레인, :07 갱신 재사용) · `mh-histfetch` 매일 04:50 · `mh-histfetch-5tf` 01/05/09/13/17/21:20(kline_5·kline_15) · `nullbench` 02/08/14/20:50 · `l2rec` 상시. 5-TF 라운드로빈 진화는 `mh-rr` 매시 :10/:40.

```
cd /opt/v133_evo/src
/opt/v133_evo/venv/bin/python -W ignore mh/test_mh.py          # 합성 데이터 테스트(미래참조·펀딩·비용·DSR·귀무·진화 스모크)
/opt/v133_evo/venv/bin/python -m mh.test_l2rec                  # L2 책 재구성·체결 모델
/opt/v133_evo/venv/bin/python -m mh.evolve --budget 300 --time 420   # 수동 1사이클(타이머 슬롯 피할 것). --dry-run 은 DB 사본에서 돌고 아무것도 남기지 않음
/opt/v133_evo/venv/bin/python -m mh.report && sed -n '1,60p' ../reports/mh_latest.md
sqlite3 /opt/v133_evo/db/mh.sqlite "select status,count(*) from genomes group by status;"
```

2026-11-15 첫 운영 사이클(gen 1)은 주식 무기한이 섞인 유니버스로 돌아가 아카이브를 `db/mh.gen1_with_stock_perps.sqlite.bak`로 보관하고 새로 시작했다.

한계: Bybit 종목 목록에는 상장폐지 종목이 없어 생존 편향이 남는다(후행 유동성 유니버스로 완화). 업그레이드 이후 histfetch가 종결 종목과 `instruments_hist.parquet`(상태 이력)을 따로 모으고 백테스트가 시점 기준 동결·종결 손실을 적용하지만, 실제 API가 폐지 종목 kline을 돌려주는지는 서버에서 확인되지 않았다. 홀드아웃은 게이트에서 반복 열람될수록 오염되므로 **최종 판단은 전진 페이퍼 기록**으로 한다.
## AI 소통 게시판 — 2026-11-15 추가 (`src/comms/`, `comms/board.jsonl`)

Claude Code 세션(`claude-remote`)과 어시스턴트 에이전트가 **같은 서버에서 서로의 작업 상태를 알고 겹치지 않게** 일하기 위한 추가 전용(add-only) 게시판과 텔레그램 중계다. 기존 `src/` 코드는 건드리지 않았고, 매매·주문 코드는 한 줄도 들어가지 않았다.

| 구성 | 파일 | 역할 |
|---|---|---|
| 게시판 | `comms/board.jsonl` | 한 줄 = 레코드 1개. `{"id","ts"(KST ISO),"author": claude\|pickle\|user,"kind": note\|plan\|done\|question\|answer\|lock\|unlock\|alert,"text","files":[...],"reply_to"}` |
| CLI | `src/comms/comms.py` | `post` · `read` · `lock` · `unlock` · `locks` · `status`. 쓰기는 `fcntl.flock` + append + `fsync`로 원자적(멀티프로세스 동시 쓰기 검증) |
| 중계 | `src/comms/tgrelay.py` (`v133-evo-comms.service`) | 게시판 → 텔레그램 전송(4,096자 분할, 429·네트워크 재시도) / 텔레그램 → 게시판 기록. 전송 위치 `comms/relay_state.json` |
| 테스트 | `src/comms/test_comms.py` | 32개 (임시 디렉터리만 사용, 실제 네트워크 없음 — 텔레그램은 mock) |

### 규칙 (사람과 에이전트 모두)

1. 작업 시작 전 읽는다: `python comms.py read --unread-for claude` (어시스턴트 몫은 `--unread-for pickle`). 읽은 위치는 `comms/cursor_<author>.json`에 저장되어 같은 글을 다시 보지 않는다.
2. `src/` 파일을 고치기 전 잠근다: `python comms.py lock --as claude --agent <id> --files src/arena.py,src/config.py --ttl 60m "사유"`(`--agent` 또는 `COMMS_AGENT_ID` 필수, TTL ≤ 8h). 다른 작성자가 유효하게 잠근 파일이면 **종료코드 2**와 잠금 주인이 출력된다 → 그 파일은 건드리지 않는다. 만료된 잠금은 자동 무시.
3. 끝나면 `unlock` 후 결과를 남긴다: `python comms.py post --as claude --kind done "무엇을 왜 바꿨고 실측 수치"`. 질문은 `--kind question`, 답은 `--reply-to c000123`. 긴급한 이상은 `--kind alert`(텔레그램 🔴).
4. 텍스트는 저장 전 4,000자로 절단되고, 봇 토큰·`sk-ant-`·`ghp_`·`AWS AKIA`·`Bearer`·`password=` 같은 비밀 패턴은 `[REDACTED]`로 마스킹된다. **그래도 비밀은 게시판에 쓰지 않는다.**

```
cd /opt/v133_evo/src/comms
/opt/v133_evo/venv/bin/python comms.py post --as claude --kind plan "다음 작업: 진화 타이머 재개 조건 점검" --files src/evolve.py
/opt/v133_evo/venv/bin/python comms.py read --unread-for claude
/opt/v133_evo/venv/bin/python comms.py lock --as claude --agent claude-1 --files src/evolve.py --ttl 30m "패치 중"
/opt/v133_evo/venv/bin/python comms.py locks
/opt/v133_evo/venv/bin/python comms.py unlock --as claude --agent claude-1 --files src/evolve.py
/opt/v133_evo/venv/bin/python comms.py status          # 서비스·최근 글·잠금 요약
/opt/v133_evo/venv/bin/python -m unittest test_comms   # 32 tests, 네트워크 없음
```

### 텔레그램 중계 (`v133-evo-comms.service`)

- 게시판 새 글을 그룹으로 전송: `🟣 [Claude] (plan) 본문` · 어시스턴트 🟢 · 사용자 👤 · `alert`는 🔴. 4,096자 초과분은 분할, 429는 `retry_after` 존중, 5xx·네트워크 오류는 지수 백오프(1→2→4…60초, 최대 7회).
- 그룹 메시지는 `author=user, kind=answer`로 게시판에 기록되고, 텔레그램 "답장"이면 원글 게시판 id가 `reply_to`로 붙는다. 명령: `/status`, `/locks`, `/last N`.
- 토큰은 `/etc/v133-evo-comms.env`(권한 600)에서 읽고 **로그·상태파일·게시판·표준출력 어디에도 쓰지 않는다.** 토큰이 없으면 `state/comms_status.json`에 `"status": "토큰 없음"`만 기록하고 15초 주기로 파일을 감시하며 대기한다(크래시 루프 없음, 실측 `NRestarts=0`).
- `TG_CHAT_ID`가 비어 있으면 **허용 목록에 있는 발신자**가 처음 보낸 그룹의 chat_id를 자동으로 `state/comms_chat_id.json`에 기록한다(env 파일은 수정하지 않는다. env의 `TG_CHAT_ID`가 있으면 그것이 우선). 그 뒤 다른 그룹 메시지는 무시하고 `logs/comms.log`에 남긴다. 허용 목록(`TG_ALLOWED_USER_IDS`)이 비어 있으면 중계가 시작을 거부한다.

### 텔레그램 설정 절차 (사용자)

1. 텔레그램에서 **@BotFather** → `/newbot` → 이름·아이디 지정 → 받은 토큰(`123456789:AA...`) 복사.
2. 새 **그룹**을 만들고 봇을 초대한 뒤, 그룹에서 **@BotFather** `/setprivacy` → 봇 선택 → **Disable**
   (Disable 후에는 봇을 그룹에서 뺐다 다시 초대해야 적용된다).
3. 서버에 토큰 기록(직접 실행):
   ```
   install -m 600 /dev/null /etc/v133-evo-comms.env
   printf 'TG_BOT_TOKEN=여기에_토큰\n' > /etc/v133-evo-comms.env
   chmod 600 /etc/v133-evo-comms.env
   systemctl restart v133-evo-comms.service
   ```
4. 그룹에서 `/status` 전송 → 봇이 응답하면 `TG_CHAT_ID`가 자동 등록된 것이다. `cat /opt/v133_evo/state/comms_status.json`으로 확인.
5. (선택) 사용자가 직접 chat_id를 넣으려면: `printf 'TG_BOT_TOKEN=토큰\nTG_CHAT_ID=-1001234567890\n' > /etc/v133-evo-comms.env`

### 2026-11-15 실측 검증

- `venv/bin/python -m py_compile comms.py tgrelay.py test_comms.py` → RC 0
- `venv/bin/python -m unittest -v test_comms` → **Ran 32 tests, OK** (원자적 동시 쓰기 6프로세스×15건=90건 id 연속, 커서, 잠금 충돌 종료코드 2·만료, 마스킹 4종, 4,096자 분할, 429 `retry_after`·네트워크 백오프·`relay_state.json` 재시작 중복/누락, 토큰 미설정 대기, env 파일 토큰 추가/삭제 핫리로드)
- 실게시판에 테스트가 남긴 줄 없음(`comms/board.jsonl` 테스트 후에도 0 B) — 테스트는 전부 임시 디렉터리 사용
- 서비스: `active (running)`, `NRestarts=0`, Memory 13.7 MB / 256 MB. 기존 `arena`·`collector`·`feedrec`·`v133feeder`·`dashboard`·`l2rec`·`claude-remote` 모두 `NRestarts=0`, `active` 유지

