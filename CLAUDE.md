# V133 EVO — Claude Code 작업 컨텍스트

이 디렉터리는 **100% 페이퍼(모의) 자동진화 트레이딩 연구 환경**이다.
서버: `research-host` (Ubuntu 26.10, 8 vCPU / 32 GB RAM / 600 GB 디스크), 대시보드 `127.0.0.1:8080`(서버 안쪽만, SSH 터널·TLS 프록시로 접속).
Bybit **공개** 시세(WebSocket/REST)만 읽고, 모든 체결은 가상 체결이다. 여기서 만드는 것은 "연구 자동화"이며 실행(실주문)이 아니다.

## 절대 규칙 (어겨서는 안 되는 것)

1. **실계좌 주문 금지.** Bybit 주문 API(`/v5/order/create` 등) 호출 코드를 추가하지 않는다. API 키를 요구·저장·사용하지 않는다. 주문·포지션 관련 함수가 필요하면 페이퍼 엔진 안에서만 만든다.
2. **`/opt/v133/v133_repo`는 읽기 전용.** 이곳은 실계좌 엔진이 들어 있는 V133 원본 저장소다(현재 기동하지 않음). 지표 계산용 `server/ind_local`만 import 해서 읽고, 그 저장소의 파일을 수정하거나 서비스를 띄우지 않는다.
3. **`src/` 수정은 신중하게.** 다른 작업(사람 또는 다른 에이전트)이 동시에 `src/`를 고치고 있을 수 있다. 편집 전에 `git`이 없는 디렉터리이므로 파일 타임스탬프(`ls -l src/`)를 확인하고, 되돌릴 수 있게 `.bak` 또는 사본을 남긴다. 편집 후에는 `python -m py_compile` 과 관련 `test_*.py`만 돌리고, **서비스 재시작은 사용자 확인 후**에 한다.
4. **운영 중 서비스는 함부로 재시작하지 않는다.** `v133-evo-collector`를 재시작하면 `Requires=` 때문에 `v133-evo-arena`가 함께 재기동되고, 아레나가 메모리에 들고 있던 미청산 페이퍼 포지션은 원장에 기록되지 않은 채 사라진다(2026-11-14 실측 263·274개 소실). `v133-evo-arena`만 단독 재시작해도 그 시점의 미청산 포지션은 같은 이유로 사라진다(2026-11-15 14:33 설정 반영용 단독 재시작 사례).
5. **`data/` 삭제 금지.** `data/ticks/`가 진화 리플레이의 원천이다. 용량이 급하면 오래된 날짜만, 사용자 확인 후 지운다(2026-11-15 기준 `data/` 590 MB, 디스크 600 GB 중 3% 사용 — 여유 충분).
6. 설정의 페이퍼 가드(`PAPER_NOTIONAL_USD`, `FEE_BPS_ROUND_TRIP` 등)를 0으로 만들거나 우회하지 않는다. 성과 수치는 이 비용 모델 위에서만 의미가 있다.

## 디렉터리 구조

| 경로 | 내용 |
|---|---|
| `src/` | 실행 코드. `collector.py`(L1 수집) · `arena.py`(L2 페이퍼 아레나) · `evolve.py`(L3 진화) · `dashboard.py`(Flask :8080) · `v133_feeder.py`(V133 지표 피더) · `feedrec.py`(공개 체결·청산 기록기) · `flowbackfill.py`(Bybit 아카이브 백필) · `discover.py`(축1 오프라인 알파 발굴) · `exittune.py`(축2 청산 TP/SL/트레일/보유 그리드 튜닝 → `state/exit_policy.json`) · `features.py`(피처 정의 `FEATURE_COLUMNS`) · `config.py`(모든 상수) · `strategies.py`(전략군·게놈) · `v133_bridge.py`(피드→전략 브리지, 플러그인) · `ledger.py` · `bybit.py`(공개 시세 클라이언트) · `test_*.py` · `bench_*.py` · `seed_*.py` |
| `state/` | 서비스가 쓰는 최신 JSON. `arena_status.json`, `collector_status.json`, `v133_feeder_status.json`, `v133_signals.json`, `v133_signal_history.jsonl`(72h, 진화 리플레이 원천), `feedrec_status.json`, `flowbackfill_status.json`, `evolution_status.json`, `universe.json`, `live_snapshot.json`, `meta_filter.json`, `discover_status.json`, `exit_policy.json` |
| `analysis/` | `beta_tick.py`(틱 벤치마크 대비 베타 귀속 분석, 읽기 전용) · `null_bench.py`(단타 아레나 무작위 진입 귀무·BH-FDR·DSR, 읽기 전용) |
| `src/mh/` | **중장기(mh) 레인**(2026-11-15 추가, 기존 코드와 독립): `histfetch` 공개 과거데이터 · `panel` 4h 시점기준 패널 · `feats` GP 터미널/연산자 · `genome` GP·캐리·LightGBM 게놈과 변이/교배 · `backtest` · `validate`(워크포워드·잠금 홀드아웃·DSR·시간이동 귀무) · `evolve`(섬·대리모델·2단계 평가) · `paper`(무상태 전진 페이퍼) · `report` · `l2rec`/`fillmodel`(L2 기록·체결비용 모델) · `test_mh.py`/`test_l2rec.py`. 설명은 README 「중장기(mh) 레인」 |
| `db/mh.sqlite` | mh 레인 원장: `genomes`(아카이브·엘리트·승격) `elite_returns` `runs` `paper` `paper_pos` |
| `data/hist/` · `data/l2/` | mh 과거 데이터(1h봉·펀딩·OI·프리미엄 parquet, `panel_4h.npz` 캐시) · L2 1초 샘플 |
| `db/arena.sqlite` | 거래 원장(SQLite, 2026-11-15 약 220 MB · 누적 약 14.6만 거래). 테이블: `trades` `strategies` `champions` `strategy_scores` `evolution_runs` `events` |
| `reports/latest.md` · `latest.json` | 가장 최근 진화 리포트(2시간마다 갱신). 과거분은 `evolution_YYYYmmdd_HHMMSS.md/json` |
| `reports/opus_debate_latest.md` | **최신 Opus 정기 토론 결과**(어시스턴트 × Claude Opus, 매일 09:00·21:00 KST 갱신): 이번 라운드 결론·실측 근거·코드 결함 합의안·한 달 로드맵·결정 대기 항목. `/opt/v133_evo` 세션은 여기부터 읽는다 |
| `data/` | `ticks/YYYY-MM-DD/*.parquet`(2초 스냅샷) · `v133_klines/<tf>/<SYM>.parquet` · `v133_local/`(청산 `liq_*.jsonl`, 흐름 `floww_*.parquet`, 아카이브 캐시 `cache_g3/`) |
| `logs/` | 서비스별 `.log`/`.out`/`.err` |
| `deploy/` | systemd 유닛 초안(설치본과 일부 값이 다를 수 있음 — 실제 값은 `systemctl cat`) |
| `venv/` | 파이썬 3.14 가상환경. **모든 실행은 `/opt/v133_evo/venv/bin/python`으로** |
| `README.md` | 설계·실측·명령의 원본 문서. 수치·동작을 확인할 때 1차 근거로 읽는다 |

## 서비스 (systemd)

| 유닛 | 역할 | 참고 |
|---|---|---|
| `v133-evo-collector.service` | Bybit 상위 50종목 2초 스냅샷 → parquet | 재시작 시 arena 동반 재기동 |
| `v133-evo-feedrec.service` | `publicTrade`·`allLiquidation` WS 기록 | 청산·흐름 지표의 원천 |
| `v133-evo-flowbackfill.timer` | 매시 :20, 지난 UTC 일자 공식 아카이브 백필 | `systemctl start v133-evo-flowbackfill.service`로 수동 1회 |
| `v133-evo-v133feeder.service` | 60초마다 V133 지표 19종 → `state/v133_signals.json` | 네트워크 없이 `--selftest` 가능 |
| `v133-evo-arena.service` | 최대 20,000전략 동시 페이퍼 매매(2026-11-15 실제 live 2,628) | DB 쓰기 주체 |
| `v133-evo-evolve.timer` | **2026-11-15 18:40 비활성화(단타 개발 중단)**. 원래 짝수시 :00 진화 1사이클 | `TimeoutStartSec=5400`, 8워커, `--children 500` |
| `v133-evo-exittune.timer` | **2026-11-15 18:40 비활성화**. 원래 홀수시 :05 축2 청산 튜닝 | `TimeoutStartSec=3600` |
| `v133-evo-discover.timer` | **2026-11-15 18:40 비활성화**. 원래 홀수시 :30 축1 알파 발굴 | `TimeoutStartSec=3600`, `state/discover.lock` |
| `v133-evo-beta.timer` | 짝수시 :40, 베타 귀속 분석(`analysis/beta_tick.py --days 2`) | 읽기 전용, `TimeoutStartSec=1800` |
| `v133-evo-dashboard.service` | gunicorn `127.0.0.1:8080`, 읽기 전용 SQLite(`mode=ro`) | 업그레이드 배포 후: 루프백 바인드, 비루프백이면 자격 증명 필수(`DASHBOARD_USER`/`DASHBOARD_PASSWORD`). 이전: 공개·비밀번호 잠금 없음 |

각 유닛은 `MemoryMax`(수집 8G / 아레나 6G / 대시보드 1G / 진화 24G / 피더 8G / 기록기 6G / 백필 10G / 발굴 14G / 청산튜닝 10G / 베타 8G)와 자동 재시작이 걸려 있다.
| `v133-evo-mh-evolve.timer` | 홀수시 :40, mh 진화 1사이클(18분 예산, 8워커, Nice 10) | `MemoryMax=18G` |
| `v133-evo-mh-paper@4h.timer` | 02/06/10/14/18/22:07, 4시간 레인 전진 페이퍼(공개 데이터 갱신 → 원장 추가) | 템플릿 `MH_TF=%i`, 무상태·재시작 안전 |
| `v133-evo-mh-paper@1h.timer` | 02/06/10/14/18/22:12, 1시간 레인 전진 페이퍼 | 드롭인 `MH_PAPER_ARGS=--skip-refresh`(:07 갱신 재사용). 2026-11-17 이전 `v133-evo-mh-paper.timer`(비템플릿)는 비활성 |
| `v133-evo-mh-histfetch.timer` | 매일 04:50, 821종 과거 데이터 증분 백필 | `MemoryMax=4G` |
| `v133-evo-mh-histfetch-5tf.timer` | 01/05/09/13/17/21:20, kline_5·kline_15만 증분(`--kinds none --intervals 5,15 --all-crypto --no-refresh`) | `MemoryMax=6G`·Nice 15, 일일 백필과 상태 파일 분리 |
| `v133-evo-nullbench.timer` | 02/08/14/20:50, 단타 아레나 무작위 벤치마크(읽기 전용) | `MemoryMax=6G` |
| `v133-evo-l2rec.service` | 주요 20종 L2 호가·체결 1초 기록(`data/l2/`, 약 0.23 GB/일) | 드롭인 `l2rec.service.d/symbols.conf`로 종목 지정 |

배치 작업 시각표(KST): `:07` mh 페이퍼 4h · `:10`/`:40` mh 5-TF 라운드로빈(rr, 28분 슬롯) · `:12` mh 페이퍼 1h(4시간마다, :07 직후) · `:20` kline_5/15 백필(4시간마다)·flowbackfill(매시) · `:40` 베타(짝수시) · `:50` 무작위 벤치마크(6시간마다) · 04:50 mh 과거 백필(일일). 수동 실행은 이 슬롯을 피한다.

## 지금 돌아가는 로직 요약

- **비용 모델**: 단일 종목 왕복 수수료 11 bps + 슬리피지 1 bps/체결, 페어 양다리 24 bps. 모의 명목 $100/거래. 순이익이 나려면 이 비용을 넘는 엣지가 필요하다.
- **전략군**: 미시구조 12종 + V133 지표 조합(`v133_ext`/`v133_ext_src` — `AND`/`QUORUM`/`SUM`/`sequence`/`veto`) + 하이브리드·페어·고래·VPIN·호가벽·스윙 등 신규 5대 축.
- **진화**: 12시간 특징 이력 리플레이 채점 → LightGBM 메타필터는 **그림자**(거래를 막지 않고 확률만 기록) → 신규 후보는 24시간·20거래 보호 → 72h 기대값 > 0 이면 활성 승격 → 성적 비례 엘리트 번식 + 2부모 교배(`CROSSOVER_SHARE` 0.35) → 회당 자식 생성은 `min(--children, MAX_CHILDREN_PER_CYCLE)`(현재 타이머가 `--children 500`을 넘기므로 **실효 500**, config 1,500은 타이머 인자를 바꿔야 적용됨)·채택 최대 900.
- **주요 상수는 전부 `src/config.py`에 있다**(2026-11-15 14:00 수정본 기준): `MAX_LIVE_STRATEGIES`(20,000), `MAX_CHILDREN_PER_CYCLE`(1,500 — 위 실효값 주의), `CHILD_ADMIT_MAX_PER_CYCLE`(900), `CHILD_MIN_EXPECTANCY_BPS`(-10), `MAX_RETIRE_PER_CYCLE`(900), `CANDIDATE_PROTECT_HOURS`(24)·`CANDIDATE_PROTECT_MIN_TRADES`(20), `CANDIDATE_MAX_IDLE_HOURS`(30), `MIN_ACTIVE_STRATEGIES`(40), `EVOLVE_HOURS`(12), `MIN_EDGE_BPS`(36 — 페어 진입 하한), `MAX_OPEN_PER_STRATEGY`(2), `MAX_TRADES_PER_STRATEGY_DAY`(250, 롤링 24h).

- **mh 레인 스냅샷(2026-11-15 18:15 KST)**: gen 2 · 아카이브 4,738개(정밀 평가 1,665) · 엘리트 157 · **승격 3개 — 모두 델타중립 펀딩 캐리**(이후 2026-11-21 감사 시점: `mh` 현재 승격 0개, `mh_v2` 현재 승격 3개이며 개별 승격은 증거로 인용하지 않는다)(선택 SR 4.0~4.9, DSR 0.97~1.00, 홀드아웃 120일 연 +12.7~14.9%·MDD ≤0.8%) · GP 단면 팩터는 아직 DSR 미통과 · 대리모델 ρ 0.61 · 전진 페이퍼 1바째. 갱신 시 `reports/mh_latest.md` 실측값으로 바꾼다.
- **실측 스냅샷(2026-11-15 15:30 KST)**: gen 20 · 활성 330 / 후보 2,298 / 퇴출 370 · 원장 누적 약 14.7만 거래(2026-11-14 14:41부터, 약 25시간분) · 거래당 평균 gross **-7.7 bps**, 비용 13.2 bps, net **-19.0 bps** · 틱 이력 2일치(`data/ticks/` 11-14, 11-15). 갱신 시 이 줄도 실측값으로 바꾼다.

## 자주 쓰는 확인 명령 (모두 읽기 전용)

```
systemctl status v133-evo-collector v133-evo-arena v133-evo-dashboard v133-evo-feedrec v133-evo-v133feeder --no-pager
systemctl list-timers 'v133-evo-*' --no-pager
tail -n 50 /opt/v133_evo/logs/arena.log

# 전략 풀 현황
sqlite3 /opt/v133_evo/db/arena.sqlite "select status,count(*) from strategies group by status;"
sqlite3 /opt/v133_evo/db/arena.sqlite "select name,family,status,generation from strategies where status='active' order by name limit 20;"

# 리포트·상태
sed -n '1,40p' /opt/v133_evo/reports/latest.md
cat /opt/v133_evo/state/arena_status.json | python3 -m json.tool | head -40

# 채점만 (전략 DB 변경 없음)
cd /opt/v133_evo/src && /opt/v133_evo/venv/bin/python evolve.py --dry-run

# 수동 진화 1회 (타이머와 동일 — 운영 중이면 겹치지 않게 주의)
cd /opt/v133_evo/src && /opt/v133_evo/venv/bin/python evolve.py --hours 12 --children 500 --workers 8
```

## 작업 습관

- 코드를 고치면 `test_*.py` 중 해당 영역(아레나 `test_new_axes.py`, 교배 `test_crossover.py`, 페어 필터 `test_pair_edge_filter.py`, 진화 `test_evo_*.py`)을 먼저 돌린다.
- 바꾼 뒤의 수치는 **추정하지 말고** `arena_status.json`·`reports/latest.md`·`sqlite3`로 실측해 보고한다.
- 주기 진화(2시간 타이머)와 수동 진화가 겹치면 DB 잠금·CPU 경합이 생긴다. 수동 실행 전 `systemctl list-timers`로 다음 실행 시각을 확인한다.
- **개발 방향(2026-11-15 사용자 지시)**: 초단타·단타 전략은 더 개발하지 않는다(무작위 벤치마크상 엣지 없음). 신규 전략·알고리즘 개발은 mh 레인(4시간 이상 보유, 시장중립)과 그 진화 엔진(GP 교배·대리모델·ML 게놈) 강화에 집중한다.
- mh 비용 상수(`PERP_COST_BPS_SIDE` 6.5, `SPOT_COST_BPS_SIDE` 11)는 아레나 상수에서 파생되며 약화하지 않는다. 승격 게이트(DSR·귀무·홀드아웃·BTC 상관)를 느슨하게 만들어 "통과 전략"을 만들지 않는다. 판단은 전진 페이퍼 기록으로 한다.
- 이 시스템에는 실계좌 배포 단계가 없다. 챔피언 전략이 나와도 V133 실계좌로 자동 반영하지 않는다.
- **② AI 소통 게시판 규칙 (어시스턴트·클로드 공용, `src/comms/comms.py`)**: ① 작업 시작 전 `cd /opt/v133_evo/src/comms && /opt/v133_evo/venv/bin/python comms.py read --unread-for claude` 로 어시스턴트가 남긴 글(계획·질문·경고)을 먼저 읽는다(읽은 위치는 `comms/cursor_claude.json`). ② `src/` 파일을 고치기 전에 `comms.py lock --as claude --agent <id> --files <경로들> --ttl 60m "사유"`(`--agent` 또는 `COMMS_AGENT_ID` 필수, TTL 최대 8시간) 로 잠근다 — 다른 작성자가 유효하게 잠근 파일이면 **종료코드 2**와 잠금 주인이 출력되므로 그 파일은 건드리지 말고 다른 일을 하거나 게시판에 남긴다(만료 잠금은 자동 무시). ③ 작업이 끝나면 `unlock` 하고 `comms.py post --as claude --kind done "바꾼 것·이유·실측 수치"` 로 결과를 남긴다(질문 `--kind question`, 답 `--reply-to <id>`, 긴급 `--kind alert`). 사용자가 텔레그램 그룹에서 보낸 메시지는 `author=user` 로 자동 기록되고, 게시판 새 글은 `v133-evo-comms.service` 가 텔레그램으로 중계한다. 비밀(토큰·키)은 게시판에 쓰지 않는다(패턴은 `[REDACTED]` 로 마스킹되지만 원문이 남지 않게 애초에 쓰지 않는다). 상세 사용법은 README 「AI 소통 게시판」.

## 프로젝트 정책 추가 (2026-11-22, 업그레이드 브랜치 `upgrade/2026-11-21`)

위의 절대 규칙·작업 습관은 하나도 바꾸지 않았다. 아래는 추가분이다.

### 실거래 단계 (결정 D13)

- `docs/PROMOTION_TO_LIVE_DESIGN.md`의 단계별 파이프라인(① 탐색 → ② 독립 검증 → ③ 전진 페이퍼 → ④ 그림자 체결 → ⑤ 소액 실거래 → ⑥ 확대 실거래)을 **프로젝트 정책으로 채택**한다. 단계별 진입·퇴출 조건과 판단 주체는 그 문서의 1.2절 표가 기준이다.
- **실행은 이 저장소 밖의 별도 저장소에 둔다.** 절대 규칙 1은 그대로다: 이 저장소에는 주문 코드와 API 키를 넣지 않는다. 위 "이 시스템에는 실계좌 배포 단계가 없다"는 문장도 이 저장소에 대해서는 그대로 맞다. 정책은 "좋은 전략이 나왔을 때 갈 곳"을 정의할 뿐 이 저장소가 주문을 낼 수 있게 만들지 않는다.
- 그 문서가 직접 요구하는 사람의 검토(같은 계열 AI끼리의 승인은 검토로 세지 않는다)와 `[제안]` 표시 수치의 확정은 사용자 몫이다. 확정 전까지 그 수치들은 제안값이다.

### 새 불변식 (어기지 않는다)

1. **비용은 더 엄격해지기만 한다.** 수수료·슬리피지·체결 비용·펀딩·참여율 상한·최소 주문 같은 비용 가정을 더 싸게 만드는 변경을 하지 않는다. 새 비용 항목은 기존 값 위에 더하거나 하한으로만 둔다. 승격·검증 기준도 기존 조건에 AND로만 얹고, 어떤 경로로도 통과가 쉬워지게 하지 않는다.
2. **버전 표식을 지킨다.** `sim_ver`(아레나 원장), `fv`(틱 스키마), `PANEL_VERSION`(mh 패널), 유전자 표식 `pair_ver`·`atr_ver`·`feed_ver`·`rule_ver`·`book_ver`, 피드의 `vt`는 지우거나 다른 뜻으로 재사용하지 않는다. 의미가 바뀌는 수정은 표식을 올려 옛 기록과 구분되게 하고, 다른 버전의 기록은 합산하지 않는다. 기존 유전자의 동작을 바꾸는 버그 수정은 유전자 표식 대신 원장의 `sim_ver`로 구분한다.
3. **현재 에폭·현재 패널 버전의 널 보정 없이는 mh 승격을 하지 않는다.** 게이트 전체의 가짜 통과율을 측정해 상한이 5% 이하로 나온 기록이 없으면 게이트는 fail closed(`not_calibrated`)다. 우회 플래그를 만들지 않는다. 게이트·백테스트·패널 코드나 패널 버전이 바뀌면 보정을 다시 한다. 홀드아웃은 에폭의 읽기 예산을 넘겨 읽지 않는다.
4. **해시 동결 파일을 고치면 개정 항목을 남긴다.** `reports/code_sha256_20261119.txt`·`reports/terms_v2_sha256.txt`에 해시가 있는 파일(사전등록이 동결한 것)을 수정할 때는 `docs/PREREG_AMENDMENT_*.md`에 파일·개정되는 조항·이유(감사 ID 또는 결정 번호)를 적는다. 판정기(`analysis/prereg_pair_gate_*.py`, `analysis/v3_spec_ref.py`)와 `reports/` 아래 파일은 수정하지 않는다.

결과 정리: 감사 항목별 처리 결과는 `docs/UPGRADE_OUTCOMES_20261122.md`, 해시 동결 파일 변경과 12-15 판정의 처리는 `docs/PREREG_AMENDMENT_20261122.md`, 배포 순서는 `ops/DEPLOY_PROCEDURES.md`와 `ops/MIGRATION.md`에 있다.
