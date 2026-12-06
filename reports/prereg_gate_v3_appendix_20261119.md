---
title: "게이트 V3 사전등록 부록 A (2026-11-19) — V2 seed · dedup · V3 활성 조건"
kind: report
---

# 게이트 V3 사전등록 부록 A — 11-20 V2 seed 규정 · dedup 규칙 · 11-21 V3 활성 조건

**동결 2026-11-19 11:06 KST** (이 시각 이후 이 파일도 사후 변경 금지) · 대상 `src/mh` 승격 게이트
부모 문서 `reports/prereg_gate_v3.md` — 동결 11-19 04:38, **본문 무변경**
sha256 `f76f03593dd69f9076dbcdfda9f56e01f125acccd085ca18a20a4c42b5622205` (`reports/prereg_gate_v3.md.sha256` 와 일치)

동결 근거
- 2026-11-19 09:00 Opus 정기 토론 합의 §F-2 (사용자 승인: "오늘 dedup·kline·rr 경보 적용 + 11/20 V2 seed 규정 → 11/21 V3 활성화")
- 그 토론의 실측: `dup_of` 운영 경로 미작동(cycle 472행 `demoted_dup` **0**), 24시간 게이트 시도의 대부분이 이미 게이트한 북의 사본
- 2026-11-19 10:32 Opus 코드 리뷰(1차, CHANGES-REQUIRED → 전 항목 반영) — 이 부록 B-1·B-6 과 §D 의 근거
- 부모 문서 §11 은 "V2 새 DB 의 seed 절차·N 규정"과 "dedup" 이 비어 있어 11-20·11-21 절차를 이대로는 실행할 수 없다. 이 부록이 그 빈 곳만 채운다.

> 부모 §3~§5(함수 정의·경계 규칙·판정식)와 §12(금지 규칙)는 **그대로**다. 이 부록은 문턱·규칙을
> 바꾸지 않는다. 11-21 활성화의 새 조건 4개만 추가한다.

---

## A. 11-20 09:00 V2 seed 절차 (동결)

`MH_TERMS=V2` 는 11-20 00:00 UTC(09:00 KST) 이전에 import 되면 거부되므로(`mhconfig.py` freeze),
V2 DB 는 **09:00 이후**에 만들어야 한다. 그런데 08:50 N_eff 스냅샷은 "그 유닛이 쓸 DB"를 읽어야
한다(부모 §11-5). 그래서 스냅샷 전에 **V1 DB 사본을 seed** 해 둔다 — `MH_TERMS` 없이 도는
`v3_neff_snapshot.py` 는 freeze 검사를 하지 않으므로 스냅샷은 성립한다.

**08:45 (KST) — seed**
1. `mh-rr` 비활성 확인(`systemctl is-active v133-evo-mh-rr.service` = `inactive`) — 부모 §11-4.
   08:58 에도 active 면 그날은 **V2 활성화만 하고 V3 는 켜지 않는다**.
2. V1 DB 정합: `sqlite3 db/mh.sqlite "PRAGMA wal_checkpoint(TRUNCATE)"` 후
   `sqlite3 db/mh.sqlite ".backup db/mh_v2.sqlite"` (`.backup` 은 단일 일관 사본을 만든다 — `cp` 금지).
3. `db/mh_v2.sqlite` 에서:
   - `DELETE FROM paper; DELETE FROM paper_pos;` · `UPDATE genomes SET paper=0, paper_since=NULL;`
   - **미게이트 엘리트에 `gated_ts = <seed 시각>` 을 찍는다.**
     대상은 `status='elite' AND gated_ts IS NULL` 전 레인이다. 2026-11-19 09:41 실측 **709개**
     (4h 129 · 1h 147 · 1d 143 · 15m 146 · 5m 144). 찍지 않으면 V1 계보가 V2 에서 **재게이트**되어
     V1↔V2 비교가 오염되고, 잠금 홀드아웃을 다시 읽는다.
   - `keys_seen` · `trial_ledger` · `elite_returns` · `genomes`(엘리트·이력)는 **보존**한다.
   - V1 에서 `status='promoted'` 인 행이 있으면 **그대로 복사**한다(현재 0건). `gated_ts` 가 이미 있고
     V2 게이트가 다시 판정하지 않는다. 페이퍼는 위에서 비웠으므로, V2 유닛의 첫 사이클이
     승격·상위 엘리트를 다시 shadow 추적한다. V1 승격은 **V1 게이트의 증거**이고 V2 판정이 아니다 —
     보고서에 V2 승격으로 쓰지 않는다.
4. `MH_STATE_DIR=/opt/v133_evo/state/mh_v2` 디렉터리 생성(빈 상태로 시작).

**N 정의 (동결)**
- V2 DB 의 N = `SELECT SUM(n_trials) FROM trial_ledger` — 즉 **N_seed + V2 누적**. 레인별 N·V3 전용
  원장 분리는 금지(부모 §4·§12).
- **N_seed = 08:45 시점 `db/mh_v2.sqlite` 의 `SUM(n_trials)`** 를 그대로 적는다. 11-19 09:41 V1 값은
  **695,962**, 11-19 10:50 값은 **711,962** (하루에도 +9% 움직인다). 확정값은 08:45 에 측정해
  `reports/v3_activation_20261120.md` 와 그날 첫 `runs.notes` 에 남긴다.
- seed 후 V1 이 계속 평가한 시행은 V2 의 N 에 들어가지 않는다(N 이 2배가 되어도 문턱은 +2.6%).
- `var_sr`(V2 경로 전용)은 초기에 V1 이력과 섞인다 — 기록만 하고 V3 는 쓰지 않는다.

**09:00 이후** — `MH_TERMS=V2` 별도 유닛 기동(`MH_DB=db/mh_v2.sqlite`, `MH_STATE_DIR=state/mh_v2`),
`MH_GATE_V3` **미설정**(V3 는 11-21). 부모 §11-1 의 해시 확인(9/9 OK + prereg sidecar)을 먼저 한다.

---

## B. dedup 규칙 (2026-11-19 라이브 적용)

**결함(11-19 토론 확정)**
- `db.dup_of` 는 cycle 경로에서 **한 번도 작동한 적이 없다**: `evolve` 가 승격 키만 `series` 로 넘겨
  엘리트 후보는 `key not in series` → 항상 None. `gate_log` cycle `demoted_dup` **0/472**
  (8건은 전부 `rereview_v2`). 비교 집합도 `status='promoted'` 뿐이었고 그 레인이 승격 0이면 영원히 침묵.
- 그래서 24시간 게이트 시도 144건(4h 60 · 1h 60 · 1d 24, 11-18 10:11~11-19 10:11) 중
  **133건(92%)** 이 이미 게이트한 북의 사본(|ρ|>0.85)이었다. 사본마다 잠금 홀드아웃을 다시 읽었다.

**규칙 (동결)**
1. **게이트 진입 전 차단**(`evolve.gate_todo`): 후보의 **선택구간** 수익류를 **참조 집합**과
   `_overlap_corr` 로 비교한다. `|ρ| > 0.85` 면 `gate_log(verdict='skipped_dup', dup_of=상대키)` 로
   기록하고 `gated_ts` 를 찍어 재시도하지 않으며, **홀드아웃을 읽지 않는다**. 게이트 좌석은 다음
   후보로 넘어간다(사본은 심사한 좌석이지 소비한 좌석이 아니다).
2. **참조 집합 = 게이트 통계가 있는 책**(`gated_ts IS NOT NULL AND dsr IS NOT NULL` — `dsr` 이
   있다는 것이 곧 홀드아웃을 읽었다는 뜻이다) + 같은 호출에서 이미 채택된 후보.
   - `skipped_dup` 사본은 `dsr` 이 NULL 이므로 참조가 아니다(사본의 사본으로 사슬이 생겨
     ρ(C,A)≤0.85 인 C 가 막히는 것을 방지).
   - 11-20 seed 가 찍는 `gated_ts`(미게이트 엘리트 709개, `dsr` NULL)도 참조가 아니다. 그렇지 않으면
     V2 에서 V1 엘리트의 자식 대부분이 "아무도 시험하지 않은 책"과의 사본으로 사라져 게이트 큐와
     V1↔V2 비교가 함께 오염된다.
   - 참조 스트림이 없는 책의 수는 `runs.notes.dedup.ref_no_stream` 에 기록한다.
     11-19 11:02 실측: 4h 참조 306 중 스트림 191(없음 115) · 1h 165/165 · 1d 69/69 ·
     미게이트 엘리트 4h 129 · 1h 147 · 1d 145 → **큐 고갈 없음**.
   - 같은 호출 안에서 사본으로 막힌 후보의 상대가 `expired`/오류로 `gated_ts` 를 못 받으면, 그 사본은
     다음 사이클에 재심사되지 않는다(영구 `skipped_dup`). 드문 경로이며 엄격한 방향이다.
3. **2차 안전망**(`db.dup_of`): 후보 자신의 스트림을 포함해 **(fitness, id) 가 더 나은 elite·promoted**
   와 대칭 비교, 컷 **0.85**(이전 0.90). 통과했는데 사본이면 `demoted_dup`. 같은 레인의 스트림만
   넘기므로 레인 간 비교는 일어나지 않는다.
4. 컷 0.85 는 `evolve.py` 로컬 상수다(`mhconfig.py` 는 TERMS_V2 해시 대상 — 무변경).
5. **부작용 없음**: N 은 평가 수에서 오므로 게이트 시도가 줄어도 N·문턱은 불변. 선택구간 데이터만 쓰고
   홀드아웃을 읽지 않으므로 forking path 가 아니다.
6. **`skipped_dup` 행은 `genomes.dsr` 이 NULL** 이다(게이트 통계를 만들지 않았다). `mh.report` 는
   `gated_ts` 최근 15행을 출력하므로, 이 행을 `_f(dsr)` 로 포맷하고 결과를 **"사본 생략(dedup)"** 으로
   표시하도록 고쳤다(11-19 Opus 리뷰 BLOCKER #1). 이 수정 없이는 `mh-paper` 의 `report.write()` 가
   `TypeError` 로 실패한다.
7. **되돌리기**(사전 기록):
   `UPDATE genomes SET gated_ts=NULL WHERE key IN (SELECT key FROM gate_log WHERE verdict='skipped_dup' AND ts>=<적용시각>);`
   `DELETE FROM gate_log WHERE verdict='skipped_dup' AND stage='cycle' AND ts>=<적용시각>;`
   코드 원복은 `src/mh/{evolve,db,validate,report}.py.bak_dedup_20261119` 로 mv.
8. **범위**: dedup 은 `mh.evolve` 를 도는 모든 레인(4h·1h·1d, 그리고 자기 DB 로 도는 v3ind 레인 포함)에
   적용된다. 참조 집합이 비어 있는 레인(15m/5m·v3ind DB)에서는 아무것도 막지 않는다(무해).

**트립와이어 재정의 (부모 §7)** — 부모는 "레인당 20/일 초과 또는 ρ≥0.85 군집 3건 이상 통과"였다.
dedup 이후 고유 북만 게이트되므로:
- **레인당 고유 승격 20/일 초과** → 동결·재심
- **같은 ρ≥0.85 군집에서 2건 이상 승격** → 동결·재심 (dedup 이 1건으로 줄이므로 3건은 사문이 된다)
- 문턱을 사후에 올리는 것은 여전히 금지. 이 재정의는 **엄격함을 낮추지 않는다**(사본 통과 자체가
  불가능해졌으므로).

**측정(적용 전 재생, 읽기 전용)**: 같은 24h 창에서 컷 0.85 → `skipped_dup` **133 / 게이트 11**,
컷 0.90 → 109 / 35. 예시: 4h `f659df9f~b28c7968` ρ0.908, 1d `fd7401e1~5713d6cf` ρ0.991.
(재생 스크립트는 최소겹침을 고정값으로 썼고 운영 코드는 `max(NOVELTY_MIN_OVERLAP, 짧은쪽/2)` 이므로
운영 수치는 이보다 작거나 같다 — 133은 상한 추정이다.)

---

## C. V3 활성 조건 — 2026-11-21 09:00 (부모 §11 의 11-20 을 대체)

부모는 11-20 활성화를 전제했으나, 그날은 **V2 단독**(통제 실험)이고 V3 는 아래 4조건이 모두
충족될 때 **이르면 11-21 09:01** 에 켠다. 하나라도 어긋나면 **12-11**.

| # | 조건 | 확인 방법 |
|---|---|---|
| 1 | 이 부록 A·B·C 승인(사용자) | 게시판·대화 기록 |
| 2 | dedup 라이브 **24시간 무사고** | 11-19 적용 ~ 11-20 09:00 `gate_log`: `skipped_dup` 만 신규, `stage='cycle'` 예외 0, `demoted_dup` 0, 승격 소수(고유), `mh-paper` 리포트 실패 0 |
| 3 | 골든 동치 `MISMATCH 0` (15케이스, 1e-9) | `analysis/v3_operating_dump.py` → `analysis/v3_spec_ref.py --verify-operating` (픽스처 sha `5b480e68…`) |
| 4 | 08:50 V2 DB **N_eff 스냅샷 동결** + 08:55 재확인 | `MH_DB=db/mh_v2.sqlite analysis/v3_neff_snapshot.py` → sha256 → `MH_V3_SNAPSHOT_SHA256` |

추가 불변(부모 §11-4·6·7 그대로): 08:40 rr 슬롯이 08:58 에 active 면 그날 V3 없음 · 게이트는 스냅샷
파일만 읽고 라이브 재계산 금지 · `h2_index(p) < T` 이고 `h2 > sel_end` — V3 경로는 이 조건이 깨지면
**fail closed**(V2 는 기존대로 `h2=T` fail-open 유지, 동결 비트동일).

**11-21 실행 순서**: 08:45 rr 비활성 확인 → 08:50 스냅샷(sha 기록) → 08:55 골든 15케이스 →
09:01 `MH_GATE_V3=1` + `MH_V3_SNAPSHOT`·`MH_V3_SNAPSHOT_SHA256` 로 V2 유닛 재기동 →
`gate_log.detail.v3` 에 `n_eff · S · S_used · K · N · snapshot_sha256 · q · sr0_ann · thr_ann · den`
기록 확인(`detail.gate_v3_state` 는 스냅샷 상태 — 사용 불가면 `fail_closed` + 이유).

---

## D. 오늘(11-19) 배포·검증 기록

| 항목 | 값 |
|---|---|
| 운영 모듈 | `src/mh/gate_v3.py` (신규) · `validate.py` `gate(..., n_eff=None)` · `evolve.py` (dedup·`series_now`·`_v3_lane`) · `db.py` (`dup_of` 대칭·후보 포함) · `report.py` (skipped_dup 표기, BLOCKER #1) |
| 신규 파일 | `analysis/rr_watch.py` · `analysis/v3_operating_dump.py` · `analysis/rr_replay_dedup.py` · `src/mh/test_dedup.py` · `src/mh/test_gate_v3.py` · `v133-evo-mh-kline-refresh.{service,timer}` · `v133-evo-mh-rr.service.d/10-rr-watch.conf` |
| 플래그 | `MH_GATE_V3` **미설정** (기본 off). off 경로는 같은 패널·DB·`n_trials`·`var_sr` 에서 구코드와 **비트 동일**(2북 전 필드 일치, `v3` 키 없음) |
| 골든 | 15케이스 **MISMATCH 0** (상대 1e-9) |
| 회귀 | `test_mh` 26 · `test_terms_v2` 9 · `test_lanes` 13(5 skip) · `test_dedup` 8 · `test_gate_v3` 8 — 실패 0 |
| 레인 확인 | 1d 레인 V3 `q=5·UPY=365·sr0_ann 2.171·thr_ann 2.998` 정상, `h2<T` 확인(1h 67봉·1d 3봉) |
| dedup 재생 | 24h 144 시도 → 133 skip(0.85, 상한 추정) · 11 게이트 |
| kline | 스모크 516종목/516잡/실패 0/**24초**/2,364봉, 타이머 02·06·10·14·18·22:**02** |
| rr 감시 | 1,740초 경고·1,800초/`SERVICE_RESULT=timeout` 경보. oneshot 은 `ActiveEnterTimestampMonotonic=0` 이므로 `ExecMainStartTimestampMonotonic`(+`ExecStartPre` 표식)으로 측정 |
| 해시 | `reports/terms_v2_sha256.txt` **9/9 OK**(9파일 무변경 — evolve/db/validate/report 는 동결 설계상 해시 밖). 배포 코드·유닛 지문은 `reports/code_sha256_20261119.txt` 에 별도 기록 |

---

## E. 개정 이력

| 일시(KST) | 내용 |
|---|---|
| 2026-11-19 10:22 | 최초 초판. A(11-20 V2 seed·N_seed) · B(dedup 0.85·dup_of 대칭) · C(V3 11-21 4조건) · D(당시 검증) |
| 2026-11-19 10:55 | Opus 리뷰(1차) 반영 — ① B-2 **참조 집합을 "홀드아웃을 읽은 책"으로 한정**(seed 표식·skipped_dup 제외, `ref_no_stream` 기록) ② B-6 `skipped_dup` 행의 `dsr NULL` → `report.py` 수정(BLOCKER) ③ A-3 V1 `promoted` 행 처리 명문화 ④ B-8 dedup 범위(v3ind 포함, 빈 참조 집합은 무해) ⑤ C·D 에 V3 경로 `h2` fail-closed·`gate_log.detail` 필드·1d 레인 상수 확인 추가 |
| **2026-11-19 11:06** | Opus 리뷰(2차, APPROVE) 반영 — ① B-2 참조 규칙을 `gated_ts AND dsr` 로 단순화(구 gate_log 이전 게이트 북 포함, 4h 306/191) + 같은 배치 사본의 `expired` 경계 명문화 ② B-6 표기를 `미판정(사본·seed)` 로 ③ V3 경로는 `h2 <= sel_end` **와** `h2 >= T` 둘 다 fail closed 이고 그때 홀드아웃 통계를 쓰지 않는다(부모 §6) ④ 배포 순서에 `report.py` 를 evolve 앞에 추가 ⑤ `series_now`(2차 안전망)도 같은 참조 집합 사용 |
