# TERMS_V2 사전 준비 — 사전등록 코드 스냅샷 편차 기록 (2026-11-19 22:5x KST)

11-20 09:00 `TERMS_V2` 단독 활성화 전 사전 준비(N1·N2·V2 유닛·기록기·kline 가드)에서, 사전등록
스냅샷 `reports/code_sha256_20261119.txt`(25종) 중 **2건이 의도적으로 바뀌었다**. 이 문서가 그 편차의
근거·전후 해시·영향 범위를 남긴다.  (동결 9파일 `reports/terms_v2_sha256.txt` 는 **9/9 OK 유지**.)

## 바뀐 파일 (25종 중 2건)

| 파일 | 이전 sha256 | 이후 sha256 | 이유 |
|---|---|---|---|
| `src/mh/report.py` | `a9cad0b0975f762d…` (동일) | `751f6f3f2a2510f3b45aacbaff98492e7a02da75caa533a55680cfc7cdcdea60` | N1: V2 리포트 접미사 |
| `/etc/systemd/system/v133-evo-mh-kline-refresh.service` | `080cf8b38cd0de19…` | `5e201b91b09ca30aa207d128f33830f197f2df77333ee1fb2d25214343e4f9ba` | `ExecCondition` 가드 수정 |

25종 밖이지만 함께 바뀐 파일:

| 파일 | 이전 | 이후 |
|---|---|---|
| `src/mh/overlay.py` | `d4f503bbce4b3d7c…` (25종 목록에 없음) | `524440c43a8bd33fcd9a9d3b21443f64842717305b19d07c55e2bcf0463996fa` |

신규 파일(기존 해시 없음): `src/mh/test_report_split.py`(`e69547c380e0f8d3…`),
`analysis/v2_cycle_log.py`, V2 유닛 6종, `deploy/20-alt.conf`(`f35846dd9233544f…`).

## 왜 바뀌었나

1. **N1 — V2가 V1 리포트를 덮어쓰는 결함**(2026-11-19 21:00 Opus 지적, 코드로 확인).
   `report.py:215` 의 이름은 `C.REPORT_DIR` 고정이라 V2 러너·V2 paper 가 같은 `reports/mh_latest*.md` 를
   덮었다.  `_base_name()` 을 두어 **V2 일 때만** `mh_latest_v2[_<lane>]` / `overlay_<lane>_v2_latest.json`
   을 쓴다.  `MH_TERMS` 미설정(V1)에서는 이름식이 종전과 **문자열 단위로 동일**하며,
   `src/mh/test_report_split.py` 6건이 V1 이름 불변·V2 이름 분리·두 이름의 서로소를 검사한다.
2. **kline 가드 — `systemctl is-active` 가 `activating` 에도 rc=3** 을 주어(2026-11-19 21:13 실측)
   슬롯이 도는 중에 `! is-active --quiet` 가드가 열렸다.  `ActiveState` 를 직접 읽어
   `inactive|failed|빈 값(유닛 없음)` 만 허용한다.  가드 목록에 `paper@1d`·`paper-v2@4h` 를 추가했다.

## 사전등록 의미에 대한 영향: 없음

- 동결 9파일(panel·feats·mhconfig·flowhist·paper·test_terms_v2·pair_maker_eval·flow_symbols·flowhist_run)
  **무변경, 9/9 OK**.  게이트 문턱(`PROMOTE_*`), 홀드아웃 t, ρ 컷, 피처 정의, 패널·창 상수, 동결 시각
  상수(`TERMS_V2_FREEZE_MS`) 전부 그대로다.
- 바뀐 두 파일은 **출력 파일 이름**과 **동시 쓰기 회피 가드**뿐이며, 사이클·게이트 계산 경로에 닿지 않는다.

## 11-20 08:30 점검에서의 읽는 법

- `sha256sum -c reports/terms_v2_sha256.txt` → **9/9 OK** (그대로).
- `sha256sum -c reports/code_sha256_20261119.txt` → **23/25 OK + 위 2건 FAILED**.  이 2건은 위 표의
  의도된 편차이며, 활성화 차단 사유가 아니다.  (25/25 를 기대하는 체크리스트는 이 문서를 근거로 읽는다.)
- `git` 저장소가 아니므로 원본 백업은 `src/mh/report.py.bak_n1_20261119_n1`,
  `src/mh/overlay.py.bak_n1_20261119_n1`,
  `/etc/systemd/system/v133-evo-mh-kline-refresh.service.bak_20261119_n1` 에 있다(롤백용).

기록 시각: 2026-11-19 (KST) · 작성: assistant (서브에이전트, Opus 검증 APPROVE 경유)
