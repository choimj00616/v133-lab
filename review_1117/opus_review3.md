## 1. 최종 판정: **적용 가능**

수정할 항목은 없습니다. 2차 리뷰 때 "수정 후 적용"이던 a도 이제 적용해도 됩니다.

## 2. M9 처리 확인
- **M9는 닫혔습니다.**
  - `trial_stats`는 이제 `COALESCE(sr_n,n1) > 0`인 행만 분산 계산에 넣고, 분모는 `SUM(COALESCE(sr_n,n1))`입니다. `NULLIF`는 빠졌습니다.
  - `migrate()`와 시드 스크립트는 시드 행에 `sr_n=0`을 씁니다.
  - N(`SUM(n_trials)`)은 그대로라서 게이트가 느슨해질 수 없고, 엄격해지는 방향으로만 움직입니다.
  - 2차 때 지적한 `sr_n=0` 경로(sr_bar가 전부 유한하지 않은 행)도 같은 조건으로 걸러집니다.
- **staging 수치를 따로 재계산했고 일치합니다.**
  - 라이브 `mh.sqlite`를 읽기 전용(`mode=ro`)으로 열고, 4h gen16을 빼고 나머지는 n1을 분모로 다시 계산했습니다.
  - 4h 4.660655e-04, 1h 7.734968e-03, 1d 4.292252e-03, 15m 8.332724e-03, 5m 9.342923e-03으로 다섯 레인 모두 같습니다.
  - 15m·5m은 행이 1개뿐이라 "나머지 행의 중앙값"이 없습니다. 그래서 시드 규칙이 성립하지 않고 `sr_n=n1`로 남습니다. 맞는 처리입니다. 표본은 각각 513개, 433개로 30 이상이라 분산이 계산됩니다.
- **delta 범위는 의도한 것만 건드렸습니다.** `db.py`의 migrate 시드 값과 `trial_stats` 쿼리, docstring과 주석, `test_lanes` 시드 단언("제외" 기준, 15% 이상 차이 확인), 시드 스크립트의 UPDATE 값과 출력 문구만 바뀌었습니다. 2차에서 고치라고 한 "looser hurdle" 문구도 정정됐습니다.
- **라이브 DB는 아직 손대지 않은 상태입니다.** `sr_n` 컬럼이 없습니다. staging의 `data`가 라이브 `data`를 가리키는 심링크이지만 DB는 오염되지 않았습니다.

## 3. 남은 치명·중대: **없음**
경미한 것이 하나 있습니다(막을 정도는 아님). `ledger_add`의 upsert는 `sr_n=COALESCE(sr_n,0)+excluded.sr_n`입니다. 시드 행과 같은 (lane, gen)에 다시 쓰이면 시드 행이 분산 계산에 다시 들어갑니다. 4h 최대 gen이 56이라 지금은 일어날 수 없습니다.

**지금 시점 주의:** `v133-evo-mh-rr.timer`의 다음 실행이 12:10입니다. 적용은 rr 타이머를 멈추고 서비스가 `inactive`인 것을 확인한 뒤에 하세요. 구 paper 타이머 전환은 14:07 전에 끝내야 합니다.

## 4. 적용 후 30분 내 확인 명령
```bash
# 1) 시드/sr_n 상태: 4h gen16만 sr_n=0, NULL 0행
sqlite3 "file:/opt/v133_evo/db/mh.sqlite?mode=ro" "select lane,gen,n1,n2,sr_n from trial_ledger where sr_n is null or sr_n<>n1;"

# 2) 레인별 분산 (4h 4.66e-4 ±5% 밖이면 a 중단)
sqlite3 "file:/opt/v133_evo/db/mh.sqlite?mode=ro" "select lane,sum(sr_n),printf('%.6e',(sum(sum_sr2)/sum(sr_n)-(sum(sum_sr)/sum(sr_n))*(sum(sum_sr)/sum(sr_n)))*sum(sr_n)/(sum(sr_n)-1)) from trial_ledger where coalesce(sr_n,n1)>0 group by lane;"

# 3) 코드 컴파일 + 레인 테스트
cd /opt/v133_evo/src && /opt/v133_evo/venv/bin/python -m py_compile mh/db.py mh/evolve.py mh/paper.py && for tf in 4h 1h 1d 15m 5m; do MH_TF=$tf /opt/v133_evo/venv/bin/python mh/test_lanes.py || echo "FAIL $tf"; done

# 4) 타이머: :07 paper 타이머가 하나뿐인지, rr 재개 여부
systemctl list-timers 'v133-evo-mh-*' --no-pager

# 5) 1h drop-in 반영 확인
systemctl cat v133-evo-mh-paper@1h.service --no-pager

# 6) 첫 실행 로그 (refresh_failures·last_bar 확인)
tail -n 40 /opt/v133_evo/logs/mh_paper.out; ls -lt /opt/v133_evo/state/ | grep -i -E 'mh|paper' | head

# 7) 게이트가 다시 살아났는지 (var=None/fail-closed가 사라져야 함)
sqlite3 "file:/opt/v133_evo/db/mh.sqlite?mode=ro" "select * from gate_log order by rowid desc limit 5;"

# 8) 강등 2건의 1h paper 행 생성
sqlite3 "file:/opt/v133_evo/db/mh.sqlite?mode=ro" "select lane,count(*),max(ts) from paper group by lane;"

# 9) e: 강제청산 거래 기록 + 아레나 무재시작 확인
sqlite3 "file:/opt/v133_evo/db/arena.sqlite?mode=ro" "select count(*),max(exit_ts) from trades where exit_ts > strftime('%s','now','-30 minutes');"; systemctl show v133-evo-arena -p ActiveEnterTimestamp
```
`trades` 테이블의 컬럼명이 `exit_ts`가 아니면 `.schema trades`로 확인한 뒤 바꿔 쓰세요. 9번의 `ActiveEnterTimestamp`는 적용 전 값과 같아야 합니다.

이번 확인에서 테스트는 돌리지 않았고, 수치 대조는 전부 읽기 전용 쿼리로만 했습니다.
