#!/bin/bash
# V133 EVO mh - flow_60 아카이브 집계 러너 (v133-evo-mh-flowhist.service 가 호출)
#  * --symbols 고정 60종: --top 은 최근 60일 유동성 기준이라 집합이 바뀐다(V2 사전등록에 부적합).
#  * --since 생략 금지: 기본값 2023-01-01 → 300GB 재백필이 시작된다. 최근 10일만 되감는다.
#  * manifest 에 있는 (종목,날짜)는 건너뛰므로 재실행은 사실상 0 다운로드.
#  * flock: 타이머와 수동 실행이 겹치면 같은 parquet 을 동시에 쓰게 된다 → 한 번에 하나만.
set -u
# [WP-H1] lock dir is configurable: the hardened unit (ProtectSystem=strict, non-root) cannot write /var/lock.
LOCK_DIR="${V133_LOCK_DIR:-/var/lock}"
mkdir -p "$LOCK_DIR" 2>/dev/null || true
exec 9>"$LOCK_DIR/v133-mh-flowhist.lock"
if ! flock -n 9; then
  echo "another flowhist run holds $LOCK_DIR/v133-mh-flowhist.lock — skip"
  exit 0
fi
cd /opt/v133_evo/src || exit 1
SYMS=$(tr -d '\n' < /opt/v133_evo/deploy/mh_flow_symbols.txt)
SINCE=$(date -u -d '10 days ago' +%F)
exec /opt/v133_evo/venv/bin/python -m mh.flowhist \
  --symbols "$SYMS" --since "$SINCE" \
  --workers 4 --budget-gb 20 --max-seconds 1500
