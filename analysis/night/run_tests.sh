#!/bin/bash
# 밤샘 전수 테스트: 실 DB·상태 오염 없이 임시 경로에서 모든 test_*.py 실행
set -u
ROOT=/opt/v133_evo
TMP=/tmp/mhtest_$$
mkdir -p "$TMP/state" "$TMP/db"
export MH_STATE_DIR="$TMP/state"
export MH_DB="$TMP/db/mh.sqlite"
export MH_TERMS=V1
export PYTHONPATH="$ROOT/src"
LOG=/opt/v133_evo/reports/night_tests_$(date +%Y%m%d_%H%M).log
: > "$LOG"
echo "== temp=$TMP start=$(date '+%F %T')" | tee -a "$LOG"
run() {  # $1 = module path relative to src, $2 = label
  local f="$1"
  echo "---- $f" | tee -a "$LOG"
  local t0=$(date +%s)
  timeout 1200 bash -c "cd $ROOT/src && nice -n 10 $ROOT/venv/bin/python -m ${f%.py}" >> "$LOG" 2>&1
  local rc=$?
  local dt=$(( $(date +%s) - t0 ))
  echo "RC=$rc ${dt}s $f" | tee -a "$LOG"
  echo "RC=$rc ${dt}s $f" >> /tmp/night_test_results.txt
}
: > /tmp/night_test_results.txt
for f in $(cd "$ROOT/src" && ls test_*.py); do run "$f"; done
for f in mh/test_l2rec.py mh/test_mh.py mh/test_lanes.py mh/test_terms_v2.py comms/test_comms.py; do run "$f"; done
echo "== done $(date '+%F %T')" | tee -a "$LOG"
rm -rf "$TMP"
