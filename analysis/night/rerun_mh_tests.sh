#!/bin/bash
set -u
ROOT=/opt/v133_evo
TMP=/tmp/mhtest_rr_$$
mkdir -p "$TMP/state" "$TMP/db"
export MH_STATE_DIR="$TMP/state" MH_DB="$TMP/db/mh.sqlite" MH_TERMS=V1 PYTHONPATH="$ROOT/src"
LOG=/opt/v133_evo/reports/night_tests_mh_$(date +%Y%m%d_%H%M).log
: > "$LOG"
for mod in mh.test_l2rec mh.test_mh mh.test_lanes mh.test_terms_v2 comms.test_comms; do
  echo "---- $mod" >> "$LOG"
  t0=$(date +%s)
  timeout 1500 bash -c "cd $ROOT/src && nice -n 10 $ROOT/venv/bin/python -m $mod" >> "$LOG" 2>&1
  rc=$?; dt=$(( $(date +%s) - t0 ))
  echo "RC=$rc ${dt}s $mod" >> "$LOG"; echo "RC=$rc ${dt}s $mod" >> /tmp/night_test_results2.txt
done
rm -rf "$TMP"
