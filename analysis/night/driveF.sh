#!/bin/bash
set -u
cd /opt/v133_evo/analysis/night
export OMP_NUM_THREADS=2
PY=/opt/v133_evo/venv/bin/python
for tf in 1d 4h; do
  nice -n 15 $PY expF.py --parts F1,F3 --tf $tf --tag v1 > /opt/v133_evo/logs/night_F13_$tf.log 2>&1
  nice -n 15 $PY expF.py --parts F2 --tf $tf --tag v1 > /opt/v133_evo/logs/night_F2_$tf.log 2>&1
done
echo DONE_F > /opt/v133_evo/logs/night_F.done
