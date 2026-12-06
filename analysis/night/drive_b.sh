#!/bin/bash
# 실험 B IC 스캔 (1h→4h→1d→15m→5m)
set -u
cd /opt/v133_evo/analysis/night
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/opt/v133_evo/venv/bin/python
TAG=${TAG:-v1}
for tf in 4h 1h 1d 15m 5m; do
  nice -n 15 $PY expB_ic.py --tf $tf --tag $TAG > /opt/v133_evo/logs/night_B_${tf}_$TAG.log 2>&1
done
echo DONE_B > /opt/v133_evo/logs/night_B_$TAG.done
