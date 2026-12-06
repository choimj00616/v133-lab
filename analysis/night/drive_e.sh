#!/bin/bash
# 실험 E0 + E 본 그리드 순차 실행 (1d→4h→1h→15m→5m), nice 15 · 스레드 2
set -u
cd /opt/v133_evo/analysis/night
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/opt/v133_evo/venv/bin/python
TAG=${TAG:-v1}
nice -n 15 $PY expE0_donchian.py --tag $TAG > /opt/v133_evo/logs/night_E0_$TAG.log 2>&1
for tf in 1d 4h 1h 15m 5m; do
  nice -n 15 $PY expE_channels.py --tf $tf --tag $TAG > /opt/v133_evo/logs/night_E_${tf}_$TAG.log 2>&1
done
echo DONE_E > /opt/v133_evo/logs/night_E_$TAG.done
