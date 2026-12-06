#!/bin/bash
# v3ind 피처(지표 + 기하) 재추출 — 최신 1h 패널(panel_1h.npz) 기준.
# 산출물은 임시 파일로 만든 뒤 검증하고 원자적으로 교체한다(실패 시 기존 파일 그대로).
# src/mh/* 는 읽기만 한다(수정 없음). 페이퍼 전용, 실주문 없음.
# 2026-11-18 꼬리 NaN 감시 보완: ① 경고 임계 fin==0.0 → fin<1.0, ② kline_60 신선도 진단(패널 종목만,
#   parquet 마지막 봉 기준), ③ 기존보다 덜 담은 산출물을 거부하는 교체 게이트.
#   (14:00 산출물은 마지막 행 174×14 전부 NaN 이었는데 최근 3행 평균이 67% 라 옛 임계로는 조용히 통과했다.)
set -u
BASE=/opt/v133_evo
PY=$BASE/venv/bin/python
cd "$BASE/src" || exit 1

FEAT=$BASE/data/hist/v3ind_feat_1h.npz
GEO=$BASE/data/hist/v3ind_geom_1h.npz
PANEL=$BASE/data/hist/panel_1h.npz

echo "=== $(date '+%F %T') 시작 ==="

# (C) SIGKILL 등으로 남은 1시간 이상 된 임시 산출물 정리
find "$BASE/data/hist" -maxdepth 1 -name 'v3ind_*_1h.tmp.*.npz' -mmin +60 -print -delete 2>/dev/null

# 시작 시점의 기저 패널 마지막 봉 — 실행 중 mh-rr 이 패널을 다시 써도 이 값과 비교한다
PANEL_LAST=$($PY - "$PANEL" <<'EOF'
import sys
import numpy as np
z = np.load(sys.argv[1], allow_pickle=False)
print(int(np.asarray(z["ts"], np.int64).reshape(-1)[-1]))
EOF
) || { echo "기저 패널을 읽지 못했다: $PANEL"; exit 1; }
echo "기저 패널 mtime $(date -r "$PANEL" '+%F %T') · 마지막 봉 $(date -d @$((PANEL_LAST / 1000)) '+%F %T')"

# (D) kline_60 신선도 진단 — 01:55/13:55 발화 시 원천 1h 봉이 뒤처져 있으면 추출 꼬리가 통째로
#     NaN 이 된다.  실봉 판정은 src/mh/panel.real_rows 와 같은 규칙(① turnover 전부 0 ② xret 전부 0)
#     이다 — **저장 배열 근사**이므로 panel.build 의 trim 패치(2026-11-18) 후에는 fake 가 거의 0 이고,
#     주된 신호는 lag(원천 지연)와 그 아래 종목별 신선도다.  fake 는 옛 패널 캐시(최대 6시간)나
#     다른 경로가 만든 패널에서만 남는다.
#     종목 신선도는 **패널 열로 한정**하고 mtime 이 아니라 parquet 의 마지막 봉 시각으로 본다
#     (mtime 이 봉 종료보다 뒤여도 그 봉이 들어 있다는 보장이 없다).
#     STALE 은 아래 경고 문구·게이트 판단의 참고값일 뿐, 그 자체로 교체를 막지는 않는다.
PROBE=$($PY - "$PANEL" <<'EOF'
import os
import sys
import time

import numpy as np
import pandas as pd

BAR_MS = 3_600_000
pan = sys.argv[1]
z = np.load(pan, allow_pickle=False)
ts = np.asarray(z["ts"], np.int64).reshape(-1)
turn = np.asarray(z["a_turnover"], np.float64)
xr = np.asarray(z["a_xret"], np.float64)
real = (np.nansum(np.abs(turn), axis=1) > 0) & (np.where(np.isfinite(xr), np.abs(xr), 0.0).max(axis=1) > 0)
fake = 0
for i in range(len(ts) - 1, -1, -1):
    if real[i]:
        break
    fake += 1
now_ms = int(time.time() * 1000)
print("신선도: 기저 패널 마지막 봉 %s · %.1f시간 전 · 실봉 없는 꼬리 %d행"
      % (time.strftime("%F %H:%M UTC", time.gmtime(ts[-1] / 1000)), (now_ms - ts[-1]) / 3.6e6, fake))

k60 = os.path.join(os.path.dirname(pan), "kline_60")
lag = -1
if os.path.isdir(k60):
    behind = checked = 0
    for s in [str(x) for x in z["symbols"]]:
        pth = os.path.join(k60, s + ".parquet")
        if not os.path.exists(pth):
            continue
        try:
            t = pd.read_parquet(pth, columns=["ts"])
            last_close = int(t.ts.values[-1]) + BAR_MS if len(t) else 0
        except Exception:  # noqa: BLE001
            continue
        checked += 1
        if last_close < int(ts[-1]):
            behind += 1
    print("신선도: 패널 종목 중 %d/%d 종목의 kline_60 마지막 봉이 패널 끝보다 뒤" % (behind, checked))
    btc = os.path.join(k60, "BTCUSDT.parquet")
    if os.path.exists(btc):
        d = pd.read_parquet(btc, columns=["ts"])
        b_last = int(d.ts.values[-1]) + BAR_MS          # 봉 마감 시각
        lag = int(round((int(ts[-1]) - b_last) / BAR_MS))
        print("신선도: BTCUSDT kline_60 마지막 봉 %s · 파일 %s · 패널 격자 대비 %d행 뒤"
              % (time.strftime("%F %H:%M UTC", time.gmtime(b_last / 1000)),
                 time.strftime("%F %H:%M", time.localtime(os.path.getmtime(btc))), lag))
stale = 1 if (fake or lag > 0) else 0
print("!! 신선도 경고: 패널 꼬리에 실봉이 없거나 원천 1h 봉이 지연 — 추출 꼬리가 NaN 일 수 있다"
      if stale else "신선도: 정상")
print("V3IND_PROBE fake=%d lag=%d stale=%d" % (fake, lag, stale))
EOF
) || { echo "!! 경고: 신선도 진단 실패 — 계속 진행한다"; PROBE=""; }
printf '%s\n' "$PROBE" | grep -v '^V3IND_PROBE ' || true
STALE=$(printf '%s\n' "$PROBE" | sed -n 's/^V3IND_PROBE .*stale=\([0-9-]*\)$/\1/p' | tail -1)
STALE=${STALE:-0}

# [WP-H1 wave 2 / D12] record the v3ind selection start for this panel BEFORE any selection step (extract/geom/select.py).
# Idempotent: the first writer wins, later runs are no-ops. MH_LANE_TAG tells mh.* modules which lane the DB/panel belong to.
export MH_LANE_TAG=v3ind
$PY -W ignore -m mh.db lane-selection-start --tag v3ind --panel "$PANEL" --apply || { echo "lane-selection-start 실패 — 중단"; exit 1; }

# np.savez 는 이름이 .npz 로 끝나야 확장자를 덧붙이지 않는다 → 접미부를 확장자 앞에 둔다
FEAT_TMP=$BASE/data/hist/v3ind_feat_1h.tmp.$$.npz
GEO_TMP=$BASE/data/hist/v3ind_geom_1h.tmp.$$.npz
trap 'rm -f "$FEAT_TMP" "$GEO_TMP"' EXIT

$PY -W ignore -m v3ind.extract --out "$FEAT_TMP" || { echo "extract 실패"; exit 1; }
$PY -W ignore -m v3ind.geom --out "$GEO_TMP" || { echo "geom 실패"; exit 1; }

# (A)(B) 산출물 검증: 두 파일 각각 행/종목/단조성 + 시작 시점 패널보다 뒤처지지 않았는지
# (E) 꼬리 NaN 감시(fin<1.0) · (F) 교체 게이트(더 새 데이터를 잃지 않는 선에서만 교체)
$PY - "$FEAT_TMP" "$GEO_TMP" "$PANEL_LAST" "$FEAT" "$STALE" <<'EOF'
import os
import sys

import numpy as np

feat, geo, panel_last, old_feat, stale = (sys.argv[1], sys.argv[2], int(sys.argv[3]),
                                          sys.argv[4], int(sys.argv[5]))
BAR_MS = 3600000
META = ("ts", "symbols", "cols")


def btc_tail(z):
    """BTCUSDT 기준 꼬리 유한값 비율 → (최근 3행 평균, 마지막 행 평균). 피처 평균이다."""
    ks = [k for k in z.files if k not in META]
    syms = [str(s) for s in z["symbols"]]
    if not ks or "BTCUSDT" not in syms:
        return 1.0, 1.0
    j = syms.index("BTCUSDT")
    r3 = [float(np.isfinite(z[k][-3:, j]).mean()) for k in ks]
    r1 = [float(np.isfinite(z[k][-1, j]).mean()) for k in ks]
    return float(np.mean(r3)), float(np.mean(r1))


last = {}
feat_fin1 = None
for tag, path in (("feat", feat), ("geom", geo)):
    z = np.load(path, allow_pickle=False)
    ts = np.asarray(z["ts"], np.int64).reshape(-1)
    if len(ts) < 100:
        raise SystemExit("%s 행이 너무 적다: %d" % (tag, len(ts)))
    if "symbols" not in z.files or len(z["symbols"]) < 2:
        raise SystemExit("%s symbols 없음" % tag)
    if len(ts) > 1 and np.any(np.diff(ts) <= 0):
        raise SystemExit("%s ts 비단조" % tag)
    last[tag] = int(ts[-1])
    if last[tag] + 2 * BAR_MS < panel_last:
        raise SystemExit("%s 마지막 봉이 기저 패널보다 %d행 뒤처졌다"
                         % (tag, (panel_last - last[tag]) // BAR_MS))
    print("%s 행 %d · 종목 %d · 마지막 봉 %s"
          % (tag, len(ts), len(z["symbols"]), np.datetime64(last[tag], "ms")))
    # ts 꼬리는 격자만 보므로, 마지막 행에 실제 값이 있는지도 본다(경고 임계 fin < 1.0)
    if tag == "feat":
        fin3, fin1 = btc_tail(z)
        feat_fin1 = fin1
        print("  BTCUSDT 꼬리 유한값: 최근 3행 %.0f%% · 마지막 행 %.0f%%" % (fin3 * 100, fin1 * 100))
        if fin3 < 1.0:
            print("!! 경고: 꼬리에 NaN — 원천 1h 봉 갱신 지연 의심 (신선도 stale=%d)" % stale)
# 두 산출물의 격자 끝이 크게 어긋나면(24행 초과) 경고만 — lane 은 ts 로 정렬하므로 치명적이지 않다
if abs(last["feat"] - last["geom"]) > 24 * BAR_MS:
    print("!! 경고: feat/geom 마지막 봉 차이 %d행"
          % (abs(last["feat"] - last["geom"]) // BAR_MS))

# (F) 교체 게이트: 더 새 데이터를 잃는 교체만 막는다.  꼬리 한 행이 NaN 이라는 이유로 더 많은 행을
#     담은 산출물을 거부하면 오히려 손해다(옛 파일 유지 = 꼬리 12행 이상이 통째로 비는 경우).
#     따라서 '새 격자가 기존보다 뒤로 가지 않았고 꼬리도 나쁜' 경우만 보류한다.
old_fin1 = old_last = None
if os.path.exists(old_feat):
    try:
        oz = np.load(old_feat, allow_pickle=False)
        old_fin1 = btc_tail(oz)[1]
        old_last = int(np.asarray(oz["ts"], np.int64).reshape(-1)[-1])
    except Exception as e:  # noqa: BLE001
        print("  기존 feat 파일을 읽지 못했다(비교 생략): %s" % e)
advance = old_last is None or last["feat"] > old_last
worse = (feat_fin1 is not None and feat_fin1 < 1.0
         and old_fin1 is not None and feat_fin1 < old_fin1 - 1e-12)
print("  교체 판단: 새 꼬리 %s · 기존 %s · 격자 %s (기존 %s)"
      % ("n/a" if feat_fin1 is None else "%.0f%%" % (feat_fin1 * 100),
         "n/a" if old_fin1 is None else "%.0f%%" % (old_fin1 * 100),
         "더 새로움" if advance else "뒤처지거나 같음",
         "n/a" if old_last is None else np.datetime64(old_last, "ms")))
if worse and not advance:
    print("!! 신선도 게이트: 새 산출물이 기존보다 나쁘고 더 새롭지도 않다 — 교체 보류(기존 유지) · stale=%d"
          % stale)
    sys.exit(3)
if worse:
    print("  참고: 꼬리 한 행이 NaN 이지만 격자가 더 새로우므로 교체한다")
EOF
RC=$?
if [ "$RC" -eq 3 ]; then
  echo "교체 보류 $(date '+%F %T') — 기존 파일 유지, 다음 발화에서 재시도(정상 상태, 유닛 실패 아님)"
  exit 0
elif [ "$RC" -ne 0 ]; then
  echo "검증 실패(rc=$RC) $(date '+%F %T') — 교체 취소, 기존 파일 유지"
  exit 1
fi

mv -f "$FEAT_TMP" "$FEAT"
mv -f "$GEO_TMP" "$GEO"
trap - EXIT
echo "교체 완료 $(date '+%F %T') · feat $(du -h "$FEAT" | cut -f1) / geom $(du -h "$GEO" | cut -f1)"
