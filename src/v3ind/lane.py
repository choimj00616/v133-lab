"""V3 격리 GP 연구 레인 — 기존 `src/mh` 를 **한 줄도 고치지 않고** 새 터미널만 얹는다.

  * DB      : db/mh_v3_ind.sqlite (별도, 기존 mh.sqlite · arena.sqlite 무접촉)
  * 패널    : data/hist/panel_v3ind_1h.npz (1h 패널 캐시 복사본 + V3 피처 a_* 필드)
  * 상태    : state/v3ind/ (mh_status 등 분리)
  * 레인    : MH_TF=1h (5m+ 요구 중 상위 프레임), MH_TERMS=V1 (TERMS_V2 사전등록 불변)

  python -m v3ind.lane --build-only      # 패널·DB 준비만
  python -m v3ind.lane --budget 200 --time 900 --workers 4 --no-report
"""
import argparse
import hashlib
import json
import os
import sys
import time

BASE = "/opt/v133_evo"
sys.path.insert(0, os.path.join(BASE, "src"))

os.environ["MH_TF"] = "1h"
os.environ["MH_DB"] = os.environ.get("V3_DB") or os.path.join(BASE, "db", "mh_v3_ind.sqlite")
os.environ["MH_PANEL"] = os.environ.get("V3_PANEL") or os.path.join(BASE, "data", "hist", "panel_v3ind_1h.npz")
os.environ["MH_STATE_DIR"] = os.environ.get("V3_STATE") or os.path.join(BASE, "state", "v3ind")
os.environ["MH_TERMS"] = "V1"
os.environ["MH_LANE_TAG"] = "v3ind"      # validate.regions: GP 폴드는 선별 구간 뒤에서 시작(D12)

import numpy as np  # noqa: E402

from mh import feats as F          # noqa: E402
from mh import mhconfig as C       # noqa: E402
from mh import panel as PN         # noqa: E402

HIST = os.path.join(BASE, "data", "hist")
SEL_JSON = os.path.join(BASE, "reports", "v3ind_selection.json")
IND = os.path.join(HIST, "v3ind_feat_1h.npz")
GEO = os.path.join(HIST, "v3ind_geom_1h.npz")
BASE_PANEL = os.path.join(HIST, "panel_1h.npz")

# V3 피처(v3ind_feat_1h.npz · v3ind_geom_1h.npz)는 자동 재추출 타이머가 없다. 기저 패널만
# 재빌드되면 피처 꼬리가 비므로(NaN) 로그로 드러내고, 재추출 없이는 레인 평가가 무의미해지는
# 지점(약 2주)에서 멈춘다.
TAIL_WARN_BARS = 72      # 약 3일
TAIL_FAIL_BARS = 336     # 약 2주

# 터미널 -> 아일랜드(채널·기하 = 추세/자유 섬). 정의는 선택 결과와 무관하게 고정.
ISLANDS = {
    "v3i_bb_pos": ("free", "trend"), "v3i_bb_width": ("free", "trend"),
    "v3i_bb2_pos": ("free", "trend"),
    "v3i_ucl_c4": ("free", "trend"), "v3i_ucl_span": ("free", "trend"),
    "v3i_ucl_c2": ("free", "trend"),
    "v3i_ltz_z1": ("free", "trend"), "v3i_ltz_span": ("free", "trend"),
    "v3i_ltz_z2": ("free", "trend"),
    "v3i_ma_rib": ("free", "trend"), "v3i_ma_spread": ("free", "trend"),
    "v3i_ara_up": ("free", "trend"), "v3i_ara_dn": ("free", "trend"),
    "v3i_ara_asym": ("free", "trend"),
    "v3i_ct_pos": ("free", "trend"), "v3i_ct_up": ("free", "trend"),
    "v3i_rsi_tl": ("free", "trend"), "v3i_rsi_up1": ("free", "trend"),
    "v3g_poc": ("free", "trend"), "v3g_ltz": ("free", "trend"), "v3g_zone": ("free", "trend"),
}


def selected():
    """선별 통과 터미널. 선별 파일이 없으면 비어 있다(fail closed)."""
    try:
        d = json.load(open(SEL_JSON))
    except Exception:  # noqa: BLE001
        return [], {}
    ok = {}
    for k, v in (d.get("terminals") or {}).items():
        if v.get("pass_all") and v.get("pit_pass") is not False:
            ok[k] = v
    return sorted(ok), ok


# ------------------------------------------------------------------ 정렬 도우미
def _npz_symbols(z):
    """추출 npz 의 종목 이름 목록(피처 배열의 **열 순서**)."""
    return [str(s) for s in z["symbols"]]


def _npz_cols(z, n_syms):
    """추출 npz 의 `cols` — 실제로 값을 채운 열 번호(없으면 전 열). 범위 밖은 결함이다."""
    if "cols" not in z.files:
        return np.arange(n_syms, dtype=np.int64)
    c = np.asarray(z["cols"], np.int64).reshape(-1)
    if len(c) and (int(c.min()) < 0 or int(c.max()) >= n_syms):
        raise SystemExit(f"cols 가 symbols 범위를 벗어난다: {int(c.min())}~{int(c.max())} "
                         f"(symbols {n_syms})")
    return c


def _check_unique(names, what):
    seen, dup = set(), []
    for s in names:
        if s in seen and s not in dup:
            dup.append(s)
        seen.add(s)
    if dup:
        raise SystemExit(f"{what} 종목 이름이 중복이다: {dup[:5]}")


def _row_index(src_ts, ts):
    """소스 격자 시각 -> 기저 패널 행 위치.

    기저 패널이 재빌드되면서 T 가 늘어도(51513 -> 51518) 소스는 앞부분만 덮으므로,
    겹치는 행만 골라 넣고 나머지는 NaN 으로 둔다. 겹치지 않는 소스 행은 버린다.
    """
    src = np.asarray(src_ts, np.int64).reshape(-1)
    pn = np.asarray(ts, np.int64).reshape(-1)
    if len(src) > 1 and np.any(np.diff(src) <= 0):
        raise SystemExit("V3 피처 ts 가 단조증가가 아니다 — 추출 결과를 먼저 확인하라")
    if not len(pn) or not len(src):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    pos = np.searchsorted(pn, src, side="left")
    ok = pos < len(pn)
    pos = np.where(ok, pos, 0)
    ok &= pn[pos] == src
    rows = np.nonzero(ok)[0]
    return rows, pos[rows]


def _col_index(src_syms, names):
    """종목 이름 -> 소스 배열 열 번호. 없는 종목은 -1(그 열은 NaN 으로 남긴다)."""
    where = {s: i for i, s in enumerate(src_syms)}
    return np.array([where.get(s, -1) for s in names], np.int64)


def _align_feats(z, ts, names, only=None):
    """V3 피처 npz -> 기저 패널 격자·종목 순서에 맞춘 (T, len(names)) 배열들.

    추출 결과는 (T_src, len(z["symbols"])) 전폭 배열이고 실제 값은 `cols` 열에만 있다.
    행은 **ts**(searchsorted), 열은 **종목 이름**으로 맞춘다. 위치 인덱스로 붙이면
    기저 패널이 재빌드되어 행이 늘거나 종목 순서가 바뀔 때 조용히 어긋난다.
    """
    src_syms = _npz_symbols(z)
    _check_unique(src_syms, "피처 파일")
    src_ts = np.asarray(z["ts"], np.int64).reshape(-1)
    rows, dst = _row_index(src_ts, ts)
    cmap = _col_index(src_syms, names)
    tgt = np.nonzero(cmap >= 0)[0]
    feats = {}
    for k in z.files:
        if not k.startswith("v3"):
            continue
        if only is not None and k not in only:
            continue
        src = z[k]
        if src.ndim != 2 or src.shape[0] != len(src_ts) or src.shape[1] != len(src_syms):
            raise SystemExit(f"{k}: 소스 모양 {src.shape} 가 ts {len(src_ts)} · "
                             f"symbols {len(src_syms)} 와 맞지 않는다")
        a = np.full((len(ts), len(names)), np.nan, np.float32)
        if len(rows) and len(tgt):
            a[np.ix_(dst, tgt)] = src[np.ix_(rows, cmap[tgt])]
        feats[k] = a
    # 꼬리: 마지막으로 겹친 행 뒤에 남은 패널 행 수(재추출 없이는 NaN 인 구간)
    tail = len(ts) - (int(dst[-1]) + 1) if len(dst) else len(ts)
    return feats, {"rows": len(rows), "dropped": len(src_ts) - len(rows),
                   "miss": int(np.sum(cmap < 0)), "tail": tail}


def build_panel(only=None):
    z = np.load(BASE_PANEL, allow_pickle=False)
    ts = np.asarray(z["ts"], np.int64).reshape(-1)
    symbols = [str(s) for s in z["symbols"]]
    T, N = len(ts), len(symbols)
    if T == 0 or N == 0:
        raise SystemExit(f"기저 패널이 비었다: {BASE_PANEL}")
    if T > 1 and np.any(np.diff(ts) <= 0):
        raise SystemExit("기저 패널 ts 가 단조증가가 아니다 — 캐시를 다시 만들어라")
    _check_unique(symbols, "기저 패널")
    arr = {}
    for k in z.files:
        if not k.startswith("a_"):
            continue
        v = z[k]
        if v.shape != (T, N):
            raise SystemExit(f"기저 패널 {k} 모양 {v.shape} != {(T, N)}")
        arr[k[2:]] = v

    zi = np.load(IND, allow_pickle=False)
    zg = np.load(GEO, allow_pickle=False)

    # 피처가 있는 종목 집합은 **이름**으로 정한다. 추출 당시 `cols` 는 그때의 패널 위치라
    # 재빌드 후에는 무효이므로, 이름을 현재 패널 위치로 다시 옮긴다.
    i_syms = _npz_symbols(zi)
    have = {i_syms[int(i)] for i in _npz_cols(zi, len(i_syms))}
    keep = np.array([i for i, s in enumerate(symbols) if s in have], np.int64)
    syms = [symbols[i] for i in keep]
    if not syms:
        raise SystemExit("지표 피처 종목이 기저 패널에 하나도 없다 — 추출 시점과 패널 종목을 확인하라")
    if "BTCUSDT" not in syms:
        raise SystemExit("BTCUSDT 가 추출 열에 없다")

    feats = {}
    notes = []
    tail = 0
    for tag, zz in (("지표", zi), ("기하", zg)):
        f, st = _align_feats(zz, ts, syms, only)
        if f and st["rows"] == 0:
            raise SystemExit(f"{tag} 피처 ts 가 기저 패널 격자와 하나도 겹치지 않는다 — 정렬 실패")
        dup = set(feats) & set(f)
        if dup:
            raise SystemExit(f"지표/기하 피처 이름 충돌: {sorted(dup)}")
        feats.update(f)
        notes.append(f"{tag} 행 {st['rows']}/{st['rows'] + st['dropped']}"
                     + (f"(−{st['dropped']})" if st["dropped"] else "")
                     + (f" 종목결손 {st['miss']}" if st["miss"] else "")
                     + (f" 꼬리 {st['tail']}행 NaN" if st["tail"] else ""))
        if f:
            tail = max(tail, st["tail"])

    out = {k: np.ascontiguousarray(v[:, keep]) for k, v in arr.items()}
    out.update({k: np.ascontiguousarray(v) for k, v in feats.items()})
    liq = np.ascontiguousarray(z["liq_rank"][:, keep])
    age = np.ascontiguousarray(z["age_bars"][:, keep])

    # 최종 검증: 모든 필드가 (T, N). 행/열이 어긋난 채로 저장되면 터미널 평가가 통째로 죽는다.
    want = (T, len(syms))
    bad = {k: v.shape for k, v in out.items() if v.shape != want}
    if bad:
        raise SystemExit(f"패널 필드 모양 불일치(기대 {want}): {bad}")
    if liq.shape != want or age.shape != want:
        raise SystemExit(f"liq_rank/age_bars 모양 불일치(기대 {want})")
    if feats and tail > TAIL_FAIL_BARS:
        raise SystemExit(f"V3 피처 꼬리가 {tail}행 NaN(>{TAIL_FAIL_BARS}) — 기저 패널만 앞서 있다. "
                         f"`python -m v3ind.extract` · `python -m v3ind.geom` 재실행 후 다시 돌려라")
    if feats and tail > TAIL_WARN_BARS:
        print(f"!! 경고: V3 피처 꼬리 {tail}행이 NaN(>{TAIL_WARN_BARS}) — extract/geom 재추출 필요",
              flush=True)

    # 기저 패널의 버전과 종목별 상장폐지·원천 종료 정보(F3)를 그대로 넘긴다(없으면 Panel 기본값).
    def _col(name, dt):
        return np.asarray(z[name], dt).reshape(-1)[keep] if name in z.files else None

    try:
        import json as _json
        base_info = _json.loads(str(z["panel_info"])) if "panel_info" in z.files else {}
    except Exception:  # noqa: BLE001
        base_info = {}
    pver = int(z["panel_version"]) if "panel_version" in z.files else int(getattr(PN, "PANEL_VERSION", 1))
    p = PN.Panel(ts, syms, out, liq, age,
                 spot_first_ms=np.asarray(z["spot_first_ms"], np.int64)[keep],
                 last_src_ms=_col("last_src_ms", np.int64), delisted=_col("delisted", bool),
                 gone_ms=_col("gone_ms", np.int64), version=pver, info=base_info)
    os.makedirs(os.path.dirname(C.PANEL_CACHE), exist_ok=True)
    PN.save(p, C.PANEL_CACHE)
    print(f"패널 저장 {C.PANEL_CACHE} · T={p.T} N={p.N} 필드 {len(out)} "
          f"(V3 {len(feats)}: {', '.join(sorted(feats))}) · " + " · ".join(notes), flush=True)
    return p


def register(names):
    """선별 통과 터미널만 F.TERMINALS 에 등록한다(기존 터미널은 그대로)."""
    added = []
    for k in names:
        if k not in ISLANDS:
            continue

        def fn(p, k=k):
            return p.a[k] if k in p.a else np.full((p.T, p.N), np.nan, np.float32)

        F.TERMINALS[k] = (fn, ISLANDS[k])
        added.append(k)
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--time", type=int, default=900)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--all-features", action="store_true", help="선별 무시(디버그 전용)")
    a = ap.parse_args()

    names, sel = selected()
    if a.all_features:
        names = sorted(ISLANDS)
    os.makedirs(C.STATE_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(C.DB_PATH), exist_ok=True)
    print(f"V3 레인: DB={C.DB_PATH} TF={C.LANE} TERMS={C.TERMS_VERSION} 패널={C.PANEL_CACHE}", flush=True)
    print(f"선별 통과 터미널 {len(names)}: {', '.join(names) if names else '(없음)'}", flush=True)
    p = build_panel(only=set(names) if not a.all_features else None)
    added = register(names)
    reg_f = os.path.join(C.STATE_DIR, "registered.json")
    prev = None
    if os.path.exists(reg_f):
        try:
            prev = json.load(open(reg_f))
        except Exception:  # noqa: BLE001
            prev = None
    prev_names = (prev or {}).get("names")
    if prev_names is not None and sorted(prev_names) != sorted(added):
        raise SystemExit(f"이 DB 는 다른 터미널 집합으로 시작됐다({prev_names}). 재현성을 위해 "
                         f"터미널 집합을 바꾸려면 DB 를 새로 만들어라.")
    # 종목 집합이 바뀌면 같은 DB 안에 다른 단면이 섞인다. 기준선(symbols0)은 **처음 한 번만** 적고
    # 덮지 않는다 — 매 실행 현재 집합과 비교해야 이탈이 계속 드러난다. 한두 종목 상장폐지는
    # 허용하고 경고만 하지만, 10% 를 넘게 빠지거나 **추가**가 생기면 중단한다(keep 은 추출 열
    # 이름에서 오므로 재추출 없이 종목이 늘 수 없다 = 추출물 파손 신호).
    prev_syms = (prev or {}).get("symbols")
    base = list((prev or {}).get("symbols0") or prev_syms or p.symbols)
    gone = sorted(set(base) - set(p.symbols))
    new = sorted(set(p.symbols) - set(base))
    if gone or new:
        print(f"!! 경고: 이 DB 의 종목 집합이 기준선과 다르다 (빠짐 {len(gone)} {gone[:8]} · "
              f"추가 {len(new)} {new[:8]}) — 재현성이 필요하면 DB 를 새로 만들어라", flush=True)
        if new or len(gone) * 10 > len(base):
            raise SystemExit(f"종목 집합이 기준선에서 크게 벗어났다(기준 {len(base)} → 현재 "
                             f"{len(p.symbols)}). 패널·추출물을 확인하고, 재현성이 필요하면 "
                             f"DB 를 새로 만들어라.")
    # H7: 지표 선별에 쓴 검정 수(후보 x 기간).  GP 선택 폴드와 같은 구간에서 골랐으므로 시행 원장
    # (db.py trial_ledger, WP-F 소유)에 가산해야 한다 — 여기서는 등록 파일과 로그에 명시만 한다.
    try:
        screen_trials = int(json.load(open(SEL_JSON)).get("n_screen_trials") or 0)
    except Exception:  # noqa: BLE001
        screen_trials = 0
    print(f"지표 선별 검정 수(시행 원장 가산 요청): {screen_trials}", flush=True)
    json.dump({"names": sorted(added), "symbols": list(p.symbols), "screen_trials": screen_trials,
               "symbols0": base,
               "symbols_sha1": hashlib.sha1("\n".join(p.symbols).encode()).hexdigest()[:12],
               "symbols0_sha1": hashlib.sha1("\n".join(base).encode()).hexdigest()[:12],
               "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, open(reg_f, "w"), indent=1)
    print(f"등록 {len(added)}개 · 전체 터미널 {len(F.TERMINALS)}개", flush=True)
    if a.build_only:
        return
    if not added:
        raise SystemExit("등록된 V3 터미널이 없다 — 선별 결과를 먼저 확인하라")

    # 패널 캐시는 우리가 방금 만든 것이다: 재빌드/스테일 판정 없이 그대로 쓴다.
    def _get(max_age_h=None, verbose=False):
        p = PN.load(C.PANEL_CACHE)
        if p is None:
            raise SystemExit(f"V3 패널이 없다: {C.PANEL_CACHE}")
        return p

    PN.get = _get

    from mh import db as D
    con = D.connect()
    D.migrate(con)
    con.commit()
    con.close()

    from mh import evolve
    evolve.STATUS = os.path.join(C.STATE_DIR, "mh_status.json")
    # reports/mh_latest_1h.* 는 라이브 1h 레인의 것이다 — 절대 덮지 않는다.
    sys.argv = ["v3ind.lane", "--budget", str(a.budget), "--time", str(a.time),
                "--workers", str(a.workers), "--no-report"] + \
               (["--seed", str(a.seed)] if a.seed is not None else [])
    t0 = time.time()
    evolve.main()
    print(f"V3 레인 사이클 완료 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
