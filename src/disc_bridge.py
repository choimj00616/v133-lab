"""축 1 (2026-11-15): ``disc_rule`` — 오프라인 알파 발굴 규칙을 아레나에 연결.

``discover.py`` 는 2초 틱 히스토리(+V133 19소스 히스토리)를 오프라인으로 전수
탐색해, **시장 베타를 제거한 뒤에도** 15분~4시간 순수 알파가 왕복 수수료(11 bps)
이상을 내는 선형 점수 규칙을 찾는다.  그 규칙은 이 모듈이 등록하는 가족
``disc_rule`` 의 파라미터로 저장되므로, 아레나와 리플레이는 다른 가족과 똑같이
그 규칙을 페이퍼 매매한다 (아레나 코드는 손대지 않는다).

규칙 형태 (행 하나만 읽는다 — 미래 참조 없음)::

    score = Σ_i w_i · (x_i - center[symbol][i]) / scale[symbol][i]
    score >= thr  -> long        score <= -thr -> short

``center``/``scale`` 은 **학습 구간에서만** 계산한 종목별 중앙값·IQR 스케일이라
규칙이 학습 구간 밖의 값을 미리 알지 못한다.  진입 후 청산은 아레나의 표준
경로(tp/sl/trail/hold)가 담당한다.

안전: 이 가족은 신호만 낸다. 주문·실계좌 경로가 없다.
"""
import logging
import math

import config
import strategies

log = logging.getLogger("disc_bridge")

DISC_FAMILY = "disc_rule"


def _num(v, default=0.0):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return default if f != f else f


def _feat(row, name):
    """Finite feature value, or None when the row does not carry it (NaN/missing)."""
    v = row.get(name)
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


# --- liquidation sign (E2) ------------------------------------------------------
# features.py had the allLiquidation side backwards before FEATURE_SCHEMA_VERSION
# 2: its ``liq_long_60s`` held the short liquidations and vice versa.  A rule
# discovered on that data (params without ``fv`` >= 2) learnt its weights on the
# swapped columns, so on a (corrected) row it reads the partner column and keeps
# meaning what it meant when it was validated.  Signed liquidation columns
# (if features.py ever adds them, ``LIQ_SIGNED_COLUMNS``) flip sign instead.
LIQ_SWAP = {"liq_long_60s": "liq_short_60s", "liq_short_60s": "liq_long_60s"}


def _liq_signed():
    try:
        import features
        return set(getattr(features, "LIQ_SIGNED_COLUMNS", ())) - set(LIQ_SWAP)
    except Exception:                                   # noqa: BLE001
        return set()


def _rule_ver(p):
    try:
        return int(p.get("rule_ver") or 1)
    except (TypeError, ValueError):
        return 1


def _old_sign(p):
    try:
        return int(p.get("fv") or 1) < 2
    except (TypeError, ValueError):
        return True


def sig_disc_rule(row, p):
    """Linear z-score rule over one row (no look-ahead, no cross-row state).

    rule_ver 1 (rules stored before 2026-11-21): ``bias + sum(w * z)``, no clip.
    book_ver 2 (wave 3): a feature named after one of the six old book columns
    reads its corrected column (``features.BOOK_V2_COLUMNS``); a row without it
    gives no signal (the missing-feature rule below).
    rule_ver 2: exactly discover.py's score - each z clipped to +-``CLIP_Z`` and
    the sum divided by sqrt(len(feats)) - so the arena trades the rule that was
    validated offline (discover.py should write ``rule_ver: 2``).
    Any missing / NaN feature -> no signal, as in discover.py (C11: it used to
    count as 0.0, i.e. a large fake z-score).
    """
    if _num(row.get("spread_bps")) > _num(p.get("max_spread"), 30.0):
        return 0
    feats = p.get("feats") or ()
    if not feats:
        return 0
    sym = row.get("symbol")
    norm = p.get("norm") or {}
    nz = norm.get(sym)
    if not nz or len(nz) < 2 * len(feats):
        return 0
    v2 = _rule_ver(p) >= 2
    clip = float(getattr(config, "DISC_CLIP_Z", 6.0))
    # every row reaching a signal is in the corrected convention (live rows carry
    # fv 2; the replay loaders swap old rows in place without stamping fv), so
    # the swap is decided by the rule's own convention alone
    old = _old_sign(p)
    bmap = strategies.book_v2_map() if strategies.book_v2(p) else None
    signed = _liq_signed() if old else ()
    acc = 0.0
    i = 0
    for f in feats:
        name = f[0]
        w = _num(f[1])
        c = _num(nz[i])
        s = _num(nz[i + 1])
        i += 2
        if s <= 0:
            continue
        col = LIQ_SWAP.get(name, name) if old else name
        if bmap:                       # book_ver 2: the corrected book column, no fallback
            col = bmap.get(col, col)
        x = _feat(row, col)
        if x is None:
            return 0
        if old and name in signed:
            x = -x
        z = (x - c) / s
        if v2:
            z = max(-clip, min(clip, z))
        acc += w * z
    if v2:
        acc = acc / math.sqrt(len(feats))
    score = _num(p.get("bias"), 0.0) + acc
    thr = _num(p.get("thr"), 1.5)
    side = 1 if score >= thr else (-1 if score <= -thr else 0)
    if side == 0:
        return 0
    lo = _num(p.get("abs_min"), 0.0)
    if lo > 0 and abs(score) < lo:
        return 0
    return side


def register():
    grid = {"thr": (0.5, 3.5), "max_spread": (2.0, 25.0), "hold": (900, 14400),
            "tp": (40.0, 600.0), "sl": (30.0, 400.0), "cool": (60.0, 1800.0),
            "trail_give": (10.0, 120.0)}
    strategies.register_signal(DISC_FAMILY, sig_disc_rule, dict(grid))
    log.info("disc_rule registered (offline alpha rules, %s)", DISC_FAMILY)
    return DISC_FAMILY


def rule_name(feats, thr):
    """Stable name from the rule's own signature (a re-discovery updates it)."""
    tags = "_".join(str(f[0]).replace("_", "")[:7] for f in feats[:3])
    return "disc_%s_t%d" % (tags[:54], int(round(thr * 10)))


register()
