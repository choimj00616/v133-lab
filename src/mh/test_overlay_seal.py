"""overlay H2 봉인 컷 회귀 — 2026-11-21.

  python -m mh.test_overlay_seal

검사:
  1. 기본 컷은 게이트(``validate.h2_index``)와 **같은 경계**다(패널 ts 는 봉 종료 시각).
  2. ``end_ms=0`` 은 자르지 않는다(측정 전용 경로).
  3. 명시 컷: 체결이 컷을 넘는 봉은 제외되고, 경계에서 딱 끝나는 봉은 포함된다.
  4. ``_px_before`` 는 종료 시각을 미리 만든 3-튜플도 받는다(2-튜플 동작 불변).
  5. ``run`` 기본값은 days=300 + H2 봉인(None).
"""
import inspect

import numpy as np

from mh import mhconfig as C


def _panel(T=400, step_ms=4 * 3600_000):
    class _P(object):
        pass
    p = _P()
    p.T = T
    p.ts = np.arange(T, dtype=np.int64) * step_ms + 1_600_000_000_000
    return p


def test_seal_matches_the_gate_boundary():
    from mh import overlay as OV, validate as V
    p = _panel()
    old = C.H2_START_MS
    try:
        C.H2_START_MS = int(p.ts[-100])
        assert OV._end_index(p) == V.h2_index(p), (OV._end_index(p), V.h2_index(p))
        # limit = ts[300] - EXEC(1h) = ts[300] 직전 -> ts[300] 은 limit 보다 뒤이므로 빠진다, i_end = 300
        assert OV._end_index(p) == 300, OV._end_index(p)
    finally:
        C.H2_START_MS = old


def test_zero_means_no_cut():
    from mh import overlay as OV
    p = _panel()
    assert OV._end_index(p, 0) == p.T


def test_explicit_cut_excludes_the_crossing_bar():
    from mh import overlay as OV
    p = _panel()
    exec100 = int(p.ts[100]) + C.EXEC_MS          # 봉 100 의 체결 시각
    assert OV._end_index(p, exec100) == 101, OV._end_index(p, exec100)
    assert OV._end_index(p, exec100 - 1) == 100, OV._end_index(p, exec100 - 1)


def test_px_before_accepts_precomputed_ends():
    from mh import overlay as OV
    ts = np.array([0, 300_000, 600_000, 900_000], np.int64)
    px = np.array([1.0, 2.0, 3.0, 4.0])
    step = 300_000
    two = (ts, px)
    three = (ts, px, ts + step)
    for t_ms in (0, 1, 599_999, 600_000, 1_200_000, 1_399_999):
        a = OV._px_before(two, t_ms, step)
        b = OV._px_before(three, t_ms, step)
        assert (np.isnan(a) and np.isnan(b)) or a == b, (t_ms, a, b)
    assert OV._px_before(three, 600_000, step) == 2.0


def test_run_defaults_are_300_days_and_sealed():
    from mh import overlay as OV
    par = inspect.signature(OV.run).parameters
    assert par["days"].default == 300, par["days"].default
    assert par["end_ms"].default is None, par["end_ms"].default


def main():
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print("test_overlay_seal: %d passed" % n)


if __name__ == "__main__":
    main()
