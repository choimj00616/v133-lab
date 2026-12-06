"""N1 리포트 분리 단위테스트 (네트워크·DB·실데이터 불필요).

검사:
  1. V1(`MH_TERMS` 미설정)에서는 report/overlay 의 파일 이름이 **역사적 문자열과 정확히 같다**
     (`mh_latest`/`mh_latest_<lane>`, `overlay_<lane>_latest.json`) — 비트 동일 동작.
  2. V2(`C.TERMS_VERSION = "V2"`)에서는 레인별로 `mh_latest_v2[_<lane>]`,
     `overlay_<lane>_v2_latest.json` 이고 V1 이름과 절대 겹치지 않는다.
  3. 레인 5종 전부에서 V1 이름과 V2 이름의 집합이 서로소다(덮어쓰기 불가).

V2 는 동결 시각 전에 import 하면 mhconfig 가 SystemExit 로 거부하므로, 여기서는 import 뒤에
`C.TERMS_VERSION` 을 직접 바꿔 검사한다(파일 이름 규칙만 보는 순수 함수 테스트).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mh import mhconfig as C  # noqa: E402
from mh import overlay, report  # noqa: E402

LANES = ("1d", "4h", "1h", "15m", "5m")


def _with_terms(version, fn, lane="4h"):
    old_v, old_l = C.TERMS_VERSION, C.LANE
    try:
        C.TERMS_VERSION, C.LANE = version, lane
        return fn()
    finally:
        C.TERMS_VERSION, C.LANE = old_v, old_l


def _base(lane):
    return "mh_latest" if lane == "4h" else "mh_latest_%s" % lane


def test_v1_report_names_are_unchanged():
    for lane in LANES:
        got = _with_terms("V1", report._base_name, lane)
        assert got == _base(lane), (lane, got, _base(lane))


def test_v1_overlay_names_are_unchanged():
    for lane in ("5m", "15m"):
        got = _with_terms("V1", lambda: overlay._out_path(lane), "4h")
        assert os.path.basename(got) == "overlay_%s_latest.json" % lane, got
        assert os.path.dirname(got) == C.REPORT_DIR


def test_v2_report_names_carry_the_suffix():
    assert _with_terms("V2", report._base_name, "4h") == "mh_latest_v2"
    for lane in ("1d", "1h", "15m", "5m"):
        assert _with_terms("V2", report._base_name, lane) == "mh_latest_v2_%s" % lane


def test_v2_overlay_names_carry_the_suffix():
    for lane in ("5m", "15m"):
        got = _with_terms("V2", lambda: overlay._out_path(lane), "4h")
        assert os.path.basename(got) == "overlay_%s_v2_latest.json" % lane, got


def test_v1_and_v2_names_never_collide():
    for lane in LANES:
        v1 = _with_terms("V1", report._base_name, lane)
        v2 = _with_terms("V2", report._base_name, lane)
        assert v1 != v2, lane
        assert v2.startswith("mh_latest_v2"), v2
    for lane in ("5m", "15m"):
        a = os.path.basename(_with_terms("V1", lambda: overlay._out_path(lane), "4h"))
        b = os.path.basename(_with_terms("V2", lambda: overlay._out_path(lane), "4h"))
        assert a != b, lane


def test_terms_version_defaults_to_v1_outside_a_v2_process():
    # 테스트 프로세스는 MH_TERMS 를 세우지 않는다 → 기본 V1
    assert C.TERMS_VERSION == "V1", C.TERMS_VERSION


def main():
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"test_report_split: {n} passed")


if __name__ == "__main__":
    main()
