"""WP-G 단위테스트 (네트워크·서버 데이터·ind_local 불필요): v3ind/select.py · extract.py · pit.py.

    cd src && python -m v3ind.test_upg_g

H3 NW 지연·다중검정 · H6 ts/이름 정렬 · H7 선별 검정 수 · H4 덩어리 vs 단일 호출 · 200 가드 로그 ·
H5 PIT4 실제 검사와 pit_decide.
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from v3ind import extract as E   # noqa: E402
from v3ind import pit as PT      # noqa: E402
from v3ind import select as S    # noqa: E402

BAR = 3_600_000


# ------------------------------------------------------------------ H3
def test_h3_nw_lag_covers_overlap_and_lowers_t():
    assert S.nw_lag(1) == 5 and S.nw_lag(24) >= 24
    # 24 봉 겹치는 목표의 IC: 같은 값이 24 번 반복되는 자기상관 계열 -> 지연 5 로는 t 가 부풀려진다
    rng = np.random.default_rng(0)
    base = rng.normal(0.0, 1.0, 400)
    x = np.convolve(base, np.ones(24) / 24.0, mode="valid") + 0.02
    _, t5, _ = S.nw_t(x, lag=5)
    _, t36, _ = S.nw_t(x, lag=S.nw_lag(24))
    assert abs(t36) < abs(t5), (t5, t36)


def test_h3_multiplicity_holm_blocks_a_lucky_candidate():
    # 42 개 검정 중 하나만 |t|=3.1 (원 p~0.0019): 기존 규칙(|t|>=3)은 통과, Holm 가족 보정은 탈락
    terms = {}
    for i in range(21):
        terms["v3i_%d" % i] = {"h1": {"t": 0.5}, "d1": {"t": 0.4}, "pass_t_raw": False}
    terms["v3i_0"]["d1"]["t"] = 3.1
    terms["v3i_0"]["pass_t_raw"] = True
    out = {"terminals": terms}
    S.apply_multiplicity(out)
    assert out["n_screen_trials"] == 42 and out["multiplicity"]["family"] == 42
    assert terms["v3i_0"]["pass_t_raw"] is True and terms["v3i_0"]["pass_t"] is False
    # 매우 강한 후보는 보정 후에도 통과한다
    terms["v3i_1"]["h1"]["t"] = 6.0
    terms["v3i_1"]["pass_t_raw"] = True
    S.apply_multiplicity(out)
    assert terms["v3i_1"]["pass_t"] is True
    adj = S.holm_adjust({"a": 0.001, "b": 0.04, "c": 0.5})
    assert adj["a"] == 0.003 and adj["b"] <= adj["c"]


# ------------------------------------------------------------------ H6
def test_h6_alignment_is_by_ts_and_symbol_name():
    d = tempfile.mkdtemp(prefix="upg_sel_")
    panel_ts = (np.arange(10, dtype=np.int64) + 5) * BAR            # 패널은 5 행 더 늦게 시작
    panel_syms = ["AAA", "BBB", "CCC", "DDD"]
    src_ts = (np.arange(12, dtype=np.int64) + 3) * BAR              # 소스는 3 에서 시작(겹침 5..14)
    src_syms = ["DDD", "AAA", "ZZZ", "CCC", "BBB"]                  # 순서가 다르고 패널에 없는 ZZZ 가 있다
    v = np.arange(12 * 5, dtype=np.float32).reshape(12, 5) + 100.0
    cols = np.array([0, 1, 3, 4], np.int32)                         # ZZZ(2) 는 채워지지 않음
    path = os.path.join(d, "f.npz")
    np.savez(path, ts=src_ts, symbols=np.array(src_syms), cols=cols, v3i_x=v)
    z = np.load(path, allow_pickle=False)
    feats, tgt, info = S.align_to_panel(z, panel_ts, panel_syms)
    a = feats["v3i_x"]
    # 패널 행 r(ts=(r+5)*BAR) 은 소스 행 r+2, 패널 종목 AAA 는 소스 열 1
    assert a[0, 0] == v[2, 1] and a[3, 1] == v[5, 4] and a[2, 2] == v[4, 3] and a[1, 3] == v[3, 0]
    assert info["missing_syms"] == 0 and info["dropped_rows"] == 2
    # 옛 방식(위치 인덱스)은 다른 값을 낸다 -> 이 테스트가 옛 코드에서 실패함을 보인다
    naive = v[0:10][:, [0, 1, 2, 3]]
    assert naive[0, 0] != a[0, 0]
    # 겹치지 않는 패널 꼬리는 NaN
    pn2 = np.concatenate([panel_ts, panel_ts[-1] + BAR * np.arange(1, 4)])
    a2 = S.align_to_panel(z, pn2, panel_syms)[0]["v3i_x"]
    assert np.isnan(a2[-3:]).all() and np.isfinite(a2[:10, 0]).all()


# ------------------------------------------------------------------ H4 / 가드
def _install_fake(repaint):
    """T 행 격자, 모듈 'fk': 호출마다 최근 10 봉(시작 <= end_ms)을 돌려준다."""
    state = {}
    d = pd.DataFrame({"ts": np.arange(3, dtype=np.int64) * BAR, "open": 1.0, "high": 1.0, "low": 1.0,
                      "close": 1.0, "turnover": 1.0})

    def call(mid, sym, res, end_ms, store, dd):
        state["calls"] = state.get("calls", 0) + 1
        return {"end": int(end_ms)}

    def series_of(p):
        end = p["end"]
        starts = np.arange(max(0, end // BAR - 9), end // BAR + 1, dtype=np.int64) * BAR
        return starts, None

    def fn(p, starts, dd, _):
        v = (starts // BAR).astype(np.float64)
        if repaint:                                     # 소급 재계산: 값이 호출 시점(end)에 따라 변한다
            v = v + p["end"] / BAR * 1e-3
        return {"f": v}

    saved = (E.sym_bars, E.Store, E.call, E.series_of, dict(E.MODS), E.GUARD_CALLS)
    E.sym_bars = lambda sym: d
    E.Store = lambda sym: None
    E.call = call
    E.series_of = series_of
    E.MODS.clear()
    E.MODS["fk"] = (fn, "60", 1)
    return saved, state


def _restore(saved):
    E.sym_bars, E.Store, E.call, E.series_of = saved[:4]
    E.MODS.clear()
    E.MODS.update(saved[4])
    E.GUARD_CALLS = saved[5]


def test_h4_verify_chunked_detects_lookahead_and_passes_clean():
    grid = np.arange(60, dtype=np.int64) * BAR
    for repaint, expect_ok in ((False, True), (True, False)):
        saved, _ = _install_fake(repaint)
        try:
            ch = E.chain_symbol("S", grid)
            assert np.isfinite(ch["f"]).all()
            res = E.verify_chunked("S", grid, ch, n_rows=12)
            assert res["fk"]["checked"] > 0
            assert res["fk"]["ok"] is expect_ok, (repaint, res)
        finally:
            _restore(saved)


def test_guard_hit_is_recorded_not_silent():
    grid = np.arange(60, dtype=np.int64) * BAR
    saved, state = _install_fake(False)
    try:
        E.GUARD_CALLS = 2
        E.STATS.clear()
        import logging
        recs = []

        class H(logging.Handler):
            def emit(self, r):
                recs.append(r.getMessage())
        h = H()
        E.log.addHandler(h)
        ch = E.chain_symbol("S", grid)
        E.log.removeHandler(h)
        st = E.STATS[("S", "fk")]
        assert st["stop"] == "guard" and st["unfilled_rows"] == 60 - 2 * 10, st
        assert int(np.isnan(ch["f"]).sum()) == st["unfilled_rows"]
        assert any("가드" in m for m in recs), recs
    finally:
        _restore(saved)


# ------------------------------------------------------------------ H5
def test_h5_pit4_checks_the_bars_actually_used():
    d = pd.DataFrame({"ts": np.arange(600, dtype=np.int64) * BAR, "open": 1.0, "high": 1.0, "low": 1.0,
                      "close": 1.0, "turnover": 1.0})
    grid = np.arange(600, dtype=np.int64) * BAR
    saved = (E.sym_bars, E.Store, dict(E.MODS))
    E.sym_bars = lambda sym: d
    E.Store = lambda sym: None
    E.MODS.clear()
    E.MODS["fk"] = (lambda *a: {}, "60", 1)

    def frame(dd, end_ms):
        b = dd[dd.ts.values <= end_ms]
        return pd.DataFrame({"t": b.ts.values})

    def ok_series(p):
        end = p["end"]
        return np.arange(end // BAR - 5, end // BAR + 1, dtype=np.int64) * BAR, None

    def leaky_series(p):                                 # 격자 시점보다 한 봉 앞선 값을 쓴다
        end = p["end"]
        return np.arange(end // BAR - 5, end // BAR + 2, dtype=np.int64) * BAR, None
    try:
        call = lambda mid, sym, res, end_ms, store, dd: {"end": int(end_ms)}   # noqa: E731
        good = PT.pit4_check("S", grid, ["fk"], n_rows=5, call=call, series_of=ok_series, frame=frame)
        bad = PT.pit4_check("S", grid, ["fk"], n_rows=5, call=call, series_of=leaky_series, frame=frame)
        assert good["ok"] is True and good["checked"] > 0
        assert bad["ok"] is False and bad["violations"][0]["kind"] == "series"
        # 옛 PIT4(격자 % 1h == 0)는 두 경우 모두 True 라서 누수를 못 잡았다
        assert bool(np.all(grid % BAR == 0)) is True
    finally:
        E.sym_bars, E.Store = saved[:2]
        E.MODS.clear()
        E.MODS.update(saved[2])


def test_h5_pit_decide_requires_enough_symbols_and_any_failure_vetoes():
    ok = {"pit1": {"v3i_a": True}, "pit2": {"v3i_a": True}, "pit4": True}
    out = {"ind": {"A": ok, "B": ok, "C": ok, "D": {"pit1": {"v3i_a": True}, "pit2": {"v3i_a": False}, "pit4": True}},
           "geom": {}}
    assert PT.pit_decide(["v3i_a"], out, ["A", "B", "C"])["v3i_a"] is True
    assert PT.pit_decide(["v3i_a"], out, ["A", "B"])["v3i_a"] is None           # 표본 종목 부족 -> 판정 불가
    assert PT.pit_decide(["v3i_a"], out, ["A", "B", "C", "D"])["v3i_a"] is False  # 한 종목 위반이면 탈락
    out["ind"]["A"] = {"pit1": {"v3i_a": True}, "pit2": {"v3i_a": True}, "pit4": None}
    assert PT.pit_decide(["v3i_a"], out, ["A"])["v3i_a"] is None


# ------------------------------------------------------------------ D12
def test_d12_screen_window_is_earlier_than_gp_folds_or_fails_closed():
    ts = (np.arange(10_000, dtype=np.int64)) * BAR + S.MS_FROM
    lo, hi = S.screen_bounds(ts, gp_start_idx=5000)
    assert lo == 0 and hi == 5000 - (S.D1 + 1) and hi <= 5000                 # GP 구간과 겹치지 않는다
    try:
        S.screen_bounds(ts, gp_start_idx=1000)                                 # 앞선 구간이 너무 짧다
        raise AssertionError("fail closed 가 아니다")
    except SystemExit as e:
        assert "선별 구간 부족" in str(e)
    # MS_FROM 이전 패널(GP 가 패널 시작부터)이면 선별할 앞선 구간이 없다
    ts2 = np.arange(10_000, dtype=np.int64) * BAR + S.MS_FROM - 8000 * BAR
    try:
        S.screen_bounds(ts2, gp_start_idx=100)
        raise AssertionError("fail closed 가 아니다")
    except SystemExit:
        pass


def test_lane_tag_is_set_by_lane_select_and_pit():
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "MH_LANE_TAG"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for mod in ("v3ind.lane", "v3ind.select", "v3ind.pit"):
        out = subprocess.run([sys.executable, "-c",
                              "import %s, mh.mhconfig as C; print(C.LANE_TAG)" % mod],
                             cwd=here, env=env, capture_output=True, text=True)
        assert out.returncode == 0 and out.stdout.strip().endswith("v3ind"), (mod, out.stdout, out.stderr[-300:])


def test_h5_pit4_catches_partial_4h_bar_and_leaky_store():
    d = pd.DataFrame({"ts": np.arange(600, dtype=np.int64) * BAR, "open": 1.0, "high": 1.0, "low": 1.0,
                      "close": 1.0, "turnover": 1.0})
    grid = np.arange(600, dtype=np.int64) * BAR
    saved = (E.sym_bars, E.Store, dict(E.MODS))
    E.sym_bars = lambda sym: d
    E.Store = lambda sym: (lambda symfull, tf, end_ms=None: pd.DataFrame({"t": np.array([], np.int64)}))
    E.MODS.clear()
    E.MODS["h4"] = (lambda *a: {}, "240", 1)

    def frame(dd, end_ms):
        return pd.DataFrame({"t": dd[dd.ts.values <= end_ms].ts.values})

    def series_partial(p):          # 4h 봉이 1시간 전에 시작 -> 아직 닫히지 않았다(시작 <= end_ms 이므로 옛 검사는 통과)
        e = p["end"]
        return np.array([e - 8 * BAR, e - 4 * BAR, e - BAR], np.int64), None

    def series_closed(p):
        e = p["end"]
        return np.array([e - 8 * BAR, e - 4 * BAR + BAR * 0 - 3 * BAR], np.int64), None   # 시작 e-8h, e-7h?  마지막 e-7h+4h <= e+1h

    def call_plain(mid, sym, res, end_ms, store, dd):
        return {"end": int(end_ms)}

    def call_leaky_store(mid, sym, res, end_ms, store, dd):
        store("X", "240", end_ms)                       # 정상 호출 (빈 프레임)
        store.inner = lambda symfull, tf, end=None: pd.DataFrame({"t": np.array([end_ms - BAR], np.int64)})
        store("X", "240", end_ms)                       # 4h 봉이 1h 전 시작 -> 미완성 프레임을 돌려줌
        return {"end": int(end_ms)}
    try:
        bad = PT.pit4_check("S", grid, ["h4"], n_rows=4, call=call_plain, series_of=series_partial, frame=frame)
        assert bad["ok"] is False and bad["violations"][0]["kind"] == "series"
        good = PT.pit4_check("S", grid, ["h4"], n_rows=4, call=call_plain, series_of=series_closed, frame=frame)
        assert good["ok"] is True and "not_covered" in good["coverage"]
        leak = PT.pit4_check("S", grid, ["h4"], n_rows=4, call=call_leaky_store, series_of=series_closed, frame=frame)
        assert leak["ok"] is False and any(v["kind"] == "store" for v in leak["violations"]), leak
        assert leak["store_calls"] >= 4
    finally:
        E.sym_bars, E.Store = saved[:2]
        E.MODS.clear()
        E.MODS.update(saved[2])


def test_h4_mismatch_fails_the_run_and_stats_travel_from_workers():
    ok = {"A": {"m": {"checked": 5, "mismatch": 0, "ok": True}}}
    bad = {"A": {"m": {"checked": 5, "mismatch": 2, "ok": False}}, "B": {"error": "boom"}}
    assert E.verify_failures(ok) == [] and E.verify_failures(bad) == [("A", "m"), ("B", "error")]
    # 워커 결과에 STATS 가 실려 부모에서 합쳐진다
    grid = np.arange(60, dtype=np.int64) * BAR
    saved, _ = _install_fake(False)
    try:
        E.GUARD_CALLS = 2
        E.STATS.clear()
        E._G.update({"symbols": ["S"], "grid": grid})
        i, f, e, stt = E.w_one(("S", 0))
        E.STATS.clear()                               # 부모 프로세스에는 아무것도 없다
        E.merge_stats(stt)
        assert E.STATS[("S", "fk")]["stop"] == "guard" and E.STATS[("S", "fk")]["unfilled_rows"] > 0
    finally:
        _restore(saved)


def main():
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"test_upg_g (v3ind): {n} passed")


if __name__ == "__main__":
    main()
