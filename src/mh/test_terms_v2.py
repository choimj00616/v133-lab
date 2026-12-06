"""TERMS_V2 / 오버레이 / 레인 재편 단위테스트 (네트워크·실데이터 불필요).

검사:
  1. TERMS_V2 는 동결 시각(2026-11-20 00:00 UTC) 이전에 import 되면 거부된다(fail closed).
  2. kline_60 보조 필드(_aux_arrays): clv·ret_1h·turn_hhi·rsj·prefund_drift 값이 정의대로이고
     미래 값을 쓰지 않는다(마지막 봉을 바꾸면 그 이전 값이 변하지 않는다).
  3. 공식 체결 아카이브 집계(_flow_arrays): 1h → 레인 바 합산, 커버리지 부족은 NaN,
     공개 지연(26h) 반영 — 미공개 구간은 NaN, 꼬리는 스테일 값, 최신 원자료는 값을 못 바꾼다.
  3-b. paper.flow_coverage 게이트(고정 60종 절대 기준·fail closed·캐리 면제)와
     absorb_1d 의 수익률 지연 정렬.
  4. flowhist.aggregate: 합성 프린트에서 시간별 건수·순흐름·큰손·VPIN·kyle 이 계산되고,
     큰손 임계값이 미래를 보지 않는다(뒷 버킷을 바꿔도 앞 버킷 카운트 불변).
  5. overlay._px_before: t 이하에서 끝나는 서브바 종가.
  6. roundrobin.wheel(): 15m/5m GP 레인이 없고 오버레이 job 이 들어 있다.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import mhconfig as C  # noqa: E402
from mh import panel as P  # noqa: E402


def test_terms_v2_frozen_before_1120():
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, MH_TERMS="V2", PYTHONPATH=src)
    r = subprocess.run([sys.executable, "-c", "import mh.mhconfig as C; print(C.TERMS_VERSION)"],
                       cwd=src, env=env, capture_output=True, text=True)
    import time as _t
    if _t.time() * 1000 < C.TERMS_V2_FREEZE_MS:    # 아직 동결 전이면 거부되어야 한다
        assert r.returncode != 0, "TERMS_V2 must fail closed before the 11-20 freeze"
        assert "frozen" in (r.stderr or ""), r.stderr
    r2 = subprocess.run([sys.executable, "-c", "import mh.mhconfig as C; print(C.TERMS_VERSION)"],
                        cwd=src, env=dict(os.environ, PYTHONPATH=src), capture_output=True, text=True)
    assert r2.returncode == 0 and r2.stdout.strip() == "V1", "the default terms must stay V1"


def _synth_hours(n=400, seed=3):
    rng = np.random.default_rng(seed)
    ts = np.arange(1_700_000_000_000, 1_700_000_000_000 + n * 3_600_000, 3_600_000, dtype=np.int64)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    high = close * (1 + np.abs(rng.normal(0, 0.002, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.002, n)))
    turn = rng.uniform(1e6, 5e6, n)
    return ts, close, high, low, turn


def test_aux_arrays_are_pit_and_correct():
    """실제 호출 경로와 같게: hh/ll/c4 는 이미 bar_pos 로 잘린 T 길이 (G=4 레인)."""
    ts, close, high, low, turn = _synth_hours()
    S = len(ts)
    G = 4
    bar_pos = np.arange(G - 1, S, G)
    T = len(bar_pos)
    hh = np.array([high[max(0, b - G + 1):b + 1].max() for b in bar_pos], float)
    ll = np.array([low[max(0, b - G + 1):b + 1].min() for b in bar_pos], float)
    c4 = close[bar_pos]
    fdf = pd.DataFrame({"ts": [ts[4], ts[104], ts[204]], "rate": [0.0, 0.0, 0.0]})
    a = P._aux_arrays(ts, bar_pos, close, hh, ll, c4, turn, fdf)
    assert set(a) == {"clv", "ret_1h", "turn_hhi", "prefund_drift", "rsj"}
    for name in ("clv", "ret_1h", "turn_hhi", "prefund_drift", "rsj"):
        assert a[name].shape == (T,), name
    # C1 회귀: G>1 레인에서 보조 필드가 전부 NaN 이 되면 안 된다
    for name in ("clv", "turn_hhi", "rsj"):
        assert not np.all(~np.isfinite(a[name])), name
    lr = np.diff(np.log(close), prepend=np.nan)
    assert np.allclose(a["ret_1h"], lr[bar_pos], equal_nan=True)
    assert np.allclose(a["clv"], (c4 - ll) / (hh - ll) - 0.5, equal_nan=True)
    for i in (5, 50, len(bar_pos) - 1):
        b = bar_pos[i]
        w = turn[max(0, b - 23):b + 1]
        assert abs(a["turn_hhi"][i] - (w ** 2).sum() / (w.sum() ** 2)) < 1e-5
    assert np.nanmax(np.abs(a["rsj"])) <= 1.0 + 1e-6
    # C2: prefund_drift = 정산 직전 1h 수익률의 최근 3회 평균
    i = int(np.argmax(bar_pos >= 204))
    assert abs(a["prefund_drift"][i] - float(np.nanmean(lr[[4, 104, 204]]))) < 1e-6
    assert np.all(np.isnan(a["prefund_drift"][:1])), "정산 이전은 NaN"
    # PIT: 마지막 봉을 바꿔도 그 이전 값은 그대로
    c2 = close.copy()
    c2[-1] *= 1.5
    b2 = P._aux_arrays(ts, bar_pos, c2, hh, ll, c2[bar_pos], turn, fdf)
    for name in ("clv", "ret_1h", "turn_hhi", "rsj", "prefund_drift"):
        assert np.allclose(a[name][:-1], b2[name][:-1], equal_nan=True), name


def test_flow_arrays_sum_and_nan_policy():
    """레인 모형(grid=1h 끝, G=레인 바당 1h 봉 수): 26h 지연·창 합산·NaN 정책·꼬리 비-NaN·PIT."""
    ts, close, high, low, turn = _synth_hours()
    S = len(ts)
    G = max(1, int(round(C.BAR_MS / float(P.SRC_MS))))     # 이 프로세스 레인의 실제 G (1h 1 · 4h 4 · 1d 24)
    lag_bars = int(C.FLOW_LAG_BARS)
    lag_src = lag_bars * G
    # 지연은 레인 바 올림: 1h 26 · 4h 7(=28h) · 1d 2(=48h)
    assert lag_bars == int(-(-C.FLOW_PUBLIC_LAG_HOURS // C.BAR_HOURS)), lag_bars
    assert lag_src >= 26, (lag_src, G)               # 소스(1h) 좌표 기준 최소 26시간
    assert lag_src == int(round(lag_bars * C.BAR_HOURS)), (lag_src, G)
    day = tempfile.mkdtemp()
    old = C.FLOW_DIR
    C.FLOW_DIR = day
    try:
        dense = pd.DataFrame({"ts": ts.astype(np.int64), "ntr": 1.0, "notional": 100.0, "net": 10.0,
                              "bign": 0.5, "bignet": 5.0, "vpin": 0.4, "kyle": np.nan,
                              "big_thr": np.nan})
        dense.loc[dense.index[lag_src], "kyle"] = 0.02        # 하루 마지막 봉 하나에만 kyle
        dense.to_parquet(os.path.join(day, "AAA.parquet"), index=False)
        bar_pos = np.arange(G - 1, S, G)                      # 4h 레인: 3, 7, 11, ...
        bp = bar_pos - lag_src
        out = P._flow_arrays("AAA", ts, bar_pos, G)
        # 공개 전 구간은 NaN.  G>1 이면 창이 50% 미만만 찬 바도 NaN(0 으로 채우지 않는다)
        assert np.all(np.isnan(out["f_ntr"][bp < 0]))
        if G > 1:
            assert np.all(np.isnan(out["f_ntr"][bp < 1]))
        # 창이 가득 찬 바는 G 배(소스 봉마다 1.0 씩 합산) — 창 길이 정의는 그대로다
        fullw = bp >= G - 1
        assert np.allclose(out["f_ntr"][fullw], G)
        assert np.allclose(out["f_net"][fullw], 10.0 * G)
        assert np.allclose(out["f_vpin"][fullw], 0.4)
        # kyle: 자기 봉 + 26h 이후부터, **다음 날 마지막 봉까지(24h)** 만 유지된다(사전등록 §3)
        assert np.allclose(out["f_kyle"][(bp >= lag_src) & (bp <= lag_src + 24)], 0.02)
        assert np.all(np.isnan(out["f_kyle"][bp < lag_src]))
        assert np.all(np.isnan(out["f_kyle"][bp > lag_src + 24])), "kyle ffill 한도가 없다"
        # 커버리지 부족(창 4봉 중 1봉만 있음) → NaN (0 으로 채우지 않는다)
        if G > 1:                       # G=1(1h 레인)에서는 봉 1개가 곧 커버리지 100% 다
            sparse = dense.iloc[[0, 4, 8]].reset_index(drop=True)
            sparse.to_parquet(os.path.join(day, "DDD.parquet"), index=False)
            sp = P._flow_arrays("DDD", ts, bar_pos, G)
            assert np.all(np.isnan(sp["f_ntr"])) and np.all(np.isnan(sp["f_net"]))
        # 꼬리(최신 바)는 NaN 이 아니다 — 공개된 가장 최근 창을 들고 있다
        assert np.isfinite(out["f_ntr"][-1])
        # PIT: 마지막 원자료 행을 바꿔도 패널 값은 하나도 변하지 않는다(아직 공개 전)
        alt = dense.copy()
        alt.loc[alt.index[-1], "ntr"] = 999.0
        alt.loc[alt.index[-1], "notional"] = 9e7
        alt.to_parquet(os.path.join(day, "CCC.parquet"), index=False)
        pit = P._flow_arrays("CCC", ts, bar_pos, G)
        for name in ("f_ntr", "f_notional", "f_net", "f_bign", "f_vpin"):
            assert np.allclose(out[name], pit[name], equal_nan=True), name
        # 없는 종목은 전부 NaN
        miss = P._flow_arrays("ZZZ", ts, bar_pos, G)
        assert all(np.isnan(v).all() for v in miss.values())
    finally:
        C.FLOW_DIR = old


def test_flow_lag_is_lane_scaled():
    """지연은 '26시간 이상'을 레인 바 단위로 올린 것: 1h 26 · 4h 7(=28h) · 1d 2(=48h).

    테스트가 구현 상수에서 기대값을 만들면(동어반복) 단위 오류를 못 잡는다.  레인별로
    실제 프로세스를 띄워 **시간**으로 확인한다.
    """
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    want = {"1h": (26, 26.0), "4h": (7, 28.0), "1d": (2, 48.0)}
    for lane, (bars, hours) in want.items():
        env = dict(os.environ, MH_TF=lane, PYTHONPATH=src)
        env.pop("MH_TERMS", None)
        r = subprocess.run([sys.executable, "-c",
                            "import mh.mhconfig as C; print(int(C.FLOW_LAG_BARS), float(C.FLOW_LAG_BARS*C.BAR_HOURS))"],
                           cwd=src, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        got = [float(x) for x in r.stdout.split()]
        assert got[0] == bars and got[1] == hours, (lane, got)
        assert got[1] >= 26.0, (lane, got)          # 25.4h 실측 + 여유


def test_flow_coverage_gate_is_absolute_and_fail_closed():
    """paper.flow_coverage: 고정 60종 기준 절대 0.95, V2 에 flow 필드가 없으면 fail closed, V1 은 면제."""
    from mh import paper as PP
    PNm = P                      # 이 파일의 panel 별칭
    loc = {}
    try:
        with open(PP.FLOW_SYMBOLS_FILE) as f:
            loc["syms"] = [x.strip() for x in f.read().replace("\n", ",").split(",") if x.strip()][:20]
    except Exception:  # noqa: BLE001
        loc["syms"] = ["S%d" % i for i in range(20)]

    class FakeP:
        def __init__(self, a, symbols):
            self.a = a
            self.T, self.N = (a["f_ntr"].shape if "f_ntr" in a else (30, len(symbols)))
            self.symbols = list(symbols)

    syms = loc["syms"] + ["OTHER1", "OTHER2"]
    T = 200
    a = np.ones((T, len(syms)), np.float32)
    old = PNm.FLOW_FIELDS
    try:
        PNm.FLOW_FIELDS = ()
        ok, ref = PP.flow_coverage(FakeP({"f_ntr": a}, syms))
        assert ok.all() and ref is None, "V1 은 게이트를 걸지 않는다"
        PNm.FLOW_FIELDS = ("f_ntr",)
        ok, ref = PP.flow_coverage(FakeP({"f_ntr": a}, syms))
        assert ok.all() and abs(ref - 1.0) < 1e-9
        # 고정 60종 중 2종이 빠지면 18/20=0.90 → 절대 기준 0.95 미달로 **막힌다**
        a2 = a.copy()
        a2[:, :2] = np.nan
        ok2, ref2 = PP.flow_coverage(FakeP({"f_ntr": a2}, syms))
        assert not ok2.any(), (ref2, float(ok2.mean()))
        # flow 가 통째로 죽으면 fail closed
        ok3, ref3 = PP.flow_coverage(FakeP({"f_ntr": np.full_like(a, np.nan)}, syms))
        assert not ok3.any() and ref3 == 0.0
        # V2 인데 필드 자체가 없으면 막는다
        ok4, _ = PP.flow_coverage(FakeP({}, syms))
        assert not ok4.any()
        # flow 를 안 쓰는 게놈(캐리)은 게이트 면제
        assert not PP.uses_flow({"kind": "carry", "carry": {"k": 5}})
        assert PP.uses_flow({"expr": ["cmp", "tflow_imb", 0.1]})
    finally:
        PNm.FLOW_FIELDS = old


def test_absorb_uses_lagged_return():
    """absorb_1d 는 흐름(지연)과 **같은 시점**의 수익률을 쓴다 — 수익률도 FLOW_LAG_BARS 만큼 민다."""
    lag = int(C.FLOW_LAG_BARS)
    if lag <= 0 or C.bars(24) < 2:
        return                     # 1d 레인은 24h 창이 1봉이라 roll_sum 이 정의되지 않는다(V2 는 4h·1h)
    T, N = 120, 6
    rng = np.random.default_rng(11)
    close = np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0)) * 100
    net = rng.normal(0, 1e6, (T, N))
    notional = np.abs(rng.normal(0, 1e7, (T, N))) + 1e6

    class FakeP:
        def __init__(self):
            self.a = {"f_net": net.astype(np.float32), "f_notional": notional.astype(np.float32),
                      "close": close.astype(np.float32)}
            self.T, self.N = T, N
            self._cache = {}

        def __getattr__(self, k):                  # Panel 과 같은 방식으로 a[k] 노출
            a = self.__dict__.get("a")
            if a is not None and k in a:
                return a[k]
            raise AttributeError(k)

    from mh import feats as F
    p = FakeP()
    got = F._absorb(p)
    w = C.bars(24)
    n32 = net.astype(np.float32)
    v32 = notional.astype(np.float32)
    n = F.roll_sum(n32, w)
    v = F.roll_sum(v32, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = n / np.where(np.abs(v) > 0, v, np.nan)
    ret = F.logret(close.astype(np.float32), w)
    ret_lag = F.shift(ret, lag)
    want = F._f32(F.cs_rank(r) - F.cs_rank(ret_lag))
    want0 = F._f32(F.cs_rank(r) - F.cs_rank(ret))
    assert np.allclose(got, want, equal_nan=True), "absorb_1d 가 지연된 수익률을 쓰지 않는다"
    both = np.isfinite(got) & np.isfinite(want0)
    assert np.isfinite(both).sum() > 100
    assert np.nanmax(np.abs(got[both] - want0[both])) > 1e-6, "지연 적용이 값에 반영되지 않았다"


def test_flowhist_aggregate_is_pit():
    from mh import flowhist as FH
    import gzip
    import io
    day = "2026-01-02"
    n = 300
    rng = np.random.default_rng(5)
    ts = []
    base0 = (1_766_000_000_000 // 3_600_000) * 3_600_000      # 정시 정렬
    for h in range(4):
        base = base0 + h * 3_600_000
        ts += [base + int(x) for x in np.sort(rng.uniform(0, 3_600_000, n // 4))]
    df = pd.DataFrame({"timestamp": ts, "side": ["Buy" if i % 2 else "Sell" for i in range(len(ts))],
                       "size": rng.uniform(0.1, 5, len(ts)), "price": rng.uniform(99, 101, len(ts))})
    df["grossValue"] = df.price * df["size"]
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as f:
        f.write(df.to_csv(index=False).encode())
    raw = buf.getvalue()
    a, p99 = FH.aggregate(raw, "TESTUSDT", day)
    assert a is not None and len(a) == 4 and p99 > 0
    assert int(a.ntr.sum()) == len(ts)
    assert abs(a.notional.sum() - df.grossValue.sum()) < 1e-6
    assert set(a.columns) >= {"ts", "ntr", "notional", "net", "bign", "bignet", "vpin", "kyle", "big_thr"}
    # C3 회귀: VPIN = |Σ부호명목|/Σ명목 — 항상 1 이면 정의가 틀린 것
    vp = a.vpin[np.isfinite(a.vpin)]
    assert len(vp) and (vp < 0.999).any(), "vpin must not be identically 1"
    # PIT: 뒷 버킷(3~4시간)의 명목을 크게 바꿔도 앞 버킷의 큰손 카운트는 변하지 않는다
    df2 = df.copy()
    late = df2.timestamp >= base0 + 2 * 3_600_000
    df2.loc[late, "grossValue"] = df2.loc[late, "grossValue"] * 1000
    buf2 = io.BytesIO()
    with gzip.GzipFile(fileobj=buf2, mode="wb") as f:
        f.write(df2.to_csv(index=False).encode())
    b, _ = FH.aggregate(buf2.getvalue(), "TESTUSDT", day)
    # PIT: 뒤 시간대(2~4시간)를 바꿔도 앞 시간대(0~1시간)의 큰손 카운트는 그대로다
    assert list(a.bign[:2]) == list(b.bign[:2])
    assert list(a.bignet[:2]) == list(b.bignet[:2])


def test_overlay_price_lookup():
    """kline ts 는 봉 시작 시각: t_ms 이하에서 '끝나는' 봉의 종가를 골라야 한다 (C4)."""
    from mh import overlay as OV
    ts = np.array([0, 300_000, 600_000, 900_000], np.int64)
    px = np.array([1.0, 2.0, 3.0, 4.0])
    step = 300_000
    assert OV._px_before((ts, px), 600_000, step) == 2.0      # 600000 에 끝나는 봉은 ts=300000
    assert OV._px_before((ts, px), 599_999, step) == 1.0
    assert OV._px_before((ts, px), 1_200_000, step) == 4.0
    assert np.isnan(OV._px_before((ts, px), 100_000, step))


def test_wheel_drops_subdaily_gp_lanes():
    from mh import roundrobin as RR
    w = RR.wheel()
    kinds = {k for k, _ in w}
    assert ("lane", "15m") not in w and ("lane", "5m") not in w
    assert ("lane", "4h") in w and ("lane", "1h") in w and ("lane", "1d") in w
    assert ("ovl", "ovl5m") in w and ("ovl", "ovl15m") in w
    assert kinds == {"lane", "ovl"}
    # 15m/5m GP 슬롯이 사라졌으므로 4h·1h 가중치가 늘었어야 한다
    assert C.LANES["4h"]["weight"] > 14 and C.LANES["1h"]["weight"] > 14
    assert C.LANES["5m"]["weight"] == 0 and C.LANES["15m"]["weight"] == 0


def main():
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"test_terms_v2: {n} passed")


if __name__ == "__main__":
    main()
