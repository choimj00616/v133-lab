"""WP-G 단위테스트 (네트워크·서버 데이터 불필요): paper.py / report.py / fillmodel.py 수정 검증.

    cd src && python -m mh.test_upg_g

H1 한 번의 짧은 트랜잭션 · H8 갱신 게이트 · H9 감사 기록(가중치·패널 버전·늦게채움) ·
H11 영구 공백 · H16 paper_since 저장 · H12 리포트 통계 · H2/H13 체결 모델.
"""
import os
import sqlite3
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import db as D            # noqa: E402
from mh import fillmodel as FM    # noqa: E402
from mh import l2rec as R         # noqa: E402
from mh import mhconfig as C      # noqa: E402
from mh import paper as P         # noqa: E402
from mh import report as RP       # noqa: E402

HR = 3_600_000
T0 = 1_800_000_000_000


def _meta():
    return {"panel_version": 3, "panel_n": 80, "panel_t": 10, "refresh_ts": 111, "refresh_fail": 0,
            "refresh_jobs": 320}


def _series(T, net=0.001):
    z = np.zeros(T)
    return {"cost": z + 0.0001, "net": z + net, "turn": z + 0.1, "gross": z + net + 0.0001, "fund": z,
            "expo": z + 1.0}


def _mem():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(D.SCHEMA)
    return con


# ------------------------------------------------------------------ H16
def test_h16_paper_since_null_is_persisted_and_recording_starts():
    since, persist = P.resolve_since(None, 1000)
    assert since == 1000 and persist == 1000
    assert P.resolve_since(777, 1000) == (777, None)
    # 두 번의 실행: 첫 실행은 since 를 저장하고(바 0개), 둘째 실행(새 바 도착)은 바를 기록한다
    con = _mem()
    ts1 = T0 + np.arange(5) * 4 * HR
    con.execute("INSERT INTO genomes (key, kind, paper, lane, genome) VALUES ('k','xs',1,?, '{}')", (C.LANE,))
    s1 = _series(5)
    w1 = np.zeros((5, 3))
    since, persist = P.resolve_since(None, ts1[-1])
    pl = P.plan_genome({"kind": "xs"}, s1, w1, ts1, np.ones(5, bool), None, 0, since, int(ts1[-1]) + 1000,
                       ["A", "B", "C"], _meta(), "k")
    assert pl["n_add"] == 0
    P.commit(con, [pl], [("k", persist)], [])
    got = con.execute("SELECT paper_since FROM genomes WHERE key='k'").fetchone()[0]
    assert got == int(ts1[-1]), got
    # 새 바 2개
    ts2 = np.concatenate([ts1, ts1[-1] + np.array([1, 2]) * 4 * HR])
    since2, persist2 = P.resolve_since(got, ts2[-1])
    assert persist2 is None
    pl2 = P.plan_genome({"kind": "xs"}, _series(7), np.zeros((7, 3)), ts2, np.ones(7, bool), None, 0, since2,
                        int(ts2[-1]) + 1000, ["A", "B", "C"], _meta(), "k")
    assert pl2["n_add"] == 2, pl2["n_add"]


# ------------------------------------------------------------------ H1
def test_h1_commit_is_atomic_and_plan_has_no_db():
    import inspect
    assert "con" not in inspect.signature(P.plan_genome).parameters       # 계산 단계는 DB 에 닿지 않는다
    d = tempfile.mkdtemp(prefix="upg_g_")
    path = os.path.join(d, "t.sqlite")
    con = sqlite3.connect(path)
    con.executescript(D.SCHEMA)
    ts = T0 + np.arange(3) * 4 * HR
    good = P.plan_genome({"kind": "xs"}, _series(3), np.zeros((3, 2)), ts, np.ones(3, bool), None, 0, 0,
                         int(ts[-1]) + 1000, ["A", "B"], _meta(), "good")
    bad = dict(good)
    bad["paper"] = [("bad", 1, 0, 0, 0, 0, 0)]                          # 열 수 불일치 -> 예외
    try:
        P.commit(con, [good, bad], [], [])
        raise AssertionError("commit 이 예외를 내지 않았다")
    except sqlite3.Error:
        pass
    n = con.execute("SELECT COUNT(*) FROM paper").fetchone()[0]
    assert n == 0, f"롤백되지 않음: {n}"                                 # 중간 실패 -> 이 실행의 기록이 통째로 없다(원자적)
    P.commit(con, [good], [], [])
    assert con.execute("SELECT COUNT(*) FROM paper").fetchone()[0] == 3
    con.close()


# ------------------------------------------------------------------ H9
def test_h9_audit_rows_store_weights_version_and_late_flag():
    ts = T0 + np.arange(4) * 4 * HR
    w = np.zeros((4, 2))
    w[:, 0] = 0.5
    w[:, 1] = -0.5
    now = int(ts[-1]) + 1000                      # 마지막 바는 정시, 앞 바들은 늦게 채움
    pl = P.plan_genome({"kind": "xs"}, _series(4), w, ts, np.ones(4, bool), None, 0, 0, now, ["AAA", "BBB"],
                       _meta(), "k")
    kinds = [a[2] for a in pl["audit"]]
    assert kinds[-1] == "live" and kinds[0] == "late", kinds
    a = pl["audit"][-1]
    assert a[4] == 3 and a[5] == 80 and a[7] == 111                      # 패널 버전·N·갱신 시각
    assert '"AAA": 0.5' in a[10] and '"BBB": -0.5' in a[11]               # 봉별 가중치


# ------------------------------------------------------------------ H11
def test_h11_permanent_flow_gap_does_not_stall_forever_and_never_hides_a_loss():
    T = 12
    ts = T0 + np.arange(T) * 4 * HR
    gate = np.ones(T, bool)
    gate[3:6] = False                              # 오래전 영구 공백
    now = int(ts[-1]) + 200 * HR                   # 공백은 giveup(72h) 보다 훨씬 오래됨
    s = _series(T)
    s["net"][4] = -0.05                            # 공백 안의 큰 손실
    pl = P.plan_genome({"kind": "xs"}, s, np.zeros((T, 2)), ts, np.ones(T, bool), gate, 0, 0, now,
                       ["A", "B"], _meta(), "k", giveup_ms=72 * HR)
    assert pl["gap_skipped"] == 3 and pl["n_add"] == T and pl["stalled_since"] is None
    assert sum(1 for a in pl["audit"] if a[2] == "gap") == 3
    rows = {r[1]: r for r in pl["paper"]}
    assert rows[int(ts[4])][5] == -0.05, "공백 안의 손실이 기록에서 사라졌다"
    # 계산 불가(NaN) 바: 0 비중 전환으로 기록하고 비용을 청구한다
    s2 = _series(T)
    s2["net"][4] = np.nan
    w2 = np.zeros((T, 2))
    w2[:, 0] = 0.5
    w2[:, 1] = -0.5
    pl2 = P.plan_genome({"kind": "xs"}, s2, w2, ts, np.ones(T, bool), gate, 0, 0, now, ["A", "B"], _meta(), "k",
                        giveup_ms=72 * HR)
    z = [a for a in pl2["audit"] if a[2] == "gap_zero"]
    assert len(z) == 1 and pl2["gap_zero"] == 1
    r4 = {r[1]: r for r in pl2["paper"]}[int(ts[4])]
    assert r4[4] > 0 and r4[5] == -r4[4] and r4[7] == 0.0, r4
    # 같은 공백이 최근이면 기존처럼 멈춘다
    now2 = int(ts[5]) + 1 * HR
    pl3 = P.plan_genome({"kind": "xs"}, _series(T), np.zeros((T, 2)), ts, np.ones(T, bool), gate, 0, 0, now2,
                        ["A", "B"], _meta(), "k", giveup_ms=72 * HR)
    assert pl3["n_add"] == 3 and pl3["stalled_since"] == int(ts[3]) and pl3["gap_skipped"] == 0


def test_h8_gated_run_keeps_last_accepted_reference_n():
    assert P.refresh_gate(0, 320, 55, 100, min_n=0) is not None
    assert P.refresh_gate(0, 320, 55, 100, min_n=0, ref_age_days=1.0) is not None     # 같은 기준으로 계속 차단
    assert P.refresh_gate(0, 320, 55, 100, min_n=0, ref_age_days=20.0) is None        # 기준이 낡으면 명시적 회복
    assert P.refresh_gate(0, 320, 75, 100, min_n=0) is None                            # N 이 돌아오면 회복
    # 실제 run(): 차단된 실행은 기준을 덮어쓰지 않으므로 둘째 실행도 차단된다
    import json as _j
    from mh import panel as PN
    from mh import test_mh as TM
    for d_ in (os.path.dirname(C.DB_PATH), C.STATE_DIR):
        os.makedirs(d_, exist_ok=True)
    con = D.connect()
    g = TM.mom_genome(+1)
    big = TM.synth(T=400, N=8, edge=0.003, seed=41)
    small = TM.synth(T=400, N=4, edge=0.003, seed=41)
    D.insert(con, {"key": "refgate01", "island": "free", "kind": g["kind"], "gen": 1, "created_ts": D.now(),
                   "fidelity": 2, "fitness": 0.1, "sr_bar": 0.01, "status": "evaluated", "lane": C.LANE,
                   "genome": _j.dumps(g), "paper": 1, "paper_since": int(big.ts[-20])})
    con.commit()
    old = PN.build
    try:
        PN.build = lambda **kw: big
        st1 = P.run(skip_refresh=True)
        assert not st1.get("gated") and st1["ref_panel_n"] == 8
        PN.build = lambda **kw: small
        st2 = P.run(skip_refresh=True)
        assert "universe_shrunk" in (st2.get("gated") or ""), st2
        assert st2["ref_panel_n"] == 8
        st3 = P.run(skip_refresh=True)                           # 옛 코드: 상태 파일의 N=4 가 기준이 되어 통과
        assert "universe_shrunk" in (st3.get("gated") or ""), st3
    finally:
        PN.build = old


# ------------------------------------------------------------------ H8
def test_h8_refresh_gate():
    assert P.refresh_gate(0, 320, 100, 100) is None
    assert P.refresh_gate(60, 320, 100, 100) is not None                  # 실패율 18% > 10%
    assert P.refresh_gate(0, 320, 20, None) is not None                   # 유니버스 너무 작음
    assert P.refresh_gate(0, 320, 60, 100) is not None                    # 직전 대비 60% 로 급감


# ------------------------------------------------------------------ H12
def test_h12_report_stats():
    con = _mem()
    con.execute("INSERT INTO genomes (key, kind, lane, sr, ho_sr) VALUES ('long','xs',?,1.5,0.5)", (C.LANE,))
    con.execute("INSERT INTO genomes (key, kind, lane, sr) VALUES ('short','xs',?,2.0)", (C.LANE,))
    rng = np.random.default_rng(1)
    for i, x in enumerate(rng.normal(0.0004, 0.01, 120)):
        con.execute("INSERT INTO paper VALUES ('long',?,0,0,0,?,0,0)", (T0 + i * 4 * HR, float(x)))
    for i in range(10):
        con.execute("INSERT INTO paper VALUES ('short',?,0,0,0,0.02,0,0)", (T0 + i * 4 * HR,))
    con.execute(P.AUDIT_DDL)
    con.execute("INSERT INTO paper_audit (key, ts, kind) VALUES ('long', 1, 'late')")
    ps = {r["key"]: r for r in RP.paper_stats(con)}
    lg, sh = ps["long"], ps["short"]
    assert lg["enough"] and lg["ci_lo"] < lg["mean_bar"] < lg["ci_hi"] and lg["t"] is not None
    assert lg["bt_sr"] == 1.5 and lg["sr_minus_bt"] == lg["sr"] - 1.5 and lg["late_bars"] == 1
    assert not sh["enough"] and sh["sr"] is None and sh["t"] is None and sh["ci_lo"] is None  # 10 바로는 SR 을 내지 않는다
    # 낙관적 정렬 방지: 누적 수익이 큰 짧은 기록이 위로 올라가지 않는다
    assert sh["cum"] > lg["cum"]
    order = [r["key"] for r in sorted(ps.values(), key=lambda x: (-x["bars"], x["key"]))]
    assert order == ["long", "short"]


# ------------------------------------------------------------------ H13 / H2
def _gappy_rows(n=3500):
    a = R.CI
    rows = np.full((n, R.NCOL), np.nan)
    t0 = 1_700_006_400_000
    i = np.arange(n)
    rows[:, a["ts"]] = t0 + i * 1000
    rows[:, a["ok"]] = 1
    vol = ((i % 100) >= 40) & ((i % 100) < 60)           # 변동성 구간: 가격이 크게 움직인다
    bid = 100.0 + np.where(vol, 0.3 * np.sign(np.sin(i * 1.7)), 0.0)
    rows[:, a["bid"]] = bid
    rows[:, a["ask"]] = bid + 0.1
    for k in range(R.LEVELS):
        rows[:, a[f"bp{k}"]] = bid - k * 0.1
        rows[:, a[f"ap{k}"]] = bid + 0.1 + k * 0.1
        rows[:, a[f"bq{k}"]] = 10.0
        rows[:, a[f"aq{k}"]] = 10.0
    for c in ("buy_vol", "sell_vol", "buy_vol_touch", "sell_vol_touch"):
        rows[:, a[c]] = 1.0
    for c in ("buy_cnt", "sell_cnt", "buy_cnt_touch", "sell_cnt_touch"):
        rows[:, a[c]] = 1
    keep = (i % 100) != 50                                # 변동성 구간 한가운데 수신 공백
    return rows[keep]


def test_h13_gap_windows_are_not_dropped_and_bias_is_reported():
    d = tempfile.mkdtemp(prefix="upg_fm_")
    rows = _gappy_rows()
    R.write_hour(d, "GAPUSDT", R.utc_key(1_700_006_400_000), rows)
    m = FM.maker_estimate("GAPUSDT", 100, horizon_s=30, stride=5, data_dir=d)
    assert m["n_starts"] > m["n_starts_strict"] > 0, (m["n_starts"], m["n_starts_strict"])
    assert m["gap_window_frac"] > 0
    assert m["cost_bps"] >= m["cost_bps_strict_windows"]                 # 더 엄격해지기만 한다
    assert "gap_bias_bps" in m and "n_eff_windows" in m and "cover_days" in m
    # 공백 인접 마스크
    ts = np.arange(200, dtype=np.int64) * 1000
    ok = np.ones(200)
    ok[100] = 0
    msk = FM._gap_adjacent_mask(ts, ok, near_s=5)
    assert msk[95:106].all() and not msk[:90].any() and not msk[110:].any(), np.nonzero(msk)[0].tolist()


def test_h13_sample_gate_needs_effective_windows_and_days():
    saved = (FM.data_days, FM.impact_bps, FM.maker_estimate)
    try:
        FM.data_days = lambda *a, **k: 10.0
        FM.impact_bps = lambda *a, **k: {"mean": 1.0, "gap_adjacent_mean": 4.0, "gap_adjacent_n": 100}
        base = {"n_starts": 5000, "cost_bps": 3.0, "n_eff_windows": 500.0, "cover_days": 7}
        FM.maker_estimate = lambda *a, **k: dict(base)
        r = FM.rebalance_cost_bps("X", 1000, "best", window_days=7)
        assert r["usable"] and r["source"] == "own_l2"
        # 공백 인접 비용이 더 크면 테이커 비용에 그쪽을 쓴다(5.5 + 4.0 = 9.5)
        assert abs(r["taker_bps"] - 9.5) < 1e-9, r["taker_bps"]
        FM.maker_estimate = lambda *a, **k: {**base, "n_eff_windows": 20.0}       # 시작점은 많지만 거의 겹침
        assert FM.rebalance_cost_bps("X", 1000, "best", window_days=7)["usable"] is False
        FM.maker_estimate = lambda *a, **k: {**base, "cover_days": 1}             # 하루치에 갇힘
        assert FM.rebalance_cost_bps("X", 1000, "best", window_days=7)["usable"] is False
        # taker 모드는 maker 표본에 영향받지 않는다
        assert FM.rebalance_cost_bps("X", 1000, "taker", window_days=7)["usable"] is True
    finally:
        FM.data_days, FM.impact_bps, FM.maker_estimate = saved


def test_h2_bucket_costs_are_conservative_and_monotone():
    ranks = {"A": 2, "B": 5, "C": 20, "D": 45}
    res = {"A": {"usable": True, "bps": 7.0}, "B": {"usable": True, "bps": 8.0}, "C": {"usable": True, "bps": 12.0},
           "D": {"usable": False, "bps": 6.5}}
    t = FM.build_bucket_table(10_000, ranks, results=res)
    assert t["bps"][0] == 8.0                                  # 버킷 최댓값(중앙값 7.5 아님)
    assert t["bps"][1] == 12.0 and t["estimated"][2] is True    # [30,60) 관측 없음
    assert t["bps"][2] >= t["bps"][1] * FM.BUCKET_STEP_UP - 1e-9
    assert all(t["bps"][i] <= t["bps"][i + 1] for i in range(len(t["bps"]) - 1))
    assert min(t["bps"]) >= FM.TAKER_FLOOR_BPS
    saved = FM.rebalance_cost_bps
    try:
        FM.rebalance_cost_bps = lambda *a, **k: {"usable": False, "bps": FM.TAKER_FLOOR_BPS}
        c = FM.cost_for_symbol("NOL2", 10_000, liq_rank=70, table=t)          # L2 없는 종목 -> 버킷 비용
        assert c["source"] == "bucket" and c["bps"] >= t["bps"][3] and c["bps"] > FM.TAKER_FLOOR_BPS
        assert FM.cost_for_symbol("NOL2", 10_000)["bps"] == FM.TAKER_FLOOR_BPS
    finally:
        FM.rebalance_cost_bps = saved
    assert FM.bucket_of(None) == len(FM.BUCKET_EDGES) and FM.bucket_of(0) == 0


# ------------------------------------------------------------------ wave 2
def test_w2_entry_cost_uses_cost_matrix_and_series_extras_are_audited():
    w = np.array([0.5, -0.5, 0.0])
    flat = P.entry_cost({"kind": "xs"}, w)
    assert abs(flat - P.B.PERP * 1.0) < 1e-12
    cm = np.array([P.B.PERP, P.B.PERP + 0.0010, P.B.PERP])           # 얇은 종목은 유동성 가산
    assert P.entry_cost({"kind": "xs"}, w, cm) > flat
    # plan_genome: 첫 바 진입 비용이 cm 을 반영하고, delist/drift/proxy 가 감사에 기록되며 net 은 건드리지 않는다
    T = 4
    ts = T0 + np.arange(T) * 4 * HR
    s = _series(T)
    s["delist"] = np.array([0.0, 0.0, -0.01, 0.0])
    s["drift"] = np.full(T, 0.0002)
    s["proxy"] = np.array([1.0, 1.0, 0.5, 0.0])
    w2 = np.zeros((T, 3))
    w2[:, 0], w2[:, 1] = 0.5, -0.5
    cmm = np.tile(cm, (T, 1))
    now = int(ts[-1]) + 1000
    a = P.plan_genome({"kind": "xs"}, s, w2, ts, np.ones(T, bool), None, 0, 0, now, ["A", "B", "C"], _meta(), "k",
                      cm=cmm)
    b = P.plan_genome({"kind": "xs"}, s, w2, ts, np.ones(T, bool), None, 0, 0, now, ["A", "B", "C"], _meta(), "k")
    # 첫 기록 바(t=1 이후, t>0)에서 cm 쪽 비용이 더 크다 = net 이 더 낮다
    assert a["paper"][1][5] < b["paper"][1][5]            # 첫 진입이 있는 바(t=1)
    assert a["paper"][2][5] == b["paper"][2][5] == s["net"][2]          # net 에 delist 를 다시 빼지 않는다
    ex = {r[1]: r[13:16] for r in a["audit"]}
    assert ex[int(ts[2])] == (-0.01, 0.0002, 0.5), ex


def test_w2_btc_corr_forward_and_report_columns():
    rng = np.random.default_rng(3)
    btc = rng.normal(0, 0.01, 60)
    ts = T0 + np.arange(60) * 4 * HR
    by = {int(t): float(r) for t, r in zip(ts, btc)}
    n, c = P.btc_corr_forward(ts, btc * 0.5 + rng.normal(0, 0.001, 60), by)
    assert n == 60 and c > 0.9
    assert P.btc_corr_forward(ts[:5], btc[:5], by)[1] is None          # 표본 부족
    con = _mem()
    con.execute("INSERT INTO genomes (key, kind, lane) VALUES ('k','xs',?)", (C.LANE,))
    for i in range(40):
        con.execute("INSERT INTO paper VALUES ('k',?,0,0,0,0.001,0,0)", (T0 + i * 4 * HR,))
    con.execute(P.AUDIT_DDL)
    con.execute("INSERT INTO paper_audit (key, ts, kind, delist, drift, proxy) VALUES ('k', 1, 'live', -0.02, 0.0, 1.0)")
    con.execute(P.BTC_DDL)
    con.execute("INSERT INTO paper_btc VALUES ('k', 1, 40, 0.37)")
    r = RP.paper_stats(con)[0]
    assert r["btc_corr_fwd"] == 0.37 and r["delist_sum"] == -0.02 and r["proxy_share"] == 1.0


def test_w2_report_gate_block_shows_epoch_reasons_and_rhos():
    import json as _j
    notes = {"epoch": {"epoch_id": 1, "label": "e1", "read_budget": 1, "reads": 0}, "panel_version": 2,
             "gate": {"block": "not_calibrated", "queued": 3, "refused_by_budget": 0, "not_read": 2,
                      "not_read_reasons": {"not_calibrated": 2}},
             "surrogate": {"rho_time": 0.1, "rho_lineage": 0.2},
             "trial_measurements": {"var_sr_stage1": 0.001, "n_stage1": 100, "var_sr_stage2_6fold": 0.002,
                                    "n_stage2": 40, "n_screened_by_surrogate": 7, "n_trials_lane": 500}}
    con = _mem()
    L = chr(10).join(RP._gate_block(con, [{"notes": _j.dumps(notes)}]))
    for need in ("에폭 1", "not_calibrated", "시간순 +0.10", "계보 분할 +0.20", "G7", "7개"):
        assert need in L, (need, L)


def test_w2_h14_maker_exit_uses_own_path_not_ledger_close():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                    "analysis"))
    import pair_maker_eval as PM
    sec = 1000
    t = np.arange(0, 600) * 2 * sec + 1_000_000          # 2 초 테이프
    n = len(t)
    pa = np.where(t < 1_000_000 + 400 * sec, 100.0, 100.0 + (t - (1_000_000 + 400 * sec)) / sec * 0.01)  # 400초 이후 상승
    pb = np.full(n, 50.0)
    mk = lambda p: (t, p, p - 0.01, p + 0.01, p)           # noqa: E731
    a_tape, b_tape = mk(pa), mk(pb)
    ea = {"px": 100.0, "t": int(t[10]), "maker": True}
    eb = {"px": 50.0, "t": int(t[10]), "maker": True}
    ts_fill = int(t[200])                                   # 늦게 체결
    ledger_close = int(t[210])                              # 원장은 일찍 청산(테이커 경로)
    ts_exit = PM.own_path_exit_ts(a_tape, b_tape, +1, ea, eb, ts_fill, "tp", 30.0, 900 * sec)
    assert ts_exit > ledger_close and ts_exit > 1_000_000 + 400 * sec, (ts_exit, ledger_close)
    # 경로가 수준에 닿지 않으면 체결 + 보유 시간
    assert PM.own_path_exit_ts(a_tape, b_tape, +1, ea, eb, ts_fill, "tp", 5000.0, 300 * sec) == ts_fill + 300 * sec
    assert PM.own_path_exit_ts(a_tape, b_tape, +1, ea, eb, ts_fill, "time", 0.0, 300 * sec) == ts_fill + 300 * sec


# ------------------------------------------------------------------ wave 3
def test_w3_arena_table_export_is_conservative_atomic_and_fail_closed():
    res = {"AAA": {"usable": True, "bps": 7.2, "days": 9.0}, "BBB": {"usable": True, "bps": 6.0, "days": 8.0},
           "CCC": {"usable": False, "bps": 6.5, "days": 2.0, "reason": "only 2.00 days"}}
    doc, why = FM.build_arena_table(100, results=res, now_ms=123)
    assert doc is not None and why == "ok"
    assert doc["by_symbol"] == {"AAA": 7.2, "BBB": FM.TAKER_FLOOR_BPS}          # 6.0 은 하한으로 올림, CCC 는 제외
    assert doc["default_bps"] == 7.2 and doc["generated_ms"] == 123 and doc["notional_usd"] == 100.0
    assert doc["data_span"]["symbols_usable"] == 2 and doc["data_span"]["days_max"] == 9.0
    assert all(v >= FM.TAKER_FLOOR_BPS for v in doc["by_symbol"].values()) and doc["default_bps"] >= FM.TAKER_FLOOR_BPS
    none, why2 = FM.build_arena_table(100, results={"CCC": res["CCC"]})
    assert none is None and "usable=False" in why2 and "2.00 days" in why2
    assert FM.build_arena_table(100, results={})[0] is None
    d = tempfile.mkdtemp(prefix="upg_arena_")
    path = os.path.join(d, "sub", "fill_cost_table.json")
    FM.write_arena_table(doc, path)
    import json as _j
    assert _j.load(open(path))["default_bps"] == 7.2 and not os.path.exists(path + ".tmp")
    # CLI: usable=False 이면 파일을 쓰지 않는다(빈 L2 폴더)
    out = os.path.join(d, "cli.json")
    rc = FM.main(["export-arena-table", "--data-dir", d, "--out", out])
    assert rc == 1 and not os.path.exists(out)


def test_w3_paper_fill_state_installed_once_and_failure_falls_back_to_rank_cost():
    calls = {"build": 0, "set": []}

    class Fake:
        @staticmethod
        def build_fill_state(p):
            calls["build"] += 1
            return {"usable": True, "own": {"A": 9.0}, "stamp": "x"}

        @staticmethod
        def set_fill_state(stt):
            calls["set"].append(stt)

    stt, err = P.install_fill_state(object(), Fake)
    assert err is None and stt["usable"] and calls["build"] == 1 and calls["set"][0] is stt

    class Broken(Fake):
        @staticmethod
        def build_fill_state(p):
            raise RuntimeError("l2 unreadable")
    calls["set"].clear()
    stt, err = P.install_fill_state(object(), Broken)
    assert "l2 unreadable" in err and stt["usable"] is False and calls["set"][-1]["usable"] is False
    assert P.install_fill_state(object(), object())[1] is not None             # API 없음 -> 오류 문자열, 예외 없음


def test_followup_history_window_and_fail_closed():
    base = {"kind": "xs", "book": {}}
    gate = {"kind": "xs", "book": {"gate": "calm"}}
    ml = {"kind": "ml"}
    assert P.required_history([base])[0] == 240
    assert P.required_history([base, gate])[0] == 400 and P.required_history([gate])[1] == {"gate": 400}
    assert P.required_history([base, gate, ml])[0] == 900
    assert P.required_history([])[0] == 240
    gm = {"a": base, "b": gate, "c": ml}
    assert P.history_short(gm, 500.0) == {"c": 860}
    assert P.history_short(gm, 300.0) == {"b": 400, "c": 860}
    assert P.history_short(gm, 100.0) == {"a": 220, "b": 400, "c": 860}
    assert P.history_short(gm, 900.0) == {}
    # panel_version 은 감사 기록에 남는다(run 은 getattr(PN, "PANEL_VERSION", 1) 을 meta 로 넘긴다)
    ts = T0 + np.arange(2) * 4 * HR
    pl = P.plan_genome({"kind": "xs"}, _series(2), np.zeros((2, 2)), ts, np.ones(2, bool), None, 0, 0,
                       int(ts[-1]) + 1000, ["A", "B"], _meta(), "k")
    assert pl["audit"][0][4] == 3


def main():
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"test_upg_g (mh): {n} passed")


if __name__ == "__main__":
    main()
