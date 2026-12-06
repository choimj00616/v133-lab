"""Forward PAPER tracking for promoted / top-elite mid-horizon genomes.

Stateless and restart-safe: every run (1) refreshes recent public history for the
current liquid universe, (2) rebuilds a tail panel, (3) re-runs each tracked
genome with exactly the backtest code path and (4) appends to the `paper` ledger
only the bars that closed AFTER the genome started paper tracking and are not
yet recorded.  Positions are therefore never held in memory and cannot be lost.

No order endpoint, no keys: purely simulated fills at public prices.
"""
import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import backtest as B  # noqa: E402
from mh import db as D  # noqa: E402
from mh import histfetch as HF  # noqa: E402
from mh import mhconfig as C  # noqa: E402
from mh import panel as PN  # noqa: E402

log = logging.getLogger("mh.paper")
# One template instance per lane (systemd ``v133-evo-mh-paper@<lane>.service``), so the status
# file carries the lane: the 1 h run must not overwrite the 4 h run's record.  The 4 h lane also
# keeps writing the legacy unsuffixed name for readers that predate the template.
STATUS = os.path.join(C.STATE_DIR, "mh_paper_status_%s.json" % C.LANE)
LEGACY_STATUS = os.path.join(C.STATE_DIR, "mh_paper_status.json")
DAY_MS = 86_400_000


# 다음 바에 flow(TERMS_V2 7피처)가 실제로 도착했는지 보는 기준.  지연 패치 뒤에는 최신 바도
# NaN 이 아니라 '공개된 가장 최근 창' 값이라 isfinite 로는 결측을 잡을 수 없다.  그래서
# 종목별 유한 비율(coverage)이 최근 중앙값의 FLOW_COVER_SHARE 배 이상인지를 본다.
# 커버리지는 **사전등록 고정 60종**(deploy/mh_flow_symbols.txt) 기준으로 잰다.  패널 전체 N 대비로
# 재면 정상값이 0.16 정도라 12종이 빠져도 통과하고, 장애가 길면 기준값이 장애 수준으로 내려가
# 게이트가 스스로 열린다(2026-11-17 Opus 2차 검증 N2).  그래서 절대 기준 0.95 로 본다.
FLOW_COVER_MIN = 0.95
FLOW_SYMBOLS_FILE = os.path.join(C.BASE, "deploy", "mh_flow_symbols.txt")
FLOW_TERMINALS = ("tflow_imb", "big_imb", "ntr_shock", "avg_size", "vpin_5m", "kyle_1d", "absorb_1d")

# 말단 가짜 봉 이중 가드(2026-11-18).  panel.build 가 ffill 전 마스크(_xsrc)로 꼬리를 절단하지만
# ① 캐시된 패널·다른 경로가 만든 패널은 절단 전 상태일 수 있고 ② 이 원장은 영구 기록이라
# (``INSERT OR IGNORE`` + last 전진) 한 번 굳으면 정정되지 않는다.  그래서 여기서 한 번 더 막는다.
# **꼬리에만** 적용한다 — 중간 행을 건너꿨으면 그 행은 영구히 사라지고(재계산 경로 없음),
# 꼬리는 다음 실행이 원자료가 도착한 뒤 다시 시도한다.  창은 레인 시간 8시간
# (1h 8봉 · 4h 2봉 · 1d 2봉) — ffill 한도(3시간)+1봉 안쪽에서만 가짜가 생긴다.
FAKE_TAIL_BARS = max(2, int(np.ceil(8.0 / C.BAR_HOURS)))


def _flow_symbols():
    try:
        with open(FLOW_SYMBOLS_FILE) as f:
            return {x.strip() for x in f.read().replace("\n", ",").split(",") if x.strip()}
    except Exception:  # noqa: BLE001
        return set()


def flow_coverage(p):
    """-> (ok[T] bool, ref float|None).  V1(flow 필드 없음)이면 (전부 True, None)."""
    if not PN.FLOW_FIELDS:
        return np.ones(p.T, bool), None
    if "f_ntr" not in p.a:                     # V2 인데 flow 필드가 없다 → fail closed
        return np.zeros(p.T, bool), 0.0
    a = np.asarray(p.a["f_ntr"])
    if a.ndim != 2 or not p.T:
        return np.zeros(p.T, bool), 0.0
    want = _flow_symbols()
    idx = [j for j, sym in enumerate(p.symbols) if (not want or sym in want)]
    if not idx:
        return np.zeros(p.T, bool), 0.0
    cov = np.isfinite(a[:, idx]).mean(1)
    ref = float(np.median(cov[-min(p.T, 180):]))
    return cov >= FLOW_COVER_MIN, ref


def uses_flow(genome):
    """이 게놈이 flow 7피처 터미널을 참조하는가(아니면 장애 중에도 계속 기록한다 — 캐리 등)."""
    js = json.dumps(genome)
    return any(t in js for t in FLOW_TERMINALS)


# ---- 전진 기록 감사(H9) --------------------------------------------------------------------
# paper 테이블 자체(db.py, WP-F 소유)는 건드리지 않고, 같은 (key, ts) 로 붙는 감사 테이블을
# 이 모듈에서 만든다.  kind: live(정시) / late(늦게 채움) / gap(영구 공백으로 건너뜀, paper 행 없음).
AUDIT_DDL = (
    "CREATE TABLE IF NOT EXISTS paper_audit ("
    "key TEXT, ts INTEGER, kind TEXT, run_ts INTEGER, panel_version INTEGER, panel_n INTEGER, "
    "panel_t INTEGER, refresh_ts INTEGER, refresh_fail INTEGER, refresh_jobs INTEGER, "
    "w_held TEXT, w_decided TEXT, note TEXT, delist REAL, drift REAL, proxy REAL, "
    "PRIMARY KEY (key, ts))")
# 전진 기간 BTC 상관(책별, 마지막 계산값) — 기록만, 게이트에 쓰이지 않는다.
BTC_DDL = ("CREATE TABLE IF NOT EXISTS paper_btc (key TEXT PRIMARY KEY, ts INTEGER, n INTEGER, corr REAL)")
BTC_MIN_N = 20
LATE_HOURS = float(getattr(C, "PAPER_LATE_HOURS", max(2.0 * C.BAR_HOURS, 6.0)))
GAP_GIVEUP_HOURS = float(getattr(C, "PAPER_GAP_GIVEUP_HOURS", 72.0))
MAX_REFRESH_FAIL_FRAC = float(getattr(C, "PAPER_MAX_REFRESH_FAIL_FRAC", 0.10))
MIN_PANEL_N = int(getattr(C, "PAPER_MIN_PANEL_N", 50))
MIN_PANEL_N_FRAC = float(getattr(C, "PAPER_MIN_PANEL_N_FRAC", 0.70))     # 직전 실행 대비
REFRESH_MAX_AGE_H = float(getattr(C, "PAPER_REFRESH_MAX_AGE_H", 12.0))   # skip-refresh 가 믿는 갱신의 나이


def refresh(top=C.UNIVERSE_TOP + 30, workers=6):
    """Incremental update of every series for the most liquid symbols.
    -> (symbols, failures, jobs)"""
    import pandas as pd
    inst = pd.read_parquet(os.path.join(C.HIST_DIR, "instruments.parquet"))
    syms = list(inst.symbol.head(top))
    if "BTCUSDT" not in syms:
        syms.insert(0, "BTCUSDT")
    lm = dict(zip(inst.symbol, inst.launch_ms))
    jobs = [(k, s, int(lm.get(s, 0))) for s in syms for k in HF.KINDS]
    fails = 0
    with ThreadPoolExecutor(workers) as ex:
        for f in [ex.submit(HF.job, *j) for j in jobs]:
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                fails += 1
                log.warning("refresh failed: %s", e)
    return syms, fails, len(jobs)


REF_MAX_AGE_DAYS = float(getattr(C, "PAPER_REF_MAX_AGE_DAYS", 14.0))


def refresh_gate(fails, jobs, panel_n, prev_n=None, min_n=None, ref_age_days=None):
    """H8: 갱신이 너무 많이 실패했거나 유니버스가 비정상적으로 작으면 사유 문자열, 아니면 None.
    실행을 막으면 원장에 아무것도 쓰지 않고 다음 실행이 다시 시도한다(연속성 유지)."""
    if jobs and fails / float(jobs) > MAX_REFRESH_FAIL_FRAC:
        return "refresh_failed %d/%d > %.0f%%" % (fails, jobs, MAX_REFRESH_FAIL_FRAC * 100)
    floor = MIN_PANEL_N if min_n is None else min_n
    if panel_n < floor:
        return "universe_small N=%d < %d" % (panel_n, floor)
    # 기준 N 은 마지막으로 **수용된** 실행의 값이다(차단된 실행은 덮어쓰지 않는다).  회복 조건: N 이 그 기준의
    # MIN_PANEL_N_FRAC 이상으로 돌아오거나, 기준이 REF_MAX_AGE_DAYS 보다 오래되어 유니버스가 실제로 바뀐 것으로 본다.
    stale_ref = ref_age_days is not None and ref_age_days > REF_MAX_AGE_DAYS
    if prev_n and panel_n < MIN_PANEL_N_FRAC * prev_n and not stale_ref:
        return "universe_shrunk N=%d < %.0f%% of previous %d" % (panel_n, MIN_PANEL_N_FRAC * 100, prev_n)
    return None


def _prev_status():
    try:
        with open(STATUS) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def _sibling_refresh():
    """--skip-refresh 레인(1h)이 기대는 4h 레인의 갱신 기록.  -> (ts|None, fails, jobs)"""
    try:
        with open(os.path.join(C.STATE_DIR, "mh_paper_status_4h.json")) as f:
            d = json.load(f)
        return d.get("refresh_ts"), int(d.get("refresh_failures") or 0), int(d.get("refresh_jobs") or 0)
    except Exception:  # noqa: BLE001
        return None, 0, 0


def _wjson(w_row, symbols):
    nz = np.nonzero(np.abs(np.asarray(w_row, float)) > 1e-6)[0]
    return json.dumps({symbols[i]: round(float(w_row[i]), 5) for i in nz})


def resolve_since(paper_since, last_ts):
    """H16: paper_since 가 NULL 이면 지금 마감된 마지막 바를 시작점으로 **저장**한다.
    -> (since, persist_value|None).  이전에는 매 실행 p.ts[-1] 을 새로 써서 영원히 시작되지 않았다."""
    if paper_since:
        return int(paper_since), None
    return int(last_ts), int(last_ts)


def entry_cost(g, w_prev, cm=None):
    """H16/E: 전진 기록 시작 시 보유 책으로 진입하는 1회 비용.  cm(T x N, ``B.cost_matrix``)이 있으면
    종목별 유동성 가산을 포함한 값, 없으면 이전의 평탄한 PERP(캐리는 (PERP+SPOT)/2)."""
    a = np.abs(np.asarray(w_prev, float))
    if cm is not None:
        return float((np.asarray(cm, float) * a).sum())
    side = (B.PERP + B.SPOT) / 2 if g["kind"] == "carry" else B.PERP
    return side * float(a.sum())


def btc_corr_forward(ts, net, btc_ret_by_ts, min_n=BTC_MIN_N):
    """전진 기간 책 순수익과 BTC 바 수익의 상관.  -> (n, corr|None)"""
    xs, ys = [], []
    for t, v in zip(ts, net):
        r = btc_ret_by_ts.get(int(t))
        if r is not None and np.isfinite(r) and np.isfinite(v):
            xs.append(float(v))
            ys.append(float(r))
    if len(xs) < min_n:
        return len(xs), None
    x, y = np.asarray(xs), np.asarray(ys)
    if x.std() <= 0 or y.std() <= 0:
        return len(xs), None
    return len(xs), float(np.corrcoef(x, y)[0, 1])


def _ex(s, k, t):
    a = s.get(k) if hasattr(s, "get") else None
    if a is None:
        return None
    v = float(np.asarray(a)[t])
    return v if np.isfinite(v) else None


def plan_genome(g, s, w, ts, real, gate, last, since, now_ms, symbols, meta, key,
                fake_tail=FAKE_TAIL_BARS, giveup_ms=None, late_ms=None, cm=None):
    """계산만 하고 쓰지 않는다(H1).  -> dict(paper=[행], audit=[행], n_add, nan_held, fake_held, stalled_since)"""
    T = len(ts)
    giveup_ms = int(GAP_GIVEUP_HOURS * 3_600_000) if giveup_ms is None else giveup_ms
    late_ms = int(LATE_HOURS * 3_600_000) if late_ms is None else late_ms
    ok = (ts > max(last, since))
    idx = np.nonzero(ok)[0]
    first = (last == 0)
    out = {"paper": [], "audit": [], "n_add": 0, "nan_held": 0, "fake_held": 0, "stalled_since": None,
           "gap_skipped": 0}
    for j, t in enumerate(idx):
        cost, net, turn = float(s["cost"][t]), float(s["net"][t]), float(s["turn"][t])
        gap_kind = None
        bad_flow = gate is not None and not gate[t]
        fake = bool(t >= T - fake_tail and not real[t])
        nonfin = not (np.isfinite(cost) and np.isfinite(net) and np.isfinite(turn))
        if bad_flow or fake or nonfin:
            age = now_ms - int(ts[t])
            if (not fake) and age > giveup_ms:
                # H11: 영구 공백.  손실을 지우지 않는다: net/cost 가 유한하면 그 바를 그대로 paper 에 기록하고
                # 감사에 'gap' 으로 표시한다.  유한하지 않으면 보유 책을 닫는 0 비중 전환(비용은 청구)으로 기록한다.
                out["gap_skipped"] += 1
                if not (np.isfinite(cost) and np.isfinite(net) and np.isfinite(turn)):
                    wp = np.asarray(w[t - 1], float) if t > 0 else None
                    if wp is not None and np.all(np.isfinite(wp)):
                        charged = entry_cost(g, wp, None if cm is None else cm[t - 1])
                        turn_z = float(np.abs(wp).sum())
                    else:
                        charged, turn_z = float(B.PERP), 1.0           # 보유를 모르면 1x 를 닫는 비용
                    out["gap_zero"] = out.get("gap_zero", 0) + 1
                    out["paper"].append((key, int(ts[t]), 0.0, 0.0, charged, -charged, turn_z, 0.0))
                    out["audit"].append((key, int(ts[t]), "gap_zero", int(now_ms // 1000), meta["panel_version"],
                                         meta["panel_n"], meta["panel_t"], meta["refresh_ts"],
                                         meta["refresh_fail"], meta["refresh_jobs"], None, None,
                                         "nonfinite bar -> zero-weight transition, cost charged", None, None, None))
                    out["n_add"] += 1
                    first = False
                    continue
                gap_kind = "gap"
            else:
                held = int(len(idx) - j)
                out["stalled_since"] = int(ts[t])
                if fake and not bad_flow:
                    out["fake_held"] += held
                else:
                    out["nan_held"] += held
                break
        if first and t > 0:
            # net 은 이미 delist 손실을 포함한다(WP-E): 여기서 다시 빼지 않는다.
            entry = entry_cost(g, w[t - 1], None if cm is None else cm[t - 1])
            cost, net, turn = cost - entry, net - entry, turn + float(np.abs(w[t - 1]).sum())
            first = False
        out["paper"].append((key, int(ts[t]), float(s["gross"][t]), float(s["fund"][t]), cost, net, turn,
                             float(s["expo"][t])))
        kind = gap_kind or ("late" if (now_ms - int(ts[t])) > late_ms else "live")
        out["audit"].append((key, int(ts[t]), kind, int(now_ms // 1000), meta["panel_version"],
                             meta["panel_n"], meta["panel_t"], meta["refresh_ts"], meta["refresh_fail"],
                             meta["refresh_jobs"],
                             _wjson(w[t - 1], symbols) if t > 0 else None, _wjson(w[t], symbols), None,
                             _ex(s, "delist", t), _ex(s, "drift", t), _ex(s, "proxy", t)))
        out["n_add"] += 1
    return out


def commit(con, plans, since_updates, pos_rows, btc_rows=()):
    """H1: 모든 계산이 끝난 뒤 한 번의 짧은 쓰기 트랜잭션으로 반영한다."""
    if con.in_transaction:           # 앞선 암묵적 트랜잭션이 남아 있으면 먼저 닫는다
        con.commit()
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(AUDIT_DDL)
        for pl in plans:
            con.executemany("INSERT OR IGNORE INTO paper VALUES (?,?,?,?,?,?,?,?)", pl["paper"])
            con.executemany("INSERT OR IGNORE INTO paper_audit VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", pl["audit"])
        for k, v in since_updates:
            con.execute("UPDATE genomes SET paper_since=? WHERE key=? AND paper_since IS NULL", (v, k))
        for k, ts, js in pos_rows:
            con.execute("INSERT OR REPLACE INTO paper_pos VALUES (?,?,?)", (k, ts, js))
        if btc_rows:
            con.execute(BTC_DDL)
            for k, ts, n, c in btc_rows:
                con.execute("INSERT OR REPLACE INTO paper_btc VALUES (?,?,?,?)", (k, ts, n, c))
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


# 신호를 정확히 재현하는 데 필요한 최소 이력(일): cs_mask·liq_rank 60, GP/캐리 220, 체제 게이트(book.gate,
# 1년 후행 분위수) 400, ML 860.  패널 창은 여유를 둔 값(240/400/900)을 쓴다.
HIST_NEED_DAYS = {"base": 220, "gate": 400, "ml": 860}
HIST_WINDOW_DAYS = {"base": 240, "gate": 400, "ml": 900}


def _hist_class(g):
    if g.get("kind") == "ml":
        return "ml"
    if (g.get("book") or {}).get("gate"):
        return "gate"
    return "base"


def required_history(genomes):
    """-> (window_days, {class: need_days}) — 돌릴 책들 중 최대값."""
    cls = {_hist_class(g) for g in genomes} or {"base"}
    win = max(HIST_WINDOW_DAYS[c] for c in cls)
    return win, {c: HIST_NEED_DAYS[c] for c in cls}


def history_short(genomes_by_key, avail_days, tol_days=2.0):
    """가용 이력이 모자란 책 -> {key: 필요 일수}.  이 책들은 기록하지 않는다(fail closed)."""
    return {k: HIST_NEED_DAYS[_hist_class(g)] for k, g in genomes_by_key.items()
            if avail_days + tol_days < HIST_NEED_DAYS[_hist_class(g)]}


def install_fill_state(p, bt=None):
    """WP-E: 체결 모델 하한을 실행당 한 번 부모에서 만들어 설치한다(evolve 와 같은 비용 하한).
    paper.py 는 별도 워커 프로세스를 쓰지 않는다 - 만약 쓴다면 같은 state 를 ``set_fill_state`` 로 넘긴다.
    실패하면 순위 비용만 쓰는 상태(usable=False)로 되돌린다 - 더 싼 쪽으로는 절대 가지 않는다.
    -> (state, error|None)"""
    bt = bt or B
    build = getattr(bt, "build_fill_state", None)
    setter = getattr(bt, "set_fill_state", None)
    if build is None or setter is None:
        return None, "backtest has no fill-state API"
    try:
        stt = build(p)
        setter(stt)
        return stt, None
    except Exception as e:  # noqa: BLE001
        stt = {"usable": False, "own": {}, "table": None, "edges": [], "stamp": "fallback-rank-cost"}
        try:
            setter(stt)
        except Exception:  # noqa: BLE001
            pass
        return stt, str(e)[:200]


def run(skip_refresh=False):
    t0 = time.time()
    con = D.connect()
    rows = [dict(r) for r in con.execute(
        "SELECT key, genome, status, paper_since FROM genomes WHERE paper=1 AND lane=?", (C.LANE,))]
    st = {"ts": D.now(), "lane": C.LANE, "tracked": len(rows)}
    if not rows:
        st["note"] = "no genomes flagged for paper tracking yet"
        _write(st)
        return st
    prev = _prev_status()
    ref_n, ref_ts = prev.get("ref_panel_n"), prev.get("ref_panel_n_ts")
    if ref_n is None and not prev.get("gated") and prev.get("panel_N"):     # 이전 형식의 상태 파일
        ref_n, ref_ts = prev.get("panel_N"), prev.get("ts")
    st["ref_panel_n"], st["ref_panel_n_ts"] = ref_n, ref_ts              # 어떤 경로로 끝나도 기준을 이어 적는다
    if skip_refresh:
        # H8: 1h 레인은 4h 레인의 갱신에 기댄다 — 그 기록이 없거나 낡았거나 실패가 많으면 막는다.
        syms = []
        if C.LANE == "4h":                 # 4h 레인이 직접 skip 하는 것은 수동 선택 - 갱신 시점은 미상으로 기록한다
            refresh_ts, fails, njobs, stale = None, 0, 0, False
        else:
            refresh_ts, fails, njobs = _sibling_refresh()
            stale = (refresh_ts is None) or (time.time() - float(refresh_ts) > REFRESH_MAX_AGE_H * 3600)
    else:
        syms, fails, njobs = refresh()
        refresh_ts = int(time.time())
        stale = False
    gmap = {r["key"]: json.loads(r["genome"]) for r in rows}
    days, need = required_history(gmap.values())
    start = int(time.time() * 1000) - days * DAY_MS
    p = PN.build(start_ms=start, symbols=None, min_bars=60)
    pver = int(getattr(PN, "PANEL_VERSION", 1))
    st.update({"refresh_symbols": len(syms), "refresh_failures": fails, "refresh_jobs": njobs,
               "refresh_ts": refresh_ts, "panel_T": p.T, "panel_N": p.N, "panel_version": pver,
               "last_bar": time.strftime("%Y-%m-%d %H:%M", time.gmtime(p.ts[-1] / 1000))})
    ref_age = ((time.time() - float(ref_ts)) / 86400.0) if ref_ts else None
    reason = "sibling_refresh_missing_or_stale" if stale else refresh_gate(
        fails, njobs, p.N, ref_n, min_n=(0 if skip_refresh else None), ref_age_days=ref_age)
    if not reason:
        # 수용된 실행만 기준 N 을 갱신한다.
        if ref_n and p.N < MIN_PANEL_N_FRAC * ref_n:
            st["ref_reset_by_age"] = True
        st["ref_panel_n"], st["ref_panel_n_ts"] = int(p.N), int(time.time())
    if reason:
        st.update({"gated": reason, "bars_added": 0, "duration_s": round(time.time() - t0, 1)})
        log.error("paper: 실행 보류(H8) — %s", reason)
        _write(st)
        return st
    meta = {"panel_version": pver, "panel_n": int(p.N), "panel_t": int(p.T),
            "refresh_ts": int(refresh_ts) if refresh_ts else None, "refresh_fail": int(fails),
            "refresh_jobs": int(njobs)}
    flow_ok, flow_ref = flow_coverage(p)
    st.update({"flow_cover_ref": (None if flow_ref is None else round(flow_ref, 3)),
               "flow_bars_ok": int(flow_ok.sum()), "flow_bars": int(p.T)})
    # 말단 가짜 봉(원천 봉 결측·체결가 미공개) 가드: 저장 배열만으로 보는 근사 판정이다
    # (panel.build 는 ffill 전 마스크로 이미 자릅니다.  이건 캐시된 패널·중간 행 대비 이중망).
    real = PN.real_rows(p.a["turnover"], p.a["xret"]) if p.T else np.zeros(0, bool)
    if len(real) != p.T:
        log.warning("paper: real_rows 길이 불일치(%d vs T=%d) — 가짜 봉 가드 생략", len(real), p.T)
        real = np.ones(p.T, bool)
    st["real_bars"] = int(real.sum())
    st["fake_tail_bars"] = int((~real[-FAKE_TAIL_BARS:]).sum()) if p.T else 0
    now_ms = int(time.time() * 1000)
    # 이력 부족은 fail closed: 필요한 이력보다 짧은 패널로는 그 책을 기록하지 않는다.  (4h 레인의 수동
    # --skip-refresh 실행은 위 갱신 게이트와 같은 이유로 검사하지 않는다.)
    short = {}
    if p.T and not (skip_refresh and C.LANE == "4h"):
        avail = (float(p.ts[-1]) - float(p.ts[0])) / DAY_MS
        short = history_short(gmap, avail)
        if short:
            log.error("paper: 이력 부족(가용 %.0f일) - 기록하지 않는 책 %d개 %s", avail, len(short),
                      dict(list(short.items())[:5]))
    st.update({"history_window_days": days, "history_short": len(short)})
    fstate, ferr = install_fill_state(p)
    st["fill_floor_usable"] = bool(fstate and fstate.get("usable"))
    if ferr:
        st["fill_floor_error"] = ferr
        log.warning("paper: fill-state 실패 - 순위 비용으로 계속: %s", ferr)
    # 진입 비용: 종목별 유동성 가산 포함(B.cost_matrix, WP-E).  없으면 평탄한 PERP 로 되돌아간다.
    cm_fn = getattr(B, "cost_matrix", None)
    cm_perp = cm_fn(p) if cm_fn else None
    cm_carry = cm_fn(p, (B.PERP + B.SPOT) / 2) if cm_fn else None
    btc_ret = {}
    try:
        xr = np.asarray(p.a["xret"])[:, p.btc]
        btc_ret = {int(t): float(r) for t, r in zip(p.ts, xr)}
    except Exception:  # noqa: BLE001
        pass
    btc_rows = []
    # ---- 1단계: 계산만(읽기 전용).  이 동안 쓰기 잠금을 잡지 않는다(H1).
    plans, since_updates, pos_rows = [], [], []
    stalled_since = None
    added = nan_skipped = fake_skipped = pos_nan = gap_skipped = late_bars = 0
    for r in rows:
        g = gmap[r["key"]]
        k = r["key"]
        if k in short:
            continue
        try:
            s, w = B.run(g, p, ml_start=0)
        except Exception as e:  # noqa: BLE001
            log.error("paper %s failed: %s", k, e)
            continue
        last = con.execute("SELECT MAX(ts) FROM paper WHERE key=?", (k,)).fetchone()[0] or 0
        since, persist = resolve_since(r["paper_since"], p.ts[-1])
        if persist is not None:
            since_updates.append((k, persist))
        gate = flow_ok if uses_flow(g) else None       # flow 를 안 쓰는 게놈은 게이트 면제
        pl = plan_genome(g, s, w, p.ts, real, gate, last, since, now_ms, p.symbols, meta, k,
                         cm=(cm_carry if g["kind"] == "carry" else cm_perp))
        plans.append(pl)
        if btc_ret:
            old = con.execute("SELECT ts, net FROM paper WHERE key=? ORDER BY ts", (k,)).fetchall()
            allr = [(r[0], r[1]) for r in old] + [(r_[1], r_[5]) for r_ in pl["paper"]]
            n_b, c_b = btc_corr_forward([a for a, _ in allr], [b for _, b in allr], btc_ret)
            btc_rows.append((k, int(p.ts[-1]), n_b, c_b))
        added += pl["n_add"]
        nan_skipped += pl["nan_held"]
        fake_skipped += pl["fake_held"]
        gap_skipped += pl["gap_skipped"]
        late_bars += sum(1 for a in pl["audit"] if a[2] == "late")
        if pl["stalled_since"] is not None:
            stalled_since = pl["stalled_since"]
            log.warning("paper %s: 보류 %s 부터", k,
                        time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(pl["stalled_since"] / 1000)))
        wl = w[-1]
        if ((gate is not None and not gate[-1]) or not np.all(np.isfinite(wl)) or not bool(real[-1])):
            pos_nan += 1                       # 포지션도 미도착/가짜 봉 상태로 덮지 않는다
            continue
        nz = np.nonzero(np.abs(wl) > 1e-6)[0]
        pos = {p.symbols[i]: round(float(wl[i]), 5) for i in nz}
        pos_rows.append((k, int(p.ts[-1]), json.dumps(pos)))
    # ---- 2단계: 한 번의 짧은 트랜잭션
    try:
        commit(con, plans, since_updates, pos_rows, btc_rows)
    except Exception as e:  # noqa: BLE001
        log.error("paper commit failed (nothing written): %s", e)
        st.update({"commit_error": str(e)[:200], "bars_added": 0, "duration_s": round(time.time() - t0, 1)})
        _write(st)
        return st
    st.update({"bars_added": added, "nan_skipped": nan_skipped, "fake_skipped": fake_skipped,
               "pos_nan": pos_nan, "gap_skipped": gap_skipped, "late_bars": late_bars,
               "stalled_since": (time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(stalled_since / 1000))
                                 if stalled_since else None),
               "duration_s": round(time.time() - t0, 1)})
    _write(st)
    log.info("paper: %s", st)
    return st


def _write(st):
    names = [STATUS] + ([LEGACY_STATUS] if C.LANE == "4h" else [])
    for path in names:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(st, f, indent=1)
        os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-refresh", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(C.LOG_DIR, "mh_paper.log")),
                                  logging.StreamHandler()])
    run(a.skip_refresh)
    from mh import report
    report.write()


if __name__ == "__main__":
    main()
