"""Markdown/JSON report for one mid-horizon lane -> reports/mh_latest[_v2][_<lane>].md/.json

The 4 h lane keeps the original ``mh_latest.*`` names; every other lane writes
``mh_latest_<lane>.*`` so the hourly paper run cannot overwrite the 4 h report.

A ``TERMS_V2`` process runs on its own DB and must not overwrite a V1 report, so it
writes ``mh_latest_v2.*`` (4 h) / ``mh_latest_v2_<lane>.*`` instead (N1, 2026-11-19).
With ``MH_TERMS`` unset (V1) the names are exactly the historical ones.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import db as D  # noqa: E402
from mh import mhconfig as C  # noqa: E402


def _f(x, d=2, pct=False):
    if x is None:
        return "-"
    return f"{x * 100:+.{d}f}%" if pct else f"{x:+.{d}f}"


def _base_name():
    """Report stem for this process (lane + terms version).

    V1 (``MH_TERMS`` unset) returns exactly the historical strings; a V2 process adds
    ``_v2`` so the two terms versions never share a report file (N1, 2026-11-19).
    """
    if getattr(C, "TERMS_VERSION", "V1") == "V2":
        return "mh_latest_v2" if C.LANE == "4h" else "mh_latest_v2_%s" % C.LANE
    return "mh_latest" if C.LANE == "4h" else "mh_latest_%s" % C.LANE


def _load(name):
    p = os.path.join(C.STATE_DIR, name)
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


# stored elite streams are per-day for lanes below 4 h (C.SERIES_DAILY); paper rows are per bar
ANN_SERIES = 365.0 if C.SERIES_DAILY else C.BARS_PER_YEAR
ANN_PAPER = C.BARS_PER_YEAR


MIN_BARS_STAT = 30          # 이보다 짧은 전진 기록은 연환산 SR·t 를 내지 않는다(H12)
BOOT_REPS = 2000


def block_boot_ci(x, reps=BOOT_REPS, seed=20261121, alpha=0.05):
    """평균의 순환 블록 부트스트랩 CI.  블록 길이 ~ n^(1/3).  -> (lo, hi, block)"""
    x = np.asarray(x, float)
    n = len(x)
    if n < 8:
        return None, None, 0
    bl = max(1, int(round(n ** (1.0 / 3.0))))
    nb = int(np.ceil(n / bl))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(bl)[None, None, :]) % n
    m = x[idx.reshape(reps, -1)[:, :n]].mean(1)
    return float(np.percentile(m, 100 * alpha / 2)), float(np.percentile(m, 100 * (1 - alpha / 2))), bl


def nw_t_stat(x):
    """평균의 Newey-West t (Bartlett, lag = n^(1/3) 올림)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 8:
        return None
    d = x - x.mean()
    lag = max(1, int(np.ceil(n ** (1.0 / 3.0))))
    s = float((d * d).mean())
    for l in range(1, min(lag, n - 1) + 1):
        s += 2.0 * (1.0 - l / (lag + 1.0)) * float((d[l:] * d[:-l]).mean())
    se = (max(s, 0.0) / n) ** 0.5
    return float(x.mean() / se) if se > 0 else None


def paper_stats(con):
    """키별 전진 통계.  연환산 SR 만이 아니라 NW t · 블록 부트스트랩 CI · 백테스트 SR 과의 비교를 담는다(H12).
    정렬은 호출자 몫이다(결과만으로 순위를 매기지 않는다)."""
    out = []
    try:
        aud = {r[0]: (r[1], r[2], r[3]) for r in con.execute(
            "SELECT key, SUM(kind='late'), SUM(kind='gap'), SUM(kind='gap_zero') FROM paper_audit GROUP BY key")}
    except Exception:  # noqa: BLE001  (감사 테이블은 paper 실행이 처음 돌 때 만들어진다)
        aud = {}
    ext = {}
    try:      # WP-E 시리즈 키: delist(net 에 이미 포함, 표시용), drift(회전 가산), proxy(캐리의 프리미엄 대리 가격 비중)
        ext = {r[0]: (r[1], r[2], r[3]) for r in con.execute(
            "SELECT key, SUM(delist), AVG(drift), AVG(proxy) FROM paper_audit GROUP BY key")}
    except Exception:  # noqa: BLE001
        ext = {}
    btcc = {}
    try:
        btcc = {r[0]: (r[1], r[2]) for r in con.execute("SELECT key, n, corr FROM paper_btc")}
    except Exception:  # noqa: BLE001
        btcc = {}
    bt = {r[0]: (r[1], r[2]) for r in con.execute(
        "SELECT key, sr, ho_sr FROM genomes WHERE lane=?", (C.LANE,))}
    for k, n, t0, t1 in con.execute(
            "SELECT p.key, COUNT(*), MIN(p.ts), MAX(p.ts) FROM paper p JOIN genomes g ON g.key=p.key "
            "WHERE g.lane=? GROUP BY p.key", (C.LANE,)):
        x = np.array([r[0] for r in con.execute("SELECT net FROM paper WHERE key=? ORDER BY ts", (k,))])
        sd = x.std(ddof=1) if len(x) > 2 else 0
        enough = len(x) >= MIN_BARS_STAT
        lo, hi, bl = block_boot_ci(x) if enough else (None, None, 0)
        sr = float(x.mean() / sd * np.sqrt(ANN_PAPER)) if (sd > 0 and enough) else None
        sel_sr, ho_sr = bt.get(k, (None, None))
        late, gap, gapz = aud.get(k, (0, 0, 0))
        dl, dr, px = ext.get(k, (None, None, None))
        bn, bc = btcc.get(k, (0, None))
        out.append({"key": k, "bars": n, "from": t0, "to": t1, "cum": float(x.sum()),
                    "sr": sr, "mean_bar": float(x.mean()) if len(x) else None,
                    "t": nw_t_stat(x) if enough else None, "ci_lo": lo, "ci_hi": hi, "ci_block": bl,
                    "enough": bool(enough), "bt_sr": sel_sr, "bt_ho_sr": ho_sr,
                    "sr_minus_bt": (sr - sel_sr) if (sr is not None and sel_sr is not None) else None,
                    "late_bars": int(late or 0), "gap_bars": int(gap or 0) + int(gapz or 0),
                    "gap_zero_bars": int(gapz or 0),
                    "delist_sum": dl, "drift_mean": dr, "proxy_share": px,
                    "btc_corr_fwd": bc, "btc_corr_n": int(bn or 0)})
    return out


def ensemble(con, k=10, max_corr=0.5):
    S = D.get_series(con)
    rows = [r[0] for r in con.execute(
        "SELECT key FROM genomes WHERE lane=? AND status IN ('elite','promoted') "
        "ORDER BY fitness DESC LIMIT 200", (C.LANE,))]
    picked = []
    for key in rows:
        if key not in S:
            continue
        x = S[key][2].astype(np.float64)
        if np.std(x) <= 0:
            continue
        if picked and len(x) != len(picked[0]):
            continue
        if all(abs(np.corrcoef(x, y)[0, 1]) < max_corr for y in picked):
            picked.append(x)
        if len(picked) >= k:
            break
    if len(picked) < 2:
        return None
    X = np.stack([x / x.std() for x in picked])
    e = X.mean(0)
    sd = e.std(ddof=1)
    cc = np.corrcoef(np.stack(picked))
    avg = float((cc.sum() - len(picked)) / (len(picked) * (len(picked) - 1)))
    scale = np.mean([x.std() for x in picked])
    return {"n": len(picked), "sr": float(e.mean() / sd * np.sqrt(ANN_SERIES)) if sd > 0 else 0.0,
            "ret": float(e.mean() * scale * ANN_SERIES), "avg_corr": avg}


def _gate_block(con, runs):
    """게이트 차단 사유·에폭·읽기 횟수·대리모델 ρ(시간순/계보)·G7 측정치 — 최신 run 의 notes JSON(WP-F)에서 읽는다."""
    L = []
    notes = {}
    if runs:
        try:
            notes = json.loads(runs[0].get("notes") or "{}")
        except Exception:  # noqa: BLE001
            notes = {}
    ep = notes.get("epoch") or {}
    gt = notes.get("gate") or {}
    if ep:
        L.append(f"- 홀드아웃 에폭 {ep.get('epoch_id')}({ep.get('label') or '-'}) · 읽기 예산 {ep.get('read_budget')} · "
                 f"읽은 횟수 {ep.get('reads')} · 패널 버전 {notes.get('panel_version', '-')}")
    if gt:
        blk = gt.get("block")
        reasons = gt.get("not_read_reasons") or {}
        L.append(f"- 게이트: {'**차단 - ' + str(blk) + '**' if blk else '열림'} · 대기 {gt.get('queued', 0)} · "
                 f"예산 거절 {gt.get('refused_by_budget', 0)} · 미열람(not_read) {gt.get('not_read', 0)} "
                 f"{reasons if reasons else ''}")
    parked = 0
    try:
        parked = len(D.parked_keys(con, C.LANE))
    except Exception:  # noqa: BLE001
        pass
    if parked:
        L.append(f"- 보류(parked) 키 {parked}개: 게이트 시도가 반복 실패해 더 이상 시도하지 않음")
    sg = notes.get("surrogate") or {}
    if sg:
        L.append(f"- 대리모델 ρ: 시간순 {_f(sg.get('rho_time'))} · 계보 분할 {_f(sg.get('rho_lineage'))} "
                 "(기록용; 임의 분할 ρ 는 낙관적이다)")
    tm = notes.get("trial_measurements") or {}
    if tm:
        v1, v2 = tm.get("var_sr_stage1"), tm.get("var_sr_stage2_6fold")
        L.append(f"- G7 측정(기록만): 1단계 SR 분산 {v1:.2e} (n={tm.get('n_stage1')}) · "
                 if v1 else "- G7 측정(기록만): 1단계 SR 분산 - · ")
        L[-1] += (f"2단계(6폴드) {v2:.2e} (n={tm.get('n_stage2')}) · " if v2 else "2단계 - · ")
        L[-1] += f"대리모델 선별 {tm.get('n_screened_by_surrogate')}개 · 이 레인 시행 {tm.get('n_trials_lane')}"
    return L


def _holdout_text(con):
    """WP-N: the holdout length of the ACTIVE epoch.  Legacy epoch 0 (or no readable store): the
    historical text, unchanged ("마지막 {HOLDOUT_DAYS}일"); a forward / explicit epoch: its real
    length (``validate.holdout_days``, e.g. 365 days since WP-J J3)."""
    legacy = f"마지막 {C.HOLDOUT_DAYS}일"
    try:
        ep = D.active_epoch(con, create=False)
    except Exception:  # noqa: BLE001
        return legacy
    if not ep or ep.get("legacy"):
        return legacy
    from mh import validate as V
    return f"에폭 {ep.get('epoch_id')}의 {V.holdout_days(ep):g}일"


def write():
    con = D.connect()
    runs = [dict(r) for r in con.execute(
        "SELECT * FROM runs WHERE COALESCE(json_extract(notes,'$.lane'),'4h')=? "
        "ORDER BY gen DESC LIMIT 12", (C.LANE,))]
    cnt = dict(con.execute("SELECT status, COUNT(*) FROM genomes WHERE lane=? GROUP BY status",
                           (C.LANE,)).fetchall())
    kinds = dict(con.execute("SELECT kind, COUNT(*) FROM genomes WHERE lane=? GROUP BY kind",
                             (C.LANE,)).fetchall())
    n_trials, var_sr = D.trial_stats(con, lane=C.LANE)
    var_txt = f"{var_sr:.2e}" if var_sr else "추정 불가(게이트 fail-closed)"
    elites = [dict(r) for r in con.execute(
        "SELECT * FROM genomes WHERE lane=? AND status IN ('elite','promoted') "
        "ORDER BY fitness DESC LIMIT 25", (C.LANE,))]
    prom = [dict(r) for r in con.execute(
        "SELECT * FROM genomes WHERE status='promoted' AND lane=? ORDER BY fitness DESC", (C.LANE,))]
    gated = [dict(r) for r in con.execute(
        "SELECT * FROM genomes WHERE lane=? AND gated_ts IS NOT NULL "
        "ORDER BY gated_ts DESC LIMIT 15", (C.LANE,))]
    isl = [dict(r) for r in con.execute(
        "SELECT island, COUNT(*) n, MAX(fitness) best, AVG(CASE WHEN status IN ('elite','promoted') THEN fitness END) "
        "elite_avg FROM genomes WHERE lane=? GROUP BY island", (C.LANE,))]
    ps = paper_stats(con)
    hf = _load("histfetch_status.json")
    pst = _load("mh_paper_status_%s.json" % C.LANE)
    if not pst and C.LANE == "4h":          # first template run has not happened yet
        pst = _load("mh_paper_status.json")
    L = ["# V133 EVO — 중장기(mh) 진화 리포트", "",
         f"- 생성: {time.strftime('%Y-%m-%d %H:%M:%S KST')}",
         "- 대상: Bybit USDT 무기한 공개 데이터, "
         f"{C.LANE} 격자({'보유 ' + ('%.0f' % C.BAR_HOURS) + '시간' if C.BAR_HOURS >= 1 else '보유 ' + ('%.0f' % (C.BAR_HOURS * 60)) + '분'}~수일), "
         "시장중립(달러/베타) 포트폴리오, **페이퍼 전용**",
         f"- 비용: 선물 테이커 {C.PERP_COST_BPS_SIDE:.1f} bps/측(수수료 5.5 + 슬리피지 1), 캐리 현물 다리 "
         f"{C.SPOT_COST_BPS_SIDE:.1f} bps/측, 펀딩비는 보유 포지션에 정산 시각 기준으로 부과",
         f"- 검증: 선택 구간 {C.N_FOLDS}폴드 워크포워드 · {_holdout_text(con)} **잠금 홀드아웃**(승격 게이트에서만 열람) · "
         f"DSR ≥ {C.PROMOTE_DSR} · 귀무 p ≤ {C.PROMOTE_NULL_P} · |BTC 상관| ≤ {C.PROMOTE_MAX_BTC_CORR}",
         f"- 캐리 회계 `{C.GATE_RULE}`: 보유 바마다 **PIT 현물 헤지 다리**가 있어야 하고(비중 100%), "
         f"진화된 선택식은 같은 조건의 무작위 종목 선택 {getattr(C, 'CARRY_PLACEBO_R', 100)}개보다 SR이 높아야 합니다. "
         f"현물가는 무기한 선물가 − 프리미엄 지수 대리값(Bybit 현물 체결가 아님), 베이시스 기여 실측 ≈ 0", ""]
    L += ["## 아카이브", "",
          f"- 상태별: {cnt} · 종류별: {kinds}",
          f"- DSR 시행 횟수 N = {n_trials:,} (**합집합**: max(로컬 원장, 같은 홀드아웃을 읽는 모든 DB 의 공유 합집합)), "
          f"시행 간 SR 분산 = {var_txt}"]
    L += _gate_block(con, runs)
    pan = _load("mh_status_%s.json" % C.LANE).get("panel") or {}    # lane file only: the
    # unsuffixed mh_status.json is whichever lane ran last, so never fall back to it here
    if pan:
        L.append(f"- 패널: T={pan.get('T')} · N={pan.get('N')} · 현물 헤지 가능 {pan.get('spot_hedgeable', '-')}종 "
                 f"(유니버스150 내 {pan.get('spot_hedgeable_univ150', '-')}종, 상장 후 {C.SPOT_HEDGE_LAG_DAYS}일 PIT) · "
                 f"H2 봉인 이후 {pan.get('h2_bars', '-')}봉")
    nov = None
    if runs:
        try:
            nov = json.loads(runs[0]["notes"] or "{}").get("novelty")
        except Exception:  # noqa: BLE001
            nov = None
    if nov:
        n_cmp = int(nov.get("cmp", 0) or 0)
        n_skip = int(nov.get("skip", 0) or 0)
        L.append(f"- 노벨티 필터(gen {runs[0]['gen']}): 비교 {n_cmp:,}쌍 · 비교불가 {n_skip}쌍 "
                 f"({100.0 * n_skip / max(1, n_cmp):.1f}%) · 엘리트 갱신 "
                 f"{'**동결**(비교불가 {C.NOVELTY_MAX_SKIP * 100:.0f}% 초과)' if nov.get('frozen') else '정상'}")
    L.append("")
    if runs:
        L += ["## 최근 사이클", "", "| 세대 | 시각 | 소요(s) | 생성 | 1단계 | 2단계 | 신규 엘리트 | 게이트 | 승격 | 최고 적합도 | 대리모델 ρ |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in runs:
            L.append(f"| {r['gen']} | {time.strftime('%m-%d %H:%M', time.localtime(r['ts']))} | {r['duration_s']:.0f} | "
                     f"{r['n_generated']} | {r['n_eval1']} | {r['n_eval2']} | {r['n_new_elite']} | {r['n_gated']} | "
                     f"{r['n_promoted']} | {_f(r['best_fitness'])} | {_f(r['surrogate_rho'])} |")
        L.append("")
    if isl:
        L += ["## 섬(island)별", "", "| 섬 | 평가 수 | 최고 적합도 | 엘리트 평균 |", "|---|---|---|---|"]
        for r in isl:
            L.append(f"| {r['island']} | {r['n']} | {_f(r['best'])} | {_f(r['elite_avg'])} |")
        L.append("")
    L += ["## 승격(게이트 통과) 전략", ""]
    if prom:
        L += ["| 키 | 섬 | 설명 | 선택SR | DSR | 귀무 p | 홀드아웃 SR | 홀드아웃 연수익 |", "|---|---|---|---|---|---|---|---|"]
        for r in prom:
            npv = "-" if r["null_p"] is None else f"{r['null_p']:.3f}"
            L.append(f"| `{r['key']}` | {r['island']} | `{r['descr'][:70]}` | {_f(r['sr'])} | {r['dsr']:.3f} | "
                     f"{npv} | {_f(r['ho_sr'])} | {_f(r['ho_ret'], 1, True)} |")
    else:
        L.append("- 아직 없음. 게이트는 의도적으로 엄격하며, 통과 전략이 없다는 것도 유효한 결과입니다.")
    L.append("")
    L += ["## 엘리트 상위 25 (선택 구간, 수수료·펀딩 차감 후)", "",
          "| # | 섬 | 종류 | 설명 | 적합도 | SR | 폴드 SR | 양(+) 폴드 | 연수익 | 비용(연) | 펀딩(연) | 회전(연) | BTC ρ | 상태 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(elites, 1):
        b = json.loads(r["genome"]).get("book") or {}
        bk = (f" @{b.get('rebal', '?') * C.BAR_HOURS}h q{b.get('q', '')} {b.get('neutral', '')[:1]}"
              f"{' iv' if b.get('invvol') else ''}{' g:' + b['gate'] if b.get('gate') else ''}") if b else ""
        L.append(f"| {i} | {r['island']} | {r['kind']} | `{r['descr'][:60]}{bk}` | {_f(r['fitness'])} | {_f(r['sr'])} | "
                 f"{r['folds']} | {r['pos_folds']}/{C.N_FOLDS} | {_f(r['ret'], 1, True)} | {_f(r['cost'], 1, True)} | "
                 f"{_f(r['fund'], 1, True)} | {r['turn']:.0f}x | {_f(r['btc_corr'])} | {r['status']} |")
    L.append("")
    if gated:
        L += ["## 최근 게이트 판정", "", "| 키 | 설명 | DSR | 귀무 p | 홀드아웃 SR | 결과 |", "|---|---|---|---|---|---|"]
        for r in gated:
            npv = "-" if r["null_p"] is None else f"{r['null_p']:.3f}"
            # a ``skipped_dup`` row carries gated_ts but no gate statistics (the holdout was
            # never read), so dsr/null_p are NULL: format them, never crash the report
            verdict = ("미판정(사본·seed)" if r["dsr"] is None
                       else ("통과" if r["status"] == "promoted" else "탈락"))
            L.append(f"| `{r['key']}` | `{r['descr'][:60]}` | {_f(r['dsr'], 3)} | {npv} | {_f(r['ho_sr'])} | "
                     f"{verdict} |")
        L.append("")
    ens = ensemble(con)
    if ens:
        L += ["## 엘리트 앙상블 진단 (상관 0.5 미만 상위 엘리트 동일 위험 결합, 선택 구간)", "",
              f"- 구성 {ens['n']}개 · 연환산 SR {ens['sr']:+.2f} · 연수익 {ens['ret'] * 100:+.1f}% · 평균 쌍상관 {ens['avg_corr']:+.2f}",
              "- 진단용입니다. 결합 자체도 선택 과정이므로 승격 근거로 쓰지 않습니다.", ""]
    L += ["## 페이퍼 전진 테스트 (승격 + 상위 엘리트 그림자)", ""]
    if ps:
        L += ["| 키 | 바 수 | 기간 | 누적 순수익 | 바당 평균 [95% 블록CI] | NW t | 연환산 SR | 백테스트 SR(선택) | 전진−백테스트 | 늦게채움/공백 | 전진 BTC ρ | 상폐손실(net 포함) | 프록시 비중 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        # 결과만으로 순위를 매기지 않는다: 관측 길이(통계적 무게)가 큰 순, 같으면 키 순.
        for r in sorted(ps, key=lambda x: (-x["bars"], x["key"])):
            ci = (f"{_f(r['mean_bar'], 4, True)} [{_f(r['ci_lo'], 4, True)}, {_f(r['ci_hi'], 4, True)}]"
                  if r["enough"] and r["ci_lo"] is not None else "표본 부족")
            L.append(f"| `{r['key']}` | {r['bars']} | {time.strftime('%m-%d %H:%M', time.gmtime(r['from'] / 1000))} → "
                     f"{time.strftime('%m-%d %H:%M', time.gmtime(r['to'] / 1000))} UTC | {_f(r['cum'], 2, True)} | "
                     f"{ci} | {_f(r['t']) if r['t'] is not None else '-'} | {_f(r['sr'])} | {_f(r['bt_sr'])} | "
                     f"{_f(r['sr_minus_bt'])} | {r['late_bars']}/{r['gap_bars']}(0비중 {r['gap_zero_bars']}) | "
                     f"{_f(r['btc_corr_fwd']) if r['btc_corr_fwd'] is not None else '-'} | "
                     f"{_f(r['delist_sum'], 4, True) if r['delist_sum'] else '-'} | "
                     f"{_f(r['proxy_share'], 0, True) if r['proxy_share'] is not None else '-'} |")
        L.append("")
        L.append("- 전진 기록은 생성 이후 새로 마감된 바만 담습니다. 통계적 판단에는 최소 수 주가 필요합니다.")
        L.append(f"- 바 수 {MIN_BARS_STAT} 미만이면 연환산 SR·t·CI 를 내지 않습니다. CI 는 순환 블록 부트스트랩, "
                 "t 는 Newey-West 입니다. 이 표는 후보가 많은 집합이라 개별 t 를 다중 검정 보정 없이 승격 근거로 쓰지 않습니다.")
        L.append("- '늦게채움'은 정시가 아니라 이후 실행이 그때 데이터로 채운 바, '공백'은 영구 결측(72h 초과)으로 감사에 표시했지만 "
                 "**손실은 그대로 기록한** 바입니다(계산 불가 바는 0 비중 전환 + 비용 청구, 괄호 안 개수).")
    else:
        L.append("- 아직 기록된 전진 바가 없습니다(첫 4시간 바 마감 후부터 쌓입니다).")
    L.append("")
    L += ["## 데이터", "",
          f"- 과거 데이터 백필: {hf.get('state', '-')} · 작업 {hf.get('done', '-')}/{hf.get('jobs', '-')} · 실패 {len(hf.get('failed', []))} · 종목 {hf.get('symbols', '-')}",
          f"- 페이퍼 실행: {pst.get('last_bar', '-')} UTC 바까지, 추적 {pst.get('tracked', 0)}개"
          + (f" · flow 커버리지 {pst['flow_cover_ref']:.3f}({pst.get('flow_bars_ok', '?')}/{pst.get('flow_bars', '?')}바)"
             if pst.get('flow_cover_ref') is not None else "")
          + (f" · **보류 {pst['stalled_since']}**" if pst.get('stalled_since') else ""),
          "- 한계: Bybit 종목 목록에는 현재 상장 종목만 있어 상장폐지 종목이 빠집니다(생존 편향). "
          "후행 30일 유동성 유니버스로 완화하지만 제거하지는 못합니다.", ""]
    for name, title in (("null_bench_latest.md", "단타 아레나 무작위 벤치마크"), ("fillmodel_latest.md", "L2 체결비용 모델")):
        if os.path.exists(os.path.join(C.REPORT_DIR, name)):
            L.append(f"- 관련 리포트: `reports/{name}` ({title})")
    md = "\n".join(L) + "\n"
    os.makedirs(C.REPORT_DIR, exist_ok=True)
    base = _base_name()
    md_path = os.path.join(C.REPORT_DIR, base + ".md")
    with open(md_path + ".tmp", "w") as f:
        f.write(md)
    os.replace(md_path + ".tmp", md_path)
    js = {"ts": D.now(), "lane": C.LANE, "counts": cnt, "kinds": kinds, "n_trials": n_trials,
          "runs": runs, "promoted": prom, "elites": elites, "paper": ps, "novelty": nov}
    with open(os.path.join(C.REPORT_DIR, base + ".json"), "w") as f:
        json.dump(js, f, indent=1, default=str)
    return md


if __name__ == "__main__":
    print(write())
