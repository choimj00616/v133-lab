"""Runner of the many-ingredient learner (spec ``MACRO_FX_V2``; lab/MACRO.md section 6).

    python -m lab.macro.run2 freeze    --spec MACRO_FX_V2
    python -m lab.macro.run2 selfcheck --spec MACRO_FX_V2     # free, selection window only (in-sample by design)
    python -m lab.macro.run2 run       --spec MACRO_FX_V2 --stage prelim|confirm
    python -m lab.macro.run2 status    --spec MACRO_FX_V2

One strategy = the whole procedure: ingredients -> cross-sectional ranks -> pooled ridge fitted on the rows up to a
fixed training cut -> score -> long the top fraction / short the bottom fraction -> volatility-scaled portfolio.

* ``prelim`` (one validation read, history from the panel start): coefficients fitted on rows whose target is
  known by the selection end; statistics on the validation days. In the same run a second set of coefficients is
  fitted on rows known by the validation end and stored in the read's ledger result (``confirm_model``).
* ``confirm`` (sealed read, at most 800 days of warm-up, so no long training history exists in the slice): uses
  the stored ``confirm_model`` unchanged. Needs the owner's approval and data grade ``pit``.

``lab.macro.run`` / ``panel`` / ``engine`` / ``factors`` are imported, not edited (their sources are inside the
hash of ``MACRO_FX_V1``). The hash of a V2 spec covers the spec file, this module, ``learn``, ``features2``,
``panel2`` and those four modules, plus the market's windows hash.
"""
from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import sys
import traceback

import numpy as np

from lab import ledger as L
from lab import stats
from lab.macro import engine as E
from lab.macro import factors as F
from lab.macro import features2 as F2
from lab.macro import learn as LN
from lab.macro import panel as P
from lab.macro import panel2 as P2
from lab.macro import run as R

log = logging.getLogger(__name__)
EXIT_OK, EXIT_ERROR, EXIT_REFUSED = R.EXIT_OK, R.EXIT_ERROR, R.EXIT_REFUSED
Refusal = R.Refusal


def sources() -> dict[str, str]:
    return {**R.sources(), "run2": inspect.getsource(sys.modules[__name__]), "learn": inspect.getsource(LN),
            "features2": inspect.getsource(F2), "panel2": inspect.getsource(P2)}


def load(led: L.Ledger, spec_id: str) -> dict:
    raw = R.spec_path(spec_id).read_bytes()
    doc = json.loads(raw)
    if doc.get("spec") != spec_id or doc.get("runner") != "lab.macro.run2":
        raise Refusal("spec file 'spec'/'runner' do not match")
    for n in doc["ingredients"]:
        if n not in F2.NAMES:
            raise Refusal(f"unknown ingredient {n!r}")
    market = doc["market"]
    c = led.counts(market)
    comp = {"spec": spec_id, "spec_file_sha256": R._sha(raw),
            "source_sha256": {k: R._sha(v.encode()) for k, v in sorted(sources().items())},
            "windows_sha256": c["windows_hash"] if c["windows_frozen"] else None}
    K_total = 1 + int(doc["K_prior"])
    thr = max(float(stats.bonferroni_t(doc["pass"]["alpha"], K_total)), float(doc["pass"]["t_floor"]))
    return {"id": spec_id, "doc": doc, "market": market, "components": comp, "K_total": K_total, "t_threshold": thr,
            "hash": R._sha(L.canonical_json(comp).encode()), "windows_frozen": c["windows_frozen"]}


def verified(led: L.Ledger, spec_id: str) -> dict:
    sp = load(led, spec_id)
    reg = led.get_spec(f"{R.SPEC_NAME}_{sp['market']}", spec_id)
    if reg is None:
        raise Refusal(f"{spec_id} is not frozen")
    if reg["sha256"] != sp["hash"]:
        old = json.loads(reg["body"])["components"]
        diff = [k for k in sorted(set(old) | set(sp["components"])) if old.get(k) != sp["components"].get(k)]
        raise Refusal(f"{spec_id} changed since it was frozen; changed components: {diff}")
    return sp


# ------------------------------------------------------------------------------------------------ strategy
def build_panel(doc: dict) -> P.MacroPanel:
    u = doc["universe"]
    return P2.build_fx2(assets=tuple(u["assets"]), start=u["start"], min_quotes=u["min_quotes"])


def members(panel: P.MacroPanel, doc: dict) -> np.ndarray:
    """(T, N) bool, rows <= t only: a bar on row t, enough history, a finite carry inside the cap (no hyper-
    inflation regime) and a trailing volatility above the floor (not a hard peg)."""
    u = doc["universe"]
    el = F.eligible_from(panel.ret, int(u["min_history"]))
    c = panel.aux["carry"]
    vol = F.rolling_moment(panel.ret, 252, "vol") * math.sqrt(252)
    with np.errstate(invalid="ignore"):
        return el & np.isfinite(c) & (np.abs(c) <= float(u["max_abs_carry"])) & (vol >= float(u["min_annual_vol"]))


def design(panel: P.MacroPanel, doc: dict) -> tuple[np.ndarray, np.ndarray]:
    mem = members(panel, doc)
    feats = F2.compute(panel.ret, panel.aux)
    return LN.rank_features(feats, list(doc["ingredients"]), mem), mem


def fit_model(panel: P.MacroPanel, doc: dict, X: np.ndarray, mem: np.ndarray, cut: str) -> dict:
    ln = doc["learner"]
    y, known = LN.forward_target(panel.ret, mem, int(doc["lag"]), int(ln["horizon"]))
    cut_row = int(np.searchsorted(panel.dates, np.datetime64(cut, "D"), side="right")) - 1
    rows = LN.train_rows(panel.T, known, np.ones(panel.T, bool), cut_row)
    beta = LN.fit(X, y, rows, float(ln["lam"]))
    n = int(sum(np.isfinite(y[t]).sum() for t in np.flatnonzero(rows)))
    return {"beta": [float(b) for b in beta], "ingredients": list(doc["ingredients"]), "train_cut": cut,
            "train_last_row": str(panel.dates[cut_row]), "n_rows": int(rows.sum()), "n_samples": n,
            "sha256": R._sha(json.dumps([float(b) for b in beta]).encode())}


def cost_vector(panel: P.MacroPanel, doc: dict) -> np.ndarray:
    c = doc["cost_bps_one_way"]
    hi = set(c["high_cost_assets"])
    return np.array([float(c["high"]) if a in hi else float(c["base"]) for a in panel.assets])


def evaluate(panel: P.MacroPanel, doc: dict, phase: int, span: tuple[str, str], thr: float, model: dict,
             X: np.ndarray | None = None, mem: np.ndarray | None = None) -> dict:
    if X is None:
        X, mem = design(panel, doc)
    if model["ingredients"] != list(doc["ingredients"]):
        raise Refusal("model ingredients differ from the spec")
    sc = LN.score(X, np.asarray(model["beta"], dtype=float), mem)
    raw = F.xs_sleeve(sc, mem, frac=float(doc["portfolio"]["frac"]))
    c = doc["combine"]
    rb, lag = int(doc["rebalance"]), int(doc["lag"])
    tgt = E.combine_sleeves(panel.ret, [raw], rebalance=rb, lag=lag, phase=phase, vol_window=int(c["vol_window"]),
                            min_obs=int(c["min_obs"]), target_daily_vol=float(c["target_annual_vol"]) / math.sqrt(252),
                            max_scale=float(c["max_scale"]), max_gross=float(c["max_gross"]))
    bps = cost_vector(panel, doc)
    r1 = E.backtest(panel.ret, tgt, rebalance=rb, cost_bps=bps, lag=lag, phase=phase)
    r2 = E.backtest(panel.ret, tgt, rebalance=rb, cost_bps=bps, lag=lag, phase=phase,
                    cost_mult=float(doc["stress_cost_mult"]))
    m = (panel.dates >= np.datetime64(span[0], "D")) & (panel.dates <= np.datetime64(span[1], "D"))
    live = m & (np.abs(r1.weights).sum(axis=1) > 0)
    if live.sum() < 250:
        return {"stat": None, "verdict": {"passed": False, "checks": {}, "reason": "fewer than 250 invested days"}}
    m = m & (np.arange(panel.T) >= int(np.argmax(live)))
    d = panel.dates[m]
    s = R.summarize(d, r1.net[m], r2.net[m], r1.cost[m], r1.turnover[m], int(doc["pass"]["min_year_days"]))
    s["gross_exposure_mean"] = float(np.abs(r1.weights[m]).sum(axis=1).mean())
    s["members_mean"] = float(mem[m].sum(axis=1).mean())
    order = np.argsort(-np.abs(np.asarray(model["beta"])))
    return {"stat": s, "verdict": R.verdict(s, thr, doc),
            "model": {k: model[k] for k in ("train_cut", "train_last_row", "n_rows", "n_samples", "sha256")},
            "weights_by_ingredient": [[model["ingredients"][i], model["beta"][i]] for i in order],
            "_daily": {"days": d, "net": r1.net[m], "net_x2": r2.net[m]}}


# ------------------------------------------------------------------------------------------------ commands
def cmd_freeze(spec_id: str) -> int:
    doc = json.loads(R.spec_path(spec_id).read_text())
    led = R.ledger_for(doc["market"])
    if not led.counts(doc["market"])["windows_frozen"]:
        print(f"windows of {doc['market']} frozen: {led.freeze_windows(doc['market'])}")
    sp = load(led, spec_id)
    reg = led.get_spec(f"{R.SPEC_NAME}_{sp['market']}", spec_id)
    if reg is not None:
        if reg["sha256"] == sp["hash"]:
            print(f"{spec_id} already frozen: {sp['hash']}")
            return EXIT_OK
        raise Refusal(f"{spec_id} already frozen with other content; a changed spec needs a new version")
    body = L.canonical_json({"components": sp["components"], "doc": sp["doc"], "K_total": sp["K_total"],
                             "t_threshold": sp["t_threshold"]})
    led.register_spec(f"{R.SPEC_NAME}_{sp['market']}", spec_id, sp["hash"], body)
    print(f"{spec_id} frozen: K_total={sp['K_total']} t>={sp['t_threshold']:.4f}\n{sp['hash']}")
    return EXIT_OK


def cmd_selfcheck(spec_id: str) -> int:
    doc = json.loads(R.spec_path(spec_id).read_text())
    led = R.ledger_for(doc["market"])
    sp = verified(led, spec_id)
    full = build_panel(doc)
    dates = full.dates.copy()
    sel = led.selection_panel(full, sp["market"])
    del full
    ph = R.phase_of(dates, sel.dates[0], int(doc["rebalance"]))
    X, mem = design(sel, doc)
    model = fit_model(sel, doc, X, mem, doc["stages"]["prelim"]["train_cut"])
    res = evaluate(sel, doc, ph, (str(sel.eval_start), str(sel.eval_end)), sp["t_threshold"], model, X, mem)
    rep = {"spec": spec_id, "hash": sp["hash"], "window": "selection (IN-SAMPLE: the model was fitted on these days)",
           "last_row": str(sel.dates[-1]), "snapshot_id": sel.snapshot_id, **R._clean(res)}
    out = R.DATA / sp["market"] / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{spec_id}_selfcheck.json").write_text(json.dumps(rep, indent=1))
    st = rep.get("stat") or {}
    print(json.dumps({"window": rep["window"], "last_row": rep["last_row"], "model": rep.get("model"),
                      "stat": {k: v for k, v in st.items() if k != "years"}}, indent=1))
    return EXIT_OK


def cmd_run(spec_id: str, stage: str) -> int:
    doc = json.loads(R.spec_path(spec_id).read_text())
    led = R.ledger_for(doc["market"])
    sp = verified(led, spec_id)
    market = sp["market"]
    st = doc["stages"].get(stage)
    if st is None:
        raise Refusal(f"stage {stage!r} is not defined")
    purpose = f"macro_{stage}"
    prev = [r for r in led.reads_for_spec(market, sp["hash"], st["window"]) if r["purpose"] == purpose]
    if prev:
        if prev[0]["closed_ts"] is None:
            raise Refusal(f"the {stage} read {prev[0]['id']} was charged and never closed; a stage runs once")
        print(f"stage {stage} already ran (read {prev[0]['id']}); not re-run")
        return EXIT_OK
    chk = R.DATA / market / "reports" / f"{spec_id}_selfcheck.json"
    if not chk.exists() or json.loads(chk.read_text()).get("hash") != sp["hash"]:
        raise Refusal("run 'selfcheck' first for this spec hash")
    model = None
    if stage == "confirm":
        pre = [r for r in led.reads_for_spec(market, sp["hash"], "validation")
               if r["purpose"] == "macro_prelim" and r["closed_ts"] is not None]
        if not pre or not (pre[0]["result"] or {}).get("confirm_model"):
            raise Refusal("confirm needs the model stored by a closed prelim read")
        model = pre[0]["result"]["confirm_model"]
        if R._sha(json.dumps([float(b) for b in model["beta"]]).encode()) != model["sha256"]:
            raise Refusal("stored confirm model does not match its hash")
    commit, dirty = R.git_commit()
    if dirty:
        raise Refusal("lab/ has uncommitted changes; commit first")
    full = build_panel(doc)
    dates = full.dates.copy()
    token = None
    try:
        extra = {}
        if st["window"] == "validation":
            token = led.authorize_read(market, "validation", sp["hash"], purpose)
            ws = led.window_slice(full, market, "validation", token, include_selection=True)
            span = tuple(st["stat_days"])
        else:
            token = led.authorize_read(market, "sealed", sp["hash"], purpose, clusters=[f"{spec_id}:combined"])
            ws = led.window_slice(full, market, "sealed", token, warmup_days=L.MAX_WARMUP_DAYS)
            span = (str(ws.eval_start), str(ws.eval_end))
        del full
        ph = R.phase_of(dates, ws.panel.dates[0], int(doc["rebalance"]))
        X, mem = design(ws.panel, doc)
        if stage == "prelim":
            model = fit_model(ws.panel, doc, X, mem, st["train_cut"])
            extra["confirm_model"] = fit_model(ws.panel, doc, X, mem, doc["stages"]["confirm"]["train_cut"])
        res = evaluate(ws.panel, doc, ph, span, sp["t_threshold"], model, X, mem)
        led.record_trials(market, R.TRACK, spec_id, sp["hash"], 1, window="selection",
                          note=f"stage={stage} read={token.id} stat={span[0]}..{span[1]}")
        passed = bool(res["verdict"]["passed"])
        rep = {"stage": stage, "meaning": st["meaning"], "market": market, "spec": spec_id, "hash": sp["hash"],
               "read_id": token.id, "window": ws.window, "stat_days": list(span),
               "data_grade": R.data_grade(market), "snapshot_id": ws.panel.snapshot_id, "code_commit": commit,
               "K_total": sp["K_total"], "t_threshold": sp["t_threshold"], "passed": passed, "result": res,
               "doc": doc, **extra}
        led.record_result(token, R._clean(rep), passed, code_commit=commit, snapshot_id=ws.panel.snapshot_id)
    except Exception:
        traceback.print_exc()
        print("ERROR " + (f"after read {token.id} was charged; it stays recorded" if token else "before any read"),
              file=sys.stderr)
        return EXIT_ERROR
    out = R.DATA / market / "reports"
    base = out / f"{spec_id}_{stage}"
    base.with_suffix(".json").write_text(json.dumps(R._clean(rep), indent=1))
    if "_daily" in res:
        np.savez(str(base) + "_daily.npz", days=res["_daily"]["days"].astype(str), net=res["_daily"]["net"],
                 net_x2=res["_daily"]["net_x2"])
    base.with_suffix(".md").write_text(render(rep))
    print(f"stage {stage}: {'PASSED' if passed else 'not passed'} (t>={sp['t_threshold']:.2f}); {base}.md")
    return EXIT_OK


def render(rep: dict) -> str:
    s = rep["result"].get("stat")
    lines = [f"# {rep['spec']} — {rep['stage']} 결과 ({rep['market']}, 재료 {len(rep['doc']['ingredients'])}개 학습 포트폴리오)",
             "", f"- 통계 구간: {rep['stat_days'][0]} ~ {rep['stat_days'][1]} (원장 읽기 #{rep['read_id']}, {rep['window']})",
             f"- 통과 기준: t ≥ {rep['t_threshold']:.2f} (누적 시험 {rep['K_total']}회), 비용 2배 Sharpe > 0, "
             f"플러스 연도 {100 * rep['doc']['pass']['min_positive_year_share']:.0f}% 이상",
             f"- 판정: **{'기준 충족' if rep['passed'] else '미달'}**", ""]
    if not s:
        return "\n".join(lines + [f"자료 부족: {rep['result']['verdict'].get('reason', '')}", ""])
    m = rep["result"]["model"]
    lines += ["| t | Sharpe | 비용 2배 Sharpe | 연수익 | 연변동성 | 최대 낙폭 | 플러스 연도 | 연 회전율 | 연 비용 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
              f"| {s['t']:.2f} | {s['sharpe']:.2f} | {s['sharpe_x2']:.2f} | {100 * s['ann_ret']:.1f}% | "
              f"{100 * s['ann_vol']:.1f}% | {100 * s['max_drawdown']:.1f}% | {s['n_positive_years']}/{s['n_years']} | "
              f"{s['turnover_ann']:.1f} | {100 * s['cost_ann']:.2f}% |", "",
              f"- 학습: {m['train_last_row']}까지, 표본 {m['n_samples']:,}개 · 평균 대상 통화 {s['members_mean']:.1f}개", "",
              "| 연도 | 수익 |", "|---|---:|"]
    lines += [f"| {y['year']} | {100 * y['ret']:.1f}% |" for y in s["years"]]
    lines += ["", "| 재료 (학습된 가중치 큰 순) | 가중치 |", "|---|---:|"]
    lines += [f"| {n} | {b:+.4f} |" for n, b in rep["result"]["weights_by_ingredient"]]
    lines += ["", f"- 스펙 해시: {rep['hash']}", f"- 자료 스냅샷: {rep['snapshot_id']}", f"- 코드: {rep['code_commit']}", ""]
    return "\n".join(lines)


def cmd_status(spec_id: str) -> int:
    doc = json.loads(R.spec_path(spec_id).read_text())
    led = R.ledger_for(doc["market"])
    sp = load(led, spec_id)
    reg = led.get_spec(f"{R.SPEC_NAME}_{sp['market']}", spec_id)
    print(json.dumps({"spec": spec_id, "hash_now": sp["hash"], "frozen": reg is not None, "K_total": sp["K_total"],
                      "t_threshold": sp["t_threshold"],
                      "reads": [{k: r[k] for k in ("id", "window", "purpose", "closed_ts", "passed")}
                                for r in led.reads_for_spec(sp["market"], sp["hash"])]}, indent=1, default=str))
    return EXIT_OK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.macro.run2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("freeze", "selfcheck", "status"):
        sub.add_parser(n).add_argument("--spec", required=True)
    r = sub.add_parser("run")
    r.add_argument("--spec", required=True)
    r.add_argument("--stage", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if a.cmd == "freeze":
            return cmd_freeze(a.spec)
        if a.cmd == "selfcheck":
            return cmd_selfcheck(a.spec)
        if a.cmd == "status":
            return cmd_status(a.spec)
        return cmd_run(a.spec, a.stage)
    except Refusal as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
