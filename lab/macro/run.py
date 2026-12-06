"""Runner of the rebuilt lab: one pre-registered combined portfolio per market (docs/REBUILD_PLAN_20261205.md).

    python -m lab.macro.run freeze    --spec MACRO_FX_V1     # registers the spec hash (and freezes the market windows)
    python -m lab.macro.run selfcheck --spec MACRO_FX_V1     # free: selection window only (engine check, same code path)
    python -m lab.macro.run run       --spec MACRO_FX_V1 --stage prelim|confirm
    python -m lab.macro.run status    --spec MACRO_FX_V1

The spec file ``lab/<SPEC>.json`` fixes the universe, the factor sleeves, the combination, costs, stages and the
pass rule. Its hash covers the file bytes, the sources of this module / the engine / the factor blocks / the panel
builder and the market's frozen windows hash; ``run`` refuses unless that equals the registered hash. A stage runs
once; a read that was charged and never closed is spent (the list would need a new version).

Decision rows are anchored to the first row of the full panel (``phase``), so a ledger slice that starts later
rebalances on the same days as a full-history run.
Stages: ``prelim`` = one validation read (``include_selection``: history from the panel start, statistics on the
validation days); ``confirm`` = the sealed read (warm-up ``ledger.MAX_WARMUP_DAYS``), needs data grade ``pit``.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from lab import ledger as L
from lab import stats
from lab.macro import engine as E
from lab.macro import factors as F
from lab.macro import panel as P

log = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = Path("/opt/v133_lab/lab_data_macro")
TRACK = "M"
SPEC_NAME = "macro"
EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 2
BANNER = {"pit": None, "survivors_only": "살아남은 종목만으로 잰 예비 결과이며 검증된 결과가 아닙니다"}


class Refusal(Exception):
    pass


# ------------------------------------------------------------------------------------------------ spec
def spec_path(spec_id: str) -> Path:
    return REPO_ROOT / "lab" / f"{spec_id}.json"


def sources() -> dict[str, str]:
    return {"run": inspect.getsource(sys.modules[__name__]), "engine": inspect.getsource(E),
            "factors": inspect.getsource(F), "panel": inspect.getsource(P)}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def data_grade(market: str) -> str:
    p = DATA / market / "DATA_GRADE"
    g = p.read_text().strip() if p.exists() else "survivors_only"
    if g not in ("pit", "survivors_only"):
        raise Refusal(f"{p}: unknown grade {g!r}")
    return g


def ledger_for(market: str) -> L.Ledger:
    return L.Ledger(data_grade=data_grade(market), slicer=P.slice_panel)


def load(led: L.Ledger, spec_id: str) -> dict:
    raw = spec_path(spec_id).read_bytes()
    doc = json.loads(raw)
    if doc.get("spec") != spec_id:
        raise Refusal("spec file 'spec' does not match its name")
    market = doc["market"]
    c = led.counts(market)
    comp = {"spec": spec_id, "spec_file_sha256": _sha(raw),
            "source_sha256": {k: _sha(v.encode()) for k, v in sorted(sources().items())},
            "windows_sha256": c["windows_hash"] if c["windows_frozen"] else None}
    K_total = 1 + int(doc["K_prior"])
    thr = max(float(stats.bonferroni_t(doc["pass"]["alpha"], K_total)), float(doc["pass"]["t_floor"]))
    return {"id": spec_id, "doc": doc, "market": market, "components": comp, "K_total": K_total, "t_threshold": thr,
            "hash": _sha(L.canonical_json(comp).encode()), "windows_frozen": c["windows_frozen"]}


def verified(led: L.Ledger, spec_id: str) -> dict:
    sp = load(led, spec_id)
    reg = led.get_spec(f"{SPEC_NAME}_{sp['market']}", spec_id)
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
    if doc["market"] == "fx":
        return P.build_fx(assets=tuple(u["assets"]), start=u["start"], min_quotes=u["min_quotes"])
    raise Refusal(f"no panel builder for market {doc['market']!r}")


def sleeves(panel: P.MacroPanel, doc: dict) -> dict[str, np.ndarray]:
    el = F.eligible_from(panel.ret, int(doc["universe"]["min_history"]))
    out = {}
    for s in doc["sleeves"]:
        k = s["kind"]
        if k == "xs_aux":
            score = panel.aux[s["aux"]] * float(s.get("sign", 1.0))
            w = F.xs_sleeve(score, el, k=s.get("k"), frac=s.get("frac"))
        elif k == "xs_return":
            score = F.cum_return(panel.ret, int(s["window"]), int(s.get("skip", 0))) * float(s.get("sign", 1.0))
            w = F.xs_sleeve(score, el, k=s.get("k"), frac=s.get("frac"))
        elif k == "ts_return":
            w = F.ts_sleeve(F.cum_return(panel.ret, int(s["window"]), int(s.get("skip", 0))), el)
        elif k == "xs_moment":
            score = F.rolling_moment(panel.ret, int(s["window"]), s["moment"]) * float(s.get("sign", 1.0))
            w = F.xs_sleeve(score, el, k=s.get("k"), frac=s.get("frac"))
        else:
            raise Refusal(f"unknown sleeve kind {k!r}")
        out[s["name"]] = w
    return out


def targets(panel: P.MacroPanel, doc: dict, phase: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    sl = sleeves(panel, doc)
    c = doc["combine"]
    tgt = E.combine_sleeves(panel.ret, list(sl.values()), rebalance=int(doc["rebalance"]), lag=int(doc["lag"]),
                            phase=phase, vol_window=int(c["vol_window"]), min_obs=int(c["min_obs"]),
                            target_daily_vol=float(c["target_annual_vol"]) / math.sqrt(252),
                            max_scale=float(c["max_scale"]), max_gross=float(c["max_gross"]))
    return tgt, sl


def summarize(days: np.ndarray, net: np.ndarray, net2: np.ndarray, cost: np.ndarray, turn: np.ndarray,
              min_days: int) -> dict:
    def sharpe(x):
        sd = float(np.std(x, ddof=1)) if x.size > 1 else float("nan")
        return float(np.mean(x) / sd * math.sqrt(252)) if sd and sd > 0 else float("nan")

    yrs = days.astype("datetime64[Y]").astype(int) + 1970
    rows = [{"year": int(y), "n_days": int((yrs == y).sum()), "ret": float(np.prod(1 + net[yrs == y]) - 1)}
            for y in np.unique(yrs) if (yrs == y).sum() >= min_days]
    eq = np.cumprod(1 + net)
    n_pos = sum(r["ret"] > 0 for r in rows)
    return {"n_days": int(net.size), "first_day": str(days[0]), "last_day": str(days[-1]),
            "t": float(stats.t_stat(net, nw_lags=5)), "sharpe": sharpe(net), "sharpe_x2": sharpe(net2),
            "ann_ret": float(np.mean(net) * 252), "ann_vol": float(np.std(net, ddof=1) * math.sqrt(252)),
            "max_drawdown": float(np.min(eq / np.maximum.accumulate(eq) - 1)),
            "cost_ann": float(np.mean(cost) * 252), "turnover_ann": float(np.sum(turn) / (net.size / 252)),
            "n_positive_years": int(n_pos), "n_years": len(rows),
            "positive_year_share": (n_pos / len(rows)) if rows else float("nan"), "years": rows}


def verdict(s: dict, thr: float, doc: dict) -> dict:
    fin = lambda v: isinstance(v, float) and math.isfinite(v)
    ch = {"t_at_least_threshold": fin(s["t"]) and s["t"] >= thr,
          "stress_sharpe_positive": fin(s["sharpe_x2"]) and s["sharpe_x2"] > 0,
          "positive_year_share_ok": fin(s["positive_year_share"])
          and s["positive_year_share"] >= float(doc["pass"]["min_positive_year_share"])}
    return {"passed": all(ch.values()), "checks": ch}


def evaluate(panel: P.MacroPanel, doc: dict, phase: int, span: tuple[str, str], thr: float) -> dict:
    tgt, sl = targets(panel, doc, phase)
    rb, lag = int(doc["rebalance"]), int(doc["lag"])
    bps = float(doc["cost_bps_one_way"])
    r1 = E.backtest(panel.ret, tgt, rebalance=rb, cost_bps=bps, lag=lag, phase=phase, cost_mult=1.0)
    r2 = E.backtest(panel.ret, tgt, rebalance=rb, cost_bps=bps, lag=lag, phase=phase,
                    cost_mult=float(doc["stress_cost_mult"]))
    m = (panel.dates >= np.datetime64(span[0], "D")) & (panel.dates <= np.datetime64(span[1], "D"))
    live = m & (np.abs(r1.weights).sum(axis=1) > 0)
    if live.sum() < 250:
        return {"stat": None, "verdict": {"passed": False, "checks": {}, "reason": "fewer than 250 invested days"}}
    first = int(np.argmax(live))
    m = m & (np.arange(panel.T) >= first)                  # from the first invested day of the span
    d = panel.dates[m]
    s = summarize(d, r1.net[m], r2.net[m], r1.cost[m], r1.turnover[m], int(doc["pass"]["min_year_days"]))
    s["gross_exposure_mean"] = float(np.abs(r1.weights[m]).sum(axis=1).mean())
    out = {"stat": s, "verdict": verdict(s, thr, doc), "sleeves": {}}
    for name, w in sl.items():                              # information only: unit sleeve, cost x1, not judged
        rs = E.backtest(panel.ret, w, rebalance=rb, cost_bps=bps, lag=lag, phase=phase)
        x = rs.net[m]
        sd = float(np.std(x, ddof=1))
        out["sleeves"][name] = {"t": float(stats.t_stat(x, nw_lags=5)),
                                "sharpe": float(np.mean(x) / sd * math.sqrt(252)) if sd > 0 else float("nan")}
    out["_daily"] = {"days": d, "net": r1.net[m], "net_x2": r2.net[m]}
    return out


def phase_of(full_dates: np.ndarray, first_date: np.datetime64, rb: int) -> int:
    g0 = int(np.searchsorted(full_dates, first_date))
    if full_dates[g0] != first_date:
        raise Refusal("slice does not start on a panel row")
    return (-g0) % rb


# ------------------------------------------------------------------------------------------------ commands
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    return o


def git_commit() -> tuple[str, bool]:
    c = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    d = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "lab"], capture_output=True, text=True)
    return c.stdout.strip(), bool(d.stdout.strip())


def cmd_freeze(spec_id: str) -> int:
    doc = json.loads(spec_path(spec_id).read_text())
    led = ledger_for(doc["market"])
    if not led.counts(doc["market"])["windows_frozen"]:
        print(f"windows of {doc['market']} frozen: {led.freeze_windows(doc['market'])}")
    sp = load(led, spec_id)
    reg = led.get_spec(f"{SPEC_NAME}_{sp['market']}", spec_id)
    if reg is not None:
        if reg["sha256"] == sp["hash"]:
            print(f"{spec_id} already frozen: {sp['hash']}")
            return EXIT_OK
        raise Refusal(f"{spec_id} already frozen with other content; a changed spec needs a new version")
    body = L.canonical_json({"components": sp["components"], "doc": sp["doc"], "K_total": sp["K_total"],
                             "t_threshold": sp["t_threshold"]})
    led.register_spec(f"{SPEC_NAME}_{sp['market']}", spec_id, sp["hash"], body)
    print(f"{spec_id} frozen: K_total={sp['K_total']} t>={sp['t_threshold']:.4f}\n{sp['hash']}")
    return EXIT_OK


def cmd_selfcheck(spec_id: str) -> int:
    """Free: the whole pipeline on the selection window only (the panel is cut by the ledger before use)."""
    doc = json.loads(spec_path(spec_id).read_text())
    led = ledger_for(doc["market"])
    sp = verified(led, spec_id)
    full = build_panel(doc)
    dates = full.dates.copy()
    sel = led.selection_panel(full, sp["market"])
    del full
    ph = phase_of(dates, sel.dates[0], int(doc["rebalance"]))
    res = evaluate(sel, doc, ph, (str(sel.eval_start), str(sel.eval_end)), sp["t_threshold"])
    rep = {"spec": spec_id, "hash": sp["hash"], "window": "selection", "last_row": str(sel.dates[-1]),
           "snapshot_id": sel.snapshot_id, **_clean(res)}
    out = DATA / sp["market"] / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{spec_id}_selfcheck.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "stat"} | {"stat": {k: v for k, v in (rep.get("stat") or
          {}).items() if k != "years"}}, indent=1))
    return EXIT_OK


def cmd_run(spec_id: str, stage: str) -> int:
    doc = json.loads(spec_path(spec_id).read_text())
    led = ledger_for(doc["market"])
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
    chk = DATA / market / "reports" / f"{spec_id}_selfcheck.json"
    if not chk.exists() or json.loads(chk.read_text()).get("hash") != sp["hash"]:
        raise Refusal("run 'selfcheck' first for this spec hash (free; it exercises the same code path)")
    commit, dirty = git_commit()
    if dirty:
        raise Refusal("lab/ has uncommitted changes; commit first")
    full = build_panel(doc)
    dates = full.dates.copy()
    token = None
    try:
        if st["window"] == "validation":
            token = led.authorize_read(market, "validation", sp["hash"], purpose)
            ws = led.window_slice(full, market, "validation", token, include_selection=True)
            span = tuple(st["stat_days"])
        else:
            token = led.authorize_read(market, "sealed", sp["hash"], purpose, clusters=[f"{spec_id}:combined"])
            ws = led.window_slice(full, market, "sealed", token, warmup_days=L.MAX_WARMUP_DAYS)
            span = (str(ws.eval_start), str(ws.eval_end))
        del full
        ph = phase_of(dates, ws.panel.dates[0], int(doc["rebalance"]))
        res = evaluate(ws.panel, doc, ph, span, sp["t_threshold"])
        led.record_trials(market, TRACK, spec_id, sp["hash"], 1, window="selection",
                          note=f"stage={stage} read={token.id} stat={span[0]}..{span[1]}")
        passed = bool(res["verdict"]["passed"])
        rep = {"stage": stage, "meaning": st["meaning"], "market": market, "spec": spec_id, "hash": sp["hash"],
               "read_id": token.id, "window": ws.window, "stat_days": list(span), "data_grade": data_grade(market),
               "snapshot_id": ws.panel.snapshot_id, "code_commit": commit, "K_total": sp["K_total"],
               "t_threshold": sp["t_threshold"], "passed": passed, "result": res, "doc": doc}
        led.record_result(token, _clean(rep), passed, code_commit=commit, snapshot_id=ws.panel.snapshot_id)
    except Exception:
        traceback.print_exc()
        print("ERROR " + (f"after read {token.id} was charged; it stays recorded" if token else "before any read"),
              file=sys.stderr)
        return EXIT_ERROR
    out = DATA / market / "reports"
    base = out / f"{spec_id}_{stage}"
    base.with_suffix(".json").write_text(json.dumps(_clean(rep), indent=1))
    if "_daily" in res:
        np.savez(str(base) + "_daily.npz", days=res["_daily"]["days"].astype(str), net=res["_daily"]["net"],
                 net_x2=res["_daily"]["net_x2"])
    base.with_suffix(".md").write_text(render(rep))
    print(f"stage {stage}: {'PASSED' if passed else 'not passed'} (t>={sp['t_threshold']:.2f}); {base}.md")
    return EXIT_OK


def render(rep: dict) -> str:
    s = rep["result"].get("stat")
    lines = [f"# {rep['spec']} — {rep['stage']} 결과 ({rep['market']}, 결합 포트폴리오)", ""]
    if BANNER.get(rep["data_grade"]):
        lines.append(f"> **{BANNER[rep['data_grade']]}.**")
    lines += [f"- 통계 구간: {rep['stat_days'][0]} ~ {rep['stat_days'][1]} (원장 읽기 #{rep['read_id']}, {rep['window']})",
              f"- 통과 기준: t ≥ {rep['t_threshold']:.2f} (누적 시험 {rep['K_total']}회), 비용 2배 Sharpe > 0, "
              f"플러스 연도 {100 * rep['doc']['pass']['min_positive_year_share']:.0f}% 이상",
              f"- 판정: **{'기준 충족' if rep['passed'] else '미달'}**", ""]
    if not s:
        return "\n".join(lines + [f"자료 부족: {rep['result']['verdict'].get('reason', '')}", ""])
    lines += ["| t | Sharpe | 비용 2배 Sharpe | 연수익 | 연변동성 | 최대 낙폭 | 플러스 연도 | 연 회전율 | 연 비용 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
              f"| {s['t']:.2f} | {s['sharpe']:.2f} | {s['sharpe_x2']:.2f} | {100 * s['ann_ret']:.1f}% | "
              f"{100 * s['ann_vol']:.1f}% | {100 * s['max_drawdown']:.1f}% | {s['n_positive_years']}/{s['n_years']} | "
              f"{s['turnover_ann']:.1f} | {100 * s['cost_ann']:.2f}% |", "",
              "| 연도 | 수익 |", "|---|---:|"]
    lines += [f"| {y['year']} | {100 * y['ret']:.1f}% |" for y in s["years"]]
    lines += ["", "| 요인 (참고, 판정 대상 아님) | t | Sharpe |", "|---|---:|---:|"]
    lines += [f"| {k} | {v['t']:.2f} | {v['sharpe']:.2f} |" for k, v in rep["result"]["sleeves"].items()]
    lines += ["", f"- 스펙 해시: {rep['hash']}", f"- 자료 스냅샷: {rep['snapshot_id']}", f"- 코드: {rep['code_commit']}", ""]
    return "\n".join(lines)


def cmd_status(spec_id: str) -> int:
    doc = json.loads(spec_path(spec_id).read_text())
    led = ledger_for(doc["market"])
    sp = load(led, spec_id)
    reg = led.get_spec(f"{SPEC_NAME}_{sp['market']}", spec_id)
    print(json.dumps({"spec": spec_id, "hash_now": sp["hash"], "frozen": reg is not None,
                      "hash_registered": reg["sha256"] if reg else None, "K_total": sp["K_total"],
                      "t_threshold": sp["t_threshold"], "data_grade": data_grade(sp["market"]),
                      "reads": led.reads_for_spec(sp["market"], sp["hash"])}, indent=1, default=str))
    return EXIT_OK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.macro.run")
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
