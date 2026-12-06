"""Track C runner, evaluator version 3: one combined portfolio per entry (list ``US_P1``; ``lab/CANDIDATES.md`` §11).

An entry of kind ``combo`` holds 3-5 sleeves (simple GP-language keys) with fixed weights. Each sleeve is run with
the official ``run_backtest`` (``lab.candidates2.backtest_daily``: own book, own costs; no netting between sleeves,
i.e. never cheaper than one netted book) and the entry's daily return is ``sum_i w_i * net_i`` (fixed weights,
re-set daily). Statistics, verdict and the two delisting variants are those of ``lab.candidates2`` applied to the
combined series only; the sleeves are reported for information and are not judged.

Stages (us):
* ``prelim_long`` -- one validation read with ``include_selection`` (the ledger releases the panel through
  2020-12-31 and charges one validation read); statistics on 2012-01-01..2020-12-31 (nine years). Clean for this
  list because the extraction (``lab.search.simple``) loaded no row after 2011-12-31. Preliminary
  (survivors-only data).
* ``confirm`` -- the sealed window, only once the store grade is ``pit``. This is the judgment.

    python -m lab.candidates3 freeze --list US_P1
    python -m lab.candidates3 parity --list US_P1        # free: train days 2002-2011 only, panel cut at 2011-12-31
    python -m lab.candidates3 run --list US_P1 --stage prelim_long|confirm
    python -m lab.candidates3 status --list US_P1
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import inspect
import json
import logging
import math
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from lab import candidates2 as C2
from lab import ledger as L
from lab import stats

log = logging.getLogger(__name__)

REPO_ROOT = C2.REPO_ROOT
HASH_VERSION = 1
TRACK = "C"
_LIST_RE = re.compile(r"^US_P[0-9]+$")
EVALUATOR = "lab.candidates3"
SPEC_PREFIX = "track_c3_"
EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 2
PARITY_TOL = 0.10          # |t_official - train t| per sleeve on the train days (fasteval simplification only)
TRAIN_DAYS = ("2002-01-01", "2011-12-31")

CONSTANTS: dict = {
    "us": {
        **{k: v for k, v in C2.CONSTANTS["us"].items() if k not in ("stages",)},
        "combination": "daily sum of w_i * net_i over sleeves (fixed weights from the list); every sleeve its own "
                       "run_backtest book with its own costs (no netting); sleeves not judged",
        "min_sleeves": 3, "max_sleeves": 5,
        "stages": {
            "prelim_long": {"window": "validation", "stat_days": ["2012-01-01", "2020-12-31"],
                            "purpose": "track_c_prelim_long",
                            "meaning": "preliminary, 9 years the extraction never loaded (survivors-only data)"},
            "confirm": {"window": "sealed", "stat_days": "sealed window", "purpose": "track_c_confirm",
                        "meaning": "the judgment (needs grade pit)"},
        },
    },
}


class Refusal(C2.Refusal):
    pass


def list_path(list_id: str) -> Path:
    return REPO_ROOT / "lab" / f"CANDIDATES_{list_id}.json"


def evaluator_sources() -> dict[str, str]:
    src = {f"c2_{k}": v for k, v in C2.evaluator_sources().items()}
    src["candidates3"] = inspect.getsource(sys.modules[__name__])
    from lab.search import simple
    src["extraction"] = inspect.getsource(simple)
    return src


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def compute_list(led: L.Ledger, list_id: str) -> C2.FrozenList:
    if not _LIST_RE.match(list_id):
        raise Refusal(f"list id must look like US_P1, got {list_id!r}")
    market = "us"
    raw = list_path(list_id).read_bytes()
    doc = json.loads(raw)
    if doc.get("list") != list_id or doc.get("market") != market or doc.get("evaluator") != EVALUATOR:
        raise Refusal("list file 'list'/'market'/'evaluator' do not match")
    entries = doc["entries"]
    ids = [e["id"] for e in entries]
    if len(set(ids)) != len(ids) or not ids:
        raise Refusal("entry ids must be unique and non-empty")
    cons = CONSTANTS[market]
    for e in entries:
        if e.get("kind") != "combo" or e["universe"] not in cons["universes"]:
            raise Refusal(f"{e['id']}: kind must be combo with a known universe")
        sl = e["sleeves"]
        if not cons["min_sleeves"] <= len(sl) <= cons["max_sleeves"]:
            raise Refusal(f"{e['id']}: {len(sl)} sleeves")
        w = [float(s["weight"]) for s in sl]
        if any(x <= 0 for x in w) or abs(sum(w) - 1.0) > 1e-9:
            raise Refusal(f"{e['id']}: weights must be positive and sum to 1")
        for s in sl:
            C2._parse_entry({"id": e["id"], "kind": s["kind"], "key": s["key"]})
    c = led.counts(market)
    if not c["windows_frozen"]:
        raise Refusal("the us windows are not frozen")
    components = {"hash_version": HASH_VERSION, "list": list_id, "spec": f"{SPEC_PREFIX}{market}/{list_id}",
                  "list_file_sha256": _sha(raw),
                  "evaluator_sha256": {k: _sha(v.encode("utf-8")) for k, v in sorted(evaluator_sources().items())},
                  "constants_sha256": _sha(L.canonical_json(cons).encode("utf-8")),
                  "windows_sha256": c["windows_hash"]}
    list_hash = _sha(L.canonical_json(components).encode("utf-8"))
    K = len(entries)
    K_total = K + int(cons["K_prior"]) + int(doc.get("K_prior_lists", {}).get("K", 0))
    thr = float(stats.bonferroni_t(cons["alpha"], K_total))
    body = L.canonical_json({"spec": components["spec"], "list_hash": list_hash, "components": components,
                             "constants": cons, "entries": entries, "K": K, "K_total": K_total,
                             "t_threshold": thr, "list_file": f"lab/CANDIDATES_{list_id}.json"})
    return C2.FrozenList(list_id, market, doc, entries, components, list_hash, body, K, K_total, thr)


def verified_list(led: L.Ledger, list_id: str) -> C2.FrozenList:
    fl = compute_list(led, list_id)
    reg = led.get_spec(f"{SPEC_PREFIX}us", list_id)
    if reg is None:
        raise Refusal(f"list {list_id} is not frozen")
    if reg["sha256"] != fl.list_hash:
        old = json.loads(reg["body"])["components"]
        diff = [k for k in sorted(set(old) | set(fl.components)) if old.get(k) != fl.components.get(k)]
        raise Refusal(f"list {list_id} changed since it was frozen; changed components: {diff}")
    return fl


# ------------------------------------------------------------------------------------------------ evaluation
def sleeve_daily(panel, g0: int, universe_name: str, sleeve: dict, cache: dict) -> dict:
    """One sleeve with the official accounting: days, net, net_x2, cost, turnover (or a wipe-out record)."""
    cons = CONSTANTS["us"]
    pe = C2._parse_entry({"id": "s", "kind": sleeve["kind"], "key": sleeve["key"]})
    refresh = cons["universes"][universe_name]["refresh_rows"]
    k = C2.phase_trim(g0, pe["rb"], refresh)
    ck = (k, universe_name)
    if ck not in cache:
        p = C2._trim_rows(panel, k, "us")
        uni = C2.build_universe(universe_name, p, "us")
        hedge = C2.hedge_returns(p, "us")
        first = int(np.argmax(uni.any(axis=1)))
        cols = np.flatnonzero(uni[first:].any(axis=0))
        cache[ck] = {"panel": p, "uni": uni, "hedge": hedge, "cols": cols, "feats": {}}
    c = cache[ck]
    need = set(pe["leaves"]) - set(c["feats"])
    if need:
        c["feats"].update(C2.features_for("us", c["panel"], c["uni"], c["hedge"], c["cols"], need))
    sig = C2.entry_signal({"kind": sleeve["kind"]}, pe, c["panel"], c["uni"], c["feats"], c["cols"])
    out = {"phase_trim_rows": k}
    for cm in cons["cost_mults"]:
        try:
            out[cm] = C2.backtest_daily("us", c["panel"], sig, c["uni"], c["hedge"], pe, cm)
        except Exception as exc:
            if "wiped out" not in str(exc):
                raise
            out.setdefault("wiped", {})[cm] = str(exc)[:200]
    return out


def combine(runs: list[dict], weights: list[float], span: tuple[str, str]):
    """Weighted daily series on the common days inside ``span``: (days, net, net2, cost, turnover)."""
    a, b = np.datetime64(span[0], "D"), np.datetime64(span[1], "D")
    sets = []
    for r in runs:
        d = r[1.0][0]
        sets.append(set(d[(d >= a) & (d <= b)].tolist()))
    common = np.array(sorted(set.intersection(*sets)), dtype="datetime64[D]")
    net = np.zeros(common.size)
    net2 = np.zeros(common.size)
    cost = np.zeros(common.size)
    turn = np.zeros(common.size)
    for r, w in zip(runs, weights):
        d1, n1, _, c1, t1 = r[1.0]
        idx = np.searchsorted(d1, common)
        net += w * n1[idx]
        cost += w * c1[idx]
        turn += w * t1[idx]
        if 2.0 in r:
            d2, n2 = r[2.0][0], r[2.0][1]
            net2 += w * n2[np.searchsorted(d2, common)]
        else:
            net2[:] = np.nan
    return common, net, net2, cost, turn


def evaluate(fl: C2.FrozenList, panel, g0: int, span: tuple[str, str]) -> dict:
    out = {}
    for e in fl.entries:
        cache: dict = {}
        t0 = time.time()
        runs = [sleeve_daily(panel, g0, e["universe"], s, cache) for s in e["sleeves"]]
        weights = [float(s["weight"]) for s in e["sleeves"]]
        res = {"id": e["id"], "name": e.get("name"), "universe": e["universe"],
               "sleeves": [{"key": s["key"], "weight": float(s["weight"]), "phase_trim_rows": r["phase_trim_rows"],
                            "wiped_out": r.get("wiped")} for s, r in zip(e["sleeves"], runs)]}
        if any(1.0 in r.get("wiped", {}) for r in runs):
            res["stat"] = None
            res["verdict"] = {"passed": False, "checks": {}, "reason": "a sleeve wiped out (NAV <= 0) at cost x1"}
            out[e["id"]] = res
            continue
        days, net, net2, cost, turn = combine(runs, weights, span)
        if days.size < 20:
            res["stat"] = None
            res["verdict"] = {"passed": False, "checks": {}, "reason": "fewer than 20 days"}
            out[e["id"]] = res
            continue
        s = C2.summarize("us", days, net, net2, cost, turn)
        s["turnover_annual"] = float(np.mean(turn) * CONSTANTS["us"]["periods_per_year"])
        res["stat"] = s
        res["verdict"] = C2.verdict(s, fl.t_threshold, "us")
        if any(2.0 in r.get("wiped", {}) for r in runs):
            res["verdict"]["passed"] = False
            res["verdict"]["checks"]["stress_sharpe_positive"] = False
        for si, r in zip(res["sleeves"], runs):
            d1, n1, _, c1, t1 = r[1.0]
            m = (d1 >= np.datetime64(span[0], "D")) & (d1 <= np.datetime64(span[1], "D"))
            if m.sum() > 10:
                si["info"] = {"t": float(stats.t_stat(n1[m], nw_lags=5)),
                              "sharpe": float(np.mean(n1[m]) / np.std(n1[m], ddof=1) * math.sqrt(252))}
        res["correlation"] = np.corrcoef(np.vstack([r[1.0][1][np.searchsorted(r[1.0][0], days)]
                                                    for r in runs])).round(4).tolist()
        res["seconds"] = round(time.time() - t0, 1)
        res["_daily"] = {"days": days, "net": net, "net_x2": net2}
        out[e["id"]] = res
    return out


def from_anchor(panel, anchor: str, g0: int):
    """Drop the rows before the list's anchor (2026-11-29, US_P3: the include_selection slice starts at the store's
    first row, 1980, and the 41-year panel ran the US_P2 run out of memory). The extraction and the parity
    pre-flight start at the anchor too, so this is the same history; ``g0`` becomes 0 (phase-aligned)."""
    d = np.asarray(panel.dates).astype("datetime64[D]")
    a = np.datetime64(anchor, "D")
    if d[0] >= a:
        return panel, g0
    k = int(np.searchsorted(d, a))
    if k >= d.size or d[k] != a:
        raise Refusal(f"anchor {anchor} is not a row of the panel")
    fields = ("close", "open", "high", "low", "volume", "ret", "mcap", "tradable")
    # copies, so the 1980-start slice can be freed
    return dataclasses.replace(panel, dates=panel.dates[k:].copy(), meta=dict(panel.meta),
                               **{f: getattr(panel, f)[k:].copy() for f in fields}), 0


def _with_zero(res: dict, alt: dict) -> None:
    for i, r in res.items():
        a_ = alt[i]
        r["delist_zero"] = {k: a_.get(k) for k in ("stat", "verdict")}
        ok0 = bool(a_.get("verdict", {}).get("passed"))
        r["verdict"]["passed_delist_panel"] = bool(r["verdict"]["passed"])
        r["verdict"]["passed_delist_zero"] = ok0
        r["verdict"]["passed"] = bool(r["verdict"]["passed"]) and ok0


# ------------------------------------------------------------------------------------------------- commands
def cmd_freeze(list_id: str) -> int:
    io = C2.market_io("us")
    led = io["ledger"]
    fl = compute_list(led, list_id)
    reg = led.get_spec(f"{SPEC_PREFIX}us", list_id)
    if reg is not None:
        if reg["sha256"] == fl.list_hash:
            print(f"{list_id} already frozen: {fl.list_hash}")
            return EXIT_OK
        raise Refusal(f"{list_id} already frozen with other content; a changed list needs a new id")
    led.register_spec(f"{SPEC_PREFIX}us", list_id, fl.list_hash, fl.body)
    print(f"{list_id} frozen: K={fl.K} K_total={fl.K_total} t>={fl.t_threshold:.4f}\n{fl.list_hash}")
    return EXIT_OK


def cmd_parity(list_id: str) -> int:
    """Free pre-flight on the train days with the panel cut at 2011-12-31: each sleeve's official t must be within
    PARITY_TOL of the extraction's train t (no read, no row after 2011)."""
    from lab.search.simple import _cut
    io = C2.market_io("us")
    fl = compute_list(io["ledger"], list_id)
    if io["verify_manifest"]():
        raise Refusal("store differs from its manifest")
    full = io["build_panel"]()
    sel = io["ledger"].selection_panel(full, "us")
    del full
    p, _ = _cut(sel, np.zeros(sel.T), TRAIN_DAYS[1])
    del sel
    g0 = -C2.anchor_index(np.asarray(p.dates), fl.doc["anchor"], "us")
    p, g0 = from_anchor(p, fl.doc["anchor"], g0)
    rows = []
    for e in fl.entries:
        cache: dict = {}
        for s in e["sleeves"]:
            r = sleeve_daily(p, g0, e["universe"], s, cache)
            d, n = r[1.0][0], r[1.0][1]
            m = (d >= np.datetime64(TRAIN_DAYS[0], "D")) & (d <= np.datetime64(TRAIN_DAYS[1], "D"))
            t = float(stats.t_stat(n[m], nw_lags=5))
            rows.append({"id": e["id"], "key": s["key"], "train_t_extraction": s["train_t"], "t_official": t,
                         "diff": t - s["train_t"], "ok": bool(abs(t - s["train_t"]) <= PARITY_TOL)})
            print(json.dumps(rows[-1]))
    rep = {"list": list_id, "list_hash": fl.list_hash, "snapshot_id": str(p.snapshot_id), "tolerance": PARITY_TOL,
           "train_days": list(TRAIN_DAYS), "rows": rows, "all_ok": all(r["ok"] for r in rows),
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    path = io["report_dir"] / f"track_c_{list_id}_parity.json"
    path.write_text(json.dumps(C2._clean(rep), indent=1), encoding="utf-8")
    print(f"parity {'OK' if rep['all_ok'] else 'FAILED'}: {path}")
    return EXIT_OK if rep["all_ok"] else EXIT_REFUSED


def cmd_run(list_id: str, stage: str) -> int:
    io = C2.market_io("us")
    led = io["ledger"]
    fl = verified_list(led, list_id)
    st = CONSTANTS["us"]["stages"].get(stage)
    if st is None:
        raise Refusal(f"stage {stage!r} is not defined")
    prev = [r for r in led.reads_for_spec("us", fl.list_hash, st["window"]) if r["purpose"] == st["purpose"]]
    if prev:
        r = prev[0]
        if r["closed_ts"] is None:
            raise Refusal(f"the {stage} read {r['id']} was charged at {r['ts']} and never closed; a stage runs once")
        print(f"stage {stage} already ran (read {r['id']}); not re-run")
        return EXIT_OK
    par = io["report_dir"] / f"track_c_{list_id}_parity.json"
    if not par.exists() or json.loads(par.read_text())["list_hash"] != fl.list_hash \
            or not json.loads(par.read_text())["all_ok"]:
        raise Refusal("run 'parity' first: it must pass for this list hash (free, no read)")
    if io["verify_manifest"]():
        raise Refusal("store differs from its manifest")
    manifest = io["read_manifest"]()
    commit, dirty = C2.git_commit()
    if dirty:
        raise Refusal("lab/ has uncommitted changes; commit first")
    full = io["build_panel"]()
    if str(full.snapshot_id) != manifest["snapshot_id"]:
        raise Refusal("panel snapshot differs from the manifest")
    a_idx = C2.anchor_index(np.asarray(full.dates), fl.doc["anchor"], "us")
    full_dates = np.asarray(full.dates)
    token = None
    try:
        if st["window"] == "validation":
            token = led.authorize_read("us", "validation", fl.list_hash, st["purpose"])
            ws = led.window_slice(full, "us", "validation", token, include_selection=True)
            stat = tuple(st["stat_days"])
        else:
            clusters = [f"{list_id}:{e['id']}" for e in fl.entries]
            token = led.authorize_read("us", "sealed", fl.list_hash, st["purpose"], clusters=clusters)
            ws = led.window_slice(full, "us", "sealed", token, warmup_days=L.MAX_WARMUP_DAYS)
            stat = (str(ws.eval_start), str(ws.eval_end))
        g0 = int(np.searchsorted(full_dates, ws.panel.dates[0])) - a_idx
        del full
        panel, g0 = from_anchor(ws.panel, fl.doc["anchor"], g0)
        ws_meta = {"window": ws.window, "slice": {"warmup_start": str(ws.warmup_start),
                                                  "eval_start": str(ws.eval_start), "eval_end": str(ws.eval_end),
                                                  "include_selection": ws.include_selection}}
        del ws
        gc.collect()
        res = evaluate(fl, panel, g0, stat)
        gc.collect()
        zp = C2.delist_zero(panel)
        alt = evaluate(fl, zp, g0, stat)
        del zp
        _with_zero(res, alt)
        for e in fl.entries:
            led.record_trials("us", TRACK, e["id"], fl.list_hash, 1, window="selection",
                              note=f"stage={stage} read={token.id} list={list_id} stat={stat[0]}..{stat[1]}")
        passed_ids = sorted(i for i, r in res.items() if r.get("verdict", {}).get("passed"))
        rep = {"stage": stage, "meaning": st["meaning"], "market": "us", "list": list_id,
               "panel_first_day": str(panel.dates[0]),
               "list_hash": fl.list_hash, "read_id": token.id, **ws_meta,
               "stat_days": list(stat), "data_grade": io["grade"], "snapshot_id": manifest["snapshot_id"],
               "code_commit": commit, "K": fl.K, "K_total": fl.K_total, "t_threshold": fl.t_threshold,
               "passed_ids": passed_ids, "entries": res, "constants": CONSTANTS["us"]}
        led.record_result(token, C2._clean(rep), bool(passed_ids), code_commit=commit,
                          snapshot_id=manifest["snapshot_id"])
    except Exception:
        traceback.print_exc()
        print("ERROR " + (f"after read {token.id} was charged; it stays recorded" if token else "before any read"),
              file=sys.stderr)
        return EXIT_ERROR
    base = io["report_dir"] / f"track_c_{list_id}_{stage}_{manifest['snapshot_id'][:8]}"
    base.with_suffix(".json").write_text(json.dumps(C2._clean(rep), indent=1), encoding="utf-8")
    np.savez(base.with_name(base.name + "_daily.npz"),
             **{f"{i}__{k}": (v.astype(str) if k == "days" else v) for i, r in res.items()
                for k, v in r.get("_daily", {}).items()})
    base.with_suffix(".md").write_text(render(rep, fl), encoding="utf-8")
    print(f"stage {stage}: passed {passed_ids or 'none'} (t>={fl.t_threshold:.2f}); report {base.with_suffix('.md')}")
    return EXIT_OK


def render(rep: dict, fl: C2.FrozenList) -> str:
    lines = [f"# Track C {rep['stage']} 결과: {rep['list']} (us, 결합 포트폴리오)", ""]
    if rep["data_grade"] != "pit":
        lines.append(f"> **{C2.SURVIVORS_BANNER}.**")
    lines += ["", f"- 통계 구간: {rep['stat_days'][0]} ~ {rep['stat_days'][1]} (원장 읽기 #{rep['read_id']}, "
              f"{rep['window']})",
              f"- 후보 수 K={rep['K']}, 누적 K={rep['K_total']} → 통과 기준 t ≥ {rep['t_threshold']:.2f}, 비용 2배 "
              "Sharpe > 0, 플러스 연도 60% 이상, 상장폐지 -30%·0% 둘 다",
              f"- 기준을 넘은 후보: {', '.join(rep['passed_ids']) or '없음'}", ""]
    for e in fl.entries:
        r = rep["entries"][e["id"]]
        lines.append(f"## {e['id']} — {e.get('name', '')}")
        lines.append("")
        for lab_, s, v in (("상장폐지 -30%", r.get("stat"), r["verdict"]),
                           ("상장폐지 0%", (r.get("delist_zero") or {}).get("stat"),
                            (r.get("delist_zero") or {}).get("verdict") or {})):
            if not s:
                lines.append(f"- {lab_}: 자료 없음 ({v.get('reason', '')})")
                continue
            lines.append(f"- {lab_}: t {s['t']:.2f} · Sharpe {s['sharpe']:.2f} · 비용2배 Sharpe "
                         f"{s['sharpe_x2']:.2f} · 연수익 {100 * s['ann_ret']:.1f}% · 연변동성 {100 * s['ann_vol']:.1f}% · "
                         f"플러스 연도 {s['n_positive_periods']}/{s['n_periods']} · 연 회전율 "
                         f"{s.get('turnover_annual', float('nan')):.1f} · {'충족' if v.get('passed') else '미달'}")
        lines.append(f"- 최종: {'기준 충족(예비)' if r['verdict']['passed'] else '미달'}")
        if r.get("stat"):
            lines += ["", "| 연도 | 수익 |", "|---|---:|"]
            lines += [f"| {p['period']} | {100 * p['cum_ret']:.1f}% |" for p in r["stat"]["periods"]]
        lines += ["", "| 구성 팩터 | 비중 | (참고) t | (참고) Sharpe |", "|---|---:|---:|---:|"]
        for s in r["sleeves"]:
            i = s.get("info") or {}
            lines.append(f"| `{s['key']}` | {s['weight']:.3f} | {i.get('t', float('nan')):.2f} | "
                         f"{i.get('sharpe', float('nan')):.2f} |")
        lines.append("")
    lines += ["## 기록용 번호", "", f"- 목록 해시: {rep['list_hash']}", f"- 자료 스냅샷: {rep['snapshot_id']}",
              f"- 코드: {rep['code_commit']}", ""]
    return "\n".join(lines)


def cmd_status(list_id: str) -> int:
    io = C2.market_io("us")
    fl = compute_list(io["ledger"], list_id)
    reg = io["ledger"].get_spec(f"{SPEC_PREFIX}us", list_id)
    print(json.dumps({"list": list_id, "hash_now": fl.list_hash, "frozen": reg is not None,
                      "hash_registered": reg["sha256"] if reg else None, "K": fl.K, "K_total": fl.K_total,
                      "t_threshold": fl.t_threshold, "reads": io["ledger"].reads_for_spec("us", fl.list_hash)},
                     indent=1, default=str))
    return EXIT_OK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.candidates3")
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("freeze", "parity", "status"):
        sp.add_parser(name).add_argument("--list", required=True)
    r = sp.add_parser("run")
    r.add_argument("--list", required=True)
    r.add_argument("--stage", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if a.cmd == "freeze":
            return cmd_freeze(a.list)
        if a.cmd == "parity":
            return cmd_parity(a.list)
        if a.cmd == "status":
            return cmd_status(a.list)
        return cmd_run(a.list, a.stage)
    except C2.Refusal as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
