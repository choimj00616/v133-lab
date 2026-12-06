"""Lab dashboard: what the server is doing right now and the concrete results so far (read-only, Korean UI).

    python -m lab.ops.dashboard --port 8080   # serves :8080 since 2026-11-28 (old dashboard moved to 127.0.0.1:8081)

Every source is read-only: status/report files, the ledger and the old system's mh_v2 paper ledger through SQLite
``mode=ro``, ``systemctl is-active/show``, the comms board file. Nothing here reads a validation or sealed window or
computes a return on one: forward-record performance appears only through the recorded weekly watch files. A
background thread rebuilds the state every 15 s; requests are served from that snapshot. HTTP basic auth on every
path except ``/healthz`` (credentials in ``/opt/v133_lab/secrets/dashboard.env``: ``DASH_USER``, ``DASH_PASS``).
"""
from __future__ import annotations

import argparse
import base64
import glob
import hmac
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import traceback
from datetime import datetime, timezone, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LAB = Path("/opt/v133_lab")
REPO = LAB / "repo"
DATA = LAB / "lab_data"
CDATA = LAB / "lab_data_crypto"
FWD = LAB / "lab_data_crypto_fwd"
EVO = Path("/opt/v133_evo")
KST = timezone(timedelta(hours=9))
PAGE = Path(__file__).with_name("dashboard_page.html")
STATIC = Path(__file__).with_name("static")
SIGNALS = Path("/opt/v133_lab/lab_data_crypto_fwd/signals")
SID_RE = re.compile(r"^[A-Za-z0-9_\-#.]{1,60}$")
CTYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css",
          ".json": "application/json; charset=utf-8", ".txt": "text/plain; charset=utf-8", ".md": "text/plain; charset=utf-8",
          ".png": "image/png", ".svg": "image/svg+xml"}
COINS: dict = {"coins": [], "updated": None}
SECRETS = LAB / "secrets" / "dashboard.env"

MARKETS = [  # (market, label, family, data dir, propose-only)
    ("crypto_e2", "코인 상위 100 · 진화 v2 (OI·프리미엄)", "G3E", CDATA, True),
    ("crypto", "코인 상위 50", "G3", CDATA, False),
    ("crypto_wide", "코인 상위 100", "G3W", CDATA, False),
    ("crypto_xwide", "코인 상위 200", "G3X", CDATA, True),
    ("us_wide", "미국 상위 1,000 (중지, 미국 보류)", "G3UW", DATA, True),
    ("us_long", "미국 상위 300 장기 (중지)", "G3L", DATA, False),
]
LAB_UNITS = ["v133-lab-gp2@crypto_e2", "v133-lab-gp@crypto", "v133-lab-gp@crypto_wide", "v133-lab-gp@crypto_xwide",
             "v133-lab-watchdog.timer", "v133-lab-bybit-fwd.timer", "v133-lab-forward-record.timer",
             "v133-lab-forward-monitor.timer", "v133-lab-c2-CR_C3.timer", "v133-lab-signals.timer",
             "v133-lab-dashboard"]
UNIT_LABEL = {"v133-lab-gp2@crypto_e2": "탐색: 코인 진화 v2 (G3E)", "v133-lab-gp@us_wide": "탐색: 미국 상위 1,000", "v133-lab-gp@crypto": "탐색: 코인 상위 50",
              "v133-lab-gp@crypto_wide": "탐색: 코인 상위 100", "v133-lab-gp@crypto_xwide": "탐색: 코인 상위 200",
              "v133-lab-watchdog.timer": "감시 (15분)", "v133-lab-bybit-fwd.timer": "Bybit 수집 (매시 :25)",
              "v133-lab-forward-record.timer": "전진 결정 기록 (금)", "v133-lab-forward-monitor.timer": "전진 관찰 (금)",
              "v133-lab-c2-US_C2.timer": "미국 후보 추출 US_C2", "v133-lab-c2-CR_C3.timer": "코인 후보 추출 CR_C3",
              "v133-lab-signals.timer": "차트 신호 계산 (매시 :45)", "v133-lab-dashboard": "대시보드"}
EVO_UNITS = ["v133-evo-dashboard", "v133-evo-comms", "v133-evo-mh-paper-v2-1d.timer", "v133-evo-mh-paper-v2-4h.timer",
             "v133-evo-mh-histfetch.timer", "v133-evo-backup.timer"]
GEN_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ INFO gen (\d+): (\d+) evaluated, best fit ([-\d.]+), "
                    r"best test t ([-\w.]+), critical \(test\) ([-\w.]+), (\d+)/h")


# ------------------------------------------------------------------------------------------------ helpers
def clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def rjson(p: Path):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def ro(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def sh(args: list[str], timeout: int = 10) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


def tail_lines(p: Path, n_bytes: int = 400_000) -> list[str]:
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - n_bytes))
            return f.read().decode("utf-8", "replace").splitlines()[1:]
    except Exception:
        return []


def fnum(s: str):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------- collectors
def c_services() -> dict:
    units = LAB_UNITS + EVO_UNITS
    act = sh(["systemctl", "is-active", *units]).splitlines()
    out = []
    for u, a in zip(units, act + ["?"] * (len(units) - len(act))):
        row = {"unit": u, "label": UNIT_LABEL.get(u, u), "active": a.strip(), "lab": u.startswith("v133-lab")}
        if u.endswith(".timer"):
            kv = dict(x.split("=", 1) for x in sh(["systemctl", "show", "-p", "NextElapseUSecRealtime",
                                                    "-p", "LastTriggerUSec", u]).splitlines() if "=" in x)
            row["next"] = kv.get("NextElapseUSecRealtime") or ""
            row["last"] = kv.get("LastTriggerUSec") or ""
        out.append(row)
    return {"units": out}


def c_machine() -> dict:
    la = os.getloadavg()
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        mem[k] = int(v.split()[0]) * 1024
    du = shutil.disk_usage("/opt")
    up = float(Path("/proc/uptime").read_text().split()[0])
    return {"load": la, "ncpu": os.cpu_count(), "mem_total": mem.get("MemTotal"), "mem_avail": mem.get("MemAvailable"),
            "disk_total": du.total, "disk_used": du.used, "uptime_days": up / 86400}


def c_search() -> dict:
    out = []
    for m, label, fam, d, propose in MARKETS:
        st = rjson(d / "search" / f"status_{m}.json") or {}
        series = []
        for line in tail_lines(LAB / "logs" / f"gp_{m}.log"):
            g = GEN_RE.match(line)
            if g:
                series.append([g.group(1), int(g.group(2)), int(g.group(3)), fnum(g.group(5)), fnum(g.group(6)),
                               int(g.group(7))])
        if len(series) > 240:
            step = len(series) / 240
            series = [series[int(i * step)] for i in range(240)] + [series[-1]]
        run_id = st.get("run_id")
        top = []
        if run_id:
            rs = rjson(d / "search" / "runs" / run_id / "state.json") or {}
            for row in (rs.get("top_test") or [])[:8]:
                k, t, s2, py = (list(row) + [None] * 4)[:4]
                top.append({"key": k, "t_test": t, "sr_x2_test": s2, "pos_years": py})
        upd = st.get("updated")
        age = None
        if upd:
            try:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(upd)).total_seconds() / 60
            except Exception:
                pass
        out.append({"market": m, "label": label, "family": fam, "propose_only": propose, "run_id": run_id,
                    "gen": st.get("gen"), "n_evaluated": st.get("n_evaluated"), "rate": st.get("evals_per_hour"),
                    "best_t_test": st.get("best_t_test"), "best_t_test_key": st.get("best_t_test_key"),
                    "critical_t": st.get("critical_t"), "n_screen_pass": st.get("n_screen_pass"),
                    "rss_mb": st.get("rss_mb"), "age_min": age, "series": series, "top": top})
    return {"markets": out}


def c_ledger() -> dict:
    con = ro(DATA / "lab_ledger.sqlite")
    try:
        trials = [dict(r) for r in con.execute("SELECT market, track, family, SUM(n_evals) n, COUNT(*) rows "
                                               "FROM trials GROUP BY market, track, family ORDER BY market, n DESC")]
        reads = [dict(r) for r in con.execute('SELECT id, ts, market, "window" AS win, purpose, released_ts, closed_ts, '
                                              "passed, spec_hash FROM reads ORDER BY id")]
        specs = [dict(r) for r in con.execute("SELECT name, version, sha256, ts FROM specs WHERE name LIKE 'track_%' "
                                              "OR name LIKE 'monitor_%' ORDER BY ts")]
    finally:
        con.close()
    win = json.loads((REPO / "lab" / "windows.json").read_text())["markets"]
    q = f"{datetime.now(timezone.utc).year}Q{(datetime.now(timezone.utc).month - 1) // 3 + 1}"
    budgets = {}
    for m, w in win.items():
        b = w["budgets"]
        rv = [r for r in reads if r["market"] == m and r["win"] == "validation"]
        rs = [r for r in reads if r["market"] == m and r["win"] == "sealed"]
        budgets[m] = {"windows": {k: w[k] for k in ("selection", "validation", "sealed")},
                      "validation_left_quarter": b["validation_per_quarter"] - sum(1 for r in rv if r["ts"][:4] == q[:4]
                                                                                    and _quarter(r["ts"]) == q),
                      "validation_left_life": b["validation_lifetime"] - len(rv),
                      "sealed_left": b["sealed_lifetime"] - len(rs)}
    return {"trials": trials, "reads": reads, "specs": specs, "budgets": budgets,
            "totals": {m: sum(t["n"] for t in trials if t["market"] == m) for m in win}}


def _quarter(ts: str) -> str:
    d = datetime.fromisoformat(ts)
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def c_track_c() -> dict:
    lists = []
    reports = sorted(glob.glob(str(DATA / "reports" / "track_c_*_*.json")))
    for p in sorted(glob.glob(str(REPO / "lab" / "CANDIDATES_*.json"))):
        doc = rjson(Path(p)) or {}
        lid = doc.get("list")
        stages = []
        for rp in reports:
            name = Path(rp).name
            if not name.startswith(f"track_c_{lid}_") or name.endswith("_parity.json"):
                continue
            r = rjson(Path(rp)) or {}
            ents = {}
            for eid, e in (r.get("entries") or {}).items():
                s = e.get("stat") or {}
                ents[eid] = {"t": s.get("t"), "sharpe": s.get("sharpe"), "sharpe_x2": s.get("sharpe_x2"),
                             "ann_ret": s.get("ann_ret"), "pos": s.get("n_positive_periods"), "nper": s.get("n_periods"),
                             "periods": [[x["period"], x["cum_ret"]] for x in s.get("periods") or []],
                             "passed": (e.get("verdict") or {}).get("passed"),
                             "wiped": bool((e.get("wiped_out") or {}).get("1.0"))}
            stages.append({"stage": r.get("stage"), "stat_days": r.get("stat_days"), "read_id": r.get("read_id"),
                           "threshold": r.get("t_threshold"), "K_total": r.get("K_total"),
                           "reference_only": r.get("reference_only"), "grade": r.get("data_grade"), "entries": ents})
        par = rjson(DATA / "reports" / f"track_c_{lid}_parity.json")
        lists.append({"list": lid, "market": doc.get("market"), "evaluator": doc.get("evaluator", "lab.candidates"),
                      "entries": [{k: e.get(k) for k in ("id", "key", "universe", "source_run", "gate_t", "gate_days")}
                                  for e in doc.get("entries", [])],
                      "K_prior": (doc.get("K_prior_lists") or {}).get("K", 0), "stages": stages,
                      "parity_ok": (par or {}).get("all_ok"), "note": doc.get("note")})
    for l in lists:                       # a list named in a later list's K_prior_lists is superseded by it
        for o in lists:
            if o is not l and any(str(x).startswith(f"{l['list']} ") for x in (rjson(REPO / "lab" / f"CANDIDATES_{o['list']}.json") or {}).get("K_prior_lists", {}).get("lists", [])) \
                    and o["market"] == l["market"] and set(e["key"] for e in o["entries"]) == set(e["key"] for e in l["entries"]):
                l["superseded_by"] = o["list"]
    return {"lists": lists}


def c_track_a() -> dict:
    out = []
    for p in sorted(glob.glob(str(DATA / "reports" / "track_a_*_prelim_*.json"))):
        r = rjson(Path(p)) or {}
        hy = []
        for hid, h in (r.get("hypotheses") or {}).items():
            lh = h.get("lh") or {}
            hy.append({"id": hid, "name": h.get("name"), "t": lh.get("t"), "sharpe": lh.get("sharpe"),
                       "passed": (h.get("verdict") or {}).get("passed")})
        hy.sort(key=lambda x: -(x["t"] if x["t"] is not None else -99))
        out.append({"list": r.get("list"), "threshold": r.get("t_threshold"), "K_total": r.get("K_total", r.get("K")),
                    "eval": [r.get("eval_start"), r.get("eval_end")], "n": len(hy),
                    "n_pass": len(r.get("passed_ids") or []), "top": hy[:5]})
    return {"lists": out}


def c_forward() -> dict:
    rec = {}
    for name in ("decisions", "rehearsal"):
        p = FWD / "record" / f"{name}.jsonl"
        last = {}
        n = 0
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                d = json.loads(line)
                n += 1
                last[(d["list"], d["entry"])] = d
        rows = []
        for (lid, eid), d in sorted(last.items()):
            w = d.get("weights") or {}
            longs = sorted(((k.split(":")[-1], v) for k, v in w.items() if v > 0), key=lambda x: -x[1])
            shorts = sorted(((k.split(":")[-1], v) for k, v in w.items() if v < 0), key=lambda x: x[1])
            rows.append({"list": lid, "entry": eid, "decision_ts": d["decision_ts"], "n_long": len(longs),
                         "n_short": len(shorts), "longs": [a for a, _ in longs[:12]], "shorts": [a for a, _ in shorts[:12]],
                         "late": d.get("late"), "hash": d.get("hash", "")[:12]})
        rec[name] = {"n_lines": n, "last": rows}
    col = rjson(FWD / "raw" / "collector_status.json") or {}
    watches = []
    for p in sorted(glob.glob(str(FWD / "monitor" / "watch_*.json")))[-12:]:
        w = rjson(Path(p)) or {}
        watches.append({"file": Path(p).name, "stat": w.get("stat"), "rows": w.get("rows")})
    return {"record": rec, "watches": watches, "sealed_start": "2026-12-16T00:00:00+00:00",
            "judgment": "2027-12-16", "collector": {k: col.get(k) for k in ("n_registry", "n_listed_now",
                                                                           "n_delisted_seen", "n_failed",
                                                                           "finished_ms", "n_new_bars")}}


def c_old_paper() -> dict:
    p = EVO / "db" / "mh_v2.sqlite"
    con = ro(p)
    try:
        prom = {r["key"]: dict(r) for r in con.execute(
            "SELECT key, lane, kind, sr, ho_sr, ho_ret, gated_ts, paper_since, substr(descr,1,90) descr FROM genomes "
            "WHERE status='promoted'")}
        rows = con.execute("SELECT key, ts, net FROM paper WHERE key IN (SELECT key FROM genomes WHERE "
                           "status='promoted') ORDER BY ts").fetchall()
    finally:
        con.close()
    books, curve = {}, {}
    for r in rows:
        b = books.setdefault(r["key"], {"cum": 1.0, "n": 0, "last": 0})
        b["cum"] *= 1.0 + (r["net"] or 0.0)
        b["n"] += 1
        b["last"] = r["ts"]
        lane = prom[r["key"]]["lane"]
        curve.setdefault(lane, {}).setdefault(r["ts"], []).append(r["net"] or 0.0)
    lanes = {}
    for lane in sorted({v["lane"] for v in prom.values()}):
        ks = [k for k, v in prom.items() if v["lane"] == lane]
        cums = [books[k]["cum"] - 1 for k in ks if k in books]
        eq, c = [], 1.0
        for ts in sorted(curve.get(lane, {})):
            x = curve[lane][ts]
            c *= 1.0 + sum(x) / len(x)
            eq.append([ts, c - 1, len(x)])
        tab = sorted(({"key8": k[:8], "cum": books[k]["cum"] - 1, "n": books[k]["n"], "ho_sr": prom[k]["ho_sr"],
                       "descr": prom[k]["descr"]} for k in ks if k in books), key=lambda x: -x["cum"])
        lanes[lane] = {"n_books": len(ks), "n_with_paper": len(cums),
                       "mean_cum": (sum(cums) / len(cums)) if cums else None,
                       "pos_share": (sum(1 for x in cums if x > 0) / len(cums)) if cums else None,
                       "curve": eq[-400:], "best": tab[:5], "worst": tab[-5:][::-1]}
    return {"lanes": lanes, "source": str(p)}


def c_feed() -> dict:
    posts = []
    for line in tail_lines(EVO / "comms" / "board.jsonl", 200_000)[-40:]:
        try:
            d = json.loads(line)
            posts.append({k: d.get(k) for k in ("id", "ts", "author", "kind", "text")})
        except Exception:
            pass
    wd = rjson(LAB / "logs" / "watchdog_status.json") or {}
    res = [l for l in (LAB / "docs" / "RESUME.md").read_text(encoding="utf-8").splitlines()[-400:]
           if l.startswith("- ") or l.startswith("## ")][-14:]
    return {"posts": posts[::-1], "watchdog": {"checked": wd.get("checked"), "problems": wd.get("problems")},
            "resume": res}


COLLECTORS = {"services": c_services, "machine": c_machine, "search": c_search, "ledger": c_ledger,
              "track_c": c_track_c, "track_a": c_track_a, "forward": c_forward, "old_paper": c_old_paper,
              "feed": c_feed}
STATE: dict = {"built": None}
LOCK = threading.Lock()


def build() -> dict:
    st = {"built": datetime.now(KST).isoformat(timespec="seconds"), "errors": {}}
    for k, fn in COLLECTORS.items():
        t0 = time.time()
        try:
            st[k] = fn()
        except Exception as exc:  # one broken source never takes the page down
            st[k] = None
            st["errors"][k] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        st.setdefault("timing", {})[k] = round(time.time() - t0, 3)
    return clean(st)


def loop(period: float) -> None:
    global STATE
    while True:
        s = build()
        with LOCK:
            STATE = s
        time.sleep(period)


# ------------------------------------------------------------------------------------------------ server
def creds() -> tuple[str, str]:
    kv = dict(l.split("=", 1) for l in SECRETS.read_text().splitlines() if "=" in l)
    return kv["DASH_USER"].strip(), kv["DASH_PASS"].strip()


def strategies_doc() -> dict:
    out, cur = [], None
    for p in sorted(SIGNALS.glob("*.json")):
        if p.name in ("registry.json", "strategies.json"):
            continue
        d = rjson(p)
        if not d:
            continue
        last = (d.get("decisions") or [None])[-1]
        status = ""
        if d.get("kind") == "frozen":
            status = "고정 후보 · 2026-12-16~2027-12-15 전진 기록으로 판정"
            if d.get("list") == "CR_C2":
                ref = rjson(DATA / "reports" / "track_c_CR_C2_reference_49dfde5c.json") or {}
                st = ((ref.get("entries") or {}).get(d["id"]) or {}).get("stat") or {}
                if st.get("t") is not None:
                    status += f" · 참고 확인 t {st['t']:.2f}"
        elif d.get("kind") == "search_rank":
            reg = rjson(SIGNALS / "registry.json") or {}
            cr = next((x.get("current_rank") for x in reg.get("ranked", []) if x["id"] == d["id"]), None)
            d["current_rank"] = cr
            status = (f"현재 탐색 전체 {cr}위" if cr else "이전 상위 3") + f" · 시험 구간 t {d.get('gate_t') or 0:.2f} · 검증 전"
        else:
            status = ("현재 탐색 1위" if d.get("is_current_top") else "이전 1위") + f" · 시험 구간 t {d.get('gate_t') or 0:.2f} · 검증 전"
        out.append({k: d.get(k) for k in ("id", "label", "kind", "key", "universe", "rb_rows", "tf", "q", "mode",
                                          "is_current_top", "computed_at", "gate_t", "source_run", "first_seen",
                                          "current_rank")}
                   | {"status": status, "n_decisions": len(d.get("decisions") or []),
                      "last_decision_ms": last["t"] if last else None,
                      "current": ({"decision_ms": last["t"], "longs": last["longs"], "shorts": last["shorts"],
                                   "n_universe": last["n"], "k": last["k"]} if last else None)})
    order = {"search_rank": 0, "frozen": 1, "search_top": 2}
    out.sort(key=lambda x: (order.get(x["kind"], 9), x.get("current_rank") or 99, not x.get("is_current_top"), x["id"]))
    for x in out:
        if x["kind"] == "frozen" and x["id"].endswith("-01"):
            cur = cur or x["id"]
    return clean({"updated": datetime.now(KST).isoformat(timespec="seconds"), "current": cur, "strategies": out})


def signals_for(sid: str, base: str | None) -> dict | None:
    d = rjson(SIGNALS / f"{sid}.json")
    if not d or d.get("id") != sid:
        return None
    decs = d.get("decisions") or []
    if base is None:
        last = decs[-1] if decs else {}
        rk = last.get("rank") or {}
        return {"strategy": sid, "decision_ms": last.get("t"), "n_universe": last.get("n"), "k": last.get("k"),
                "longs": [{"base": b, "rank": rk.get(b)} for b in last.get("longs", [])],
                "shorts": [{"base": b, "rank": rk.get(b)} for b in last.get("shorts", [])]}
    rows = []
    for x in decs:
        side = 1 if base in x["longs"] else (-1 if base in x["shorts"] else 0)
        r = (x.get("rank") or {}).get(base)
        rows.append({"t": x["t"], "exec_t": x.get("exec_t"), "side": side, "rank": r, "in_universe": r is not None,
                     "n": x["n"], "k": x["k"]})
    return {"strategy": sid, "base": base, "rb_rows": d.get("rb_rows"), "tf": "240", "decisions": rows}


EVENT = {(0, 1): "신규 매수", (0, -1): "신규 매도", (1, 0): "매수 청산", (-1, 0): "매도 청산", (1, -1): "매수→매도",
         (-1, 1): "매도→매수", (1, 1): "매수 유지", (-1, -1): "매도 유지"}


def screener(ids: list[str], n_dec: int) -> dict:
    """Signal events (which coin, when, what) of the given strategies over their last ``n_dec`` decisions, and the
    current holdings across them. Decisions only -- no returns."""
    sdoc = {x["id"]: x for x in strategies_doc()["strategies"]}
    if not ids:
        ids = [x["id"] for x in sdoc.values() if x["kind"] == "search_rank" and x.get("current_rank")]
        ids = sorted(ids, key=lambda i: sdoc[i]["current_rank"])
    events, holds = [], {}
    for sid in ids[:12]:
        if not SID_RE.match(sid):
            continue
        d = rjson(SIGNALS / f"{sid}.json")
        if not d:
            continue
        decs = d.get("decisions") or []
        lab = (sdoc.get(sid) or {}).get("label", sid)
        prev_long, prev_short = set(), set()
        start = max(0, len(decs) - n_dec - 1)
        for i, x in enumerate(decs[start:]):
            L, S = set(x["longs"]), set(x["shorts"])
            if i > 0:
                rk = x.get("rank") or {}
                for b in sorted(L | S | prev_long | prev_short):
                    a = 1 if b in prev_long else (-1 if b in prev_short else 0)
                    c = 1 if b in L else (-1 if b in S else 0)
                    if (a, c) in EVENT:
                        events.append({"t": x["t"], "exec_t": x.get("exec_t"), "strategy": sid, "label": lab,
                                       "base": b, "event": EVENT[(a, c)], "side": c, "prev": a, "rank": rk.get(b),
                                       "n": x["n"]})
            prev_long, prev_short = L, S
        if decs:
            last = decs[-1]
            for b in last["longs"]:
                holds.setdefault(b, {"long": [], "short": []})["long"].append(sid)
            for b in last["shorts"]:
                holds.setdefault(b, {"long": [], "short": []})["short"].append(sid)
    events.sort(key=lambda e: (-e["t"], e["strategy"], e["side"] == 0, e["base"]))
    hold_rows = sorted(({"base": b, **v, "score": len(v["long"]) - len(v["short"])} for b, v in holds.items()),
                       key=lambda r: (-abs(r["score"]), -len(r["long"]) - len(r["short"]), r["base"]))
    return {"ids": ids, "strategies": [sdoc[i] for i in ids if i in sdoc], "events": events, "holdings": hold_rows}


def coins_loop() -> None:
    from lab.ops import chartdata
    global COINS
    while True:
        try:
            COINS = chartdata.coins()
        except Exception:
            traceback.print_exc()
        time.sleep(300)


DOCS = LAB / "docs"
_DOC_RE = __import__("re").compile(r"^[A-Za-z0-9_.-]+\.md$")
_PDF_RE = __import__("re").compile(r"^[A-Za-z0-9_.-]+\.pdf$")   # reports rendered to PDF (docs/*.pdf)


def md_to_html(md: str, title: str) -> str:
    """Small Markdown renderer for the lab's own documents (headings, tables, lists, bold, code); text is escaped."""
    import html as H
    import re

    def inline(t: str) -> str:
        t = H.escape(t)
        t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
        return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)

    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|\s*$", lines[i + 1]):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            out.append('<div class="tw"><table><tr>' + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows[2:])
                       + "</table></div>")
            continue
        m = re.match(r"^(#{1,4}) (.*)", ln)
        if m:
            out.append(f"<h{len(m.group(1))}>{inline(m.group(2))}</h{len(m.group(1))}>")
        elif re.match(r"^\s*(-|\d+\.) ", ln):
            tag = "ol" if re.match(r"^\s*\d+\.", ln) else "ul"
            items = []
            while i < len(lines) and re.match(r"^\s*(-|\d+\.) ", lines[i]):
                ind = len(lines[i]) - len(lines[i].lstrip())
                items.append(f'<li style="margin-left:{ind * 8}px">' + inline(re.sub(r"^\s*(-|\d+\.) ", "", lines[i]))
                             + "</li>")
                i += 1
            out.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
            continue
        elif ln.strip() == "---":
            out.append("<hr>")
        elif ln.strip():
            out.append(f"<p>{inline(ln)}</p>")
        i += 1
    css = (":root{--bg:#fff;--fg:#1d2433;--mut:#6b7280;--bd:#d1d5db;--c:#f3f4f6}"
           "@media (prefers-color-scheme:dark){:root{--bg:#111827;--fg:#e5e7eb;--mut:#9ca3af;--bd:#374151;--c:#1f2937}}"
           "body{background:var(--bg);color:var(--fg);font:15px/1.65 system-ui,sans-serif;margin:0 auto;padding:16px;"
           "max-width:900px}h1{font-size:22px}h2{font-size:18px;margin-top:28px}h3{font-size:16px}"
           ".tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}"
           "td,th{border:1px solid var(--bd);padding:6px 8px;text-align:left;vertical-align:top}"
           "code{background:var(--c);padding:1px 4px;border-radius:4px;font-size:13px;word-break:break-all}"
           "a{color:inherit}hr{border:0;border-top:1px solid var(--bd)}li{margin:3px 0}")
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{H.escape(title)}</title><style>{css}</style></head>'
            f'<body><p><a href="/">← 대시보드</a> · <a href="/docs">문서 목록</a></p>{"".join(out)}</body></html>')


class Handler(BaseHTTPRequestHandler):
    server_version = "v133lab"

    def log_message(self, fmt, *args):
        pass

    def _auth(self) -> bool:
        h = self.headers.get("Authorization", "")
        if h.startswith("Basic "):
            try:
                u, p = base64.b64decode(h[6:]).decode("utf-8").split(":", 1)
                cu, cp = creds()
                if hmac.compare_digest(u, cu) and hmac.compare_digest(p, cp):
                    return True
            except Exception:
                pass
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="v133 lab", charset="UTF-8"')
        self.end_headers()
        return False

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                                    "script-src 'self' 'unsafe-inline'; img-src 'self' data:")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj) -> None:
        self._send(200, json.dumps(clean(obj), ensure_ascii=False).encode("utf-8"), CTYPES[".json"])

    def do_GET(self):
        if self.path == "/healthz":
            return self._send(200, b"ok", "text/plain")
        if not self._auth():
            return
        if self.path.startswith("/api/state"):
            with LOCK:
                body = json.dumps(STATE, ensure_ascii=False).encode("utf-8")
            return self._send(200, body, "application/json; charset=utf-8")
        from urllib.parse import urlsplit, parse_qs
        u = urlsplit(self.path)
        path, qs = u.path, parse_qs(u.query)
        try:
            if path == "/docs":
                names = sorted({p.name for p in DOCS.glob("*.md")} | {p.name for p in DOCS.glob("*.pdf")}, reverse=True)
                md = "# 연구실 문서\n\n" + "\n".join(f"- `{n}`" for n in names)
                page = md_to_html(md, "연구실 문서")
                for n in names:
                    page = page.replace(f"<code>{n}</code>", f'<a href="/docs/{n}">{n}</a>')
                return self._send(200, page.encode("utf-8"), CTYPES[".html"])
            if path.startswith("/docs/"):
                name = path[len("/docs/"):]
                f = DOCS / name
                if _PDF_RE.match(name) and f.is_file():
                    return self._send(200, f.read_bytes(), "application/pdf")
                if not _DOC_RE.match(name) or not f.is_file():
                    return self._send(404, b"not found", "text/plain")
                return self._send(200, md_to_html(f.read_text(encoding="utf-8"), name).encode("utf-8"),
                                  CTYPES[".html"])
            if path == "/chart":
                return self._send(200, (STATIC / "chart.html").read_bytes(), CTYPES[".html"])
            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                f = (STATIC / rel).resolve()
                if STATIC.resolve() not in f.parents or not f.is_file() or f.suffix not in CTYPES:
                    return self._send(404, b"not found", "text/plain")
                return self._send(200, f.read_bytes(), CTYPES[f.suffix])
            if path == "/api/strategies":
                return self._json(strategies_doc())
            if path == "/api/coins":
                return self._json(COINS)
            if path == "/screener":
                return self._send(200, (STATIC / "screener.html").read_bytes(), CTYPES[".html"])
            if path == "/api/screener":
                ids = [x for x in ",".join(qs.get("ids") or []).split(",") if x]
                n = max(1, min(int((qs.get("n") or ["8"])[0]), 60))
                return self._json(screener(ids, n))
            if path.startswith("/api/chart/"):
                from lab.ops import chartdata
                base = path.rsplit("/", 1)[1]
                tf = (qs.get("tf") or ["240"])[0]
                n = int((qs.get("n") or ["1500"])[0])
                until = (qs.get("until") or [None])[0]
                return self._json(chartdata.candles(base, tf, n, int(until) if until else None))
            if path.startswith("/api/signals/"):
                parts = path[len("/api/signals/"):].split("/")
                from urllib.parse import unquote
                parts = [unquote(x) for x in parts]
                if not parts or not SID_RE.match(parts[0]) or (len(parts) > 1 and not re.match(r"^[A-Z0-9]{1,20}$", parts[1])):
                    return self._send(400, b"bad request", "text/plain")
                d = signals_for(parts[0], parts[1] if len(parts) > 1 else None)
                return self._json(d) if d else self._send(404, b"no such strategy", "text/plain")
        except ValueError:
            return self._send(400, b"bad request", "text/plain")
        if self.path in ("/", "/index.html") or self.path.startswith("/?"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        # old 8080 addresses (the previous dashboard: /paper?lane=1d, /api/paper, ...) land on the matching section
        self.send_response(302)
        self.send_header("Location", "/#paper" if self.path.startswith(("/paper", "/api/paper")) else "/")
        self.end_headers()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--once", action="store_true", help="build the state once, print timings and errors, exit")
    a = ap.parse_args()
    if a.once:
        s = build()
        print(json.dumps({"timing": s.get("timing"), "errors": s.get("errors")}, ensure_ascii=False, indent=1))
        return 0
    creds()
    global STATE
    STATE = build()
    threading.Thread(target=loop, args=(15.0,), daemon=True).start()
    threading.Thread(target=coins_loop, daemon=True).start()
    class Server(ThreadingHTTPServer):
        request_queue_size = 64
        daemon_threads = True
    Server((a.host, a.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
