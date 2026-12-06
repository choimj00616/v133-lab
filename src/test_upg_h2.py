#!/usr/bin/env python3
"""WP-H2 tests: dashboard auth + cache (I5/I15) and the one-off DB scripts (I14).

    EVO_BASE=<empty temp dir> python test_upg_h2.py

Temporary SQLite files / directories only; no network, no server data.
"""
import json
import os
import sqlite3
import sys
import tempfile
import re
import threading
import time

BASE = os.environ.get("EVO_BASE") or tempfile.mkdtemp(prefix="evo_h2_")
os.environ["EVO_BASE"] = BASE
os.makedirs(os.path.join(BASE, "state"), exist_ok=True)
os.makedirs(os.path.join(BASE, "reports"), exist_ok=True)
os.environ["DASHBOARD_BIND"] = "0.0.0.0:8080"
os.environ["DASHBOARD_USER"] = "viewer"
os.environ["DASHBOARD_PASSWORD"] = "correct-horse-battery"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "analysis"))

FAILS = []
N = [0]
_open = open


def open(path, mode="r", **kw):  # noqa: A001 - Windows dev box default codec is not utf-8
    if "b" not in mode:
        kw.setdefault("encoding", "utf-8")
    return _open(path, mode, **kw)


def check(name, cond, detail=""):
    N[0] += 1
    if not cond:
        FAILS.append(name)
        print("FAIL", name, detail)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc as e:  # noqa: BLE001
        return e
    return None


# ================================================================ dashboard (I5, I15)
import base64  # noqa: E402
import dashboard  # noqa: E402

# --- policy: non-loopback needs credentials, loopback may run open
env_none = {}
check("nonloopback_without_creds_refused",
      raises(lambda: dashboard.configure_auth(env_none, bind="0.0.0.0:8080"), RuntimeError) is not None)
check("unknown_bind_without_creds_refused",
      raises(lambda: dashboard.configure_auth(env_none, bind=None), RuntimeError) is not None)
check("loopback_without_creds_ok", dashboard.configure_auth(env_none, bind="127.0.0.1:8080") is False)
check("ipv6_loopback_ok", dashboard.configure_auth(env_none, bind="[::1]:8080") is False)
check("weak_password_refused",
      raises(lambda: dashboard.configure_auth({"DASHBOARD_USER": "a", "DASHBOARD_PASSWORD": "short"},
                                              bind="127.0.0.1"), RuntimeError) is not None)
pwfile = os.path.join(BASE, "pw.txt")
with open(pwfile, "w") as f:
    f.write("file-based-secret\n")
check("password_file_works",
      dashboard.configure_auth({"DASHBOARD_USER": "u", "DASHBOARD_PASSWORD_FILE": pwfile}, bind="0.0.0.0") is True)
check("detect_bind_gunicorn_argv",
      dashboard.detect_binds(argv=["gunicorn", "--bind", "0.0.0.0:8080", "dashboard:app"], environ={}) == ["0.0.0.0:8080"])
check("detect_bind_none", dashboard.detect_binds(argv=["x"], environ={}) == [])
# EVERY bind counts: any non-loopback / unparseable one requires credentials
for label, argv, envd in (
        ("env_loop_argv_open", ["g", "--bind", "0.0.0.0:8080"], {"DASHBOARD_BIND": "127.0.0.1:8080"}),
        ("short_b_attached", ["g", "-b0.0.0.0:8080"], {}),
        ("long_equals", ["g", "--bind=0.0.0.0:8080"], {}),
        ("loop_then_open_argv", ["g", "-b", "127.0.0.1:1", "--bind", "0.0.0.0:2"], {}),
        ("gunicorn_cmd_args_open", ["g"], {"GUNICORN_CMD_ARGS": "-b 127.0.0.1:1 --bind=0.0.0.0:2",
                                           "DASHBOARD_BIND": "127.0.0.1:8080"}),
        ("comma_list", ["g", "--bind", "127.0.0.1:1,0.0.0.0:2"], {}),
        ("dangling_bind", ["g", "--bind"], {"DASHBOARD_BIND": "127.0.0.1"}),
        ("host_env_open", ["g"], {"DASHBOARD_BIND": "127.0.0.1:8080", "DASHBOARD_HOST": "0.0.0.0"})):
    envx = dict(envd)
    binds = dashboard.detect_binds(argv=argv, environ=envx)
    refused = False
    try:
        # same path configure_auth uses, with an explicit environ and the argv under test
        old_argv = sys.argv
        sys.argv = argv
        dashboard.configure_auth(envx)
    except RuntimeError:
        refused = True
    finally:
        sys.argv = old_argv
    check("every_bind_checked_%s" % label, refused, binds)
old_argv = sys.argv
sys.argv = ["g", "-b", "127.0.0.1:1", "--bind=[::1]:2"]
check("all_loopback_binds_ok", dashboard.configure_auth({}) is False)
sys.argv = old_argv
# restore the credentials the module-level import used
dashboard.configure_auth(dict(os.environ), bind="0.0.0.0:8080")


def basic(u, p):
    return {"Authorization": "Basic " + base64.b64encode(("%s:%s" % (u, p)).encode()).decode()}


c = dashboard.app.test_client()
check("healthz_open", c.get("/healthz").status_code == 200)
check("index_needs_auth", c.get("/").status_code == 401)
check("index_401_has_challenge", "Basic" in c.get("/").headers.get("WWW-Authenticate", ""))
check("api_needs_auth", c.get("/api/summary").status_code == 401)
check("wrong_password_401", c.get("/", headers=basic("viewer", "nope")).status_code == 401)
check("wrong_user_401", c.get("/", headers=basic("other", "correct-horse-battery")).status_code == 401)
check("garbage_header_401", c.get("/", headers={"Authorization": "Basic !!!"}).status_code == 401)
check("post_rejected", c.post("/", headers=basic("viewer", "correct-horse-battery")).status_code == 405)
check("post_healthz_rejected", c.post("/healthz").status_code == 405)
r = c.get("/", headers=basic("viewer", "correct-horse-battery"))
check("index_ok_with_auth", r.status_code == 200, r.status_code)
page = r.get_data(as_text=True)
check("no_hardcoded_ip_in_page", re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", page) is None)
src = open(os.path.join(HERE, "dashboard.py"), encoding="utf-8").read()
check("no_hardcoded_ip_in_source", re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", src.replace("127.0.0.1", "")) is None)
check("no_store_header", "no-store" in r.headers.get("Cache-Control", ""))
r2 = c.get("/api/summary", headers=basic("viewer", "correct-horse-battery"))
check("api_ok_with_auth", r2.status_code == 200 and "strategies" in r2.get_json())
methods = {m for rule in dashboard.app.url_map.iter_rules() for m in rule.methods if rule.endpoint != "static"}
check("only_read_methods_routed", methods <= {"GET", "HEAD", "OPTIONS"}, methods)

# --- cache: heavy queries once per TTL, shared, bounded
calls = [0]
real_connect = dashboard.ledger.connect


def counting_connect(*a, **k):
    calls[0] += 1
    return real_connect(*a, **k)


dashboard.ledger.connect = counting_connect
dashboard._page_cache = dashboard.TTLCache(max_entries=8)
dashboard._agg_cache.update({"ts": 0.0, "all": {}, "day": {}, "err": None})
dashboard.PAGE_TTL_S = 60.0
hdr = basic("viewer", "correct-horse-battery")
c.get("/", headers=hdr)
first = calls[0]
for _ in range(5):
    c.get("/", headers=hdr)
check("index_queries_cached_across_requests", first > 0 and calls[0] == first, (first, calls[0]))
dashboard.ledger.connect = real_connect

clock = [1000.0]
tc = dashboard.TTLCache(max_entries=3, clock=lambda: clock[0])
n = [0]


def fn():
    n[0] += 1
    return n[0]


check("ttl_hit", tc.get("a", 10, fn) == 1 and tc.get("a", 10, fn) == 1 and n[0] == 1)
clock[0] += 11
check("ttl_expiry_recomputes", tc.get("a", 10, fn) == 2)
for k in "bcdef":
    tc.get(k, 10, fn)
check("ttl_bounded", len(tc) <= 3, len(tc))
clock[0] += 11


def boom():
    raise RuntimeError("db down")


tc2 = dashboard.TTLCache(clock=lambda: clock[0])
tc2.get("x", 5, lambda: "old")
clock[0] += 6
check("ttl_serves_stale_on_error", tc2.get("x", 5, boom) == "old")
slow = [0]
gate = threading.Event()


def slow_fn():
    slow[0] += 1
    gate.wait(2)
    return "v"


tc3 = dashboard.TTLCache()
res = []
ts = [threading.Thread(target=lambda: res.append(tc3.get("k", 5, slow_fn))) for _ in range(6)]
for t in ts:
    t.start()
time.sleep(0.2)
gate.set()
for t in ts:
    t.join()
check("ttl_single_flight", slow[0] == 1 and res == ["v"] * 6, (slow[0], res))

# ================================================================ one-off DB scripts (I14)
import arena_retire_grossneg as GN  # noqa: E402
import arena_panel_shrink as PS  # noqa: E402
import demote_dsr_bug_20261117 as DM  # noqa: E402

ARENA_SCHEMA = """
CREATE TABLE strategies (name TEXT PRIMARY KEY, family TEXT NOT NULL, params TEXT NOT NULL DEFAULT '{}',
  scope TEXT DEFAULT 'all', generation INTEGER DEFAULT 0, status TEXT DEFAULT 'active', parent TEXT,
  created_at TEXT, note TEXT);
CREATE TABLE trades (id INTEGER PRIMARY KEY AUTOINCREMENT, strategy TEXT, ts_close INTEGER,
  gross_bps REAL, net_bps REAL);
CREATE TABLE strategy_scores (strategy TEXT, trades INTEGER, tstat REAL);
CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, kind TEXT, who TEXT, msg TEXT);
"""


def mk_arena(path, rows):
    con = sqlite3.connect(path)
    con.executescript(ARENA_SCHEMA)
    for name, fam, st, note, parent in rows:
        con.execute("INSERT INTO strategies(name,family,status,note,parent) VALUES (?,?,?,?,?)",
                    (name, fam, st, note, parent))
    con.commit()
    con.close()


def snap(path, sql):
    con = sqlite3.connect(path)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def files_with(dirpath, token):
    return sorted(f for f in os.listdir(dirpath) if token in f)


def quiet(fn, *a, **k):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            return fn(*a, **k), buf.getvalue()
        except SystemExit as e:
            return e, buf.getvalue()


# --- write_restore_file never overwrites (all three copies)
for mod in (GN, PS, DM):
    d = tempfile.mkdtemp(prefix="h2_wr_")
    pth = os.path.join(d, "r.json")
    mod.write_restore_file(pth, {"a": 1})
    first_txt = open(pth).read()
    e = raises(lambda: mod.write_restore_file(pth, {"a": 2}), SystemExit)
    check("restore_never_overwritten_%s" % mod.__name__, e is not None and open(pth).read() == first_txt)

# --- grossneg
d = tempfile.mkdtemp(prefix="h2_gn_")
db = os.path.join(d, "arena.sqlite")
mk_arena(db, [("disc_feedult_posrang_t20", "disc", "active", "orig-A", None),
              ("swing_mtf_a_g18_17", "swing_atr", "candidate", None, None),
              ("revert_z_d_g8_4", "revert", "candidate", "orig-C", None),
              ("pairx", "pair_arb", "active", "keep", None)])
con = sqlite3.connect(db)
now_ms = int(time.time() * 1000)
for nm in ("disc_feedult_posrang_t20", "swing_mtf_a_g18_17", "revert_z_d_g8_4"):
    for i in range(4):
        con.execute("INSERT INTO trades(strategy,ts_close,gross_bps,net_bps) VALUES (?,?,?,?)",
                    (nm, now_ms - 1000 * i, -3.0, -14.0))
con.commit()
con.close()
GN.DB = db
out = os.path.join(d, "restore.json")
before = snap(db, "SELECT name,status,note FROM strategies ORDER BY name")
r, txt = quiet(GN.main, ["--out", out])
check("gn_dry_run_default_writes_nothing",
      snap(db, "SELECT name,status,note FROM strategies ORDER BY name") == before and not os.path.exists(out)
      and not files_with(d, ".bak_"), txt[-200:])
r, txt = quiet(GN.main, ["--apply", "--out", out])
after = snap(db, "SELECT name,status FROM strategies ORDER BY name")
check("gn_apply_retires_three", [s for n_, s in after if s == "retired"] == ["retired"] * 3, after)
check("gn_pair_untouched", ("pairx", "active") in after)
check("gn_online_backup_written", len(files_with(d, ".bak_grossneg")) == 1)
rep = json.load(open(out))
check("gn_restore_has_original_status_note",
      {p["name"]: (p["status"], p["note"]) for p in rep["prev"]}["swing_mtf_a_g18_17"] == ("candidate", None)
      and {p["name"]: (p["status"], p["note"]) for p in rep["prev"]}["disc_feedult_posrang_t20"] == ("active", "orig-A"))
check("gn_restore_sha_sidecar", os.path.exists(out + ".sha256"))
txt0 = open(out).read()
quiet(GN.main, ["--apply", "--out", out])
check("gn_second_run_does_not_overwrite_restore", open(out).read() == txt0)
r, txt = quiet(GN.main, ["--restore", out])
check("gn_restore_puts_back_original",
      snap(db, "SELECT name,status,note FROM strategies ORDER BY name") == before,
      snap(db, "SELECT name,status,note FROM strategies ORDER BY name"))
# race: a target changes status between plan and lock -> abort, nothing changed, no restore file kept
con = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
report = GN.plan(con, list(GN.TARGETS))
con.close()
con = sqlite3.connect(db)
con.execute("UPDATE strategies SET status='retired' WHERE name='revert_z_d_g8_4'")
con.commit()
con.close()
out2 = os.path.join(d, "restore2.json")
r, txt = quiet(GN.apply_retire, report, out2)
check("gn_status_recheck_inside_lock_aborts",
      isinstance(r, SystemExit) and snap(db, "SELECT status FROM strategies WHERE name='swing_mtf_a_g18_17'") == [("candidate",)]
      and not os.path.exists(out2), (r, txt[-200:]))
# failure after the restore file was written -> rolled back, DB unchanged, file set aside
con = sqlite3.connect(db)
con.execute("UPDATE strategies SET status='candidate' WHERE name='revert_z_d_g8_4'")
con.execute("CREATE TRIGGER no_events BEFORE INSERT ON events BEGIN SELECT RAISE(ABORT,'boom'); END")
con.commit()
con.close()
report = None
con = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
report = GN.plan(con, list(GN.TARGETS))
con.close()
out3 = os.path.join(d, "restore3.json")
r, txt = quiet(GN.apply_retire, report, out3)
check("gn_rollback_on_late_failure",
      isinstance(r, SystemExit)
      and all(s != "retired" for (s,) in snap(db, "SELECT status FROM strategies WHERE name!='pairx'"))
      and not os.path.exists(out3) and files_with(d, "restore3.json.rolledback"), (r, txt[-200:]))

# --- panel shrink
d = tempfile.mkdtemp(prefix="h2_ps_")
db = os.path.join(d, "arena.sqlite")
rows = [("pa1", "pair_arb", "active", "pair-note", None)]
for i in range(6):
    rows.append(("m%d" % i, "micro", "active" if i % 2 == 0 else "candidate", "n%d" % i if i else None, "pm%d" % i))
rows.append(("old1", "micro", "retired", "was-retired", None))
mk_arena(db, rows)
PS.DB = db
out = os.path.join(d, "panel.json")
before = snap(db, "SELECT name,status,note FROM strategies ORDER BY name")
r, txt = quiet(PS.main, ["--panel", "3", "--out", out])
check("ps_dry_run_default_writes_nothing",
      snap(db, "SELECT name,status,note FROM strategies ORDER BY name") == before and not os.path.exists(out)
      and not files_with(d, ".bak_"), txt[-200:])
r, txt = quiet(PS.main, ["--panel", "3", "--apply", "--out", out])
after = snap(db, "SELECT name,status,note FROM strategies ORDER BY name")
n_ret = sum(1 for _, s, _n in after if s == "retired") - 1
check("ps_apply_retires_some", n_ret >= 1 and ("pa1", "active", "pair-note") in after, after)
check("ps_backup_written", len(files_with(d, ".bak_panel3")) == 1)
check("ps_restore_has_prev", len(json.load(open(out))["prev"]) == n_ret)
r, txt = quiet(PS.main, ["--restore", out])
check("ps_restore_puts_back_original_status_and_note",
      snap(db, "SELECT name,status,note FROM strategies ORDER BY name") == before,
      snap(db, "SELECT name,status,note FROM strategies ORDER BY name"))
# legacy report without prev is refused (cannot be restored faithfully)
legacy = os.path.join(d, "legacy.json")
json.dump({"retired": ["m1"]}, open(legacy, "w"))
open(legacy + ".sha256", "w").write("%s  legacy.json\n" % PS.sha256_file(legacy))
r, txt = quiet(PS.main, ["--restore", legacy])
check("ps_legacy_report_refused",
      isinstance(r, SystemExit) and snap(db, "SELECT name,status,note FROM strategies ORDER BY name") == before)
# tampered restore file refused
tam = os.path.join(d, "tam.json")
quiet(PS.main, ["--panel", "3", "--apply", "--out", tam])
rep = json.load(open(tam))
rep["prev"][0]["status"] = "active"
json.dump(rep, open(tam, "w"))
mid = snap(db, "SELECT name,status,note FROM strategies ORDER BY name")
r, txt = quiet(PS.main, ["--restore", tam])
check("ps_tampered_restore_refused", isinstance(r, SystemExit)
      and snap(db, "SELECT name,status,note FROM strategies ORDER BY name") == mid)

# --- demote_dsr_bug (mh.sqlite subset)
d = tempfile.mkdtemp(prefix="h2_dm_")
db = os.path.join(d, "mh.sqlite")
con = sqlite3.connect(db)
con.executescript("""
CREATE TABLE genomes (key TEXT PRIMARY KEY, lane TEXT, island TEXT, kind TEXT, status TEXT, paper INTEGER,
  paper_since INTEGER, dsr REAL, ho_sr REAL, sr_bar REAL, fitness REAL);
CREATE TABLE gate_log (id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL, ts INTEGER, stage TEXT,
  verdict TEXT, v1_pass INTEGER, v2_pass INTEGER, n_trials_v1 INTEGER, n_trials_v2 INTEGER, var_sr REAL,
  dsr_v1 REAL, dsr_v2 REAL, null_p REAL, ho_sr REAL, ho_ret REAL, ho_mdd REAL, pos_folds INTEGER,
  btc_corr REAL, dup_of TEXT, prev_status TEXT, new_status TEXT, holdout_start_ms INTEGER, detail TEXT);
""")
for k in DM.KEYS:
    con.execute("INSERT INTO genomes VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (k, "1h", "i", "gp", "promoted", 0, 123, 1.0, 0.3, 0.1, 0.2))
con.commit()
con.close()
out = os.path.join(d, "dm.json")
before = snap(db, "SELECT * FROM genomes ORDER BY key")
r, txt = quiet(DM.main, ["--db", db, "--out", out])
check("dm_dry_run_default", snap(db, "SELECT * FROM genomes ORDER BY key") == before and not os.path.exists(out)
      and not files_with(d, ".bak_"), txt[-200:])
r, txt = quiet(DM.main, ["--db", db, "--out", out, "--apply"])
check("dm_apply_demotes", all(s == "demoted_dsr_bug" for (s,) in snap(db, "SELECT status FROM genomes")), txt[-200:])
check("dm_backup_and_restore_file", len(files_with(d, ".bak_demote")) == 1 and os.path.exists(out))
check("dm_gate_log_rows", snap(db, "SELECT COUNT(*) FROM gate_log")[0][0] == len(DM.KEYS))
r, txt = quiet(DM.main, ["--db", db, "--out", out, "--apply"])
check("dm_second_run_nothing_to_do", "nothing to demote" in txt)
r, txt = quiet(DM.main, ["--db", db, "--restore", out])
check("dm_restore_original_status_and_paper", snap(db, "SELECT * FROM genomes ORDER BY key") == before, txt[-200:])

# --- spot_fix (needs the mh stack; skipped if not importable)
try:
    import numpy as np
    import spot_fix_20261116 as SF
    from mh import db as MD
except Exception as e:  # noqa: BLE001
    SF = None
    print("spot_fix tests skipped:", type(e).__name__, e)
if SF is not None:
    d = tempfile.mkdtemp(prefix="h2_sf_")
    db = os.path.join(d, "mh.sqlite")
    MD.connect(db).close()                       # create the real schema in a temp file
    con = sqlite3.connect(db)
    for k in SF.KEYS:
        con.execute("INSERT INTO genomes(key, kind, status, paper, paper_since, genome) VALUES (?,?,?,?,?,?)",
                    (k, "carry", "promoted", 1, 55, "{}"))
    con.execute("INSERT INTO genomes(key, kind, status, paper, fitness, sr, genome) VALUES "
                "('e1','carry','elite',0,0.5,1.5,'{}')")
    con.execute("INSERT INTO elite_returns VALUES ('e1', 0, 2, ?)", (b"old-series",))
    con.commit()
    con.close()
    report = {"items": {k: {"old": {}, "new": {"passed": False, "ho_sr": 0.1}} for k in SF.KEYS}}
    SF.C.REPORT_DIR = d
    before = snap(db, "SELECT key,status,paper,paper_since FROM genomes ORDER BY key")
    r, txt = quiet(SF.demote, apply=False, db=db, report=report)
    check("sf_demote_dry_run", snap(db, "SELECT key,status,paper,paper_since FROM genomes ORDER BY key") == before
          and not files_with(d, ".bak_"), txt[-200:])
    r, txt = quiet(SF.demote, apply=True, db=db, report=report)
    st = dict(snap(db, "SELECT key,status FROM genomes"))
    check("sf_demote_apply", all(st[k] == "demoted_exec" for k in SF.KEYS), txt[-300:])
    rf = [f for f in os.listdir(d) if f.startswith("spot_fix_demote_") and f.endswith(".json")]
    check("sf_demote_backup_and_restore_file", len(files_with(d, ".bak_spotfix_demote")) == 1 and len(rf) == 1)
    r, txt = quiet(SF.restore, os.path.join(d, rf[0]), db=db)
    check("sf_restore_original", snap(db, "SELECT key,status,paper,paper_since FROM genomes ORDER BY key") == before,
          txt[-300:])

    def fake_eval(g):
        res = {"fitness": 9.0, "sr": 9.0, "sr_bar": 9.0, "folds": [1], "pos_folds": 1, "turn": 1.0,
               "ret": 1.0, "mdd": 0.1, "expo": 1.0, "gross": 1.0, "fund": 1.0, "cost": 1.0, "btc_corr": 0.0}
        return res, {"net": np.ones(4)}, None, (0, 3)

    gb = snap(db, "SELECT key,fitness,sr,gated_ts FROM genomes WHERE key='e1'")
    r, txt = quiet(SF.reaccount, apply=False, db=db, evaluate=fake_eval)
    check("sf_reaccount_dry_run", snap(db, "SELECT key,fitness,sr,gated_ts FROM genomes WHERE key='e1'") == gb)
    r, txt = quiet(SF.reaccount, apply=True, db=db, evaluate=fake_eval)
    check("sf_reaccount_apply", snap(db, "SELECT fitness FROM genomes WHERE key='e1'") == [(9.0,)], txt[-300:])
    rf = [f for f in os.listdir(d) if f.startswith("spot_fix_reaccount_") and f.endswith(".json")]
    r, txt = quiet(SF.restore, os.path.join(d, rf[0]), db=db)
    check("sf_reaccount_restore_original",
          snap(db, "SELECT key,fitness,sr,gated_ts FROM genomes WHERE key='e1'") == gb
          and snap(db, "SELECT series FROM elite_returns WHERE key='e1'") == [(b"old-series",)], txt[-300:])

print("test_upg_h2: %d checks, %d failed%s" % (N[0], len(FAILS), (" -> " + ", ".join(FAILS)) if FAILS else ""))
sys.exit(1 if FAILS else 0)
