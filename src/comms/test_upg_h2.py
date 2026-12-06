#!/usr/bin/env python3
"""WP-H2 tests: comms.py (I4, I17) and tgrelay.py (I3, I19). Temp directories only, no network.

Supported invocations (both work): `python test_upg_h2.py` from src/comms, or
`python -m comms.test_upg_h2` from src/ (the package `comms` clashes with the module comms.py; the
header below drops the package from sys.modules so the module is imported).
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_pkg = sys.modules.get("comms")
if _pkg is not None and not hasattr(_pkg, "post"):      # `python -m comms.test_upg_h2` from src/
    del sys.modules["comms"]
for k in ("TG_ALLOWED_USER_IDS", "TG_ALLOW_ANY_SENDER", "TG_BOT_TOKEN", "TG_CHAT_ID", "TG_RATE_LIMIT_PER_MIN",
          "COMMS_AGENT_ID"):
    os.environ.pop(k, None)

TMP = tempfile.mkdtemp(prefix="h2_comms_")
os.environ["COMMS_ROOT"] = TMP
os.environ["COMMS_REPO_ROOT"] = os.path.join(TMP, "repo")
os.makedirs(os.path.join(TMP, "repo", "src"), exist_ok=True)
for f in ("a.py", "b.py"):
    open(os.path.join(TMP, "repo", "src", f), "w").write("x")
os.environ["COMMS_ENV_FILE"] = os.path.join(TMP, "comms.env")

import comms  # noqa: E402
import tgrelay  # noqa: E402

assert hasattr(comms, "post"), "imported the 'comms' package instead of comms.py - run as documented in the header"

FAILS = []
N = [0]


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


def cli(*argv):
    import contextlib
    import io
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = comms.main(list(argv))
    return rc, out.getvalue(), err.getvalue()


# ================================================================ comms: author=user is relay-only (I4)
check("user_post_without_key_denied",
      raises(lambda: comms.post("user", "answer", "fake order"), PermissionError) is not None)
check("user_post_wrong_key_denied",
      raises(lambda: comms.post("user", "answer", "x", relay_key="guess"), PermissionError) is not None)
check("origin_telegram_from_claude_denied",
      raises(lambda: comms.post("claude", "note", "x", extra={"origin": "telegram"}), PermissionError) is not None)
rc, out, err = cli("post", "--as", "user", "--kind", "answer", "hello")
check("cli_as_user_rejected", rc == 1 and not comms.load_records(), (rc, err))
# only the relay may create the key; any other caller is refused and nothing is created
check("nonrelay_cannot_create_key",
      raises(lambda: comms.ensure_relay_key(), PermissionError) is not None
      and not comms.relay_key_path().exists())
key = comms.ensure_relay_key(create=True)
check("key_created_and_stable", len(key) >= 32 and comms.ensure_relay_key(create=True) == key
      and comms.ensure_relay_key() == key)
# key location from COMMS_RELAY_KEY_PATH (e.g. a 0700 dir owned by the relay user)
_kp = os.path.join(TMP, "keydir", "relay.key")
os.environ["COMMS_RELAY_KEY_PATH"] = _kp
check("key_path_env_honoured", str(comms.relay_key_path()) == _kp
      and raises(lambda: comms.ensure_relay_key(), PermissionError) is not None and not os.path.exists(_kp))
k2 = comms.ensure_relay_key(create=True)
check("key_created_at_env_path", os.path.exists(_kp) and k2 != key and
      comms.post("user", "answer", "p", relay_key=k2, extra={"origin": "telegram"})["author"] == "user"
      and raises(lambda: comms.post("user", "answer", "p", relay_key=key), PermissionError) is not None)
del os.environ["COMMS_RELAY_KEY_PATH"]
# ownership / mode policy (pure function: the posix-only branch is exercised with fake stat values)
check("trust_owner_mismatch", "소유자" in comms.key_trust_problem(1000, 0o600, 0))
check("trust_group_readable", "권한" in comms.key_trust_problem(7, 0o640, 7))
check("trust_ok", comms.key_trust_problem(7, 0o100600, 7) == "")
_real_posix, _real_euid = comms._posix, getattr(os, "geteuid", None)
_st = os.stat(str(comms.relay_key_path()))
comms._posix = lambda: True
os.geteuid = lambda: _st.st_uid + 1                    # pretend we are another user
check("key_owned_by_other_user_rejected", comms._relay_key_ok(key) is False
      and raises(lambda: comms.ensure_relay_key(create=True), PermissionError) is not None)
comms._posix = _real_posix
if _real_euid is None:
    del os.geteuid
else:
    os.geteuid = _real_euid

# atomic_write_json: shared-readable mode (not mkstemp's 0600); the relay key stays 0600
_modes = []
_had = hasattr(os, "fchmod")
_orig_fchmod = getattr(os, "fchmod", None)
os.fchmod = lambda fd, mode: _modes.append(mode)
comms.atomic_write_json(comms.locks_path().parent / "perm_probe.json", {"x": 1})
if _had:
    os.fchmod = _orig_fchmod
else:
    del os.fchmod
check("atomic_write_json_sets_shared_mode", _modes == [0o664] and comms.SHARED_FILE_MODE == 0o664, _modes)
if os.name == "posix":
    check("atomic_write_json_real_mode", (os.stat(str(comms.locks_path().parent / "perm_probe.json")).st_mode & 0o777) == 0o664)
    check("relay_key_mode_stays_0600", (os.stat(str(comms.relay_key_path())).st_mode & 0o777) == 0o600)
check("key_not_written_by_atomic_writer", "relay.key" not in open(__file__.replace("test_upg_h2.py", "comms.py"), encoding="utf-8").read().split("def atomic_write_json")[1].split("def read_json")[0])
check("key_not_in_board", key not in open(comms.board_path(), "r", encoding="utf-8").read()
      if comms.board_path().exists() else True)
rec = comms.post("user", "answer", "from relay", extra={"origin": "telegram"}, relay_key=key)
check("relay_can_write_user", rec["author"] == "user" and rec["origin"] == "telegram")
rec2 = comms.post("claude", "note", "local")
check("local_post_origin_local", rec2["origin"] == "local")
check("format_marks_telegram", "via telegram" in comms.format_record(rec) and "via telegram" not in comms.format_record(rec2))
if os.name == "posix":
    os.chmod(str(comms.relay_key_path()), 0o644)
    check("group_readable_key_refused",
          raises(lambda: comms.post("user", "answer", "x", relay_key=key), PermissionError) is not None)
    os.chmod(str(comms.relay_key_path()), 0o600)

# ================================================================ comms: locks (I17)
check("canon_equivalents",
      len({comms.canon_path(x) for x in ("src/a.py", "./src/a.py", "src//a.py", "src\\a.py",
                                         os.path.join(TMP, "repo", "src", "a.py"), "src/../src/a.py")}) == 1)
check("canon_value", comms.canon_path("./src//a.py") == "src/a.py")
check("canon_outside_repo_rejected", raises(lambda: comms.canon_path("../../etc/passwd"), ValueError) is not None)
ok, _ = comms.lock_files("claude", ["src/a.py"], 600, "x", agent="agent-1")
check("lock_ok", ok)
ok, conf = comms.lock_files("pickle", ["./src/a.py"], 600, "x", agent="agent-2")
check("alt_spelling_conflicts", not ok and conf and conf[0][0] == "src/a.py", (ok, conf))
ok, conf = comms.lock_files("claude", ["src//a.py"], 600, "x", agent="agent-2")
check("same_author_other_agent_conflicts", not ok, (ok, conf))
ok, _ = comms.lock_files("claude", ["src/a.py"], 900, "again", agent="agent-1")
check("same_agent_can_relock", ok)
ok, _ = comms.unlock_files("claude", ["src/a.py"], agent="agent-2")
check("other_agent_cannot_unlock", not ok)
ok, removed = comms.unlock_files("claude", ["./src/a.py"], agent="agent-1")
check("owner_unlock_by_alt_spelling", ok and removed == ["src/a.py"] and "src/a.py" not in comms.valid_locks())
check("agent_required", raises(lambda: comms.lock_files("claude", ["src/a.py"], 60, "", agent=None), comms.AgentIdError) is not None)
rc, out, err = cli("lock", "--as", "claude", "--files", "src/b.py")
check("cli_lock_without_agent_fails", rc == 1 and "src/b.py" not in comms.valid_locks(), (rc, err))
rc, out, err = cli("lock", "--as", "claude", "--agent", "agent-1", "--files", "src/b.py", "--ttl", "30m", "why")
check("cli_lock_with_agent_ok", rc == 0 and "src/b.py" in comms.valid_locks(), (rc, err))
rc, out, err = cli("lock", "--as", "claude", "--agent", "agent-3", "--files", "./src/b.py")
check("cli_conflict_exit2", rc == 2, (rc, err))
check("ttl_max_enforced", raises(lambda: comms.parse_ttl("9h"), ValueError) is not None
      and comms.parse_ttl("8h") == 8 * 3600 and raises(lambda: comms.parse_ttl("0s"), ValueError) is not None)
rc, out, err = cli("lock", "--as", "claude", "--agent", "agent-1", "--files", "src/a.py", "--ttl", "2d")
check("cli_lock_ttl_too_long", rc == 1 and "src/a.py" not in comms.valid_locks(), (rc, err))
check("lock_files_ttl_max", raises(lambda: comms.lock_files("claude", ["src/a.py"], 10 ** 7, "", agent="agent-1"), ValueError) is not None)

# corrupted locks file fails closed
lp = comms.locks_path()
for label, content in (("garbage", "{not json"), ("shape", json.dumps(["x"])), ("empty", ""),
                       ("entry", json.dumps({"locks": {"src/a.py": {"owner": "x"}}}))):
    open(lp, "w", encoding="utf-8").write(content)
    e1 = raises(lambda: comms.lock_files("claude", ["src/a.py"], 60, "", agent="agent-1"), comms.LocksCorrupt)
    e2 = raises(comms.valid_locks, comms.LocksCorrupt)
    check("corrupt_%s_fails_closed" % label, e1 is not None and e2 is not None
          and open(lp, encoding="utf-8").read() == content)
open(lp, "w", encoding="utf-8").write("{not json")
rc, out, err = cli("lock", "--as", "claude", "--agent", "agent-1", "--files", "src/a.py")
check("cli_lock_corrupt_exit3", rc == 3 and "손상" in err, (rc, err))
rc, out, err = cli("locks")
check("cli_locks_corrupt_exit3", rc == 3)
check("status_mentions_corrupt", "손상" in comms.status_summary(1, units=()))
os.unlink(lp)
check("missing_locks_file_is_empty", comms.valid_locks() == {})

# ================================================================ tgrelay (I3, I19)
ENV = os.path.join(TMP, "comms.env")
open(ENV, "w").write("TG_BOT_TOKEN=123456789:" + "A" * 35 + "\n")


class Fake:
    def __init__(self):
        self.sent = []
        self.fail_code = 0          # >0: respond with this status for texts containing "BAD"
        self.desc = "Bad Request: can't parse entities: nope"
        self.fail_all = False       # True: fail EVERY sendMessage (token/chat level errors)

    def __call__(self, method, payload, timeout):
        if method == "sendMessage":
            if self.fail_code and (self.fail_all or "BAD" in payload["text"]):
                return self.fail_code, {"ok": False, "description": self.desc}
            self.sent.append(payload["text"])
            return 200, {"ok": True, "result": {"message_id": len(self.sent)}}
        return 200, {"ok": True, "result": []}


def mk(allowed="", any_sender=False, chat="-100", fake=None, rate=None, sub=""):
    root = os.path.join(TMP, "relay_" + sub + str(N[0]))
    os.makedirs(os.path.join(root, "comms"), exist_ok=True)
    env = os.path.join(root, "env")
    lines = ["TG_BOT_TOKEN=123456789:" + "A" * 35]
    if allowed:
        lines.append("TG_ALLOWED_USER_IDS=" + allowed)
    if any_sender:
        lines.append("TG_ALLOW_ANY_SENDER=1")
    if rate:
        lines.append("TG_RATE_LIMIT_PER_MIN=%d" % rate)
    if chat:
        lines.append("TG_CHAT_ID=" + chat)
    open(env, "w").write("\n".join(lines) + "\n")
    logs = []
    fake = fake or Fake()
    tg = tgrelay.Telegram("123456789:" + "A" * 35, http_post=fake, sleep=lambda s: None, max_attempts=1)
    r = tgrelay.Relay(root=root, tg=tg, chat_id=chat or None, sleep=lambda s: None,
                      log=lambda m, level="info": logs.append((level, m)), env_path=__import__("pathlib").Path(env),
                      status=tgrelay.StatusWriter(__import__("pathlib").Path(os.path.join(root, "status.json"))))
    r.load_settings(force=True)
    r.logs = logs
    r.fake = fake
    return r


def gmsg(uid, text, mid, chat=-100):
    return {"message_id": mid, "chat": {"id": chat, "type": "supergroup"}, "from": {"id": uid}, "text": text}


def users():
    return [x for x in comms.load_records() if x.get("author") == "user"]


# --- fail closed
r = mk(allowed="")
check("empty_allowlist_refuses_start", r.startup_refusal() != "")
r.tick = lambda: setattr(r, "stopping", True)       # check 가 빠지면 run 이 한 바퀴 돌고 True 로 끝난다(무한루프 방지)
check("run_returns_false_and_logs", r.run() is False and any("시작 거부" in m for _l, m in r.logs))
r.logs.clear()
n0 = len(users())
check("empty_allowlist_blocks_messages", r.handle_message(gmsg(42, "hi", 1)) == 0 and len(users()) == n0)
r = mk(allowed="", any_sender=True)
check("explicit_optout_starts", r.startup_refusal() == "")
check("optout_accepts_messages", r.handle_message(gmsg(42, "hi optout", 2)) == 1 and len(users()) == n0 + 1)
r = mk(allowed="7")
check("allowlist_starts", r.startup_refusal() == "")
check("unlisted_blocked", r.handle_message(gmsg(8, "evil", 3)) == 0)
os.environ["COMMS_ENV_FILE"] = os.path.join(TMP, "main.env")
open(os.environ["COMMS_ENV_FILE"], "w").write("TG_BOT_TOKEN=123456789:" + "A" * 35 + "\n")
_real_tick = tgrelay.Relay.tick
tgrelay.Relay.tick = lambda self: setattr(self, "stopping", True)   # 검사가 빠져도 네트워크/무한루프 없이 실패
try:
    rc_main = tgrelay.main()
finally:
    tgrelay.Relay.tick = _real_tick
check("main_exit_78_without_allowlist", rc_main == tgrelay.EXIT_CONFIG, rc_main)

# --- never auto-register a chat id from an unlisted sender
r = mk(allowed="7", chat="")
r.handle_message(gmsg(8, "register me", 4, chat=-555))
check("unlisted_cannot_register_chat", r.chat_id == "" and "TG_CHAT_ID" not in open(str(r.env_path)).read())
r = mk(allowed="", any_sender=True, chat="")
r.handle_message(gmsg(8, "register me", 5, chat=-556))
check("optout_mode_does_not_register_chat", r.chat_id == "" and "TG_CHAT_ID" not in open(str(r.env_path)).read())
r = mk(allowed="7", chat="")
r.handle_message(gmsg(7, "hello", 6, chat=-557))
check("listed_sender_registers_chat", r.chat_id == "-557")
env_text_before = open(str(r.env_path)).read()
check("env_file_never_modified", "TG_CHAT_ID" not in env_text_before and not hasattr(tgrelay, "write_env_value"))
check("chat_id_persisted_in_state_file",
      json.load(open(str(r.root / "state" / "comms_chat_id.json"), encoding="utf-8"))["chat_id"] == "-557")
# restart: a new relay on the same root (no TG_CHAT_ID anywhere) picks the saved id up ...
r_b = tgrelay.Relay(root=str(r.root), tg=tgrelay.Telegram("123456789:" + "A" * 35, http_post=Fake(), max_attempts=1),
                    chat_id=None, sleep=lambda s_: None, log=lambda m, level="info": None, env_path=r.env_path,
                    status=tgrelay.StatusWriter(__import__("pathlib").Path(os.path.join(str(r.root), "status2.json"))))
r_b.load_settings(force=True)
check("saved_chat_id_loaded_at_startup", r_b.chat_id == "-557", r_b.chat_id)
# ... and an env value takes precedence over the saved one
open(str(r.env_path), "a").write("TG_CHAT_ID=-999\n")
r_c = tgrelay.Relay(root=str(r.root), tg=tgrelay.Telegram("123456789:" + "A" * 35, http_post=Fake(), max_attempts=1),
                    chat_id=None, sleep=lambda s_: None, log=lambda m, level="info": None, env_path=r.env_path,
                    status=tgrelay.StatusWriter(__import__("pathlib").Path(os.path.join(str(r.root), "status3.json"))))
r_c.load_settings(force=True)
check("env_chat_id_beats_saved", r_c.chat_id == "-999", r_c.chat_id)
# read-only env file (hardened unit): registration still works and the file is untouched
r_ro = mk(allowed="7", chat="")
_ro_before = open(str(r_ro.env_path)).read()
if os.name == "posix":
    os.chmod(str(r_ro.env_path), 0o444)
r_ro.handle_message(gmsg(7, "hello ro", 77, chat=-558))
check("registration_works_with_readonly_env",
      r_ro.chat_id == "-558" and open(str(r_ro.env_path)).read() == _ro_before
      and os.path.exists(str(r_ro.root / "state" / "comms_chat_id.json")))

# --- origin + dedup
r = mk(allowed="7")
r.handle_message(gmsg(7, "origin check", 10))
rec = users()[-1]
check("record_origin_telegram", rec.get("origin") == "telegram" and rec["author"] == "user" and rec["text"] == "origin check")
n1 = len(users())
check("duplicate_delivery_not_reposted", r.handle_message(gmsg(7, "origin check", 10)) == 0 and len(users()) == n1)

# --- per-sender rate limit
r = mk(allowed="7,9", rate=3)
t = [1000.0]
r._clock = lambda: t[0]
n2 = len(users())
got = [r.handle_message(gmsg(7, "m%d" % i, 100 + i)) for i in range(5)]
check("rate_limit_per_sender", got == [1, 1, 1, 0, 0] and len(users()) == n2 + 3, got)
check("rate_limit_other_sender_unaffected", r.handle_message(gmsg(9, "other", 200)) == 1)
t[0] += 61
check("rate_limit_window_resets", r.handle_message(gmsg(7, "later", 300)) == 1)

# --- offset saved only after handling (no loss when the process dies in between)
r = mk(allowed="7")
seen_offset = []
real_handle = r.handle_message


def dying(msg):
    seen_offset.append(r.state.get("tg_offset", 0))
    raise RuntimeError("process died")


r.handle_message = dying
upd = {"ok": True, "result": [{"update_id": 50, "message": gmsg(7, "must not be lost", 400)}]}
r.tg_updates = upd
r._tg.get_updates = lambda offset, poll_timeout=20: upd
res = raises(r.poll_once, RuntimeError)
check("offset_not_advanced_when_handling_fails", res is not None and r.state.get("tg_offset", 0) == 0 and seen_offset == [0])
saved = tgrelay.commslib.read_json(r.state_file, {})
check("offset_not_persisted_before_handling", saved.get("tg_offset", 0) == 0)
r.handle_message = real_handle
n3 = len(users())
r.poll_once()
check("message_delivered_after_restart", len(users()) == n3 + 1 and r.state["tg_offset"] == 51)
# poison update: skipped after MAX_POISON_TRIES so it cannot block forever
r = mk(allowed="7")
r.handle_message = dying
upd = {"ok": True, "result": [{"update_id": 60, "message": gmsg(7, "poison", 401)}]}
r._tg.get_updates = lambda offset, poll_timeout=20: upd
outcomes = []
for _ in range(tgrelay.MAX_POISON_TRIES):
    outcomes.append(raises(r.poll_once, RuntimeError) is not None)
check("poison_update_eventually_skipped", outcomes == [True] * (tgrelay.MAX_POISON_TRIES - 1) + [False]
      and r.state["tg_offset"] == 61, (outcomes, r.state.get("tg_offset")))

# --- dead letter for permanently failing outbound record
fk = Fake()
fk.fail_code = 400
r = mk(allowed="7", fake=fk)
r.forward_once()                                   # first start: position at the tail
comms.post("claude", "note", "BAD record")
good = comms.post("claude", "note", "good record")
check("dead_letter_threshold_constant", tgrelay.DEAD_LETTER_AFTER == 5)
for i in range(4):                                 # literal: 4 failures must NOT dead-letter yet
    r.forward_once()
check("bad_record_blocks_until_limit",
      not any("good record" in s for s in fk.sent)
      and not os.path.exists(str(r.root / "comms" / "relay_deadletter.jsonl")) and r.state["last_id"] != good["id"])
r.forward_once()                                   # the 5th failure dead-letters
check("bad_record_dead_lettered_and_queue_moves",
      any("good record" in s for s in fk.sent) and r.state["last_id"] == good["id"]
      and os.path.exists(str(r.root / "comms" / "relay_deadletter.jsonl")))
dl = [json.loads(x) for x in open(str(r.root / "comms" / "relay_deadletter.jsonl"), encoding="utf-8")]
check("deadletter_entry_has_no_text", dl and dl[0]["attempts"] == 5 and "text" not in dl[0])
# transient failures (5xx / network) are never dead-lettered
fk2 = Fake()
fk2.fail_code = 503
r = mk(allowed="7", fake=fk2)
r.forward_once()
rec = comms.post("claude", "note", "BAD but transient")
for _ in range(tgrelay.DEAD_LETTER_AFTER * 3):
    r.forward_once()
check("transient_errors_not_dead_lettered",
      r.state["last_id"] != rec["id"] and not os.path.exists(str(r.root / "comms" / "relay_deadletter.jsonl")))

# --- token/bot/chat level errors are a blocking config error: never dead-letter, never advance last_id
for code, desc in ((401, "Unauthorized"), (403, "Forbidden: bot was blocked by the user"),
                   (404, "Not Found"), (400, "Bad Request: chat not found")):
    fk3 = Fake()
    fk3.fail_code, fk3.desc, fk3.fail_all = code, desc, True
    r = mk(allowed="7", fake=fk3)
    r.forward_once()
    recs3 = [comms.post("claude", "note", "pending %d-%d" % (code, i)) for i in range(3)]
    t = [500.0]
    r._clock = lambda: t[0]
    for _ in range(12):
        r.forward_once()
    st3 = tgrelay.commslib.read_json(r.state_file, {})
    stat = tgrelay.commslib.read_json(r.status.path, {})
    check("config_error_%d_never_dead_letters" % code,
          not os.path.exists(str(r.root / "comms" / "relay_deadletter.jsonl")), code)
    check("config_error_%d_does_not_advance" % code, r.state["last_id"] != recs3[0]["id"]
          and st3.get("last_id") != recs3[0]["id"] and not r.state.get("fail"), (code, r.state.get("last_id")))
    check("config_error_%d_surfaced_and_logged_once" % code,
          "config_error" in stat and sum(1 for _l, m in r.logs if "전송 설정 오류" in m) == 1, (code, stat))
    t[0] += 61
    r.forward_once()
    check("config_error_%d_logs_again_after_interval" % code,
          sum(1 for _l, m in r.logs if "전송 설정 오류" in m) == 2, code)
    fk3.fail_code = 0                              # config fixed -> queue drains in order, nothing lost
    t[0] += 61
    r.forward_once()
    check("config_error_%d_recovers" % code, sum(1 for x in fk3.sent if "pending %d-" % code in x) == 3, code)

# --- /locks handles a corrupt locks file like /status
rr = mk(allowed="7")
open(comms.locks_path(), "w", encoding="utf-8").write("{broken")
rr.handle_command("/locks", gmsg(7, "/locks", 900))
check("slash_locks_corrupt_message", any("손상" in x for x in rr.fake.sent), rr.fake.sent)
os.unlink(comms.locks_path())

# --- directory lock <-> path under it (prefix overlap on canonical paths)
os.makedirs(os.path.join(TMP, "repo", "src", "sub"), exist_ok=True)
open(os.path.join(TMP, "repo", "src", "sub", "c.py"), "w").write("x")
ok, _ = comms.lock_files("claude", ["src"], 600, "dir", agent="agent-1")
ok2, c2 = comms.lock_files("pickle", ["src/sub/c.py"], 600, "file", agent="agent-2")
check("dir_lock_blocks_file_under_it", ok and not ok2 and c2, (ok2, c2))
ok3, _ = comms.lock_files("claude", ["src/sub/c.py"], 600, "own file", agent="agent-1")
check("same_holder_dir_and_file_ok", ok3)
comms.unlock_files("claude", ["src", "src/sub/c.py"], agent="agent-1")
comms.lock_files("pickle", ["src/sub/c.py"], 600, "file", agent="agent-2")
ok4, c4 = comms.lock_files("claude", ["./src/"], 600, "dir", agent="agent-1")
check("file_lock_blocks_dir_above_it", not ok4 and c4, (ok4, c4))
ok5, _ = comms.lock_files("claude", ["src/a.py"], 600, "sibling", agent="agent-1")
check("sibling_not_blocked_by_other_file_lock", ok5)
check("prefix_name_not_confused", not comms._overlaps("src/ab", "src/a") and comms._overlaps("src", "src/a"))
comms.unlock_files("pickle", ["src/sub/c.py"], agent="agent-2")
comms.unlock_files("claude", ["src/a.py"], agent="agent-1")

# secrets never reach the logs
check("token_not_logged", not any("A" * 35 in m for _l, m in r.logs))

print("test_upg_h2 (comms): %d checks, %d failed%s" % (N[0], len(FAILS), (" -> " + ", ".join(FAILS)) if FAILS else ""))
sys.exit(1 if FAILS else 0)
