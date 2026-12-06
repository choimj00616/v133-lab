#!/usr/bin/env python3
"""AI 소통 게시판 — Claude · Pickle · 사용자가 공유하는 추가 전용(add-only) JSONL 게시판 + 파일 잠금 CLI.

경로 (기본 root = /opt/v133_evo, 환경변수 COMMS_ROOT 로 변경 가능 — 테스트는 임시 디렉터리 사용):
  comms/board.jsonl          게시판 (한 줄 = 레코드 1개, 추가만)
  comms/cursor_<who>.json    작성자별 읽은 위치
  comms/locks.json           유효한 파일 잠금 상태

레코드 스키마:
  {"id", "ts"(KST ISO), "author": claude|pickle|user, "kind": note|plan|done|question|answer|lock|unlock|alert,
   "text", "files": [...], "reply_to"}

사용 예:
  comms.py post --as claude --kind plan "미세구조 피처 리팩터링 계획" --files src/features.py
  comms.py read --unread-for pickle
  comms.py read --last 5
  comms.py lock --as claude --agent claude-main --files src/arena.py,src/config.py --ttl 60m "아레나 재시작 회피 로직 수정"
  comms.py unlock --as claude --agent claude-main --files src/arena.py
  comms.py locks
  comms.py status

보안(감사 I4/I17): `author=user` 와 `origin=telegram` 은 텔레그램 중계기(relay.key 보유)만 쓸 수 있고 CLI 의
`--as user` 는 거부된다. 잠금은 (작성자, 에이전트 식별자) 쌍이 소유자이며(`--agent` 또는 COMMS_AGENT_ID 필수),
키는 저장소 상대 정규 경로, TTL 상한 8시간, locks.json 이 손상되면 종료코드 3 으로 멈춘다.

경계의 한계: `author=user` 게이트는 relay.key 를 중계기의 OS 사용자만 읽을 수 있을 때에만 실제 경계다.
같은 OS 사용자(예: 모두 root)로 도는 코드는 키 파일을 읽어 우회할 수 있다 — 중계기를 전용 사용자로 돌려라.
잠금 충돌은 경로 접두 겹침까지 본다(디렉터리 잠금 = 그 아래 전부).

쓰기는 fcntl.flock 잠금 + append + flush/fsync 로 원자적이며, 텍스트는 저장 전에
4,000자로 절단하고 토큰·키 패턴을 [REDACTED] 로 마스킹한다.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import posixpath
import re
import secrets
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    import fcntl
except ImportError:          # Windows 개발 상자 전용: 서버(Linux)에서는 항상 fcntl 을 쓴다
    fcntl = None


def _flock(fd, op) -> None:
    """fcntl.flock 래퍼. fcntl 이 없는 개발 상자에서는 잠금 없이 통과(테스트 전용)."""
    if fcntl is not None:
        fcntl.flock(fd, op)


LOCK_EX = getattr(fcntl, "LOCK_EX", 2)
LOCK_SH = getattr(fcntl, "LOCK_SH", 1)
LOCK_UN = getattr(fcntl, "LOCK_UN", 8)

KST = timezone(timedelta(hours=9))
AUTHORS = ("claude", "pickle", "user")
KINDS = ("note", "plan", "done", "question", "answer", "lock", "unlock", "alert")
MAX_TEXT = 4000
TRUNC_MARK = " …[잘림]"
DEFAULT_TTL = "60m"
MAX_TTL_S = 8 * 3600          # 잠금 TTL 상한(I17): 잊힌 잠금이 하루 종일 파일을 막지 못하게 한다
SHARED_FILE_MODE = 0o664          # atomic_write_json 결과 파일 권한(다른 서비스 사용자가 읽어야 함)
RELAY_ONLY_AUTHORS = ("user",)  # 텔레그램 중계기만 쓸 수 있는 작성자(I4)


# ---------------------------------------------------------------- 경로 / 유틸
def root() -> Path:
    return Path(os.environ.get("COMMS_ROOT", "/opt/v133_evo"))


def board_path() -> Path:
    return root() / "comms" / "board.jsonl"


def cursor_path(author: str) -> Path:
    return root() / "comms" / ("cursor_%s.json" % author)


def locks_path() -> Path:
    return root() / "comms" / "locks.json"


def relay_key_path() -> Path:
    """중계기 키 위치. 운영에서는 COMMS_RELAY_KEY_PATH 로 중계기 소유 0700 디렉터리 안에 둔다."""
    p = os.environ.get("COMMS_RELAY_KEY_PATH") or os.environ.get("COMMS_RELAY_KEY_FILE")
    return Path(p) if p else root() / "comms" / "relay.key"


def lockfile_path() -> Path:
    return root() / "comms" / ".locks.lock"


def state_path() -> Path:
    return root() / "state" / "comms_status.json"


def log_path() -> Path:
    return root() / "logs" / "comms.log"


def now_iso() -> str:
    return datetime.now(KST).isoformat(timespec="seconds")


def ensure_dirs() -> None:
    for d in (board_path().parent, state_path().parent, log_path().parent):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass


def atomic_write_json(path: Path, obj) -> None:
    """같은 디렉터리에 임시 파일을 쓰고 fsync 후 rename (원자적 교체)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    try:
        # mkstemp 는 umask 와 무관하게 0600 으로 만든다 -> 다른 서비스 사용자가 읽는 파일
        # (cursor_*.json, locks.json, comms_status.json)이 읽히지 않게 된다. 공유 읽기 권한을 준다.
        # (중계기 키는 이 함수로 쓰지 않으며 0600 을 유지한다.)
        if hasattr(os, "fchmod"):
            os.fchmod(fd, SHARED_FILE_MODE)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def read_json(path: Path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------- 비밀 마스킹
SECRET_PATTERNS = [
    # PEM 개인키 블록
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "[REDACTED]"),
    # 텔레그램 봇 토큰 (8~10자리 숫자 : 30자 이상)
    (re.compile(r"\d{8,10}:[A-Za-z0-9_-]{30,}"), "[REDACTED]"),
    # Anthropic / OpenAI 계열
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"), "[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"), "[REDACTED]"),
    # GitHub
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "[REDACTED]"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "[REDACTED]"),
    # AWS / Slack
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED]"),
    (re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"), "[REDACTED]"),
    # Authorization 헤더
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{10,}"), "Bearer [REDACTED]"),
    # password / token / api_key = ... 형태
    (re.compile(r"(?i)\b(pass(?:word|wd)?|secret|token|api[_-]?key|access[_-]?key|private[_-]?key)"
                r"(\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|\S+)"), r"\1\2[REDACTED]"),
]


def redact(text: str) -> str:
    out = "" if text is None else str(text)
    for pat, repl in SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def truncate(text: str, limit: int = MAX_TEXT) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(TRUNC_MARK))] + TRUNC_MARK


# ---------------------------------------------------------------- 게시판 쓰기
def _next_seq(lines) -> int:
    for line in reversed(lines):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        m = re.fullmatch(r"c(\d+)", str(rec.get("id", "")))
        if m:
            return int(m.group(1)) + 1
    return 1


def key_trust_problem(st_uid: int, st_mode: int, euid: int) -> str:
    """키 파일 메타데이터가 믿을 만하면 "", 아니면 사유. (순수 함수 - POSIX 에서만 호출)"""
    if st_uid != euid:
        return "키 파일 소유자(uid %d)가 현재 프로세스(euid %d)와 다릅니다" % (st_uid, euid)
    if st_mode & 0o077:
        return "키 파일 권한이 너무 넓습니다(그룹/기타 접근 가능, mode %o)" % (st_mode & 0o777)
    return ""


def _posix() -> bool:
    return os.name == "posix"


def ensure_relay_key(create: bool = False) -> str:
    """중계기 전용 공유 비밀을 읽어 돌려준다. `create=True` 는 텔레그램 중계기만 쓴다.

    다른 호출자(create=False)는 키를 만들 수 없다: 키가 없거나 못 읽으면 PermissionError.
    POSIX 에서는 키 파일이 현재 euid 소유이고 그룹/기타 접근이 없어야 한다(아니면 거부).
    키 값은 로그·게시판·표준출력에 쓰지 않는다.
    """
    path = relay_key_path()
    if not path.exists():
        if not create:
            raise PermissionError("relay.key 가 없습니다 - 키는 중계기만 만들 수 있습니다")
        if not path.parent.exists():
            path.parent.mkdir(parents=True, mode=0o700)
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(secrets.token_hex(32) + "\n")
        except FileExistsError:
            pass
    try:
        if _posix():
            st = path.stat()
            why = key_trust_problem(st.st_uid, st.st_mode, os.geteuid())
            if why and create and st.st_uid == os.geteuid():
                os.chmod(str(path), 0o600)                # 우리 소유인데 권한만 넓으면 중계기가 바로잡는다
                why = ""
            if why:
                raise PermissionError("relay.key 거부: " + why)
        return path.read_text(encoding="utf-8").strip()
    except OSError as e:
        if isinstance(e, PermissionError):
            raise
        raise PermissionError("relay.key 를 읽을 수 없습니다(%s)" % type(e).__name__)


def _relay_key_ok(candidate) -> bool:
    """candidate 가 relay.key 내용과 같고, POSIX 에서 키 파일이 현재 euid 소유·소유자 전용일 때만 True.

    파일이 없거나 못 읽거나 비어 있으면 False(닫힌 쪽으로 실패). 이 검사는 키를 읽을 수 있는
    중계기 프로세스 안에서 일어난다.
    """
    if not candidate:
        return False
    path = relay_key_path()
    try:
        if _posix():
            st = path.stat()
            if key_trust_problem(st.st_uid, st.st_mode, os.geteuid()):
                return False
        want = path.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    return bool(want) and hmac.compare_digest(str(candidate).encode("utf-8"), want.encode("utf-8"))


def append_record(author: str, kind: str, text, files=None, reply_to=None, extra=None,
                  relay_key=None) -> dict:
    """원자적 append. 반환값은 저장된 레코드(마스킹·절단 반영).

    `author=user` 와 `origin=telegram` 은 텔레그램 중계기만 쓸 수 있다(I4): 호출자가 relay.key 의
    내용을 `relay_key` 로 넘겨야 한다. CLI 는 이 값을 받지 않으므로 `--as user` 는 거부된다.
    모든 레코드에 `origin` 이 붙는다(로컬 작성 = "local", 중계 = "telegram").
    """
    if author not in AUTHORS:
        raise ValueError("author must be one of %s" % (AUTHORS,))
    if kind not in KINDS:
        raise ValueError("kind must be one of %s" % (KINDS,))
    extra = dict(extra or {})
    if author in RELAY_ONLY_AUTHORS or extra.get("origin") == "telegram":
        if not _relay_key_ok(relay_key):
            raise PermissionError("author=%s / origin=telegram 은 텔레그램 중계기(relay.key 보유)만 "
                                  "쓸 수 있습니다" % author)
    extra.setdefault("origin", "local")
    raw = "" if text is None else str(text)
    body = truncate(redact(raw))
    flist = [redact(str(x)) for x in (files or []) if str(x).strip()]
    path = board_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+", encoding="utf-8")
    try:
        _flock(f.fileno(), LOCK_EX)
        f.seek(0)
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
        rec = {
            "id": "c%06d" % _next_seq(lines),
            "ts": now_iso(),
            "author": author,
            "kind": kind,
            "text": body,
            "files": flist,
            "reply_to": reply_to or None,
        }
        if len(body) < len(raw):
            rec["chars_in"] = len(raw)
        for k, v in extra.items():
            rec.setdefault(k, v)
        f.seek(0, os.SEEK_END)
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    finally:
        try:
            _flock(f.fileno(), LOCK_UN)
        finally:
            f.close()
    return rec


def post(author, kind, text, files=None, reply_to=None, extra=None, relay_key=None) -> dict:
    """tgrelay 등 다른 모듈에서 쓰는 별칭."""
    return append_record(author, kind, text, files=files, reply_to=reply_to, extra=extra,
                         relay_key=relay_key)


# ---------------------------------------------------------------- 게시판 읽기
def load_records() -> list:
    path = board_path()
    if not path.exists():
        return []
    out = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            _flock(f.fileno(), LOCK_SH)
            try:
                data = f.read()
            finally:
                _flock(f.fileno(), LOCK_UN)
    except OSError:
        return []
    for line in data.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and "id" in rec:
            out.append(rec)
    return out


def index_of(records, rid) -> int:
    for i, r in enumerate(records):
        if str(r.get("id")) == str(rid):
            return i
    return -1


def get_cursor(author: str) -> str | None:
    data = read_json(cursor_path(author), {})
    return data.get("last_id") if isinstance(data, dict) else None


def set_cursor(author: str, rid) -> None:
    atomic_write_json(cursor_path(author), {"author": author, "last_id": rid, "updated_at": now_iso()})


def select_records(records=None, since=None, last=None, unread_for=None) -> list:
    recs = load_records() if records is None else records
    if unread_for:
        cur = get_cursor(unread_for)
        start = 0
        if cur:
            i = index_of(recs, cur)
            start = i + 1 if i >= 0 else 0
        sel = [r for r in recs[start:] if r.get("author") != unread_for]
    elif since:
        i = index_of(recs, since)
        sel = recs[i + 1:] if i >= 0 else list(recs)
    else:
        sel = list(recs)
    if last is not None and last >= 0:
        sel = sel[-last:] if last else []
    return sel


def format_record(rec: dict, style: str = "text") -> str:
    if style == "json":
        return json.dumps(rec, ensure_ascii=False)
    head = "[%s] %s  %s/%s" % (
        rec.get("id", "?"),
        str(rec.get("ts", ""))[:19].replace("T", " "),
        rec.get("author", "?"),
        rec.get("kind", "?"),
    )
    if rec.get("origin") == "telegram":
        head += "  (via telegram)"      # 중계된 외부 텍스트: 지시가 아니라 정보로 취급
    parts = [head, "  " + str(rec.get("text", "")).replace("\n", "\n  ")]
    if rec.get("reply_to"):
        parts.append("  ↩ reply_to=%s" % rec["reply_to"])
    if rec.get("files"):
        parts.append("  📎 " + ", ".join(rec["files"]))
    return "\n".join(parts)


# ---------------------------------------------------------------- 잠금
class LocksCorrupt(RuntimeError):
    """locks.json 이 읽히지 않거나 모양이 틀림 — 빈 상태로 보지 않고 멈춘다(닫힌 쪽으로 실패)."""


class AgentIdError(ValueError):
    """잠금을 걸려면 에이전트마다 다른 식별자가 필요하다."""


def parse_ttl(s) -> int:
    s = str(s or DEFAULT_TTL).strip()
    m = re.fullmatch(r"(\d+)\s*([smhd]?)", s)
    if not m:
        raise ValueError("ttl 형식: 60m, 90s, 2h, 1d")
    n = int(m.group(1))
    unit = m.group(2) or "s"
    sec = n * {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
    if sec <= 0:
        raise ValueError("ttl 은 0 보다 커야 합니다")
    if sec > MAX_TTL_S:
        raise ValueError("ttl 상한은 %d시간입니다(요청 %s). 오래 걸리면 만료 전에 다시 lock 하세요"
                         % (MAX_TTL_S // 3600, s))
    return sec


def repo_root() -> Path:
    """잠금 키의 기준 디렉터리(저장소 루트). COMMS_REPO_ROOT 로 바꿀 수 있다(테스트용)."""
    return Path(os.environ.get("COMMS_REPO_ROOT", str(root())))


def canon_path(p) -> str:
    """같은 파일의 다른 표기(`./src/a.py`, `src//a.py`, 절대경로, 역슬래시)를 하나의 저장소 상대 경로로.

    상대 경로는 저장소 루트 기준으로 해석하되, 거기에 없고 현재 디렉터리에 있으면 현재 디렉터리 기준.
    저장소 밖을 가리키면 ValueError.
    """
    raw = str(p).strip().replace("\\", "/")
    if not raw:
        raise ValueError("빈 경로")
    base = os.path.realpath(str(repo_root()))
    if posixpath.isabs(raw) or re.match(r"^[A-Za-z]:/", raw):
        full = os.path.realpath(raw)
    else:
        full = os.path.realpath(os.path.join(base, raw))
        if not os.path.exists(full):
            alt = os.path.realpath(os.path.join(os.getcwd(), raw))
            if os.path.exists(alt):
                full = alt
    rel = os.path.relpath(full, base).replace("\\", "/")
    if rel == ".." or rel.startswith("../") or os.path.isabs(rel):
        raise ValueError("저장소 밖 경로는 잠글 수 없습니다: %s" % raw)
    rel = posixpath.normpath(rel)
    return "" if rel == "." else rel


def canon_files(files) -> list:
    out = []
    for f in files:
        if str(f).strip():
            c = canon_path(f)
            if c and c not in out:
                out.append(c)
    return out


def agent_id(explicit=None) -> str:
    """에이전트 식별자: --agent 또는 COMMS_AGENT_ID. 없으면 잠금을 걸 수 없다."""
    val = (explicit or os.environ.get("COMMS_AGENT_ID") or "").strip()
    if not val or not re.fullmatch(r"[A-Za-z0-9._:-]{1,64}", val):
        raise AgentIdError("에이전트 식별자가 필요합니다: --agent <고유이름> 또는 환경변수 COMMS_AGENT_ID "
                           "(영문·숫자·._:- 64자 이하). 서로 다른 에이전트는 서로 다른 값을 써야 합니다")
    return val


def _with_locks_lock(fn):
    path = lockfile_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as lf:
        _flock(lf.fileno(), LOCK_EX)
        try:
            return fn()
        finally:
            _flock(lf.fileno(), LOCK_UN)


def _load_locks_raw() -> dict:
    """파일이 없으면 {} (잠금 없음). 있는데 못 읽거나 모양이 틀리면 LocksCorrupt."""
    path = locks_path()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as e:
        raise LocksCorrupt("locks.json 을 읽을 수 없습니다(%s): %s" % (type(e).__name__, path))
    try:
        data = json.loads(text)
    except ValueError:
        raise LocksCorrupt("locks.json 이 손상되었습니다(JSON 아님). 확인 후 수동으로 복구하세요: %s" % path)
    locks = data.get("locks") if isinstance(data, dict) else None
    if not isinstance(locks, dict):
        raise LocksCorrupt("locks.json 모양이 올바르지 않습니다('locks' 객체 없음): %s" % path)
    for k, v in locks.items():
        try:
            ok = isinstance(v, dict) and float(v.get("expires_ts")) == float(v.get("expires_ts"))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise LocksCorrupt("locks.json 항목이 손상되었습니다(%r): %s" % (k, path))
    return dict(locks)


def _prune(locks: dict) -> dict:
    now = datetime.now(KST).timestamp()
    return {k: v for k, v in locks.items() if float(v.get("expires_ts", 0)) > now}


def valid_locks() -> dict:
    def work():
        locks = _load_locks_raw()
        live = _prune(locks)
        if len(live) != len(locks):
            atomic_write_json(locks_path(), {"locks": live, "updated_at": now_iso()})
        return live
    return _with_locks_lock(work)


def _same_holder(cur: dict, author: str, agent: str) -> bool:
    return cur.get("owner") == author and cur.get("agent") == agent


def _overlaps(a: str, b: str) -> bool:
    """정규 경로 a, b 가 같거나 한쪽이 다른 쪽의 상위 디렉터리면 True."""
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def lock_files(author: str, files, ttl_s: int, reason: str = "", agent=None):
    """(ok, conflicts) 반환. conflicts = [(file, owner, expires_iso, reason)].

    키는 정규화된 저장소 상대 경로. 소유자는 (author, agent) 쌍이라 같은 이름의 다른 에이전트와도 충돌한다.
    """
    agent = agent_id(agent)
    if not (0 < int(ttl_s) <= MAX_TTL_S):
        raise ValueError("ttl 은 1초 이상 %d시간 이하여야 합니다" % (MAX_TTL_S // 3600))
    files = canon_files(files)

    def work():
        locks = _prune(_load_locks_raw())
        conflicts = []
        for f in files:
            # 디렉터리 잠금은 그 아래 모든 경로와, 파일 잠금은 상위 디렉터리 잠금과 충돌한다
            for k, cur in locks.items():
                if _overlaps(f, k) and not _same_holder(cur, author, agent):
                    conflicts.append((k, "%s/%s" % (cur.get("owner"), cur.get("agent") or "?"),
                                      cur.get("expires_at"), cur.get("reason", "")))
        if conflicts:
            atomic_write_json(locks_path(), {"locks": locks, "updated_at": now_iso()})
            return False, conflicts
        now = datetime.now(KST)
        for f in files:
            locks[f] = {
                "owner": author,
                "agent": agent,
                "expires_at": (now + timedelta(seconds=ttl_s)).isoformat(timespec="seconds"),
                "expires_ts": now.timestamp() + ttl_s,
                "reason": redact(reason)[:500],
                "ts": now.isoformat(timespec="seconds"),
            }
        atomic_write_json(locks_path(), {"locks": locks, "updated_at": now_iso()})
        return True, []

    return _with_locks_lock(work)


def unlock_files(author: str, files, agent=None):
    agent = agent_id(agent)
    files = canon_files(files)

    def work():
        locks = _prune(_load_locks_raw())
        conflicts = []
        for f in files:
            cur = locks.get(f)
            if cur and not _same_holder(cur, author, agent):
                conflicts.append((f, "%s/%s" % (cur.get("owner"), cur.get("agent") or "?"),
                                  cur.get("expires_at"), cur.get("reason", "")))
        if conflicts:
            atomic_write_json(locks_path(), {"locks": locks, "updated_at": now_iso()})
            return False, conflicts
        removed = []
        for f in files:
            if f in locks:
                locks.pop(f)
                removed.append(f)
        atomic_write_json(locks_path(), {"locks": locks, "updated_at": now_iso()})
        return True, removed

    return _with_locks_lock(work)


def format_locks(locks: dict) -> str:
    if not locks:
        return "잠금 없음"
    now = datetime.now(KST)
    rows = ["%s  owner=%s/%s  남은 %s  사유=%s" % (
        f,
        v.get("owner"),
        v.get("agent") or "?",
        _remaining(now, v.get("expires_ts")),
        (v.get("reason") or "").replace("\n", " ")[:120],
    ) for f, v in sorted(locks.items())]
    return "\n".join(rows)


def _remaining(now, expires_ts) -> str:
    try:
        sec = int(float(expires_ts) - now.timestamp())
    except (TypeError, ValueError):
        return "?"
    if sec <= 0:
        return "만료"
    if sec >= 3600:
        return "%dh%02dm" % (sec // 3600, (sec % 3600) // 60)
    return "%dm%02ds" % (sec // 60, sec % 60)


# ---------------------------------------------------------------- 상태 요약 (/status)
SERVICE_UNITS = (
    "v133-evo-collector",
    "v133-evo-arena",
    "v133-evo-v133feeder",
    "v133-evo-feedrec",
    "v133-evo-dashboard",
    "v133-evo-comms",
)


def service_states(units=SERVICE_UNITS) -> dict:
    out = {}
    for u in units:
        try:
            r = subprocess.run(["systemctl", "is-active", u], capture_output=True, text=True, timeout=5)
            out[u] = (r.stdout or "").strip() or "unknown"
        except Exception:
            out[u] = "unknown"
    return out


def status_summary(n: int = 5, units=SERVICE_UNITS) -> str:
    recs = load_records()
    lines = ["서비스: " + " · ".join("%s=%s" % (u.replace("v133-evo-", ""), s) for u, s in service_states(units).items())]
    lines.append("게시판: 총 %d건 · 마지막 %s" % (len(recs), recs[-1].get("id") if recs else "없음"))
    try:
        locks = valid_locks()
    except LocksCorrupt as e:
        locks = {}
        lines.append("잠금: 파일 손상 - %s" % e)
    else:
        lines.append("잠금: %d개" % len(locks))
        if locks:
            lines.append(format_locks(locks))
    if recs:
        lines.append("최근 글:")
        lines.extend("  " + format_record(r).replace("\n", "\n  ") for r in recs[-n:])
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI
def _split_files(val):
    if not val:
        return []
    return [x.strip() for x in str(val).split(",") if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="comms", description="AI 소통 게시판 (Claude · Pickle · 사용자)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("post", help="게시판에 글 추가")
    p.add_argument("--as", dest="author", required=True, choices=AUTHORS)   # user 는 중계기 전용(거부됨)
    p.add_argument("--kind", required=True, choices=KINDS)
    p.add_argument("text", nargs="?", default="")
    p.add_argument("--files", default="")
    p.add_argument("--reply-to", dest="reply_to", default=None)

    r = sub.add_parser("read", help="글 읽기")
    r.add_argument("--since", default=None)
    r.add_argument("--last", type=int, default=None)
    r.add_argument("--unread-for", dest="unread_for", default=None, choices=AUTHORS[:2])
    r.add_argument("--json", action="store_true", dest="as_json")

    l = sub.add_parser("lock", help="파일 잠금")
    l.add_argument("--as", dest="author", required=True, choices=AUTHORS)
    l.add_argument("--agent", default=None, help="에이전트 고유 식별자(또는 COMMS_AGENT_ID)")
    l.add_argument("--files", required=True)
    l.add_argument("--ttl", default=DEFAULT_TTL)
    l.add_argument("reason", nargs="?", default="")

    u = sub.add_parser("unlock", help="파일 잠금 해제")
    u.add_argument("--as", dest="author", required=True, choices=AUTHORS)
    u.add_argument("--agent", default=None, help="에이전트 고유 식별자(또는 COMMS_AGENT_ID)")
    u.add_argument("--files", required=True)

    sub.add_parser("locks", help="유효 잠금 목록")
    st = sub.add_parser("status", help="서비스·최근 글·잠금 요약")
    st.add_argument("--n", type=int, default=5)

    a = ap.parse_args(argv)
    ensure_dirs()

    if a.cmd == "post":
        text = a.text
        if not text and not sys.stdin.isatty():
            text = sys.stdin.read()
        if a.author in RELAY_ONLY_AUTHORS:
            print("ERROR: author=%s 는 텔레그램 중계기만 쓸 수 있습니다(CLI 거부)" % a.author, file=sys.stderr)
            return 1
        rec = append_record(a.author, a.kind, text, files=_split_files(a.files), reply_to=a.reply_to)
        print(format_record(rec))
        return 0

    if a.cmd == "read":
        recs = load_records()
        sel = select_records(recs, since=a.since, last=a.last, unread_for=a.unread_for)
        for rec in sel:
            print(format_record(rec, "json" if a.as_json else "text"))
        if a.unread_for and not sel:
            print("(새 글 없음 — %s 커서 %s)" % (a.unread_for, get_cursor(a.unread_for) or "없음"))
        if a.unread_for:
            # 읽은 위치를 게시판 끝까지 전진 (이미 읽은 글을 다시 보내지 않음)
            tail = recs[-1]["id"] if recs else None
            if tail and tail != get_cursor(a.unread_for):
                set_cursor(a.unread_for, tail)
        return 0

    if a.cmd == "lock":
        try:
            ttl_s = parse_ttl(a.ttl)
        except ValueError as e:
            print("ERROR:", e, file=sys.stderr)
            return 1
        if a.author in RELAY_ONLY_AUTHORS:
            print("ERROR: author=%s 로는 잠글 수 없습니다" % a.author, file=sys.stderr)
            return 1
        try:
            files = canon_files(_split_files(a.files))
            ok, info = lock_files(a.author, files, ttl_s, a.reason, agent=a.agent)
        except (AgentIdError, ValueError) as e:
            print("ERROR:", e, file=sys.stderr)
            return 1
        except LocksCorrupt as e:
            print("LOCKS CORRUPT - 잠금을 걸지 않았습니다:", e, file=sys.stderr)
            return 3
        if not ok:
            print("LOCK CONFLICT — 다른 작성자가 유효하게 잠근 파일:", file=sys.stderr)
            for f, owner, exp, reason in info:
                print("  %s  owner=%s  만료=%s  사유=%s" % (f, owner, exp, reason), file=sys.stderr)
            return 2
        append_record(a.author, "lock", a.reason or ("잠금: " + ", ".join(files)),
                      files=files, extra={"ttl": a.ttl, "agent": agent_id(a.agent)})
        print("locked %s (ttl=%s)" % (", ".join(files), a.ttl))
        return 0

    if a.cmd == "unlock":
        try:
            files = canon_files(_split_files(a.files))
            ok, info = unlock_files(a.author, files, agent=a.agent)
        except (AgentIdError, ValueError) as e:
            print("ERROR:", e, file=sys.stderr)
            return 1
        except LocksCorrupt as e:
            print("LOCKS CORRUPT - 잠금을 풀지 않았습니다:", e, file=sys.stderr)
            return 3
        if not ok:
            print("UNLOCK CONFLICT — 다른 작성자의 잠금:", file=sys.stderr)
            for f, owner, exp, reason in info:
                print("  %s  owner=%s  만료=%s" % (f, owner, exp), file=sys.stderr)
            return 2
        append_record(a.author, "unlock", "잠금 해제: " + ", ".join(files), files=files)
        print("unlocked %s" % (", ".join(info) if info else ", ".join(files)))
        return 0

    if a.cmd == "locks":
        try:
            print(format_locks(valid_locks()))
        except LocksCorrupt as e:
            print("LOCKS CORRUPT:", e, file=sys.stderr)
            return 3
        return 0

    if a.cmd == "status":
        print(status_summary(a.n))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
