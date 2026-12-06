#!/usr/bin/env python3
"""AI 소통 게시판 ↔ 텔레그램 중계 (상시 서비스, `v133-evo-comms.service`).

하는 일
  1) 게시판(`comms/board.jsonl`)의 새 줄을 텔레그램 그룹으로 전송 (4096자 분할, 429/네트워크 재시도)
     · 전송 위치는 `comms/relay_state.json` 에 원자적으로 저장 → 재시작해도 중복·누락 없음
  2) `getUpdates` 롱폴링으로 그룹 메시지를 받아 게시판에 `author=user, kind=answer` 로 기록
     · 텔레그램 "답장" 이면 원글 게시판 id 를 reply_to 로 연결
  3) `/status`, `/locks`, `/last N` 명령 응답

토큰
  `/etc/v133-evo-comms.env` (권한 600, `TG_BOT_TOKEN=...`, 선택 `TG_CHAT_ID=...`) 또는 프로세스 환경변수.
  토큰은 로그·상태파일·게시판·표준출력 어디에도 쓰지 않는다. 토큰이 없으면 크래시 없이
  `state/comms_status.json` 에 "토큰 없음" 만 기록하고 대기한다.

발신자 제한 (감사 I3: 닫힌 쪽으로 실패)
  `TG_ALLOWED_USER_IDS`(쉼표 구분 텔레그램 사용자 id, 예: `TG_ALLOWED_USER_IDS=123456789,987654321`)가
  필수다. 그 id 가 보낸 그룹 메시지만 게시판에 기록하고 명령(`/status` 등)에 응답한다. 그 밖의 발신자는
  게시판·명령 어디에도 반영하지 않고 로그·상태에 횟수만 남긴다. 허용목록이 비어 있으면 시작을 거부한다
  (종료코드 78, 로그 한 줄). 명시적으로 전원 허용하려면 `TG_ALLOW_ANY_SENDER=1` 을 따로 설정해야 하며,
  그 모드에서도 chat_id 자동 등록은 하지 않는다(허용목록에 있는 발신자만 등록 가능).
  발신자별 수신 속도 제한(`TG_RATE_LIMIT_PER_MIN`, 기본 10건/분)을 넘는 메시지는 버린다.
  게시판 `author=user` 레코드는 relay.key 를 가진 이 중계기만 쓸 수 있고 `origin=telegram` 이 붙는다.

실행: /opt/v133_evo/venv/bin/python /opt/v133_evo/src/comms/tgrelay.py
"""
from __future__ import annotations

import json
import os
import re
import signal
import sys
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import comms as commslib  # noqa: E402  (같은 디렉터리의 게시판 라이브러리)

KST = timezone(timedelta(hours=9))
DEFAULT_ENV_FILE = "/etc/v133-evo-comms.env"
API_BASE = "https://api.telegram.org/bot%s/%s"
SPLIT_LIMIT = 4096
MAX_BACKLOG = 30
EXIT_CONFIG = 78                 # sysexits EX_CONFIG: 허용목록 없음 → 시작 거부
DEAD_LETTER_AFTER = 5            # 영구 오류(4xx)가 이 횟수 반복된 레코드는 데드레터로 보내고 건너뛴다
DEFAULT_RATE_PER_MIN = 10        # 발신자별 분당 수신 한도
RATE_WINDOW_S = 60.0
MAX_POISON_TRIES = 3             # 처리 중 예외가 난 업데이트는 이 횟수까지 재시도 후 건너뜀(오프셋 전진)
AUTHOR_EMOJI = {"claude": "🟣", "pickle": "🟢", "user": "👤"}
AUTHOR_NAME = {"claude": "Claude", "pickle": "Pickle", "user": "사용자"}
PLACEHOLDER_SENDER_IDS = {1087968824, 136817688}  # GroupAnonymousBot, "채널로 보내기" 가명 id


def parse_allowed_ids(raw) -> set:
    """`TG_ALLOWED_USER_IDS` 문자열 → 정수 id 집합. 숫자가 아닌 토큰은 무시한다.

    텔레그램의 가명 발신자 id(익명 관리자 GroupAnonymousBot=1087968824, 채널 대신 보내기=136817688)는
    허용목록에 들어 있어도 걸러낸다 — 이 id 는 "누구든" 통과시키는 문이 되기 때문이다.
    """
    out = set()
    for part in re.split(r"[,\s;]+", str(raw or "")):
        part = part.strip()
        if part and re.fullmatch(r"-?\d+", part):
            out.add(int(part))
    out.difference_update(PLACEHOLDER_SENDER_IDS)
    return out


def _truthy(v) -> bool:
    return str(v or "").strip().lower() in ("1", "true", "yes", "on")


def allow_any_from_env(file_env: dict) -> bool:
    """TG_ALLOW_ANY_SENDER 명시적 옵트아웃(전원 허용). env 파일에 키가 있으면 파일이 기준."""
    key = "TG_ALLOW_ANY_SENDER"
    if key in file_env:
        return _truthy(file_env.get(key))
    return _truthy(os.environ.get(key))


def rate_limit_from_env(file_env: dict) -> int:
    key = "TG_RATE_LIMIT_PER_MIN"
    raw = file_env.get(key) if key in file_env else os.environ.get(key)
    try:
        v = int(str(raw).strip())
        return v if v > 0 else DEFAULT_RATE_PER_MIN
    except (TypeError, ValueError):
        return DEFAULT_RATE_PER_MIN


def allowed_from_env(file_env: dict) -> str:
    """env 파일에 키가 있으면 파일이 기준(빈 값 = 제한 없음), 없으면 프로세스 환경변수.

    유닛의 `EnvironmentFile=/etc/v133-evo-comms.env` 가 시작 시 값을 os.environ 으로 복사하므로
    os.environ 을 먼저 보면 이후 파일 수정이 반영되지 않는다(재시작 전까지).
    """
    key = "TG_ALLOWED_USER_IDS"
    if key in file_env:
        return (file_env.get(key) or "").strip()
    return (os.environ.get(key) or "").strip()


# ---------------------------------------------------------------- 시간 / 파일
def now_iso() -> str:
    return datetime.now(KST).isoformat(timespec="seconds")


def env_file_path() -> Path:
    return Path(os.environ.get("COMMS_ENV_FILE", DEFAULT_ENV_FILE))


def read_env_file(path: Path | None = None) -> dict:
    p = path or env_file_path()
    out = {}
    try:
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


# ---------------------------------------------------------------- 로그 / 상태
class Logger:
    def __init__(self, path: Path | None = None, token_getter=None):
        self.path = path or commslib.log_path()
        self._token_getter = token_getter or (lambda: "")

    def scrub(self, s: str) -> str:
        token = self._token_getter() or ""
        s = str(s)
        if token:
            s = s.replace(token, "***")
        # 만약을 대비해 텔레그램 토큰 형태도 지운다
        return re.sub(r"\d{8,10}:[A-Za-z0-9_-]{30,}", "***", s)

    def __call__(self, msg: str, level: str = "info") -> None:
        line = "%s %-5s %s" % (now_iso(), level.upper(), self.scrub(msg))
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass
        try:
            print(line, flush=True)
        except Exception:
            pass


class StatusWriter:
    """state/comms_status.json 원자적 기록 (병합)."""

    def __init__(self, path: Path | None = None):
        self.path = path or commslib.state_path()
        self._cache = {}

    def update(self, **fields) -> dict:
        cur = commslib.read_json(self.path, {})
        if not isinstance(cur, dict):
            cur = {}
        cur.update(fields)
        cur["updated_at"] = now_iso()
        commslib.atomic_write_json(self.path, cur)
        self._cache = cur
        return cur


# ---------------------------------------------------------------- 텔레그램 API
# 400 설명 중 "이 메시지 자체" 가 문제인 것(재시도해도 같은 결과, 다른 글은 정상 전송 가능).
# 401/403/404 와 chat not found 같은 400 은 토큰·봇·채팅 설정 오류라서 여기에 들어가지 않는다.
MESSAGE_ERROR_MARKERS = ("can't parse entities", "can't parse", "message is too long",
                         "message text is empty", "text must be non-empty", "message must be non-empty")
CONFIG_ERROR_BACKOFF_S = 60.0     # 설정 오류 때 전송 재시도 간격(로그도 이 간격에 1회)


def is_message_error(code: int, description: str) -> bool:
    d = str(description or "").lower()
    return code == 400 and any(m in d for m in MESSAGE_ERROR_MARKERS)


class TelegramError(Exception):
    def __init__(self, message: str, code: int = 0, permanent: bool = False, message_specific: bool = False):
        super().__init__(message)
        self.code = code
        self.permanent = permanent
        self.message_specific = message_specific   # True 일 때만 데드레터 대상


def default_http_post(token: str, method: str, payload: dict, timeout: float = 30.0):
    """(status_code, body_dict) 반환. 네트워크 예외는 그대로 올린다."""
    url = API_BASE % (token, method)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            body = json.loads(raw) if raw else {}
            return resp.status, body
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            body = {"description": raw[:200]}
        return e.code, body


class Telegram:
    """sendMessage / getUpdates 호출 + 재시도(429 retry_after, 5xx·네트워크 지수 백오프)."""

    def __init__(self, token: str, http_post=None, sleep=time.sleep, log=None, max_attempts: int = 7,
                 backoff_base: float = 1.0, backoff_cap: float = 60.0, max_retry_after: float = 60.0):
        self.token = token
        self._http = http_post or (lambda m, p, t: default_http_post(token, m, p, t))
        self.sleep = sleep
        self.log = log or (lambda *a, **k: None)
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.max_retry_after = max_retry_after

    def call(self, method: str, payload: dict, timeout: float = 30.0) -> dict:
        delay = self.backoff_base
        attempt = 0
        while True:
            attempt += 1
            try:
                code, body = self._http(method, payload, timeout)
            except Exception as e:  # 네트워크 오류 → 지수 백오프
                if attempt >= self.max_attempts:
                    raise TelegramError("network: %s" % type(e).__name__)
                self.log("network error on %s (%s), retry %d/%d in %.1fs"
                         % (method, type(e).__name__, attempt, self.max_attempts, delay))
                self.sleep(delay)
                delay = min(delay * 2, self.backoff_cap)
                continue
            body = body if isinstance(body, dict) else {}
            if code == 200 and body.get("ok", True):
                return body
            if code == 429:
                ra = None
                try:
                    ra = float((body.get("parameters") or {}).get("retry_after"))
                except (TypeError, ValueError):
                    ra = None
                wait = min(ra if ra is not None else self.backoff_base, self.max_retry_after)
                if attempt >= self.max_attempts:
                    raise TelegramError("429 rate limited after %d attempts" % attempt, code=429)
                self.log("429 rate limited on %s, honor retry_after=%s (wait %.1fs)"
                         % (method, ra, wait))
                self.sleep(wait)
                continue
            if code >= 500:
                if attempt >= self.max_attempts:
                    raise TelegramError("server error %d on %s" % (code, method), code=code)
                self.log("server error %d on %s, retry %d/%d in %.1fs"
                         % (code, method, attempt, self.max_attempts, delay))
                self.sleep(delay)
                delay = min(delay * 2, self.backoff_cap)
                continue
            raise TelegramError("telegram %d on %s: %s"
                                % (code, method, str(body.get("description", ""))[:200]),
                                code=code, permanent=True,
                                message_specific=is_message_error(code, body.get("description", "")))

    def send_message(self, chat_id, text: str) -> dict:
        return self.call("sendMessage", {
            "chat_id": chat_id,
            "text": text,
            "disable_web_page_preview": True,
            "disable_notification": False,
        }, timeout=30.0)

    def get_updates(self, offset: int, poll_timeout: int = 25) -> dict:
        return self.call("getUpdates", {
            "offset": offset,
            "timeout": poll_timeout,
            "allowed_updates": ["message"],
        }, timeout=poll_timeout + 15)


# ---------------------------------------------------------------- 메시지 형식
def format_record(rec: dict) -> str:
    author = rec.get("author") or "user"
    kind = rec.get("kind") or "note"
    emoji = "🔴" if kind == "alert" else AUTHOR_EMOJI.get(author, "⚪")
    name = AUTHOR_NAME.get(author, author)
    text = str(rec.get("text") or "")
    head = "%s [%s] (%s)" % (emoji, name, kind)
    body = "%s %s" % (head, text)
    if rec.get("reply_to"):
        body += "\n↩︎ %s" % rec["reply_to"]
    if rec.get("files"):
        body += "\n📎 " + ", ".join(str(x) for x in rec["files"])
    return body


def split_message(text: str, limit: int = SPLIT_LIMIT) -> list:
    """4096자 초과 메시지를 줄 경계 우선으로 분할 (한 줄이 limit 보다 길면 강제 절단)."""
    text = str(text)
    if len(text) <= limit:
        return [text]
    chunks, cur = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if len(cur) + len(line) > limit:
            chunks.append(cur)
            cur = line
        else:
            cur += line
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c != ""]


# ---------------------------------------------------------------- 중계기
class Relay:
    def __init__(self, root: Path | None = None, tg: Telegram | None = None, chat_id=None,
                 sleep=time.sleep, log=None, env_path: Path | None = None,
                 http_post=None, poll_timeout: int = 20, status=None):
        if root is not None:
            os.environ["COMMS_ROOT"] = str(root)
        self.root = commslib.root()
        self.env_path = env_path or env_file_path()
        self.sleep = sleep
        self.poll_timeout = poll_timeout
        self._log = log
        self._http_post = http_post
        self._tg = tg
        self._external_tg = tg is not None  # 테스트/주입용 인스턴스는 재구성하지 않는다
        self.chat_id = "" if chat_id is None else str(chat_id)
        self.token = tg.token if tg is not None else ""
        self.status = status or StatusWriter()
        self.state_file = self.root / "comms" / "relay_state.json"
        self.state = self._load_state()
        self.stopping = False
        self._env_mtime = 0.0
        self._no_token_logged = False
        self._last_backlog_note = None
        self._rx_error = False
        # 발신자 제한: 비어 있으면 제한 없음(예전 동작). 값이 있으면 그 id 만 통과.
        # 숫자가 아닌 값이 들어오면 '전원 허용'으로 풀리지 않고 전원 차단으로 동작한다(아래 _allowlist_broken).
        self.allowed_raw = allowed_from_env(read_env_file(self.env_path))
        self.allowed_ids = parse_allowed_ids(self.allowed_raw)
        self._allowlist_broken = bool(self.allowed_raw) and not self.allowed_ids
        self._bad_allowlist_logged = False
        file_env0 = read_env_file(self.env_path)
        self.allow_any = allow_any_from_env(file_env0)
        self.rate_limit = rate_limit_from_env(file_env0)
        self._clock = time.monotonic          # 테스트에서 교체
        self._cfg_block_until = 0.0           # 설정 오류(401/403/404 ...) 시 전송 재개 시각
        self._cfg_log_ts = 0.0
        self._rate = {}                       # 발신자 -> 최근 수신 시각 목록(크기 제한)
        self._rate_dropped = 0
        self._rate_log_ts = 0.0
        self._relay_key = None                # 지연 생성: 게시판에 author=user 를 쓸 때만 필요
        self._seen_senders = {}       # dict = 삽입 순서 보존 (기록한 발신자 순서)
        self._blocked_total = 0
        self._blocked_log_ts = 0.0

    # -- 로그 (토큰 스크럽)
    def log(self, msg: str, level: str = "info") -> None:
        if self._log is None:
            self._log = Logger(token_getter=lambda: self.token)
        self._log(msg, level)

    # -- 상태 파일
    def _load_state(self) -> dict:
        st = commslib.read_json(self.state_file, {})
        if not isinstance(st, dict):
            st = {}
        st.setdefault("last_id", None)
        st.setdefault("initialized", st.get("last_id") is not None)
        st.setdefault("tg_offset", 0)
        st.setdefault("msg_board", {})   # 텔레그램 message_id -> 게시판 id
        st.setdefault("sent", 0)
        return st

    def save_state(self) -> None:
        self.state["updated_at"] = now_iso()
        commslib.atomic_write_json(self.state_file, self.state)

    # -- 설정
    def load_settings(self, force: bool = False) -> bool:
        """env 파일/환경변수에서 토큰·chat_id 재적재. 토큰 보유 여부 반환."""
        try:
            mtime = self.env_path.stat().st_mtime
        except OSError:
            mtime = 0.0
        if not force and mtime == self._env_mtime and self.token:
            return True
        self._env_mtime = mtime
        file_env = read_env_file(self.env_path)
        token = (os.environ.get("TG_BOT_TOKEN") or "").strip() or (file_env.get("TG_BOT_TOKEN") or "").strip()
        chat = (os.environ.get("TG_CHAT_ID") or "").strip() or (file_env.get("TG_CHAT_ID") or "").strip()
        allowed = allowed_from_env(file_env)
        self.allowed_raw = allowed
        self.allowed_ids = parse_allowed_ids(allowed)
        self._allowlist_broken = bool(allowed) and not self.allowed_ids
        self.allow_any = allow_any_from_env(file_env)
        self.rate_limit = rate_limit_from_env(file_env)
        if self._allowlist_broken and not self._bad_allowlist_logged:
            self._bad_allowlist_logged = True
            self.log("TG_ALLOWED_USER_IDS 값에 숫자 id 가 없어 전원 차단으로 동작합니다: %r"
                     % allowed[:80], "warn")
        elif not allowed:
            self._bad_allowlist_logged = False
        if self._external_tg:
            if token:
                self.token = token
        elif token != self.token:
            # 토큰이 새로 생기거나 바뀌면(오타 수정 포함) 재시작 없이 다시 연결한다
            self.token = token
            self._tg = (Telegram(token, http_post=self._http_post, sleep=self.sleep, log=self.log)
                        if token else None)
        if chat and chat != self.chat_id and str(chat).lstrip("-").isdigit():
            self.chat_id = str(chat)                 # 환경/env 파일 값이 항상 우선
        elif not chat and not self.chat_id:
            saved = self._load_saved_chat_id()
            if saved:
                self.chat_id = saved
        self.status.update(
            token_present=bool(self.token),
            chat_id_configured=bool(self.chat_id),
            chat_id=self.chat_id or None,
            sender_filter=("whitelist" if self.allowed_ids else
                           ("invalid" if self._allowlist_broken else ("open(opt-out)" if self.allow_any else "closed"))),
            allowed_user_ids=sorted(self.allowed_ids) or None,
        )
        return bool(self.token)

    # -- 자동 등록한 chat_id 보관 (env 파일은 수정하지 않는다: 하드닝된 유닛에서 /etc 는 읽기 전용)
    def chat_id_file(self) -> Path:
        return self.root / "state" / "comms_chat_id.json"

    def _load_saved_chat_id(self) -> str:
        d = commslib.read_json(self.chat_id_file(), {})
        v = str(d.get("chat_id", "")) if isinstance(d, dict) else ""
        return v if re.fullmatch(r"-?\d+", v) else ""

    def _save_chat_id(self, chat_id) -> bool:
        try:
            commslib.atomic_write_json(self.chat_id_file(), {"chat_id": str(chat_id), "saved_at": now_iso()})
            return True
        except OSError:
            return False

    # -- 게시판 → 텔레그램
    def pending_records(self) -> list:
        recs = commslib.load_records()
        last = self.state.get("last_id")
        if last is None:
            return list(recs)
        i = commslib.index_of(recs, last)
        if i >= 0:
            return recs[i + 1:]
        return [r for r in recs if str(r.get("id")) > str(last)]

    def forward_once(self) -> int:
        """새 글을 텔레그램으로 보내고 전송 위치를 갱신. 보낸 글 수 반환."""
        if self._tg is None:
            return 0
        if self._clock() < self._cfg_block_until:      # 설정 오류 백오프 중
            return 0
        recs = commslib.load_records()
        if not self.state.get("initialized"):
            # 최초 시작: 과거 글을 몰아 보내지 않고 현재 위치부터 시작
            self.state["last_id"] = recs[-1]["id"] if recs else None
            self.state["initialized"] = True
            self.save_state()
            if recs:
                self.log("relay 첫 시작 — 기존 %d건은 건너뛰고 %s 부터 중계" % (len(recs), recs[-1]["id"]))
            else:
                self.log("relay 첫 시작 — 게시판이 비어 있어 첫 글부터 중계")
            return 0
        pending = self.pending_records()
        if not pending:
            return 0
        if not self.chat_id:
            note = "chat_id 미설정 — 그룹에서 봇에게 /status 를 보내면 자동 등록"
            if note != self._last_backlog_note:
                self.log(note, "warn")
                self._last_backlog_note = note
            self.status.update(status="chat_id 없음 — 그룹 메시지 대기", pending=len(pending))
            return 0
        if len(pending) > MAX_BACKLOG:
            skipped = len(pending) - MAX_BACKLOG
            pending = pending[-MAX_BACKLOG:]
            self.log("밀린 글 %d건 생략하고 최근 %d건만 전송" % (skipped, MAX_BACKLOG), "warn")
            try:
                self._send_text("🔄 밀린 글 %d건 생략 — 최근 %d건만 중계합니다" % (skipped, MAX_BACKLOG))
            except TelegramError as e:
                self.log("생략 안내 전송 실패: %s" % e, "error")
                return 0
        sent = 0
        for rec in pending:
            if not self.send_record(rec):
                break
            sent += 1
        return sent

    def _send_text(self, text: str) -> None:
        for chunk in split_message(text):
            self._tg.send_message(self.chat_id, chunk)

    def _config_error(self, err) -> None:
        self._cfg_block_until = self._clock() + CONFIG_ERROR_BACKOFF_S
        self.status.update(status="전송 차단 — 토큰/봇/채팅 설정 오류", config_error=str(err)[:300],
                           last_error=str(err)[:300], last_error_at=now_iso())
        if self._clock() - self._cfg_log_ts >= CONFIG_ERROR_BACKOFF_S or self._cfg_log_ts == 0.0:
            self._cfg_log_ts = self._clock() or 1e-9
            self.log("전송 설정 오류(%s) — 데드레터 없이 전송을 멈추고 %d초 뒤 재시도합니다. "
                     "토큰·봇 권한·chat_id 를 확인하세요" % (err, int(CONFIG_ERROR_BACKOFF_S)), "error")

    def _dead_letter(self, rec: dict, err, attempts: int) -> None:
        """영구 실패 레코드를 `comms/relay_deadletter.jsonl` 에 남기고 전송 위치를 그 뒤로 옮긴다."""
        path = self.root / "comms" / "relay_deadletter.jsonl"
        entry = {"ts": now_iso(), "id": rec.get("id"), "author": rec.get("author"), "kind": rec.get("kind"),
                 "attempts": attempts, "error": str(err)[:300]}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError as e:
            self.log("데드레터 기록 실패 %s: %s — 전송 위치를 옮기지 않음" % (rec.get("id"), type(e).__name__), "error")
            return
        self.state.get("fail", {}).pop(str(rec["id"]), None)
        self.state["last_id"] = rec["id"]
        self.state["dead_lettered"] = int(self.state.get("dead_lettered", 0)) + 1
        self.save_state()
        self.log("레코드 %s 를 %d회 영구 실패 후 데드레터로 보내고 건너뜀 (%s)" % (rec.get("id"), attempts, err), "error")
        self.status.update(dead_lettered=self.state["dead_lettered"], last_dead_letter=rec.get("id"),
                           last_error=str(err)[:300], last_error_at=now_iso())

    def send_record(self, rec: dict) -> bool:
        text = format_record(rec)
        try:
            msg_id = None
            for chunk in split_message(text):
                body = self._tg.send_message(self.chat_id, chunk)
                res = body.get("result") or {}
                if isinstance(res, dict) and res.get("message_id"):
                    msg_id = res.get("message_id")
        except TelegramError as e:
            if e.permanent and not e.message_specific:
                # 401/403/404, chat not found 등: 설정 오류. 어떤 글도 보낼 수 없으므로 전송 위치를 옮기지 않고
                # (데드레터 금지) 길게 쉰다. 로그·상태는 간격당 1회.
                self._config_error(e)
                return False
            if e.permanent and e.message_specific:
                # 이 메시지 자체의 영구 오류(예: can't parse entities) → N 회 후 데드레터로 보내고 건너뛴다
                fails = self.state.setdefault("fail", {})
                n = int(fails.get(str(rec["id"]), 0)) + 1
                fails[str(rec["id"])] = n
                if n >= DEAD_LETTER_AFTER:
                    self._dead_letter(rec, e, n)
                    return True
                self.save_state()
            self.log("전송 실패 %s (%s) — 다음 주기에 재시도" % (rec.get("id"), e), "error")
            self.status.update(status="전송 실패 — 재시도 대기", last_error=str(e)[:300], last_error_at=now_iso())
            return False
        if msg_id is not None:
            self.state["msg_board"][str(msg_id)] = rec["id"]
            if len(self.state["msg_board"]) > 500:
                for k in list(self.state["msg_board"])[: len(self.state["msg_board"]) - 500]:
                    self.state["msg_board"].pop(k, None)
        self.state.get("fail", {}).pop(str(rec["id"]), None)
        self.state["last_id"] = rec["id"]
        self.state["sent"] = int(self.state.get("sent", 0)) + 1
        self.save_state()
        self.status.update(status="running", relay_last_id=rec["id"], sent=self.state["sent"],
                           last_sent_at=now_iso())
        return True

    # -- 텔레그램 → 게시판
    def poll_once(self) -> int:
        if self._tg is None:
            return 0
        offset = int(self.state.get("tg_offset", 0) or 0)
        try:
            body = self._tg.get_updates(offset, poll_timeout=self.poll_timeout)
        except TelegramError as e:
            self.log("getUpdates 실패: %s" % e, "warn")
            self._rx_error = True
            self.status.update(status="running (수신 오류)", last_error="getUpdates: %s" % str(e)[:200],
                               last_error_at=now_iso())
            # 토큰 오류·권한 오류는 영구적이므로 길게 쉰다(로그 폭주·API 남용 방지)
            self.sleep(30.0 if (e.permanent or e.code in (401, 403, 404)) else 2.0)
            return 0
        if getattr(self, "_rx_error", False):
            self._rx_error = False
            self.status.update(status="running", last_error=None)
        handled = 0
        for upd in body.get("result") or []:
            if not isinstance(upd, dict):
                continue
            upd_id = int(upd.get("update_id", 0) or 0)
            msg = upd.get("message") or upd.get("channel_post")
            # 처리(게시판 기록)를 먼저 하고 그 다음에 오프셋을 저장한다: 두 단계 사이에 프로세스가 죽어도
            # 같은 업데이트가 다시 오고(at-least-once), 게시판 쪽 tg_key 중복 검사가 이중 기록을 막는다.
            if isinstance(msg, dict):
                try:
                    handled += self.handle_message(msg)
                except Exception as e:  # noqa: BLE001
                    poison = self.state.setdefault("poison", {})
                    tries = int(poison.get(str(upd_id), 0)) + 1
                    if tries < MAX_POISON_TRIES:
                        poison[str(upd_id)] = tries
                        self.save_state()
                        self.log("업데이트 %s 처리 예외(%s) — 오프셋 유지, 재시도 %d/%d"
                                 % (upd_id, type(e).__name__, tries, MAX_POISON_TRIES), "error")
                        raise
                    self.log("업데이트 %s 가 %d회 연속 예외(%s) — 건너뜀" % (upd_id, tries, type(e).__name__), "error")
                    poison.pop(str(upd_id), None)
            if upd_id >= offset:
                offset = upd_id + 1
                self.state["tg_offset"] = offset
                self.state.get("poison", {}).pop(str(upd_id), None)
                self.save_state()
        return handled

    def handle_message(self, msg: dict) -> int:
        chat = msg.get("chat") or {}
        ctype = chat.get("type")
        chat_id = chat.get("id")
        text = msg.get("text") or msg.get("caption") or ""
        if ctype not in ("group", "supergroup"):
            self.log("그룹이 아닌 chat(%s, type=%s) 메시지 무시" % (chat_id, ctype))
            return 0
        # 발신자 확인: 그룹 구성원 누구나 게시판 author=user 로 적히던 구멍을 막는다.
        # chat_id 자동 등록보다 먼저 해야 낯선 사람의 그룹이 먼저 등록되어 게시판이 흘러가지 않는다.
        # from.id 가 없거나(sender_chat 등) 숫자가 아니면 확인할 수 없으므로, 목록이 설정된 경우에는 차단 쪽으로 둔다.
        from_id = None if msg.get("sender_chat") else (msg.get("from") or {}).get("id")
        if from_id is not None and not isinstance(from_id, int):
            from_id = None
        if self.chat_id and str(chat_id) != str(self.chat_id):
            self.log("다른 chat(%s ≠ %s) 메시지 무시: %s" % (chat_id, self.chat_id, text[:80]))
            return 0
        if self.allowed_ids or self._allowlist_broken:
            if from_id not in self.allowed_ids:
                self._note_blocked(from_id, msg)
                return 0
        elif self.allow_any:
            self._note_sender(from_id, msg)
        else:
            # 허용목록이 비어 있고 명시적 옵트아웃도 없으면 모두 차단(닫힌 쪽으로 실패, I3)
            self._note_blocked(from_id, msg)
            return 0
        if not self._rate_ok(from_id):
            return 0
        if not self.chat_id:
            # 허용목록에 있는 발신자만 그룹을 등록할 수 있다(낯선 사람의 그룹이 먼저 등록되는 것을 막는다)
            if from_id is None or from_id not in self.allowed_ids:
                self.log("chat_id 미설정 — 허용목록 밖 발신자의 그룹은 자동 등록하지 않음 (TG_CHAT_ID 를 직접 설정)", "warn")
                return 0
            self.chat_id = str(chat_id)
            ok = self._save_chat_id(self.chat_id)
            self.log("그룹 chat_id=%s 등록 (state 파일 기록 %s; env 파일은 수정하지 않음)"
                     % (self.chat_id, "성공" if ok else "실패"))
            self.status.update(status="running", chat_id_configured=True, chat_id=self.chat_id)
        if text.startswith("/"):
            self.handle_command(text, msg)
            return 0
        reply_to = None
        r = msg.get("reply_to_message") or {}
        if isinstance(r, dict) and r.get("message_id") is not None:
            reply_to = self.state.get("msg_board", {}).get(str(r.get("message_id")))
        files = []
        doc = msg.get("document") or {}
        if isinstance(doc, dict) and doc.get("file_name"):
            files = [doc["file_name"]]
        body = text or ("[%s]" % (msg.get("photo") and "사진" or "텍스트 없는 메시지"))
        tg_key = "%s:%s" % (chat_id, msg.get("message_id"))
        if msg.get("message_id") is not None and self._already_posted(tg_key):
            self.log("이미 게시판에 기록된 텔레그램 메시지 %s — 중복 기록 생략" % tg_key)
            return 0
        rec = commslib.post("user", "answer", body, files=files, reply_to=reply_to,
                            extra={"origin": "telegram", "tg_key": tg_key}, relay_key=self._key())
        # 별도 접수 확인은 보내지 않는다 — 다음 주기에 이 기록이 그룹으로 에코되어
        # 사용자는 그 메시지에 "답장"으로 이어갈 수 있다(그 message_id 가 게시판 id 로 매핑된다).
        self.log("사용자 메시지 → 게시판 %s (reply_to=%s)" % (rec["id"], reply_to))
        return 1

    def _key(self) -> str:
        if self._relay_key is None:
            self._relay_key = commslib.ensure_relay_key(create=True)   # 키를 만들 수 있는 유일한 호출자
        return self._relay_key

    def _already_posted(self, tg_key: str) -> bool:
        for r in commslib.load_records()[-300:]:
            if r.get("tg_key") == tg_key:
                return True
        return False

    def _rate_ok(self, from_id) -> bool:
        """발신자별 슬라이딩 윈도(RATE_WINDOW_S) 속도 제한. 초과분은 버린다(로그는 10초에 1회)."""
        key = from_id if from_id is not None else "anon"
        now = self._clock()
        hist = [t for t in self._rate.get(key, []) if now - t < RATE_WINDOW_S]
        if len(hist) >= self.rate_limit:
            self._rate[key] = hist
            self._rate_dropped += 1
            if now - self._rate_log_ts >= 10.0:
                self._rate_log_ts = now
                self.log("발신자 %s 수신 속도 제한(%d건/%ds) 초과 — 메시지 폐기 (누적 %d건)"
                         % (key, self.rate_limit, int(RATE_WINDOW_S), self._rate_dropped), "warn")
            self.status.update(rate_limited_messages=self._rate_dropped)
            return False
        hist.append(now)
        if key not in self._rate and len(self._rate) >= 500:      # 메모리 상한
            self._rate.pop(next(iter(self._rate)))
        self._rate[key] = hist
        return True

    def _note_sender(self, from_id, msg: dict) -> None:
        """허용목록이 없을 때: 처음 보는 발신자 id 를 1회만 기록(목록을 채울 근거)."""
        if from_id is None or from_id in self._seen_senders or len(self._seen_senders) >= 200:
            return
        self._seen_senders[from_id] = now_iso()
        who = (msg.get("from") or {}).get("username") or ""
        self.log("텔레그램 발신자 from.id=%s%s 기록 (TG_ALLOWED_USER_IDS 미설정, TG_ALLOW_ANY_SENDER 옵트아웃 — 전원 통과 중)"
                 % (from_id, (" @" + str(who)) if who else ""))
        self.status.update(sender_filter="off", sender_ids_seen=list(self._seen_senders)[-20:])

    def _note_blocked(self, from_id, msg: dict) -> None:
        """허용목록 밖 발신자: 게시판·명령에 반영하지 않고 횟수만 센다(로그만 10초에 1회)."""
        self._blocked_total += 1
        who = (msg.get("from") or {}).get("username") or ""
        self.status.update(status="running",
                           sender_filter=("whitelist" if self.allowed_ids else
                                          ("invalid" if self._allowlist_broken else "closed")),
                           blocked_messages=self._blocked_total,
                           last_blocked_from_id=from_id, last_blocked_at=now_iso())
        now = time.monotonic()
        if now - self._blocked_log_ts < 10.0:
            return
        self._blocked_log_ts = now
        self.log("허용목록 밖 발신자 from.id=%s%s 무시 (누적 %d건)"
                 % (from_id, (" @" + str(who)) if who else "", self._blocked_total), "warn")

    def handle_command(self, text: str, msg: dict) -> None:
        parts = text.strip().split()
        cmd = parts[0].split("@")[0].lower()
        try:
            if cmd == "/status":
                reply = commslib.status_summary(n=3)
            elif cmd == "/locks":
                try:
                    reply = "잠금:\n" + commslib.format_locks(commslib.valid_locks())
                except commslib.LocksCorrupt as e:
                    reply = "잠금: 파일 손상 - %s" % e
            elif cmd == "/last":
                n = 5
                if len(parts) > 1 and parts[1].isdigit():
                    n = max(1, min(int(parts[1]), 20))
                recs = commslib.load_records()[-n:]
                reply = "최근 %d건 (총 %d건):\n" % (len(recs), len(commslib.load_records()))
                reply += "\n\n".join(format_record(r) for r in recs) if recs else "(글 없음)"
            else:
                reply = "명령: /status · /locks · /last N"
        except Exception as e:  # 명령 처리 실패가 서비스를 멈추지 않게
            reply = "명령 처리 오류: %s" % type(e).__name__
            self.log("명령 처리 예외: %s" % e, "error")
        try:
            self._send_text(reply)
        except TelegramError as e:
            self.log("명령 응답 전송 실패: %s" % e, "warn")

    # -- 메인 루프
    def tick(self) -> None:
        has_token = self.load_settings()
        if not has_token:
            if not self._no_token_logged:
                self.status.update(status="토큰 없음", token_present=False, last_error=None,
                                   hint="TG_BOT_TOKEN 을 %s 에 기록" % self.env_path)
                self.log("TG_BOT_TOKEN 없음 — 대기합니다 (15초 주기로 %s 감시)" % self.env_path, "warn")
                self._no_token_logged = True
                self._rx_error = False
            self.status.update(status="토큰 없음", token_present=False)
            self.sleep(15.0)
            return
        self._no_token_logged = False
        self.forward_once()
        self.poll_once()
        self.status.update(status=("running (수신 오류)" if getattr(self, "_rx_error", False) else "running"),
                           token_present=True)

    def startup_refusal(self) -> str:
        """허용목록이 없고 옵트아웃도 없으면 시작을 거부할 사유를, 아니면 빈 문자열을 돌려준다."""
        if self.allowed_ids or self.allow_any:
            return ""
        if self._allowlist_broken:
            return "TG_ALLOWED_USER_IDS 에 숫자 id 가 없습니다(%r)" % self.allowed_raw[:40]
        return "TG_ALLOWED_USER_IDS 가 비어 있습니다"

    def run(self) -> bool:
        self.load_settings(force=True)
        why = self.startup_refusal()
        if why:
            self.log("시작 거부: %s. 허용할 텔레그램 사용자 id 를 %s 의 TG_ALLOWED_USER_IDS 에 설정하세요 "
                     "(전원 허용은 TG_ALLOW_ANY_SENDER=1 을 명시해야 함)" % (why, self.env_path), "error")
            self.status.update(status="시작 거부 — 허용목록 없음", token_present=bool(self.token))
            return False
        if self.token:
            self.status.update(status="running", token_present=True)
            self.log("중계 시작 (chat_id=%s, board=%s)" % (self.chat_id or "미설정", commslib.board_path()))
        while not self.stopping:
            try:
                self.tick()
            except Exception:
                self.log("루프 예외:\n" + traceback.format_exc()[-1500:], "error")
                self.sleep(5.0)
        return True


def main() -> int:
    relay = Relay(poll_timeout=20)

    def _stop(signum, frame):
        relay.stopping = True
        relay.log("SIGTERM/SIGINT 수신 — 종료", "warn")

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        if relay.run() is False:
            return EXIT_CONFIG
    except Exception:
        relay.log("치명 예외:\n" + traceback.format_exc()[-1500:], "error")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
