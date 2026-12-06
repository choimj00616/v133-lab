"""Monitoring dashboard for the V133 evolution platform (Flask, port 8080).

Read-only: the only routes are GET (`/`, `/api/summary`, `/healthz`); any other method is rejected.

Access control (audit I5)
  * HTTP Basic auth driven by environment variables:
      DASHBOARD_USER, DASHBOARD_PASSWORD  (or DASHBOARD_PASSWORD_FILE = a file holding the password)
  * When the dashboard is bound to a non-loopback address the credentials are REQUIRED: the module
    refuses to load (so gunicorn/Flask refuse to start) without them. `/healthz` stays open.
  * The bind address is read from DASHBOARD_BIND (or DASHBOARD_HOST for `python dashboard.py`), else from gunicorn's `--bind/-b` argument or
    GUNICORN_CMD_ARGS, else from `python dashboard.py` (0.0.0.0).  An unknown bind counts as
    non-loopback (fail closed).  Loopback binds (127.0.0.1, ::1, localhost) may run without a password.
  * Basic auth over plain HTTP is still readable on the wire: put a TLS terminator in front or keep
    the bind on loopback and use an SSH tunnel.  Secrets are never printed or logged.

Load (audit I15): the rendered page and the JSON summary are cached for a short TTL (default 15 s,
DASHBOARD_CACHE_TTL) and shared by all requests of a worker; one thread recomputes while the others
get the previous value; the cache holds at most a few fixed keys.
"""
import glob
import hashlib
import hmac
import html
import json
import math
import os
import sys
import threading
import time
from collections import OrderedDict, defaultdict
from datetime import datetime, timedelta, timezone

from flask import Flask, jsonify, render_template_string, Response, request

import config
import ledger

app = Flask(__name__)
if not os.path.exists(config.DB_PATH):
    ledger.init()
KST = timezone(timedelta(hours=9))


# ---------------------------------------------------------------- access control (I5)
LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")
MIN_PASSWORD_LEN = 8
PUBLIC_PATHS = ("/healthz",)
_auth = {"user": "", "pw_digest": b"", "enabled": False, "bind": None}


def _bind_host(bind):
    """'0.0.0.0:8080' / '[::1]:8080' / '127.0.0.1' -> host part (lower case)."""
    b = str(bind or "").strip()
    if not b:
        return ""
    if b.startswith("["):
        return b[1:].split("]", 1)[0].lower()
    if b.count(":") == 1:
        return b.rsplit(":", 1)[0].lower()
    return b.lower()


def detect_binds(argv=None, environ=None):
    """EVERY bind this process may listen on: env values plus all `-b X`, `-bX`, `--bind X`,
    `--bind=X` occurrences in argv and GUNICORN_CMD_ARGS (comma lists are split).  [] = unknown."""
    env = os.environ if environ is None else environ
    found = []
    for k in ("DASHBOARD_BIND", "DASHBOARD_HOST"):
        if env.get(k):
            found.append(env[k])
    toks = list(sys.argv if argv is None else argv)
    toks += str(env.get("GUNICORN_CMD_ARGS", "")).split()
    for i, t in enumerate(toks):
        if t in ("-b", "--bind"):
            if i + 1 < len(toks):
                found.append(toks[i + 1])
            else:
                found.append("")                       # 값 없는 --bind: 해석 불가 -> 닫힌 쪽
        elif t.startswith("--bind="):
            found.append(t.split("=", 1)[1])
        elif t.startswith("-b") and not t.startswith("--") and len(t) > 2:
            found.append(t[2:])
    out = []
    for b in found:
        out.extend(x.strip() for x in str(b).split(",")) if str(b).strip() else out.append("")
    return out


def detect_bind(argv=None, environ=None):
    """First detected bind (compat helper); None = unknown."""
    b = detect_binds(argv, environ)
    return b[0] if b else None


def is_loopback_bind(bind):
    h = _bind_host(bind)
    if h == "localhost":
        return True
    try:
        import ipaddress
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False                                   # 해석 불가(빈 값, unix: 등) = loopback 아님


def _read_password(environ):
    pf = environ.get("DASHBOARD_PASSWORD_FILE", "").strip()
    if pf:
        try:
            with open(pf, "r", encoding="utf-8") as f:
                return f.read().strip()
        except OSError:
            return ""
    return environ.get("DASHBOARD_PASSWORD", "")


def configure_auth(environ=None, bind="__detect__"):
    """Load credentials from the environment; raise RuntimeError when a non-loopback bind has none.

    Returns True when auth is enabled.  The password itself is kept only as a SHA-256 digest."""
    env = os.environ if environ is None else environ
    binds = detect_binds(environ=env) if bind == "__detect__" else [x.strip() for x in str(bind or "").split(",")] if bind else []
    bind = ",".join(binds) if binds else None
    user = env.get("DASHBOARD_USER", "")
    pw = _read_password(env)
    have = bool(user) and bool(pw)
    if have and len(pw) < MIN_PASSWORD_LEN:
        raise RuntimeError("DASHBOARD_PASSWORD 가 너무 짧습니다(최소 %d자) — 시작을 거부합니다" % MIN_PASSWORD_LEN)
    # 하나라도 loopback 이 아니거나 해석 불가이거나, 바인드를 전혀 알 수 없으면 인증 필수
    if not have and (not binds or not all(is_loopback_bind(b) for b in binds)):
        raise RuntimeError(
            "대시보드 시작 거부: 바인드 주소(%s)가 loopback 이 아닌데 DASHBOARD_USER/DASHBOARD_PASSWORD"
            "(또는 DASHBOARD_PASSWORD_FILE)가 없습니다. 인증을 설정하거나 127.0.0.1 에 바인드하세요."
            % (bind or "알 수 없음"))
    _auth["bind"] = bind
    _auth["enabled"] = have
    _auth["user"] = user if have else ""
    _auth["pw_digest"] = hashlib.sha256(pw.encode("utf-8")).digest() if have else b""
    return have


def _check_basic(header):
    """True when the Authorization header carries the configured user/password (constant time)."""
    import base64
    if not header or not header.lower().startswith("basic "):
        return False
    try:
        raw = base64.b64decode(header[6:].strip(), validate=True).decode("utf-8")
    except Exception:  # noqa: BLE001
        return False
    user, sep, pw = raw.partition(":")
    if not sep:
        return False
    ok_user = hmac.compare_digest(hashlib.sha256(user.encode("utf-8")).digest(),
                                  hashlib.sha256(_auth["user"].encode("utf-8")).digest())
    ok_pw = hmac.compare_digest(hashlib.sha256(pw.encode("utf-8")).digest(), _auth["pw_digest"])
    return bool(ok_user and ok_pw)


@app.before_request
def _guard():
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        return Response("read-only dashboard", status=405, mimetype="text/plain")
    if request.path in PUBLIC_PATHS or not _auth["enabled"]:
        return None
    if _check_basic(request.headers.get("Authorization", "")):
        return None
    return Response("authentication required", status=401, mimetype="text/plain",
                    headers={"WWW-Authenticate": 'Basic realm="V133 EVO", charset="UTF-8"'})


@app.after_request
def _headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.path not in PUBLIC_PATHS:
        resp.headers["Cache-Control"] = "no-store"
    return resp


configure_auth()      # 인증 없이 non-loopback 이면 여기서 RuntimeError → 서버가 뜨지 않는다


# ---------------------------------------------------------------- short-TTL page cache (I15)
class TTLCache:
    """Few fixed keys, value shared by all requests; one thread recomputes while the rest get the old value."""

    def __init__(self, max_entries=8, clock=time.time):
        self.max_entries = max_entries
        self._clock = clock
        self._d = OrderedDict()
        self._lock = threading.Lock()
        self._klocks = {}

    def _klock(self, key):
        with self._lock:
            lk = self._klocks.get(key)
            if lk is None:
                if len(self._klocks) >= self.max_entries * 2:
                    self._klocks.pop(next(iter(self._klocks)))
                lk = self._klocks[key] = threading.Lock()
            return lk

    def _peek(self, key):
        with self._lock:
            return self._d.get(key)

    def get(self, key, ttl, fn):
        ent = self._peek(key)
        if ent is not None and self._clock() - ent[0] < ttl:
            return ent[1]
        lk = self._klock(key)
        if not lk.acquire(blocking=False):
            if ent is not None:               # 다른 스레드가 계산 중 -> 지난 값으로 즉시 응답
                return ent[1]
            lk.acquire()                      # 값이 아직 없으면 계산이 끝날 때까지 기다린다
        try:
            ent = self._peek(key)
            if ent is not None and self._clock() - ent[0] < ttl:
                return ent[1]
            try:
                val = fn()
            except Exception:                 # noqa: BLE001 - 화면이 죽는 것보다 지난 값이 낫다
                if ent is not None:
                    return ent[1]
                raise
            with self._lock:
                self._d[key] = (self._clock(), val)
                self._d.move_to_end(key)
                while len(self._d) > self.max_entries:
                    self._d.popitem(last=False)
            return val
        finally:
            lk.release()

    def __len__(self):
        with self._lock:
            return len(self._d)


def _env_ttl():
    try:
        v = float(os.environ.get("DASHBOARD_CACHE_TTL", "15"))
        return v if v >= 0 else 15.0
    except ValueError:
        return 15.0


PAGE_TTL_S = _env_ttl()
_page_cache = TTLCache(max_entries=8)

# V133 indicator feed: display order and one-line meaning of each vote source
V133_ORDER = ["prism", "ult_cluster", "ult_ltzone", "liner", "bb_multi", "ult_beam",
              "pandora", "ult_cloud", "key_levels", "echo", "ob_walls",
              "liq", "bubble", "vp", "delta", "cvd"]
V133_LABELS = {
    "prism": "프리즘 존 터치",
    "ult_cluster": "울트라 클러스터 지지/저항",
    "ult_ltzone": "장기 존(고점/저점)",
    "liner": "추세선 터치",
    "bb_multi": "다중 볼린저 이탈/크로스",
    "ult_beam": "빔 블루/옐로",
    "pandora": "판도라 매수/매도 (BTC)",
    "ult_cloud": "구름 상·하단 (문맥)",
    "key_levels": "주요 레벨 근접/돌파",
    "echo": "유사 과거 경로 (문맥)",
    "ob_walls": "호가벽",
    "liq": "청산 캐스케이드 페이드",
    "bubble": "대형 테이커 체결 클러스터",
    "vp": "매물대 값영역 이탈",
    "delta": "봉 테이커 델타",
    "cvd": "누적 델타 다이버전스",
}
_cache = {"disk": (0, 0.0)}
# 전체 기간 집계 캐시: all(전체) / day(24h) / ts / err(폴백 사유)
_agg_cache = {"ts": 0.0, "all": {}, "day": {}, "err": None}
_agg_lock = threading.Lock()   # gthread(2 workers x 2 threads) 안에서 재계산 중복 방지
AGG_TTL_S = 60.0   # 전체 기간 집계(3초대)를 30초 자동 새로고침마다 다시 하지 않는다
DAY_MS = 86400000


def _cached():
    return _agg_cache["all"], _agg_cache["day"]


def cached_aggs(now_ms):
    """전체 기간·24h 전략별 집계를 몇 초간 재사용한다.

    2026-11-18: 예전에는 `load_trades(limit=200000)` 로 최근 20만 건만 파이썬에서 집계해
    전체 35만 건 중 43%가 빠졌다. 이제 SQL GROUP BY 로 전체 기간을 집계하고, Python 힙에는
    전략별 행(3천여 개)만 남긴다. SQL 경로가 실패하면 옛 20만 건 집계로 폴백한다.
    재계산은 한 스레드만 하고, 그 사이 들어온 요청은 직전 값을 그대로 받는다(첫 계산만 대기).
    """
    if _agg_cache["ts"] > 0 and time.time() - _agg_cache["ts"] < AGG_TTL_S:
        return _cached()
    if not _agg_lock.acquire(blocking=False):
        if _agg_cache["ts"] > 0:          # 다른 스레드가 계산 중 → 지난 값으로 즉시 응답
            return _cached()
        _agg_lock.acquire()               # 캐시가 아직 없으면 계산이 끝날 때까지 기다린다
    try:
        if _agg_cache["ts"] > 0 and time.time() - _agg_cache["ts"] < AGG_TTL_S:
            return _cached()        # 기다리는 사이 다른 스레드가 갱신했다
        err = None
        try:
            all_agg, day_agg = agg_sql(now_ms - DAY_MS)
        except Exception as exc:  # noqa: BLE001 - 화면이 죽는 것보다 옛 경로가 낫다
            print("!! agg_sql 실패 → 20만 건 파이썬 집계 폴백: %r" % (exc,), flush=True)
            rows = load_trades(limit=200000)
            all_agg = agg(rows)
            day_agg = agg([r for r in rows if (r["ts_close"] or 0) >= now_ms - DAY_MS])
            err = repr(exc)
        _agg_cache.update({"ts": time.time(), "all": all_agg, "day": day_agg, "err": err})
        return all_agg, day_agg
    finally:
        _agg_lock.release()


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default if default is not None else {}


def _params(st):
    try:
        return json.loads(st.get("params") or "{}")
    except Exception:
        return {}


_MODE_BADGE = {"all": "AND", "quorum": "QUORUM", "sum": "SUM",
               "sequence": "SEQ", "veto": "VETO"}

# The 5 new strategy axes (2026-11-14).
NEW_FAMILIES = ("v133_hybrid", "v133_seq", "pair_arb", "whale_burst", "vpin_tox",
                "wall_pressure", "v133_swing", "swing_atr", "funding_settle")
LIVE_STATUS = ("active", "candidate")  # 리더보드 노출 대상: 가동/연구 중 (retired=은퇴 제외)
FAM_LABEL = {
    "v133_hybrid": "🧬 V133×미시구조 하이브리드",
    "v133_ext": "V133 피드",
    "v133_ext_src": "V133 조합 (AND/QUORUM/SUM/SEQ/VETO)",
    "pair_arb": "⚖️ 50종목 페어",
    "whale_burst": "🐋 고래 체결 연타",
    "vpin_tox": "🧪 VPIN 독성",
    "wall_pressure": "🧱 호가벽 압력",
    "v133_swing": "🌊 V133 스윙(ATR)",
    "swing_atr": "🌊 스윙(ATR)",
    "funding_settle": "💸 펀딩 정산",
}


def _v133_mode(st):
    """AND / QUORUM / SUM / SEQ / VETO badge for the V133 feed families, else ''."""
    fam = st.get("family")
    prm = _params(st)
    if fam == "v133_hybrid":
        return "HYB"
    if fam == "v133_swing":
        return "SWING"
    if fam not in ("v133_ext", "v133_ext_src"):
        return ""
    return _MODE_BADGE.get(str(prm.get("mode") or "sum").lower(), "SUM")


def _axis_params(family, prm):
    """One-line readable setting for the new-axis table."""
    def g(k, d=""):
        v = prm.get(k)
        return d if v in (None, "") else v
    if family == "v133_hybrid":
        return "%s · 방향 %s(%s) · conf≥%s" % (g("entry", "?"), g("dir_sources", "-"),
                                              g("dir_mode", "sum"), g("dir_min_conf", 0))
    if family == "pair_arb":
        pairs = [x for x in str(prm.get("pairs") or "").split(",") if x]
        return "%d쌍 %s · z%s→exit%s · %ss창 · corr≥%s · 비용%sbps · edge≥%sbps" % (
            len(pairs), pairs[0] if pairs else "-", g("z_entry", "-"), g("z_exit", "-"),
            g("window_sec", "-"), g("min_corr", "-"), g("cost_bps", "-"),
            g("min_edge_bps", config.MIN_EDGE_BPS))
    if family == "whale_burst":
        return "burst≥%s · 순체결≥%s · ret30≥%s" % (g("burst_min", "-"), g("w_net_min", "-"),
                                                    g("r_min", "-"))
    if family == "vpin_tox":
        return "VPIN≥%s (×%s) · delta≥%s%s" % (g("vpin_min", "-"), g("vpin_ratio", "-"),
                                              g("delta_min", "-"), " · fade" if prm.get("fade") else "")
    if family == "wall_pressure":
        return "%s · 벽≥%s · depth×%s · pull≥%s" % (g("mode", "both"), g("wall_thr", "-"),
                                                    g("surge_min", "-"), g("wall_flip", "-"))
    if family in ("v133_swing", "swing_atr"):
        srcs = g("sources", g("atr_src", "atr_300s"))
        return "%s · TP %s×ATR / SL %s×ATR · hold %ss" % (srcs, g("tp_atr", "-"),
                                                         g("sl_atr", "-"), g("hold", "-"))
    if family == "funding_settle":
        return "|펀딩|≥%sbps · 정산 전%sm/후%sm" % (g("fund_thr", "-"), g("pre_min", "-"),
                                                  g("post_min", "-"))
    return ""


def disk_usage():
    now = time.time()
    ts, val = _cache["disk"]
    if now - ts < 60:
        return val
    total = 0
    files = 0
    for f in glob.glob(os.path.join(config.TICKS, "*", "*.parquet")):
        try:
            total += os.path.getsize(f)
            files += 1
        except OSError:
            pass
    gb = total / 1e9
    out = {"bytes": total, "files": files, "gb": round(gb, 3),
           "h": ("%.2f GB" % gb) if gb >= 1 else ("%.1f MB" % (total / 1e6))}
    _cache["disk"] = (now, out)
    return out


def load_trades(limit=None, since_ms=None):
    con = ledger.connect(readonly=True)
    q = "SELECT strategy,symbol,side,ts_open,ts_close,net_bps,net_usd,hold_sec,exit_reason,meta_prob FROM trades"
    params = []
    if since_ms:
        q += " WHERE ts_close >= ?"
        params.append(since_ms)
    q += " ORDER BY ts_close DESC"
    if limit:
        q += " LIMIT %d" % int(limit)
    rows = [dict(r) for r in con.execute(q, params).fetchall()]
    con.close()
    return rows


def agg(rows):
    per = defaultdict(lambda: {"nets": [], "wins": 0})
    for r in rows:
        d = per[r["strategy"]]
        d["nets"].append(r["net_bps"] or 0.0)
        if (r["net_bps"] or 0) > 0:
            d["wins"] += 1
    out = {}
    for k, d in per.items():
        a = d["nets"]
        n = len(a)
        mean = sum(a) / n if n else 0.0
        sd = (sum((x - mean) ** 2 for x in a) / (n - 1)) ** 0.5 if n > 1 else 0.0
        eq = 0.0
        peak = 0.0
        dd = 0.0
        for x in a:
            eq += x
            peak = max(peak, eq)
            dd = max(dd, peak - eq)
        gw = sum(x for x in a if x > 0)
        gl = -sum(x for x in a if x < 0)
        out[k] = {"trades": n, "expectancy_bps": mean, "win_rate": d["wins"] / n if n else 0.0,
                  "sharpe": mean / sd * math.sqrt(n) if sd > 0 else 0.0,
                  "profit_factor": (gw / gl) if gl > 0 else (99.0 if gw > 0 else 0.0),
                  "max_dd_bps": dd, "tstat": mean / (sd / math.sqrt(n)) if sd > 0 and n > 1 else 0.0,
                  "sum_bps": sum(a)}
    return out


def load_recent(limit=30):
    """최근 체결(최신순) — 예전에는 20만 건 전체를 읽어 앞 30건만 썼다."""
    con = ledger.connect(readonly=True)
    try:
        q = ("SELECT strategy,symbol,side,ts_close,hold_sec,net_bps,exit_reason FROM trades"
             " ORDER BY ts_close DESC LIMIT %d" % int(limit))
        return [dict(r) for r in con.execute(q).fetchall()]
    finally:
        con.close()


def _stat(n, mean, sum_bps, wins, gw, gl, ssq, mdd):
    """SQL 한 행 → `agg()` 와 같은 지표 dict. n=0 이면 None."""
    n = int(n or 0)
    if n <= 0:
        return None
    mean = float(mean or 0.0)
    ssq = float(ssq or 0.0)
    # 표본분산 = (Σx² − n·mean²) / (n−1). 완전제곱식이라 아주 작은 분산에서는 자릿수 손실이
    # 있으므로 음수는 0 으로 자른다(그 경우 sd=0 → sharpe/tstat 0).
    var = (ssq - n * mean * mean) / (n - 1) if n > 1 else 0.0
    if var <= 1e-12 * max(1.0, mean * mean):   # 완전제곱식 잔차 → sd 폭주 방지
        var = 0.0
    sd = math.sqrt(var) if var > 0 else 0.0
    gw = float(gw or 0.0)
    gl = float(gl or 0.0)
    return {"trades": n, "expectancy_bps": mean, "win_rate": (wins or 0) / n,
            "sharpe": mean / sd * math.sqrt(n) if sd > 0 else 0.0,
            "profit_factor": (gw / gl) if gl > 0 else (99.0 if gw > 0 else 0.0),
            "max_dd_bps": float(mdd or 0.0),
            "tstat": mean / (sd / math.sqrt(n)) if sd > 0 and n > 1 else 0.0,
            "sum_bps": float(sum_bps or 0.0)}


def agg_sql(day_cut_ms):
    """전체 기간 + 24h 전략별 집계를 **한 번의 스캔·정렬**로 만든다(`agg()` 와 같은 키).

    예전 `cached_aggs` 는 `load_trades(limit=200000)` 로 최근 20만 건만 읽어 전체 35만 건 중
    43%가 빠졌다. 여기서는 trades 를 (전략, ts_close, id) 시간순으로 누적해 자산곡선을 만들고
    (최대낙폭의 방향이 예전 DESC 누적과 달리 시간 정방향이다), 24h 창은 같은 정렬 스트림에서
    ts_close >= :cut 인 항목만 누적한 두 번째 곡선으로 낸다. 정렬은 temp_store=FILE 로
    내리고 캐시를 제한해 `v133-evo-dashboard` MemoryMax=1G 안에서 돈다.
    """
    q = (
        "WITH src AS (SELECT strategy AS s, COALESCE(net_bps, 0.0) AS x, ts_close, id"
        " FROM trades),"
        " eq AS (SELECT s, x, ts_close, id,"
        "   SUM(x) OVER w AS e,"
        "   SUM(CASE WHEN ts_close >= :cut THEN x ELSE 0.0 END) OVER w AS de"
        "   FROM src WINDOW w AS (PARTITION BY s ORDER BY ts_close, id ROWS UNBOUNDED PRECEDING)),"
        " dip AS (SELECT s, x, ts_close,"
        "   MAX(MAX(e) OVER w2, 0.0) - e AS d, MAX(MAX(de) OVER w2, 0.0) - de AS dd"
        "   FROM eq WINDOW w2 AS (PARTITION BY s ORDER BY ts_close, id ROWS UNBOUNDED PRECEDING))"
        " SELECT s, COUNT(*) AS n, AVG(x) AS m, SUM(x) AS sum_bps,"
        " SUM(CASE WHEN x > 0 THEN 1 ELSE 0 END) AS wins,"
        " SUM(CASE WHEN x > 0 THEN x ELSE 0.0 END) AS gw,"
        " SUM(CASE WHEN x < 0 THEN -x ELSE 0.0 END) AS gl,"
        " SUM(x * x) AS ssq, MAX(d) AS mdd,"
        " SUM(CASE WHEN ts_close >= :cut THEN 1 ELSE 0 END) AS dn,"
        " SUM(CASE WHEN ts_close >= :cut THEN x ELSE 0.0 END) AS dsum,"
        " SUM(CASE WHEN ts_close >= :cut AND x > 0 THEN 1 ELSE 0 END) AS dwins,"
        " SUM(CASE WHEN ts_close >= :cut AND x > 0 THEN x ELSE 0.0 END) AS dgw,"
        " SUM(CASE WHEN ts_close >= :cut AND x < 0 THEN -x ELSE 0.0 END) AS dgl,"
        " SUM(CASE WHEN ts_close >= :cut THEN x * x ELSE 0.0 END) AS dssq,"
        " MAX(dd) AS dmdd"
        " FROM dip GROUP BY s")
    con = ledger.connect(readonly=True)
    try:
        con.execute("PRAGMA cache_size=-64000")
        con.execute("PRAGMA mmap_size=134217728")
        con.execute("PRAGMA temp_store=FILE")
        rows = con.execute(q, {"cut": int(day_cut_ms)}).fetchall()
    finally:
        con.close()
    all_agg, day_agg = {}, {}
    for r in rows:
        name = r["s"]
        a = _stat(r["n"], r["m"], r["sum_bps"], r["wins"], r["gw"], r["gl"], r["ssq"], r["mdd"])
        if a:
            all_agg[name] = a
        d = _stat(r["dn"], (r["dsum"] / r["dn"]) if r["dn"] else 0.0, r["dsum"], r["dwins"],
                  r["dgw"], r["dgl"], r["dssq"], r["dmdd"])
        if d:
            day_agg[name] = d
    return all_agg, day_agg


def md_to_html(md):
    """Very small markdown renderer: headings, bullets, pipe tables, bold."""
    out = []
    lines = md.splitlines()
    i = 0
    in_ul = False
    while i < len(lines):
        line = lines[i]
        if in_ul and not line.startswith(("- ", "  - ")):
            out.append("</ul>")
            in_ul = False
        if line.startswith("# "):
            out.append("<h1>%s</h1>" % html.escape(line[2:]))
        elif line.startswith("## "):
            out.append("<h2>%s</h2>" % html.escape(line[3:]))
        elif line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in block]
            rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
            out.append('<table class="grid">')
            for j, r in enumerate(rows):
                tag = "th" if j == 0 else "td"
                out.append("<tr>" + "".join("<%s>%s</%s>" % (tag, html.escape(c), tag) for c in r) + "</tr>")
            out.append("</table>")
            continue
        elif line.startswith(("- ", "  - ")):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append("<li>%s</li>" % html.escape(line.strip()[2:]))
        elif line.strip() == "":
            pass
        else:
            txt = html.escape(line)
            txt = txt.replace("**", "")
            out.append("<p>%s</p>" % txt)
        i += 1
    if in_ul:
        out.append("</ul>")
    return "\n".join(out)


PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30">
<title>V133 EVO — Paper Arena</title>
<style>
:root{--bg:#0b0f14;--panel:#121821;--line:#1e2733;--txt:#dbe6f2;--dim:#7d8fa4;
--up:#3ddc97;--down:#ff5c7a;--accent:#5aa9ff;--warn:#ffc857}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,"Noto Sans KR",sans-serif}
header{display:flex;flex-wrap:wrap;gap:14px;align-items:center;justify-content:space-between;
padding:16px 22px;border-bottom:1px solid var(--line);background:linear-gradient(180deg,#101720,#0b0f14)}
h1{font-size:17px;margin:0;letter-spacing:.3px}
h1 span{color:var(--accent)}
.sub{color:var(--dim);font-size:12px}
.pills{display:flex;gap:8px;flex-wrap:wrap}
.pill{border:1px solid var(--line);border-radius:999px;padding:4px 10px;font-size:12px;color:var(--dim);background:#0e141c}
.pill b{color:var(--txt);font-weight:600}
.on{color:var(--up);border-color:#1d4436}
.off{color:var(--down);border-color:#43222b}
main{padding:18px 22px 60px;max-width:1500px;margin:0 auto}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(168px,1fr));gap:12px;margin-bottom:18px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 14px}
.card .k{color:var(--dim);font-size:11.5px;text-transform:uppercase;letter-spacing:.6px}
.card .v{font-size:22px;font-weight:650;margin-top:6px}
.card .s{color:var(--dim);font-size:11.5px;margin-top:2px}
section{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-bottom:16px}
section h2{font-size:13.5px;margin:0 0 10px;color:var(--dim);text-transform:uppercase;letter-spacing:.8px}
table{width:100%;border-collapse:collapse;font-size:12.8px}
th,td{text-align:right;padding:6px 8px;border-bottom:1px solid #17202b;white-space:nowrap}
th:first-child,td:first-child,th.l,td.l{text-align:left}
th{color:var(--dim);font-weight:600;font-size:11.5px;text-transform:uppercase}
tr:hover td{background:#151d27}
.pos{color:var(--up)}.neg{color:var(--down)}.dim{color:var(--dim)}
.tag{display:inline-block;padding:1px 7px;border-radius:999px;font-size:11px;border:1px solid var(--line);color:var(--dim)}
.tag.active{color:var(--up);border-color:#1d4436}.tag.candidate{color:var(--warn);border-color:#4a3d1e}
.tag.retired{color:var(--down);border-color:#43222b}
.two{display:grid;grid-template-columns:1.15fr .85fr;gap:16px}
@media(max-width:1000px){.two{grid-template-columns:1fr}}
.md h1,.md h2{font-size:14px;color:var(--txt);margin:14px 0 6px;text-transform:none;letter-spacing:0}
.md table.grid{font-size:12px}
.md ul{margin:6px 0 6px 18px;padding:0}
.md p{margin:4px 0;color:var(--dim)}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
footer{color:var(--dim);font-size:11.5px;text-align:center;padding:10px}
.bar{height:6px;background:#1a2430;border-radius:3px;overflow:hidden;margin-top:6px}
.bar>i{display:block;height:100%;background:linear-gradient(90deg,#2b6cb0,#5aa9ff)}
</style></head><body>
<header>
  <div>
    <h1>V133 <span>EVO</span> · Paper Arena</h1>
    <div class="sub">{{ host }} · {{ now }}· 갱신 {{ refresh }}초 · 실계좌 실행 OFF</div>
  </div>
  <div class="pills">
    <span class="pill {{ 'on' if col_ok else 'off' }}">수집기 <b>{{ col_state }}</b></span>
    <span class="pill {{ 'on' if arena_ok else 'off' }}">아레나 <b>{{ arena_state }}</b></span>
    <span class="pill {{ 'on' if evo_ok else 'off' }}">진화 <b>{{ evo_state }}</b></span>
    <span class="pill">모의 <b>{{ positions }} 포지션</b></span>
  </div>
</header>
<main>
<div class="cards">
  <div class="card"><div class="k">종목</div><div class="v">{{ n_symbols }}</div><div class="s">BTC·ETH 포함 유동성 상위</div></div>
  <div class="card"><div class="k">수집 행 (오늘)</div><div class="v">{{ "{:,}".format(rows_today) }}</div><div class="s">2초 스냅샷 · 총 {{ "{:,}".format(rows_total) }}</div></div>
  <div class="card"><div class="k">데이터</div><div class="v">{{ disk.h }}</div><div class="s">{{ disk.files }} parquet 조각</div></div>
  <div class="card"><div class="k">모의 거래 (오늘)</div><div class="v">{{ trades_today }}</div><div class="s">누적 {{ "{:,}".format(trades_total) }}</div></div>
  <div class="card"><div class="k">최근 24h 기대값</div><div class="v {{ 'pos' if day_exp>0 else 'neg' }}">{{ "%.2f"|format(day_exp) }} bps</div><div class="s">수수료 11bps 차감 후</div></div>
  <div class="card"><div class="k">챔피언</div><div class="v">{{ champions|length }}</div><div class="s">여러 날 순양수 전략</div></div>
  <div class="card"><div class="k">세대</div><div class="v">gen {{ generation }}</div><div class="s">{{ evo_time }}</div></div>
</div>

<section>
  <h2>전략 리더보드 — 가동·후보 전략만 (전체 기간 · 최근 24h)</h2>
  <table>
    <tr><th class="l">전략</th><th class="l">상태</th><th>거래</th><th>기대(bps)</th><th>승률</th><th>Sharpe</th><th>PF</th><th>MDD(bps)</th><th>t</th>
        <th>24h 거래</th><th>24h 기대</th><th>24h 합(bps)</th></tr>
    {% for r in board %}
    <tr><td class="l mono">{{ r.name }}{% if r.mode %} <span class="tag">{{ r.mode }}</span>{% endif %}</td><td class="l"><span class="tag {{ r.status }}">{{ r.status }}</span></td>
      <td>{{ r.trades }}</td><td class="{{ 'pos' if r.expectancy_bps>0 else 'neg' }}">{{ "%.2f"|format(r.expectancy_bps) }}</td>
      <td>{{ "%.0f"|format(r.win_rate*100) }}%</td><td>{{ "%.2f"|format(r.sharpe) }}</td><td>{{ "%.2f"|format(r.profit_factor) }}</td>
      <td>{{ "%.0f"|format(r.max_dd_bps) }}</td><td>{{ "%.2f"|format(r.tstat) }}</td>
      <td>{{ r.d_trades }}</td><td class="{{ 'pos' if r.d_exp>0 else 'neg' }}">{{ "%.2f"|format(r.d_exp) }}</td>
      <td class="{{ 'pos' if r.d_sum>0 else 'neg' }}">{{ "%.0f"|format(r.d_sum) }}</td></tr>
    {% else %}
    <tr><td colspan="12" class="dim">아직 체결된 모의 거래가 없습니다. 수집기와 아레나가 데이터를 쌓는 중입니다.</td></tr>
    {% endfor %}
  </table>
</section>

<section>
  <h2>V133 지표 피드 ({{ feed_info.sig }}개 심볼 신호 · 주기 #{{ feed_info.cycle }}, {{ feed_info.age }}초 전)</h2>
  <table>
    <tr><th class="l">지표</th><th class="l">설명</th><th>이번 피드 투표</th><th>누적 이벤트</th><th>avg ms</th></tr>
    {% for r in v133_rows %}
    <tr><td class="l mono">{{ r.src }}</td><td class="l dim">{{ r.label }}</td>
      <td class="{{ 'pos' if r.votes else 'dim' }}">{{ r.votes }}</td>
      <td>{{ "{:,}".format(r.events) }}</td><td>{{ r.ms if r.ms else '-' }}</td></tr>
    {% endfor %}
  </table>
  <div class="dim mono" style="margin-top:6px">
    청산·체결 기록기: {{ feed_info.rec_age }}초 전 · publicTrade {{ "{:,}".format(feed_info.trades or 0) }}건 · 청산 {{ feed_info.liq or 0 }}건 · 대형 체결 {{ feed_info.big or 0 }}건 · WS {{ feed_info.rec_ws }}
  </div>
</section>

<section>
  <h2>신규 5대 축 — 패밀리별 성적 ({{ axis_total }}개 전략)</h2>
  <table>
    <tr><th class="l">패밀리</th><th>전략</th><th>거래</th><th>기대(bps)</th><th>24h 거래</th><th>24h 합(bps)</th></tr>
    {% for r in fam_rows %}
    <tr><td class="l">{{ r.label }}</td><td>{{ r.strategies }}</td><td>{{ r.trades }}</td>
      <td class="{{ 'pos' if r.exp>0 else 'neg' }}">{{ "%.2f"|format(r.exp) }}</td>
      <td>{{ r.d_trades }}</td>
      <td class="{{ 'pos' if r.d_sum>0 else 'neg' }}">{{ "%.0f"|format(r.d_sum) }}</td></tr>
    {% else %}
    <tr><td colspan="6" class="dim">신규 패밀리 전략이 아직 없습니다.</td></tr>
    {% endfor %}
  </table>
  <table style="margin-top:10px">
    <tr><th class="l">전략</th><th class="l">패밀리</th><th class="l">설정</th><th class="l">상태</th>
        <th>거래</th><th>기대(bps)</th><th>24h 거래</th><th>24h 합(bps)</th></tr>
    {% for r in axis_rows %}
    <tr><td class="l mono">{{ r.name }}</td><td class="l">{{ r.label }}</td>
      <td class="l mono dim">{{ r.setting }}</td>
      <td class="l"><span class="tag {{ r.status }}">{{ r.status }}</span></td>
      <td>{{ r.trades }}</td><td class="{{ 'pos' if r.exp>0 else 'neg' }}">{{ "%.2f"|format(r.exp) }}</td>
      <td>{{ r.d_trades }}</td>
      <td class="{{ 'pos' if r.d_sum>0 else 'neg' }}">{{ "%.0f"|format(r.d_sum) }}</td></tr>
    {% endfor %}
  </table>
  <div class="dim mono" style="margin-top:6px">
    하이브리드 = V133 방향 게이트가 허락할 때만 미시구조 타점 · 페어 = 스프레드 Z-score 시장중립(양다리 비용 24bps 차감) ·
    고래/VPIN/벽 = 공개 체결·25호가 피처 · 스윙 = 1~12h + ATR 동적 손익절 · 펀딩 정산 = 00/08/16 UTC 창
  </div>
</section>

<section>
  <h2>V133 동시진입 조합 — 가동·후보만 ({{ combo_total }}개 · AND {{ mode_summary.AND }} / QUORUM {{ mode_summary.QUORUM }} / SUM {{ mode_summary.SUM }} / SEQ {{ mode_summary.SEQ }} / VETO {{ mode_summary.VETO }})</h2>
  <table>
    <tr><th class="l">전략</th><th class="l">모드</th><th class="l">지표 조합</th><th>min_conf</th><th class="l">범위</th>
        <th class="l">상태</th><th>거래</th><th>기대(bps)</th><th>24h 거래</th><th>24h 합(bps)</th></tr>
    {% for r in combo_rows %}
    <tr><td class="l mono">{{ r.name }}</td>
      <td class="l"><span class="tag">{{ r.mode }}{% if r.min_agree %} {{ r.min_agree }}ofM{% endif %}</span></td>
      <td class="l mono dim">{{ r.sources }}</td><td>{{ "%.2f"|format(r.min_conf) }}</td><td class="l">{{ r.scope }}</td>
      <td class="l"><span class="tag {{ r.status }}">{{ r.status }}</span></td>
      <td>{{ r.trades }}</td><td class="{{ 'pos' if r.exp>0 else 'neg' }}">{{ "%.2f"|format(r.exp) }}</td>
      <td>{{ r.d_trades }}</td><td class="{{ 'pos' if r.d_sum>0 else 'neg' }}">{{ "%.0f"|format(r.d_sum) }}</td></tr>
    {% else %}
    <tr><td colspan="10" class="dim">V133 조합 전략이 없습니다.</td></tr>
    {% endfor %}
  </table>
  <div class="dim mono" style="margin-top:6px">
    AND = 나열한 지표가 모두 같은 방향일 때만 진입 · QUORUM = min_agree개 이상 동의 + 강한 반대 없음 · SUM = 합계 부호 · 거래 0건 조합은 피드 이벤트를 기다리는 중
  </div>
</section>

<div class="two">
<section>
  <h2>최근 모의 거래</h2>
  <table>
    <tr><th class="l">시각(KST)</th><th class="l">전략</th><th class="l">심볼</th><th class="l">방향</th><th>보유</th><th>순손익(bps)</th><th class="l">청산</th></tr>
    {% for t in recent %}
    <tr><td class="l mono">{{ t.when }}</td><td class="l mono">{{ t.strategy }}</td><td class="l">{{ t.symbol }}</td>
      <td class="l">{{ t.side }}</td><td>{{ t.hold }}</td>
      <td class="{{ 'pos' if t.net>0 else 'neg' }}">{{ "%.1f"|format(t.net) }}</td><td class="l dim">{{ t.reason }}</td></tr>
    {% else %}
    <tr><td colspan="7" class="dim">거래 대기 중…</td></tr>
    {% endfor %}
  </table>
</section>
<section>
  <h2>시스템</h2>
  <table>
    <tr><th class="l">항목</th><th class="l">값</th></tr>
    <tr><td class="l">수집기 마지막 스냅샷</td><td class="l">{{ col_last }}</td></tr>
    <tr><td class="l">WS 상태</td><td class="l mono">{{ ws }}</td></tr>
    <tr><td class="l">아레나 지연</td><td class="l">{{ arena_lag }}</td></tr>
    <tr><td class="l">아레나 틱 처리</td><td class="l">{{ tick_ms }}</td></tr>
    <tr><td class="l">활성/후보/상한</td><td class="l">{{ n_active }} / {{ n_cand }} / {{ live_cap }}</td></tr>
    <tr><td class="l">페어 진입 필터</td><td class="l">{{ pair_filter }}</td></tr>
    <tr><td class="l">메타 필터</td><td class="l">{{ meta_state }}</td></tr>
    <tr><td class="l">비용 모델</td><td class="l">수수료 11 bps 왕복 + 슬리피지 1 bps/체결</td></tr>
    <tr><td class="l">진화 주기</td><td class="l">2시간마다 00/02/04/…/22 KST (systemd timer)</td></tr>
  </table>
</section>
</div>

<section class="md"><h2>최신 진화 리포트</h2>{{ report|safe }}</section>
<footer>V133 EVO · paper trading research · 자동 실주문 없음 · {{ now }}</footer>
</main></body></html>"""


@app.route("/")
def index():
    html_out = _page_cache.get("index", PAGE_TTL_S, _render_index)
    return Response(html_out, mimetype="text/html")


def _render_index():
    col = read_json(os.path.join(config.STATE, "collector_status.json"))
    arena = read_json(os.path.join(config.STATE, "arena_status.json"))
    evo = read_json(os.path.join(config.STATE, "evolution_status.json"))
    uni = read_json(os.path.join(config.STATE, "universe.json"))
    feed = read_json(os.path.join(config.STATE, "v133_signals.json"))
    fstat = read_json(os.path.join(config.STATE, "v133_feeder_status.json"))
    recstat = read_json(os.path.join(config.STATE, "feedrec_status.json"))
    now_ms = int(time.time() * 1000)

    col_ok = bool(col) and (now_ms - col.get("ts", 0)) < 60000
    arena_ok = bool(arena) and (now_ms - arena.get("ts", 0)) < 60000
    evo_ok = bool(evo) and evo.get("ok", False)

    cons = ledger.connect(readonly=True)
    try:
        strategies = {r["name"]: dict(r) for r in cons.execute("SELECT * FROM strategies").fetchall()}
        totals = cons.execute("SELECT COUNT(*) n, COALESCE(SUM(net_bps),0) s FROM trades").fetchone()
        day_row = cons.execute(
            "SELECT COUNT(*) n, COALESCE(AVG(net_bps),0) e, COALESCE(SUM(net_usd),0) u FROM trades"
            " WHERE ts_close >= ?", (now_ms - 86400000,)).fetchone()
        champs = [r["strategy"] for r in cons.execute("SELECT strategy FROM champions").fetchall()]
        today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        tt = cons.execute("SELECT COUNT(*) n FROM trades WHERE day = ?", (today_iso,)).fetchone()
    finally:
        cons.close()

    all_agg, day_agg = cached_aggs(now_ms)
    recent_rows = load_recent(30)

    board = []
    for name, m in all_agg.items():
        st = strategies.get(name, {})
        if st.get("status") not in LIVE_STATUS:
            continue  # retired(은퇴) 전략은 리더보드에서 제외
        d = day_agg.get(name, {})
        board.append({"name": name, "status": st.get("status", "?"),
                      "mode": _v133_mode(st),
                      **{k: m[k] for k in ("trades", "expectancy_bps", "win_rate", "sharpe",
                                           "profit_factor", "max_dd_bps", "tstat")},
                      "d_trades": d.get("trades", 0), "d_exp": d.get("expectancy_bps", 0.0),
                      "d_sum": d.get("sum_bps", 0.0)})
    board.sort(key=lambda x: -(x["d_exp"] if x["d_trades"] else x["expectancy_bps"]))

    # --- V133 simultaneous-entry combinations (mode / sources / live result)
    combo_rows = []
    for name, st in strategies.items():
        if st.get("family") not in ("v133_ext", "v133_ext_src"):
            continue
        if st.get("status") not in LIVE_STATUS:
            continue  # retired(은퇴) 조합 제외
        prm = _params(st)
        m = all_agg.get(name) or {}
        d = day_agg.get(name) or {}
        combo_rows.append({
            "name": name, "status": st.get("status", "?"), "family": st.get("family"),
            "mode": _MODE_BADGE.get(str(prm.get("mode") or "sum").lower(), "SUM"),
            "sources": prm.get("sources") or "(전체 피드)",
            "min_conf": prm.get("min_conf", 0.0), "min_agree": prm.get("min_agree"),
            "scope": prm.get("scope", st.get("scope")),
            "trades": m.get("trades", 0), "exp": m.get("expectancy_bps", 0.0),
            "d_trades": d.get("trades", 0), "d_sum": d.get("sum_bps", 0.0)})
    combo_rows.sort(key=lambda r: (-r["trades"], r["name"]))
    mode_summary = {"AND": 0, "QUORUM": 0, "SUM": 0, "SEQ": 0, "VETO": 0}
    for r in combo_rows:
        if r["status"] in ("active", "candidate"):
            mode_summary[r["mode"]] = mode_summary.get(r["mode"], 0) + 1

    # --- 신규 5대 축: family roll-up + per-strategy settings
    fam_rows_map = {}
    axis_rows = []
    for name, st in strategies.items():
        fam = st.get("family") or "?"
        m = all_agg.get(name) or {}
        d = day_agg.get(name) or {}
        fr = fam_rows_map.setdefault(fam, {"strategies": 0, "trades": 0, "_s": 0.0,
                                          "d_trades": 0, "d_sum": 0.0})
        fr["strategies"] += 1
        fr["trades"] += m.get("trades", 0)
        fr["_s"] += m.get("expectancy_bps", 0.0) * m.get("trades", 0)
        fr["d_trades"] += d.get("trades", 0)
        fr["d_sum"] += d.get("sum_bps", 0.0)
        if fam in NEW_FAMILIES and st.get("status") in ("active", "candidate"):
            prm = _params(st)
            axis_rows.append({"name": name, "family": fam, "label": FAM_LABEL.get(fam, fam),
                              "setting": _axis_params(fam, prm), "status": st.get("status"),
                              "trades": m.get("trades", 0), "exp": m.get("expectancy_bps", 0.0),
                              "d_trades": d.get("trades", 0), "d_sum": d.get("sum_bps", 0.0)})
    fam_rows = []
    for fam, fr in fam_rows_map.items():
        fam_rows.append({"label": FAM_LABEL.get(fam, fam), "strategies": fr["strategies"],
                         "trades": fr["trades"],
                         "exp": (fr["_s"] / fr["trades"]) if fr["trades"] else 0.0,
                         "d_trades": fr["d_trades"], "d_sum": fr["d_sum"],
                         "new": fam in NEW_FAMILIES})
    fam_rows.sort(key=lambda r: (not r["new"], -r["trades"]))
    axis_rows.sort(key=lambda r: (-r["trades"], r["name"]))

    recent = []
    for t in recent_rows[:30]:
        try:
            when = datetime.fromtimestamp((t["ts_close"] or 0) / 1000, KST).strftime("%m-%d %H:%M:%S")
        except Exception:
            when = "-"
        recent.append({"when": when, "strategy": t["strategy"], "symbol": t["symbol"],
                       "side": "LONG" if (t["side"] or 0) > 0 else "SHORT",
                       "hold": "%ds" % int(t["hold_sec"] or 0), "net": t["net_bps"] or 0.0,
                       "reason": t["exit_reason"] or ""})

    report_md = ""
    try:
        with open(os.path.join(config.REPORTS, "latest.md")) as f:
            report_md = f.read()
    except Exception:
        report_md = "아직 진화 리포트가 없습니다. 2시간 주기 실행(00/02/04/…/22 KST) 또는 수동 실행 후 생성됩니다."

    n_active = sum(1 for s in strategies.values() if s["status"] == "active")
    n_cand = sum(1 for s in strategies.values() if s["status"] == "candidate")

    # --- V133 indicator feed (feeder + public recorders) --------------------
    sigs = (feed or {}).get("signals") or {}
    votes_n = defaultdict(int)
    for _sym, _e in sigs.items():
        for _k in (_e.get("votes") or {}):
            votes_n[_k] += 1
    ev = (fstat or {}).get("events_by_source") or {}
    ms = (fstat or {}).get("indicator_ms_avg") or {}
    v133_rows = []
    for src in V133_ORDER:
        v133_rows.append({"src": src, "label": V133_LABELS.get(src, src),
                          "events": ev.get(src, 0), "votes": votes_n.get(src, 0),
                          "ms": ms.get(src), "live": src in ev})
    feed_info = {
        "sig": len(sigs), "cycle": (fstat or {}).get("cycle"),
        "age": int((now_ms - (fstat or {}).get("ts", 0)) / 1000) if fstat else None,
        "trades": (recstat or {}).get("trades"), "liq": (recstat or {}).get("liq_total"),
        "big": (recstat or {}).get("big_orders"),
        "rec_age": int((now_ms - (recstat or {}).get("ts", 0)) / 1000) if recstat else None,
        "rec_ws": ", ".join("%s:%s" % (k, v) for k, v in ((recstat or {}).get("ws") or {}).items()) or "-",
    }
    dts = datetime.now(KST)

    return render_template_string(
        PAGE,
        host=os.environ.get("DASHBOARD_LABEL", "V133 EVO"),
        now=dts.strftime("%Y-%m-%d %H:%M:%S KST"),
        refresh=30,
        col_ok=col_ok, col_state="RUNNING" if col_ok else "STALE",
        arena_ok=arena_ok, arena_state="RUNNING" if arena_ok else "STALE",
        evo_ok=evo_ok, evo_state=("gen %s" % evo.get("generation")) if evo else "PENDING",
        positions=arena.get("open_positions", 0),
        n_symbols=col.get("n_symbols", len(uni.get("symbols", []))),
        rows_today=col.get("rows_today", 0), rows_total=col.get("rows_total", 0),
        disk=disk_usage(),
        trades_today=tt["n"] if tt else 0, trades_total=totals["n"] if totals else 0,
        day_exp=day_row["e"] if day_row else 0.0,
        champions=champs, generation=evo.get("generation", 0),
        evo_time=datetime.fromtimestamp(evo.get("ts", 0) / 1000, KST).strftime("%m-%d %H:%M") if evo.get("ts") else "-",
        board=board[:24], recent=recent,
        col_last=datetime.fromtimestamp(col.get("ts", 0) / 1000, KST).strftime("%H:%M:%S") if col.get("ts") else "-",
        ws=", ".join("%s:%s" % (k, v) for k, v in (col.get("ws") or {}).items()) or "-",
        arena_lag=("%.1fs" % arena["lag_s"]) if arena.get("lag_s") is not None else "-",
        tick_ms=("%.0f ms (max %.0f ms)" % (arena.get("tick_avg_ms", 0.0), arena.get("tick_max_ms", 0.0)))
        if arena.get("tick_avg_ms") is not None else "-",
        pair_filter=("기대 수렴폭 ≥ %s bps (비용 %s bps × %s) · 차단 %s회 · 최근 edge %s"
                     % (config.MIN_EDGE_BPS, config.PAIR_COST_BPS, config.MIN_EDGE_COST_MULT,
                        arena.get("pair_entries_blocked", 0),
                        ", ".join("%.0f" % x for x in (arena.get("pair_last_edges_bps") or [])[:6]) or "-")),
        n_active=n_active, n_cand=n_cand, live_cap=config.MAX_LIVE_STRATEGIES,
        meta_state="학습됨 (그림자 필터)" if arena.get("meta_filter") else "대기 (표본 부족)",
        v133_rows=v133_rows, feed_info=feed_info, combo_rows=combo_rows[:80],
        combo_total=len(combo_rows), mode_summary=mode_summary,
        fam_rows=fam_rows, axis_rows=axis_rows[:40], axis_total=len(axis_rows),
        report=md_to_html(report_md))


def _summary_payload():
    col = read_json(os.path.join(config.STATE, "collector_status.json"))
    arena = read_json(os.path.join(config.STATE, "arena_status.json"))
    evo = read_json(os.path.join(config.STATE, "evolution_status.json"))
    a, _day = cached_aggs(int(time.time() * 1000))
    return {"collector": col, "arena": arena, "evolution": evo,
            "strategies": {k: {kk: round(vv, 3) if isinstance(vv, float) else vv
                               for kk, vv in v.items()} for k, v in a.items()},
            "agg_error": _agg_cache["err"],
            "server_time": datetime.now(timezone.utc).isoformat()}


@app.route("/api/summary")
def api_summary():
    return jsonify(_page_cache.get("summary", PAGE_TTL_S, _summary_payload))


@app.route("/healthz")
def healthz():
    return Response("ok", mimetype="text/plain")


if __name__ == "__main__":
    _host = os.environ.get("DASHBOARD_HOST", "0.0.0.0")
    configure_auth(bind=",".join(x for x in (os.environ.get("DASHBOARD_BIND"), _host) if x))   # 실제 바인드로 다시 검사
    app.run(host=_host, port=8080, debug=False)
