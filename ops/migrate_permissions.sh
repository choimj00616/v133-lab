#!/usr/bin/env bash
# One-time migration helper: root-only services -> unprivileged users (audit I6/I1).  Run as ROOT on the server.
# EVERY step is a DRY-RUN unless --apply is given.  It never starts/stops/restarts services (that order is in
# ops/MIGRATION.md and must be done by a human).  Every chown/chmod/mkdir HARD-FAILS (set -e, no swallowed `&&` lists).
#   migrate_permissions.sh snapshot [--apply]   record owner/group/mode of everything under BASE (rollback data)
#   migrate_permissions.sh users    [--apply]   create groups v133 v133web v133comms v133agent + users v133evo v133web v133comms v133agent
#   migrate_permissions.sh dirs     [--apply]   create dirs, chown/chmod per the plan, secrets/key dir/outbox perms
#   migrate_permissions.sh verify               read-only checks (line endings, exec bits, relay key hidden, code not writable, venv runnable ...)
#   migrate_permissions.sh rollback [--apply]   restore ownership/modes from the snapshot
set -euo pipefail
BASE="${V133_BASE:-/opt/v133_evo}"
SNAPDIR="${SNAPDIR:-/root/v133_migration}"
SNAP="$SNAPDIR/perms_before.nul"
RELAYKEY_DIR="$BASE/relaykey"            # dedicated dir, v133comms:v133comms 0700 (see MIGRATION.md); env COMMS_RELAY_KEY_PATH points inside
CMD="${1:?usage: migrate_permissions.sh snapshot|users|dirs|verify|rollback [--apply]}"
APPLY=0; [ "${2:-}" = "--apply" ] && APPLY=1
[ "$(id -u)" = 0 ] || { echo "run as root"; exit 2; }
run() { if [ "$APPLY" = 1 ]; then echo "+ $*"; "$@"; else echo "DRY-RUN: $*"; fi; }
# existence-guarded variants that still hard-fail when the command fails
run_if_exists() { local p="$1"; shift; if [ -e "$p" ]; then run "$@"; else echo "skip (absent): $p"; fi; }

case "$CMD" in
snapshot)
  run mkdir -p "$SNAPDIR"
  echo "recording owner:group mode path for $BASE -> $SNAP"
  if [ "$APPLY" = 1 ]; then
    find "$BASE" -printf '%U:%G\t%m\t%p\0' > "$SNAP"
    cp -a /etc/systemd/system "$SNAPDIR/etc_systemd_system_before"
    echo "entries: $(tr -cd '\0' < "$SNAP" | wc -c)"
  fi
  ;;
users)
  for g in v133 v133web v133comms v133agent; do
    getent group "$g" >/dev/null || run groupadd --system "$g"
  done
  # service users: primary group v133 (shared data), plus their own group for per-service secrets
  mk() { # user, own group
    if id "$1" >/dev/null 2>&1; then run usermod -a -G "$2" "$1"
    else run useradd --system --no-create-home --shell /usr/sbin/nologin -g v133 -G "$2" "$1"; fi
  }
  mk v133evo v133
  mk v133web v133web
  mk v133comms v133comms
  id v133agent >/dev/null 2>&1 || run useradd --system --home-dir /var/lib/v133-agent --create-home --shell /usr/sbin/nologin -g v133agent v133agent
  echo "note: v133agent is deliberately NOT in group v133 (read-only 'other' access to /opt/v133_evo + its own outbox only)."
  ;;
dirs)
  [ -s "$SNAP" ] || { echo "no snapshot at $SNAP - run '$0 snapshot --apply' first (needed for rollback)"; exit 1; }
  for g in v133 v133web v133comms v133agent; do getent group "$g" >/dev/null || { echo "group $g missing - run '$0 users --apply' first"; exit 1; }; done
  for u in v133evo v133web v133comms v133agent; do id "$u" >/dev/null 2>&1 || { echo "user $u missing - run '$0 users --apply' first"; exit 1; }; done
  # symlinked data dirs: chown -R would change the link, not the target -> refuse unless explicitly allowed
  for d in db state data logs reports comms cache; do
    if [ -L "$BASE/$d" ]; then
      if [ "${ALLOW_SYMLINKED_DIRS:-0}" = 1 ]; then echo "note: $BASE/$d is a symlink -> $(readlink -f "$BASE/$d") (operating on the target)"
      else echo "REFUSING: $BASE/$d is a symlink. Re-run with ALLOW_SYMLINKED_DIRS=1 to operate on its target, or fix the layout."; exit 1; fi
    fi
  done
  # 1. code stays root-owned and read-only for services
  for d in src analysis deploy ops systemd venv; do
    if [ -e "$BASE/$d" ]; then run chown -R root:root "$BASE/$d"; run chmod -R go-w "$BASE/$d"; else echo "skip (absent): $BASE/$d"; fi
  done
  for f in CLAUDE.md README.md requirements.lock .gitattributes; do run_if_exists "$BASE/$f" chown root:root "$BASE/$f"; done
  # scripts: LF + executable (see verify)
  for f in "$BASE"/ops/*.sh "$BASE"/deploy/*.sh; do [ -e "$f" ] && run chmod 0755 "$f"; done
  # 2. writable data dirs: v133evo:v133, setgid + group-write so v133web (dashboard WAL -shm) and v133comms can cooperate
  for d in db state data logs reports comms cache backup_stage; do
    t="$BASE/$d"; [ -L "$t" ] && t="$(readlink -f "$t")"
    run mkdir -p "$t"
    run chown -R v133evo:v133 "$t"
    run find "$t" -type d -exec chmod 2775 {} +
    run find "$t" -type f -exec chmod g+rw,o+r {} +
  done
  run mkdir -p "$BASE/cache/pyc" "$BASE/cache/numba" "$BASE/cache/mpl" "$BASE/cache/home" "$BASE/state/locks"
  run chown -R v133evo:v133 "$BASE/cache" "$BASE/state/locks"
  # 3. other state dirs
  run install -d -o v133evo -g v133 -m 2775 /var/lib/v133-git
  run install -d -o v133evo -g v133 -m 0700 /var/lib/v133-gitkeys /var/lib/v133-backup
  run install -d -o v133agent -g v133agent -m 0750 /var/lib/v133-agent /var/lib/v133-agent/work
  # agent -> board channel: the agent cannot write the board (not in v133, NoNewPrivileges blocks sudo); it drops small JSON files here,
  # ops/healthcheck.py (v133evo, every 5 min) validates them and posts them to the board as "[agent] ...". Dir owner = agent, group v133 (evo may read+delete).
  run install -d -o v133agent -g v133 -m 2770 "$BASE/comms/agent_outbox"
  # 4. secrets: readable only by the service that needs them
  run_if_exists /etc/v133-evo-comms.env chown root:v133comms /etc/v133-evo-comms.env
  run_if_exists /etc/v133-evo-comms.env chmod 0640 /etc/v133-evo-comms.env
  run_if_exists /etc/v133-evo-ops.env chown root:v133 /etc/v133-evo-ops.env
  run_if_exists /etc/v133-evo-ops.env chmod 0640 /etc/v133-evo-ops.env
  run_if_exists /etc/v133-evo-dashboard.env chown root:root /etc/v133-evo-dashboard.env
  run_if_exists /etc/v133-evo-dashboard.env chmod 0600 /etc/v133-evo-dashboard.env
  run_if_exists /etc/v133-evo-dashboard.pw chown root:v133web /etc/v133-evo-dashboard.pw
  run_if_exists /etc/v133-evo-dashboard.pw chmod 0640 /etc/v133-evo-dashboard.pw
  # 4b. relay key in its OWN directory (v133comms:v133comms 0700): v133evo (group-writable comms/) can neither read it
  #     nor unlink/recreate it.  Unit: Environment=COMMS_RELAY_KEY_PATH=$RELAYKEY_DIR/relay.key
  run install -d -o v133comms -g v133comms -m 0700 "$RELAYKEY_DIR"
  if [ -e "$BASE/comms/relay.key" ] && [ ! -e "$RELAYKEY_DIR/relay.key" ]; then
    run mv "$BASE/comms/relay.key" "$RELAYKEY_DIR/relay.key"
  fi
  run_if_exists "$RELAYKEY_DIR/relay.key" chown v133comms:v133comms "$RELAYKEY_DIR/relay.key"
  run_if_exists "$RELAYKEY_DIR/relay.key" chmod 0600 "$RELAYKEY_DIR/relay.key"
  echo "reminder: install unit files/drop-ins and the logrotate file as in ops/MIGRATION.md (not done here)"
  echo "reminder: sqlite files are group-writable now; the dashboard (v133web) needs db/ writable only for the WAL -shm file."
  echo "reminder: preset TG_CHAT_ID in /etc/v133-evo-comms.env (the relay otherwise tries to persist it under state/)."
  ;;
verify)
  bad=0
  no()  { if "$@" >/dev/null 2>&1; then echo "BAD (should fail): $*"; bad=1; else echo "ok : NOT($*)"; fi; }
  yes() { if "$@" >/dev/null 2>&1; then echo "ok : $*"; else echo "BAD (should work): $*"; bad=1; fi; }
  as() { local u="$1"; shift; runuser -u "$u" -- "$@"; }
  # line endings / exec bits of everything the units execute
  crlf="$(grep -rlI $'\r' "$BASE/ops" "$BASE/deploy" "$BASE/systemd" 2>/dev/null | grep -v '\.orig$\|\.draft$' || true)"
  if [ -n "$crlf" ]; then echo "BAD: CRLF line endings in:"; echo "$crlf"; echo "     fix: sed -i 's/\\r\$//' <files>   (and keep .gitattributes eol=lf)"; bad=1; else echo "ok : no CRLF in ops/ deploy/ systemd/"; fi
  for f in "$BASE"/ops/*.sh "$BASE"/deploy/*.sh; do [ -e "$f" ] || continue; [ -x "$f" ] && echo "ok : exec $f" || { echo "BAD: not executable $f (chmod 0755)"; bad=1; }; done
  # privilege boundaries
  no  as v133agent test -w "$BASE/src"
  no  as v133agent test -w "$BASE/db"
  no  as v133evo   test -w "$BASE/src"
  no  as v133agent test -r "$RELAYKEY_DIR/relay.key"
  no  as v133evo   test -r "$RELAYKEY_DIR/relay.key"
  no  as v133evo   test -x "$RELAYKEY_DIR"
  no  as v133evo   test -w "$RELAYKEY_DIR"
  no  as v133web   test -r "$RELAYKEY_DIR/relay.key"
  no  as v133evo   test -e "$BASE/comms/relay.key"            # no stale copy in the group-writable dir
  yes as v133comms test -r "$RELAYKEY_DIR/relay.key" || true  # absent until the relay first starts: informational
  # runnable
  yes as v133evo "$BASE/venv/bin/python" -c "import sys"
  yes as v133evo test -w "$BASE/db"
  yes as v133agent test -w "$BASE/comms/agent_outbox"
  [ -e "$RELAYKEY_DIR/relay.key" ] && echo "relay.key: $(stat -c '%U:%G %a' "$RELAYKEY_DIR/relay.key") (want v133comms:v133comms 600), dir $(stat -c '%U:%G %a' "$RELAYKEY_DIR") (want 700)" || echo "relay.key not created yet (relay creates it at first start; re-run verify after)"
  [ -e /etc/v133-evo-dashboard.env ] && echo "dashboard env: $(stat -c '%U:%G %a' /etc/v133-evo-dashboard.env) (want root:root 600)" || true
  if [ "$bad" = 0 ]; then echo "verify: OK"; else echo "verify: FAILED"; exit 1; fi
  ;;
rollback)
  [ -s "$SNAP" ] || { echo "no snapshot at $SNAP"; exit 1; }
  echo "restoring ownership/mode from $SNAP (stop all v133-evo units first!)"
  if [ "$APPLY" = 1 ]; then
    while IFS=$'\t' read -r -d '' own mode path; do
      [ -e "$path" ] || [ -L "$path" ] || continue
      [ -L "$path" ] && continue
      chown "$own" "$path"; chmod "$mode" "$path"
    done < "$SNAP"
    echo "restored. Now reinstall the OLD units from your pre-hardening backups (not in this public snapshot; see MIGRATION.md rollback)."
  else
    echo "DRY-RUN: would restore $(tr -cd '\0' < "$SNAP" | wc -c) entries"
  fi
  ;;
*) echo "unknown command $CMD"; exit 2;;
esac
