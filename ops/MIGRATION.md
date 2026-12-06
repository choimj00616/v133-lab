# Migration checklist: root services -> hardened units (audit I1, I6, I8, I10, I11, I21)

Nothing here has been run. All of it is for the owner, on the server, in one planned window.

## 0. Decide the window

* **Open paper positions live in arena memory and are lost on any arena restart** (CLAUDE.md rule 4, until audit B5 persistence is deployed).
  The user change forces one arena restart. Do it **together with the arena restart that deploys the upgrade branch
  (position save/restore)**, or accept one more known loss. Never restart arena "just for permissions" earlier.
* The pending OS reboot (I22) is a second restart of everything: do it in the same window, right after the migration is verified
  and BEFORE re-enabling timers (so the reboot does not trigger the catch-up burst on top of fresh units).
* Pick a time right after a `:10` rr slot has finished and well before the next 4-hourly `:07` paper (e.g. 03:40-04:20 KST, avoid the 03:35 backup, 04:20 git snapshot and 04:50 histfetch).

## 1. Preflight (read-only; stop on any surprise)

```
timedatectl | grep 'Time zone'        # I21: timers get an explicit Asia/Seoul. If the box is NOT on Asia/Seoul, the old beta/discover/
                                      # evolve/exittune/flowbackfill timers were running on server time; the explicit zone shifts them.
systemctl --version | head -1         # needs >= 247 (FixedRandomDelay); Ubuntu 26.10 is fine
readlink -f /opt/v133_evo/venv/bin/python        # must NOT be under /root (ProtectHome + unprivileged users could not run it)
ls -ld /opt/v133 /opt/v133/v133_repo/server      # feeder imports ind_local from here: must be readable by 'other'
ls /etc/systemd/system/v133-evo-*.d /etc/systemd/system/v133-evo-*@*.d 2>/dev/null     # find drop-ins NOT in the repo (e.g. l2rec symbols.conf)
/opt/v133_evo/ops/units_drift.sh      # (after copying the repo's systemd/ and ops/ to the server) shows DIFFERS / ONLY-INSTALLED
which sqlite3 rsync flock; getent passwd | grep -c v133     # tools present, users absent
systemctl list-units 'v133-evo-*' --state=activating,running --no-legend      # no oneshot running
df -h /opt /var/lib
```
Pull any installed drop-in that the repo lacks into `systemd/<unit>.d/` first (known gap: `v133-evo-l2rec.service.d/symbols.conf`;
`v133-evo-mh-paper@1h.service.d/10-skip-refresh.conf` is a reconstruction - compare it with the server file; `30-gate-v3.conf` location is inferred).
**Unit files in `systemd/` were derived from the repo copies; if `systemctl cat` on the server shows a value that differs from the repo file
(other than the hardening lines), the server value wins - fix the repo file before installing.**

## 2. Backups before touching anything (rollback material)

```
install -d /root/v133_migration
cp -a /etc/systemd/system /root/v133_migration/etc_systemd_system_before
tar -czf /root/v133_migration/etc_v133_env.tgz /etc/v133-evo-*.env      # secrets: keep root-only, off the repo
/opt/v133_evo/ops/migrate_permissions.sh snapshot --apply               # owner:group:mode of every file under /opt/v133_evo
# one-off DB copies (on top of the nightly job): sqlite3 /opt/v133_evo/db/X.sqlite ".backup '/root/v133_migration/X.sqlite'"
```

## 3. Install the new code/units (no restarts yet) - ORDER MATTERS

```
# 3a. copy repo systemd/ ops/ deploy/ (and .gitattributes) to /opt/v133_evo/{systemd,ops,deploy} (root-owned), then NORMALISE the scripts:
#     the repo's .gitattributes forces eol=lf, but a Windows checkout / zip copy may still carry CRLF ("bad interpreter", "^M" in paths)
cd /opt/v133_evo
find ops deploy systemd -type f ! -name '*.orig' ! -name '*.draft' -exec sed -i 's/\r$//' {} +
chmod 0755 ops/*.sh deploy/*.sh
# 3b. groups and users FIRST (units and `install -g v133` below need them)
ops/migrate_permissions.sh users            # dry-run: read it
ops/migrate_permissions.sh users --apply
# 3c. units, drop-ins (directories: cp -r), logrotate, env files
cp systemd/*.service systemd/*.timer systemd/*.slice /etc/systemd/system/
for d in systemd/*.d; do install -d /etc/systemd/system/$(basename $d); cp -r $d/. /etc/systemd/system/$(basename $d)/; done
install -m 0644 ops/logrotate.conf /etc/logrotate.d/v133-evo
install -m 0640 -o root -g v133 ops/v133-evo-ops.env.example /etc/v133-evo-ops.env   # then EDIT: BACKUP_DEST, GIT_REMOTE ...
# comms env: TG_BOT_TOKEN, TG_ALLOWED_USER_IDS and **TG_CHAT_ID must be preset** (the relay otherwise tries to persist the chat id under state/
# and the code owner is changing that); keep /etc/v133-evo-comms.env root:v133comms 0640
# 3d. now (users exist) check the units; fix every complaint
systemd-analyze verify /etc/systemd/system/v133-evo-*.service /etc/systemd/system/v133-evo-*.timer
systemd-analyze calendar '*-*-* *:10:00 Asia/Seoul' '*:20 Asia/Seoul' '*-*-* 11,19:25:00 Asia/Seoul'
# keep the legacy non-template paper timer from ever running next to paper-4h (both fire at :07):
systemctl mask v133-evo-mh-paper.timer
```
Do NOT `daemon-reload` yet if you want the old processes to keep their old unit definitions - reload is harmless to running
processes, but the next (re)start uses the new unit. Proceed to step 4 right away. The `verify-hashes` timer is shipped DISABLED: do not
enable it until the preregistration amendment is done and `ops/verify_hashes.sh --record-accepted --apply` has recorded the new hashes (ops/README.md).

## 4. Users, directories, ownership (chown plan)

```
migrate_permissions.sh dirs                  # dry-run first and read it (it refuses symlinked data/db dirs unless ALLOW_SYMLINKED_DIRS=1)
migrate_permissions.sh dirs --apply          # hard-fails on the first chown/chmod error (users/groups from step 3b must exist)
```
| Path | Owner:group / mode | Why |
|---|---|---|
| `src analysis deploy ops systemd venv`, `CLAUDE.md README.md` | root:root, go-w | code is read-only for every service (this is what ends the "edit -> root runs it" path) |
| `db state data logs reports comms cache backup_stage` | v133evo:v133, dirs 2775, files g+rw | single writer identity; setgid keeps group; dashboard (v133web, group v133) needs `db/` write only for the SQLite WAL `-shm` file |
| `/etc/v133-evo-comms.env` | root:v133comms 0640 | Telegram token readable only by the relay |
| `/opt/v133_evo/relaykey/` + `relay.key` | dir v133comms:v133comms **0700**, file 0600 | board `author=user` trust key in its OWN dir (`COMMS_RELAY_KEY_PATH`, set by the comms unit): v133evo owns the group-writable `comms/` and could otherwise unlink/recreate the key; here it can neither read, unlink nor replace it. `dirs` moves an old `comms/relay.key` in; `verify` tests all of it |
| `comms/agent_outbox/` | v133agent:v133 2770 | agent -> board channel (agent cannot write the board): `{"kind":"note|plan|question|done","text":...}` files, ingested by healthcheck every 5 min and posted as `[agent] ...` (see AGENT_WORKFLOW.md) |
| `/etc/v133-evo-dashboard.env` / `.pw` | root:root 0600 / root:v133web 0640 | dashboard credentials (DASHBOARD_USER/PASSWORD[_FILE]) |
| `/etc/v133-evo-ops.env` | root:v133 0640 | no tokens expected; add none |
| `/var/lib/v133-git` 2775, `/var/lib/v133-gitkeys` 0700, `/var/lib/v133-backup` 0700 | v133evo:v133 | git dir, deploy keys, backup keys |
| `/var/lib/v133-agent` (+`work`) | v133agent:v133agent 0750 | agent clone |
Services run with `UMask=0002`, so new files stay group-writable. Root-run manual commands create root-only files: after any manual run as
root re-apply `chown -R v133evo:v133 <dir>` (or run manual tools via `sudo -u v133evo`).
Note `chown -R` over `data/` takes a while; run it BEFORE the stop window with services still running only for the dirs they do not
write... simpler: do it inside the window after the stop (step 5).

## 5. Restart order (open-position-safe as far as the old code allows)

1. `systemctl stop 'v133-evo-*.timer'` (all timers) and wait until no oneshot is active:
   `systemctl list-units 'v133-evo-*' --state=activating,running`. The `mh-rr`/`paper` jobs are stateless and DB-persisted.
2. Stop the light consumers first: `dashboard comms v133feeder` (state is regenerated), then `feedrec`, then `l2rec`
   (SIGTERM flushes the partial hour, `TimeoutStopSec=60`).
3. Deploy the new code in this window if it is also the upgrade deploy, then stop **arena** and **collector** (collector no longer cascades;
   arena has `Wants=`, not `Requires=`). **The currently running arena is the OLD process: it has no position snapshot to write, so stopping it
   loses its open paper positions ONCE, however gracefully it stops** (`TimeoutStopSec=90` only helps the NEW code on later restarts).
   Record the open-position count from `arena_status.json` just before the stop; from the second restart on, positions are restored
   (`state/arena_positions.json`). Same statement as DEPLOY_PROCEDURES.md A.5.
4. `migrate_permissions.sh dirs --apply` (ownership change while nothing writes), `systemctl daemon-reload`.
5. Start in order (feedrec before the feeder is required by the upgrade): `collector` -> wait for `state/collector_status.json` ts < 30 s -> `arena` (nothing to restore on this first start: see 3; afterwards it restores from `state/arena_positions.json`) ->
   `feedrec` -> `l2rec` -> `v133feeder` -> `dashboard` -> `comms`.
6. Verify (section 7). Only then `systemctl enable --now` the new ops timers and `systemctl start` the existing timers
   (`systemctl list-timers 'v133-evo-*'`; enabled set must equal the pre-window set; evolve/discover/exittune/mh-evolve stay disabled).
7. If the OS reboot is part of the window: reboot now, after steps 5-6 are green, and re-run section 7.

If you must keep arena running during the migration (to avoid the loss), migrate everything else and leave `v133-evo-arena.service`
as the OLD unit until the upgrade restart: arena (still root) keeps writing root-owned `db/` files, so first `chown`/`chmod g+rw`
only AFTER it stops - i.e. the permission change of `db/` effectively waits for the arena restart. Do not chown `db/` under a running root arena.

## 6. Remote-control agent

```
systemctl disable --now v133-evo-claude-remote
# as v133agent: install the CLI to /var/lib/v133-agent/.local/bin/claude, run `claude` login once (the root credentials are not reused)
sudo -u v133agent git clone /var/lib/v133-git/repo.git /var/lib/v133-agent/work     # after the first git_snapshot.sh --apply
systemctl enable --now v133-evo-claude-remote
```
Workflow: `ops/AGENT_WORKFLOW.md`.

## 7. Verification (all must pass before declaring done)

```
/opt/v133_evo/ops/migrate_permissions.sh verify       # LF line endings + exec bits, relay key dir 0700 (agent/evo/web cannot read/unlink it), code not writable by agent/evo, evo can run venv python
systemctl --failed 'v133-evo-*'                                     # none
ps -eo user,pid,cmd | grep -E 'collector|arena|feedrec|l2rec|feeder|gunicorn|tgrelay' | grep -v grep   # no 'root'
for u in collector arena feedrec v133feeder l2rec dashboard comms; do echo $u $(systemctl show -p MainPID,ActiveState,NRestarts v133-evo-$u.service | tr '\n' ' '); done
/opt/v133_evo/venv/bin/python /opt/v133_evo/ops/healthcheck.py --dry-run     # 0 problems
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/               # 200 (dashboard can read DB through WAL)
journalctl -u 'v133-evo-*' --since '-10min' -p warning --no-pager | grep -iE 'permission|read-only|denied|EROFS'   # none
systemd-analyze security v133-evo-collector.service v133-evo-arena.service | tail -3      # exposure score
sudo -u v133agent test -w /opt/v133_evo/src && echo "BAD: agent can write src"             # must print nothing
# a paper job end to end: systemctl start v133-evo-mh-kline-refresh.service; journalctl -u v133-evo-mh-kline-refresh -n 20
```
Typical first-start failures: `Permission denied` on a path outside `ReadWritePaths` (the unit's `ReadWritePaths` list is the only
place to fix it; e.g. a script writing into `src/` or `/tmp`-with-absolute-name), a python import from `/root/...`, a `.pyc` write
(set via `PYTHONPYCACHEPREFIX`), dashboard `unable to open database file` (db dir not group-writable / dashboard user not in `v133`).

## 8. Rollback

```
systemctl stop 'v133-evo-*.timer' ; stop all v133-evo services (arena last; same open-position caveat)
cp -r /root/v133_migration/etc_systemd_system_before/v133-evo-* /etc/systemd/system/    # -r: drop-in directories too; or your own pre-hardening `.orig` copies (not included in this public snapshot)
rm -rf /etc/systemd/system/v133-evo-*.d/20-order.conf ; rm /etc/systemd/system/v133-batch.slice          # new drop-ins
/opt/v133_evo/ops/migrate_permissions.sh rollback --apply                          # restores owner/group/mode of every file
systemctl daemon-reload ; start collector, arena, feedrec, l2rec, v133feeder, dashboard, comms, then the timers
```
If you roll back the comms unit to the old one: `mv /opt/v133_evo/relaykey/relay.key /opt/v133_evo/comms/relay.key` (the old unit has no COMMS_RELAY_KEY_PATH) and chown it to the user that runs the relay.
Partial rollback of one service: restore its unit file from your pre-hardening `.orig` backup (not in this public snapshot), `chown -R root:root` only what it must write, restart it.

## 9. After migration

* `ops/units_drift.sh` weekly (or after each deploy) to keep `systemd/` the single source of truth; **never install from `deploy/`**.
* Tighten per-unit `ReadWritePaths` later using the actual write set (collector/arena do not need `data/` beyond ticks, etc.).
* Dashboard: bound to 127.0.0.1:8080 by the unit; reach it by SSH tunnel or TLS proxy, then close ufw 8080 (DEPLOY_PROCEDURES.md section I).
* Upgrade-specific steps (ledger migration, epoch, calibration, seeding, first histfetch, exit codes): DEPLOY_PROCEDURES.md.
