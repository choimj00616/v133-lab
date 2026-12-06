# ops/ - operations tooling (WP-H1)

`systemd/` is the single source of truth for installed units and drop-ins. `deploy/` holds only live helper scripts
(`mh_flowhist_run.sh`, `v3ind_refresh.sh`, `mh_flow_symbols.txt`). The old unit drafts (`_drifted_drafts/*.draft`) and the
pre-hardening rollback copies (`_pre_hardening_2026-11-21/*.orig`) are not included in this public snapshot. Check drift
with `ops/units_drift.sh`.

| File | Purpose | Default mode |
|---|---|---|
| `MIGRATION.md` | window plan, chown plan, restart order, verification, rollback | doc |
| `migrate_permissions.sh` | users, dirs, ownership, snapshot, rollback | dry-run, `--apply` |
| `AGENT_WORKFLOW.md`, `apply_agent_branch.sh` | remote-control agent: branch + human approval (I1) | review only, `--merge` + typed APPLY |
| `backup.sh`, `restore_test.sh` | nightly sqlite `.backup` + tar to off-box `BACKUP_DEST`, retention, restore check (I2) | dry-run, `--apply` |
| `git_snapshot.sh` | git dir outside the work tree, daily commit + push to a private remote, secret guard (I2) | dry-run, `--apply` |
| `freeze_requirements.sh` | pinned `requirements.lock` from the venv (I2) | dry-run, `--apply` |
| `healthcheck.py` | state freshness, unit states, failed oneshots, silent slot skips -> board/Telegram alert (I9, I12) | `--dry-run` available |
| `scan_lib.sh` | secret / order-API diff scanners used by git_snapshot + apply_agent_branch (`--self-test` proves detection on a large diff; also `git_snapshot.sh --self-test`, `apply_agent_branch.sh --self-test`) | read-only |
| `verify_hashes.sh` | recorded code-hash check, ExecStartPre-capable (I18) | read-only |
| `logrotate.conf` | copytruncate rotation of `logs/*.{out,err,log}` (I20) | install to /etc/logrotate.d |
| `DEPLOY_PROCEDURES.md`, `procedures.sh` | upgrade-specific operator procedures (epoch, gate calibration, arena fill table, seeding, histfetch, deploy order, rr exit codes, dashboard access) | dry-run, `--apply` |
| `MEMORY_BUDGET.md` | MemoryMax table + shared batch slice (I7) | doc |
| `units_drift.sh` | repo `systemd/` vs `/etc/systemd/system` | read-only |
| `v133-evo-ops.env.example` | env file template (no secrets in repo) | - |

## Install of the ops units (after MIGRATION.md)

```
systemctl enable --now v133-evo-healthcheck.timer
# v133-evo-verify-hashes.timer is shipped DISABLED: enable it only after the prereg amendment + `ops/verify_hashes.sh --record-accepted --apply` (see 'Hashes belong off-box')
# after BACKUP_DEST / GIT_REMOTE are set in /etc/v133-evo-ops.env and keys + known_hosts are in place:
sudo -u v133evo bash -c 'set -a; . /etc/v133-evo-ops.env; set +a; /opt/v133_evo/ops/backup.sh'     # dry-run first (values with spaces are fine)
systemctl start v133-evo-backup.service && journalctl -u v133-evo-backup -n 30
/opt/v133_evo/ops/restore_test.sh <a snapshot dir copied from the destination>
systemctl enable --now v133-evo-backup.timer v133-evo-git-snapshot.timer
```
Run `restore_test.sh` once now and then monthly; a backup never restored is not a backup.

## Alerts (I9)
`healthcheck.py` runs every 5 min as `v133evo`; it posts `comms.py post --as claude --kind alert` (the relay forwards `alert` with a red marker).
Every service/oneshot has `OnFailure=v133-evo-alert@%n.service`. Limits in the script: collector 120 s, arena 300 s, feedrec 180 s, feeder 300 s, l2rec 180 s.
A dead checker is only detectable off-box: set `HC_PING_URL` to an external dead-man-switch service.
Not covered: the checker alerts through the same board/relay; if the relay is down, alerts stay in `logs/healthcheck.out` only.

## Silent skips (I12)
`mh.roundrobin` now exits 75 on a skipped slot (state in `state/mh_lane_rr_skips.json`) and 2 on a lane failure (`lane_failures` in `state/mh_lane_rr.json`). Not in `SuccessExitStatus`:
the unit goes failed, `OnFailure` -> `healthcheck.py --unit-failed` sends a rate-limited "skipped slot" notice for 75 and an alert for 2. The periodic healthcheck reads the same
JSON files (no log scraping). See DEPLOY_PROCEDURES.md section G for `MH_CELL_BUDGET`.

## Extra status checks (wave 2)
feeder `degraded`/`failing_pairs`/`clock.skew_ms`/`dependency.commit_ok`/`counters.flow_settle_timeout`, feedrec `gaps`/`down`/`liq_write_fail`/`parquet_write_fail`, arena
`feed_stale_batches` (the status field behind feed_too_old)/`unbooked_trades` + `state/arena_unbooked.jsonl`, paper `fill_floor_usable` (`mh_paper_status_*.json`, V1+V2),
`state/arena_held_symbols.json` age. Cumulative counters alert on INCREASE since the previous run (the first run only records a baseline). `warn:` keys re-alert every 6 h
(`HC_WARN_REALERT_S`); thresholds `HC_SKEW_WARN_MS` (1000), `HC_FLOW_SETTLE_DELTA` (50 per run).

## Dashboard access and ufw
Bound to 127.0.0.1:8080; use an SSH tunnel or a TLS reverse proxy, then `ufw delete allow 8080` (DEPLOY_PROCEDURES.md section I).

## Hashes belong off-box (I18)
A hash list stored next to its targets proves nothing against whoever can edit both. Procedure:
1. `ops/verify_hashes.sh --print-pins > pins.txt` and store `pins.txt` OFF the box (private git remote, password manager).
2. On verification pass it back: `verify_hashes.sh --pin-file pins.txt` (fails if a hash list itself changed).
3. `ops/hash_accepted.txt` is the acceptance baseline (`<sha256>  <path>` = this current content is acknowledged). This upgrade edits hash-frozen files (about 18 mismatches
   expected, incl. `src/mh/report.py`), so the daily timer would alert from day one: it is shipped DISABLED. After the prereg amendment run `verify_hashes.sh --record-accepted`
   (review), then `--record-accepted --apply`, keep a copy off-box, then enable the timer. A further edit of an accepted file is a new mismatch. Alerts from `--alert` stay active
   until the next successful verify clears them (`healthcheck.py --clear hashes`).
The daily `v133-evo-verify-hashes.timer` calls `--alert`. As ExecStartPre: `ExecStartPre=-/opt/v133_evo/ops/verify_hashes.sh --quiet --warn-only` (not added to any unit:
it would be noise until the prereg amendment settles).

## Retention of dated reports (I20)
Logs: handled by `logrotate.conf` (14 days compressed). `reports/` is **not** rotated automatically: it contains preregistrations, sealed
documents and hash lists that must never be pruned. Only these generated families are candidates, and only after the nightly backup is verified:
`reports/evolution_YYYYmmdd_HHMMSS.{md,json}` (2-hourly, evolve timer currently disabled), `mh_*_YYYYmmdd_HHMM.md`, `night_report_*`. Suggested policy: keep 30 days
in place, move older ones to the off-box backup and delete locally. List first, never delete blindly:
`find /opt/v133_evo/reports -maxdepth 1 -name 'evolution_2*' -mtime +30 -print | head`. Anything named `prereg*`, `*sha256*`, `*seal*`, `terms_v2*`, `latest*` stays.
`data/ticks` retention is a separate user decision (CLAUDE.md rule 5).

## OS updates and provider backups (I22 - documentation only)
* 24 pending updates + a pending reboot: apply during the migration window: `apt update && apt list --upgradable`, `apt upgrade`, then reboot with the
  procedure in MIGRATION.md (timers off, then verification). Enable `unattended-upgrades` for security updates only; schedule kernel reboots manually.
* Provider automatic backups are off. Enabling them gives a whole-disk fallback in addition to (not instead of) `backup.sh`; decide in the provider console.
  Take a manual snapshot immediately before the migration window.

## Reboot behaviour (I8)
Persistent timers each fire once after a reboot (catch-up). Mitigations: `RandomizedDelaySec`+`FixedRandomDelay` per timer, `After=` ordering of the paper/refresh chain,
the batch slice memory cap, OOM score ordering. rr/rr-v2 timers are `Persistent=false` (no catch-up). Expected after a reboot: kline-refresh, paper@4h/1h/1d, V2 paper
lanes, histfetch, 5tf, flowhist, nullbench, flowbackfill each run once, mostly serialised. Reboot right after a `:10` rr slot ends.

## Requests to other owners
* Position persistence (B5) ships with the new arena code; the FIRST restart onto it still loses open positions once (old process cannot snapshot) - DEPLOY_PROCEDURES.md A.5.
