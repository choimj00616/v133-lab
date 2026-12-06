# Deploy procedures for the 2026-11-21 upgrade (wave 2)

Wrappers: `ops/procedures.sh` (dry-run by default, `--apply` to act, never restarts anything). Hardening/migration itself: `MIGRATION.md`.
Everything below is the owner's call; none of it has been run.

## A. Order of deployment (the whole upgrade)

1. Before anything: nightly-style backup now (`ops/backup.sh --apply`) + provider snapshot; `systemctl stop 'v133-evo-*.timer'` and wait for oneshots.
2. Merge/install the upgraded code (read-only for services afterwards). `ops/freeze_requirements.sh` dry-run to compare the venv with the lock.
3. **Start order: collector -> arena -> feedrec -> l2rec -> feeder -> dashboard -> comms** (MIGRATION.md section 5). feedrec must be up BEFORE the feeder:
   the feeder's flow/liquidation inputs (schema v2, `fv` column) come from feedrec's files; starting the feeder first leaves it `degraded` (flow_settle_timeout counter).
4. **Ledger migration**: the new arena/ledger code migrates the ledger schema (`sim_ver` column etc.) on its first start. Take the DB copy first
   (`sqlite3 db/arena.sqlite ".backup ..."`); the migration runs once, as `v133evo` (so `db/` ownership must already be right - MIGRATION.md section 4).
   Check afterwards: `sqlite3 db/arena.sqlite "pragma integrity_check; pragma table_info(trades);" | head`.
5. **First arena restart loses the open paper positions once**: the OLD process has no position snapshot to write, so there is nothing for the new process to
   restore. Expect `state/arena_positions.json` to appear only after the NEW arena has run; from the second restart on, positions are restored. Record the loss
   (count from `arena_status.json` open_positions just before stop) as a one-time data discontinuity. Never restart arena for permissions alone.
6. **`state/exit_policy.json` is ignored until `exittune` rewrites it** (the new loader rejects the old unversioned file). exittune's timer is disabled, so the
   arena runs on the genomes' own exits meanwhile; do NOT enable the timer just for this - run it manually only if wanted
   (`sudo -u v133evo .../python src/exittune.py --hours 6 --workers 6` in the batch slice, off-slot).
7. Seed corrected genomes (B), export the arena fill-cost table (D), open the holdout epoch (C), calibrate the gate (E), first histfetch (F) - in this order, see below.
8. Re-enable the existing timers; `healthcheck.py --dry-run` must show 0 problems; wait for one full `:10` rr slot and one paper cycle and check `logs/`.

## B. Seed corrected genomes
`ops/procedures.sh seed-corrected` (runs `seed_new_strategies.py --corrected --dry-run`), then `... seed-corrected --apply`. They enter as **candidates**
(corrected pair/swing/feed definitions) and must earn promotion like everything else; old genomes stay untouched and distinguishable by their version markers.
With the default `ARENA_SCOPE=swing_pair` (`src/config.py`, WP-M) only in-scope seeds are registered: the dry run prints
`ARENA_SCOPE=swing_pair: 51 of 110 seed genomes in scope` (pair_arb 5, swing_atr 4, swing_break 8, swing_flow 10, swing_mtf 10, v133_swing_mtf 6,
v133_ext_src with hold >= 1800 s 8; docs/ARENA_SCOPE_20261122.md). That is expected, not a loss; `ARENA_SCOPE=all` restores the old behaviour (all 110).

## C. Open the forward holdout epoch (deploy time)
`ops/procedures.sh epoch-open` shows `epoch-list` and the tool's dry run; add `--sel-end <ts>` / `--days N` / `--label` / `--note` as needed (passed through);
`ops/procedures.sh epoch-open ... --apply` records it. Rules: the read budget is fixed at B=10 (D2, revised; `mhconfig.EPOCH_READ_BUDGET`, any other value is rejected) and every read is tested at alpha/10 (full Bonferroni factor 10 from the first read, null R=999); an 11th read is refused.
The 10 reads are allocated per lane (WP-J J4, `mhconfig.EPOCH_READ_ALLOC`): **1h 4, 4h 3, 1d 3** (sum = 10, asserted). A lane cannot claim beyond its share, a lane outside the table gets 0, and a lane's share is shared by every DB of that lane (mh and mh_v2, and v3ind, which runs on lane 1h). `epoch-list` shows `lane_reads` and `read_alloc` per epoch. A lane whose share is spent logs `holdout_read_alloc_exhausted` and does not start a gate.
Holdout length (WP-J J3): a forward epoch's holdout is **365 days** by default (`mhconfig.EPOCH_FORWARD_HOLDOUT_DAYS`; `--days N` with N >= 121, shorter is rejected). The V3 `ho_t` is computed from the epoch's actual holdout length, `ho_t = ho_sr * sqrt(days/365)` (threshold still 1.0). The epoch matures only when the panel reaches its real end: with the default, **no holdout read and therefore no promotion for 365 days after the epoch is opened** (`holdout_immature`). Pass `--days 121` for the old length.
Open the epoch at deploy time, not earlier
(selection data after `sel_end` is what becomes the forward holdout); an explicit epoch (`--explicit --ho-start ...`) keeps the rules (default length 121 days there) and may need `--ack-h2`.
Do it once per deploy; an already-open epoch is not replaced by running the dry run.

## C2. Forward confirmation lane (WP-K, docs/FORWARD_LANE.md) - nothing to do at deploy time
The units `systemd/v133-evo-mh-forward.service` / `.timer` ship **disabled**. Installing the code changes nothing: no spec is frozen until the owner does it.
The freeze is a **manual owner step**: review `docs/prereg/FORWARD_LANE_SPEC_DRAFT.json` (and the pre-freeze server checks in FORWARD_LANE.md section 8), fill in
`owner_review` (`{name, date}`; the tool refuses a freeze without it), then on the server
`cd /opt/v133_evo/src && MH_TF=4h /opt/v133_evo/venv/bin/python -m mh.forward_lane freeze --spec <file>` (dry run) and the same with `--apply`. Record the printed
sha256 and `state/forward_lane/frozen_spec.json` outside the server. Only after the freeze: install the units and `systemctl enable --now v133-evo-mh-forward.timer`.
Until then `ops/units_drift.sh` reports them as ONLY-IN-REPO (normal).

## C3. New collectors (WP-L, docs/DATA_SOURCES_ADDED.md) - collect-only
- `src/mh/xfetch.py` + `systemd/v133-evo-mh-xfetch.service` / `.timer` (daily 03:25 KST): the timer ships **disabled**. Dry run first
  (`python -m mh.xfetch`), then a small real test (`--run --kinds lsr,bnfund --max-symbols 5`), then, if wanted,
  `systemctl enable --now v133-evo-mh-xfetch.timer`. Nothing reads its files (no panel, feature, gate or score).
- L2 recorder: the drop-in `systemd/v133-evo-l2rec.service.d/20-top-n.conf` sets `L2_TOP_N=150` (150 symbols, `MemoryMax=4G`; owner decision 2026-11-22).
  An installed `symbols.conf` drop-in that passes an explicit `--symbols` list wins over `L2_TOP_N`, so it **must be removed** for the 150 to take effect
  (`systemctl cat v133-evo-l2rec.service` to check, remove the drop-in, `systemctl daemon-reload`, then restart l2rec - with the owner's confirmation).
  Disk/memory figures in DATA_SOURCES_ADDED.md section 7 are estimates; check `state/l2rec_status.json` (`rss_mb`, `msgs_per_s`) after the restart.

## D. Export the arena fill-cost table
`ops/procedures.sh export-arena-table` (tool `--dry-run`: prints the summary, writes nothing) then `--apply` -> `state/fill_cost_table.json`
(`python -m mh.fillmodel export-arena-table`, default notional 100 USD = arena fills). Needs recorded L2/trade data in `data/l2`. Paper reports
`fill_floor_usable` (healthcheck warns when false) once the table/floor exists; re-export after a long L2 gap or a cost-model change.

## E. Gate null calibration (per lane and DB)
Run after ANY change to gate / backtest / panel code (they feed the gate hash / panel version) and after opening a new epoch (the epoch id is in the key), once per lane that has a gate (4h, 1h, 1d) **and per DB / gate mode** (target `v1` = `v133-evo-mh-rr.service`, `db/mh.sqlite`, V2 gate; target `v2` = `v133-evo-mh-rr-v2.service`, `db/mh_v2.sqlite`, `MH_TERMS=V2`, V3 gate from the drop-in `30-gate-v3.conf`):
```
ops/procedures.sh gate-calibration 4h v2            # prints the plan and the MH_* environment it will use
ops/procedures.sh gate-calibration 4h v2 --key      # runs the script with --key-only: prints the calibration key, no search, no record
ops/procedures.sh gate-calibration 4h v2 --apply    # starts transient unit v133-evo-gatecal-4h-v2 (batch slice, 16G cap) -> logs/gatecal_4h_v2.log, --write
```
First run on the server (the pooled gating uses fork there, a path the Windows test machine could only exercise with spawn): a short no-record smoke run as the service user, e.g.
`cd /opt/v133_evo/src && MH_TF=4h ../venv/bin/python ../analysis/gate_null_calibration.py --lane 4h --replicates 1 --iid-replicates 0 --cycles 1 --budget 40 --time 300 --workers 8` (no `--write`; with the unit's `MH_*` variables for v2) - it must finish and print one `replicate timing` line.
The wrapper copies every `MH_*` variable (and `EVO_BASE`) of the named rr unit as `systemctl show -p Environment` reports it (unit file + all drop-ins, e.g. `MH_DB`, `MH_TERMS`, `MH_STATE_DIR`, `MH_GATE_V3`, `MH_V3_SNAPSHOT`, `MH_V3_SNAPSHOT_SHA256`, a server-side `MH_CELL_BUDGET`) and sets `MH_TF=<lane>` as `mh.roundrobin` does, so the record's key (`evolve.calibration_key`: epoch, lane, lane tag, panel version, gate hash, gate mode, terms, DB id) is the key the live gate of that unit looks up. `--key` and `--apply` refuse when the unit's environment cannot be read; the dry run then shows the repo copy of the unit's variables instead. Compare the `--key` output with the key in the evolve log line `gate not run this cycle: not_calibrated {...}` of the same lane and unit before spending the hours.
The run uses 6 circular-shift replicates (+1 reported-only iid replicate), 2 search cycles of 15 min each per replicate, 8 workers. `analysis/gate_null_calibration.py --write` refuses fewer than `CALIBRATION_MIN_REPLICATES` (5) replicates: only replicates with units > 0 count, so a 4-replicate record could never open the gate (the old wrapper passed 4).
**Duration (realistic): hours, not minutes.** Per replicate: ~30 min search + gating every elite of the throw-away DB with R=999 null replicates per book on a budgeted epoch. The serial gating loop was estimated at 25-95 h per lane key on 4h/1h; since WP-J J2 the books are gated in a pool of `--workers` processes (fork on the server; identical verdicts to the serial path), so expect roughly 1/8 of that for the gating plus 7 x 30 min of search: **about 6-16 h per (lane, target)**, i.e. 2-4 days for all six keys run one after the other. Measure it: the log prints one `replicate timing: search N s, gate M s for K books (pool, 8 workers)` line per replicate; multiply the first one by 7.
Memory/CPU: the calibration (16G cap, 8 workers) and an rr slot (21G cap, 8 workers) together exceed the 32 GB / 8 vCPU server. For a multi-hour run either pause the rr timers for its duration (`systemctl stop v133-evo-mh-rr.timer v133-evo-mh-rr-v2.timer`, restart them afterwards) or accept slower rr slots; do not run two calibrations at once. The transient unit survives the SSH session (`systemctl status v133-evo-gatecal-<lane>-<target>`, stop with `systemctl stop ...`; a stopped run writes no record).
It builds null panels with the persistence-preserving `circ_shift_v1` null (xret, fund, prem and spx shifted circularly in time as one block against the features, outside the gate's own shift range; at least 5 replicates with far-apart shifts, `CALIBRATION_MIN_REPLICATES`; R=999 in the gate on budgeted epochs; the unit counted is a dedup cluster per replicate), runs the real search on the null panels, gates every book with the live N/var_sr and stores
(epoch, lane, PANEL_VERSION, gate hash, n_null_books, n_false_pass, one-sided 95 % upper bound). The calibration epoch has the live epoch's holdout length (365 days by default since WP-J J3) placed at the end of the null panel. **`not_calibrated`** in the evolve log/gate table means: no
calibration record exists for exactly this (epoch, lane, panel version, gate code hash), or its false-pass upper bound exceeds `CALIBRATION_MAX_FP_UB`, or the
shared store is unreadable. The gate then FAILS CLOSED: no read of the holdout is claimed, nothing is stamped, nobody is promoted - there is no override. Fix = run
the calibration for that lane on the current code, never edit the gate.
The older iid cross-sectional permutation null (`xsec_perm_v1`) is kept only as a reported-only figure in the record's detail; it does not open the gate. The calibration key also includes lane tag, gate mode, `MH_TERMS` and db_id; the gate hash covers validate, gate_v3, backtest, feats, genome, mhconfig, fillmodel, evolve, db and panel.
`db/mh_shared.sqlite` (shared store) must be writable by `v133evo` (backup.sh covers it with the other `db/*.sqlite`).

## F. First heavy histfetch after deploy
New columns/kinds make the first incremental backfill much larger than the daily ones (`TimeoutStartSec=7200`, `MemoryMax=4G`).
`ops/procedures.sh first-histfetch` (dry-run shows the timer calendar) / `--apply` starts `v133-evo-mh-histfetch.service` once, non-blocking. Start it right after a `:40` rr slot
ends and not within 30 min of the 04:50 timer; kline-refresh skips itself while it runs (ExecCondition). Watch `logs/histfetch.out`, then let paper/rr resume.

## G. Round-robin exit codes and the CELL_BUDGET knob
`mh.roundrobin` exits **75** = slot skipped (lock held: the previous slot is still running) and **2** = lane failure. Neither is in `SuccessExitStatus`, so the unit
goes `failed` and `OnFailure` runs `healthcheck.py --unit-failed`, which separates them: 75 -> a "skipped slot" notice (re-sent at most every 6 h) built from
`state/mh_lane_rr_skips.json` (V2: `state/mh_v2/`); 2 -> an alert that includes the record `lane_failures` in `state/mh_lane_rr.json`. A lane that fails closed on `CELL_BUDGET`
(`panel.build` refuses an oversized panel) is the usual cause of 2: raise the budget with a drop-in, e.g.
`systemctl edit v133-evo-mh-rr.service` -> `[Service]` / `Environment=MH_CELL_BUDGET=<cells>` (the value named in the error/hint; more columns, never fewer; watch MemoryMax 21G).
Do the same for `v133-evo-mh-rr-v2.service` if it is the V2 lane, and for paper units if a paper lane builds the panel.

## H. v3ind
`deploy/v3ind_refresh.sh` now runs `python -m mh.db lane-selection-start --tag v3ind --panel data/hist/panel_1h.npz --apply` (idempotent, first writer wins) before extract/geom,
and both v3ind units set `MH_LANE_TAG=v3ind`. (The script does not call `select.py` itself; the marker is written before any selection step that follows.)

## I. Dashboard access
The unit binds `127.0.0.1:8080` and `src/dashboard.py` refuses a non-loopback bind without credentials. Two supported ways:
1. SSH tunnel: `ssh -L 8080:127.0.0.1:8080 root@<server>` then open `http://127.0.0.1:8080/`.
2. TLS reverse proxy (nginx/caddy) in front, with its own auth, proxying to `127.0.0.1:8080`; optionally also set Basic-auth credentials in `/etc/v133-evo-dashboard.env`
   (`DASHBOARD_USER`, `DASHBOARD_PASSWORD` or `DASHBOARD_PASSWORD_FILE`; env file `root:root 0600`, password file `root:v133web 0640`).
Then close the public port: `ufw delete allow 8080` (and `ufw status` check) - only after the tunnel/proxy works, or you lock yourself out of the dashboard (SSH 22 stays).
To bind a non-loopback address anyway, set `DASHBOARD_BIND=0.0.0.0:8080` in the env file AND credentials, otherwise the service exits at start.
