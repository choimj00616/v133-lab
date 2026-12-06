#!/usr/bin/env bash
# Thin wrappers for the one-off operator procedures of the 2026-11-21 upgrade (see ops/DEPLOY_PROCEDURES.md).
# DRY-RUN by default: without --apply each subcommand only PRINTS the command it would run (or runs the tool's own
# dry-run mode where the tool has one). Nothing here restarts a service or deletes anything.
# Run as root (it drops to the service user v133evo via runuser) or as v133evo.
#
#   procedures.sh epoch-open [mh.db epoch-open args...] [--apply]   open a forward holdout epoch (tool dry-runs without --apply)
#   procedures.sh gate-calibration <lane> <v1|v2> [--key] [--apply] null calibration of search+gate for one live gate key (HEAVY, hours;
#                                                                    --apply = start it as a transient unit AND --write; --key = print the key only)
#   procedures.sh export-arena-table [--apply]                       state/fill_cost_table.json from arena fills (tool --dry-run without --apply)
#   procedures.sh seed-corrected [--apply]                           seed_new_strategies.py --corrected (--dry-run without --apply)
#   procedures.sh first-histfetch [--apply]                          start v133-evo-mh-histfetch.service once (heavy, off-slot)
set -euo pipefail
BASE="${V133_BASE:-/opt/v133_evo}"
PY="$BASE/venv/bin/python"
SVC_USER="${V133_SVC_USER:-v133evo}"
CMD="${1:?usage: procedures.sh epoch-open|gate-calibration|export-arena-table|seed-corrected|first-histfetch ...}"; shift
APPLY=0; ARGS=()
for a in "$@"; do if [ "$a" = "--apply" ]; then APPLY=1; else ARGS+=("$a"); fi; done

as_svc() {   # run a command as the service user with the same cache env the units use
  if [ "$(id -u)" = 0 ]; then
    runuser -u "$SVC_USER" -- env PYTHONPYCACHEPREFIX="$BASE/cache/pyc" PYTHONUNBUFFERED=1 TZ=Asia/Seoul "$@"
  else
    env PYTHONPYCACHEPREFIX="$BASE/cache/pyc" PYTHONUNBUFFERED=1 TZ=Asia/Seoul "$@"
  fi
}
say() { echo "[procedures] $*"; }
cd "$BASE/src"

case "$CMD" in
epoch-open)
  # mh.db epoch-open is itself a dry run unless --apply.  The read budget is fixed at B=10 (D2 revised, mhconfig.EPOCH_READ_BUDGET;
  # per-lane allocation mhconfig.EPOCH_READ_ALLOC 1h 4 / 4h 3 / 1d 3), every read tested at alpha/10; the 11th read is refused.
  # A forward epoch's holdout is mhconfig.EPOCH_FORWARD_HOLDOUT_DAYS (365) days unless --days N (N >= 121) is passed through.
  # Run it at DEPLOY time, after the upgraded code is installed and the first rr/paper cycle has written the panel version.
  as_svc "$PY" -m mh.db epoch-list
  if [ "$APPLY" = 1 ]; then say "opening epoch (apply)"; as_svc "$PY" -m mh.db epoch-open "${ARGS[@]}" --apply
  else say "dry run of epoch-open (tool prints what it would record):"; as_svc "$PY" -m mh.db epoch-open "${ARGS[@]}"; fi
  ;;
gate-calibration)
  # WP-J J1: the record must carry EXACTLY the key the live gate looks up (evolve.calibration_key: epoch, lane, lane tag,
  # PANEL_VERSION, gate code hash, gate mode V2 / V3+snapshot sha, MH_TERMS, DB identity).  Those come from the rr unit's
  # environment, so the target names the unit and its MH_* (and EVO_BASE) variables are copied from it:
  #   v1 -> v133-evo-mh-rr.service    (db/mh.sqlite, MH_TERMS V1, gate V2)
  #   v2 -> v133-evo-mh-rr-v2.service (MH_DB=db/mh_v2.sqlite, MH_TERMS=V2, MH_STATE_DIR=state/mh_v2, and the drop-in
  #         30-gate-v3.conf: MH_GATE_V3=1, MH_V3_SNAPSHOT, MH_V3_SNAPSHOT_SHA256)
  # MH_TF is not in the unit (mh.roundrobin sets it per lane); it is set to <lane> here, as roundrobin does.
  LANE="${ARGS[0]:?usage: gate-calibration <4h|1h|1d> <v1|v2> [--key] [--apply]}"
  TARGET="${ARGS[1]:?target required: v1 (v133-evo-mh-rr) or v2 (v133-evo-mh-rr-v2) - the gate key differs per DB / gate mode}"
  KEY=0; for a in "${ARGS[@]:2}"; do case "$a" in --key) KEY=1;; *) echo "unknown argument $a"; exit 2;; esac; done
  case "$LANE" in 4h|1h|1d) ;; *) echo "lane must be 4h, 1h or 1d (lanes with a gate)"; exit 2;; esac
  case "$TARGET" in
    v1) UNIT=v133-evo-mh-rr.service
        FALLBACK=() ;;
    v2) UNIT=v133-evo-mh-rr-v2.service
        FALLBACK=("MH_TERMS=V2" "MH_DB=$BASE/db/mh_v2.sqlite" "MH_STATE_DIR=$BASE/state/mh_v2" "MH_GATE_V3=1"
                  "MH_V3_SNAPSHOT=$BASE/reports/v3_neff_snapshot_20261121.json"
                  "MH_V3_SNAPSHOT_SHA256=4bbf3f5b8e8020d96d4faf9dbb85e95fb59d68917e124820164d2609647106b2") ;;
    *) echo "target must be v1 or v2"; exit 2;;
  esac
  # the live unit's environment (unit file + every drop-in) is authoritative; the repo copy above is only shown in a dry run
  # on a machine without the unit.  --apply refuses without it: two sources of truth would be one too many.
  UENV=()
  if RAW="$(systemctl show -p Environment --value "$UNIT" 2>/dev/null)" && [ -n "$(systemctl show -p LoadState --value "$UNIT" 2>/dev/null | grep -x loaded)" ]; then
    for kv in $RAW; do
      # MH_* (mhconfig / gate_v3 / db) and EVO_BASE (config.BASE -> default DB, state and panel paths)
      case "$kv" in MH_TF=*) ;; MH_*=*|EVO_BASE=*)
        case "$kv" in *\"*|*\'*) echo "refusing: quoted value in $UNIT environment ($kv)"; exit 2;; esac
        UENV+=("$kv");; esac
    done
    SRC="systemctl show $UNIT"
  else
    if [ "$APPLY" = 1 ] || [ "$KEY" = 1 ]; then
      echo "refusing: cannot read the environment of $UNIT (systemctl); the key would not match the live gate"; exit 2
    fi
    UENV=("${FALLBACK[@]}"); SRC="repo copy of $UNIT (systemctl unavailable - dry run only)"
  fi
  say "target $TARGET = $UNIT; MH_* environment from $SRC:"
  for kv in "${UENV[@]}"; do say "  $kv"; done
  [ "${#UENV[@]}" = 0 ] && say "  (none: db/mh.sqlite, MH_TERMS V1, gate V2)"
  EOPTS=(-E MH_TF="$LANE"); for kv in "${UENV[@]}"; do EOPTS+=(-E "$kv"); done
  CAL="$BASE/analysis/gate_null_calibration.py"
  # 6 replicates = the script default: CALIBRATION_MIN_REPLICATES is 5 and only replicates with units > 0 count, so 4 could never
  # open the gate (the script now refuses --write below the minimum)
  RUN=("$PY" "$CAL" --lane "$LANE" --replicates 6 --cycles 2 --budget 600 --time 900 --workers 8)
  NAME="v133-evo-gatecal-$LANE-$TARGET"
  LOG="$BASE/logs/gatecal_${LANE}_${TARGET}.log"
  PROPS=(--slice=v133-batch.slice --uid="$SVC_USER" --gid=v133 -p MemoryMax=16G -p Nice=15 -p OOMScoreAdjust=700
         -p WorkingDirectory="$BASE/src" -E PYTHONPATH="$BASE/src" -E PYTHONPYCACHEPREFIX="$BASE/cache/pyc"
         -E PYTHONUNBUFFERED=1 -E TZ=Asia/Seoul "${EOPTS[@]}")
  if [ "$KEY" = 1 ]; then
    say "key check (no search, no calibration record; loads the lane panel and opens the lane DB / shared store as an rr cycle does):"
    systemd-run --wait --pipe --collect "${PROPS[@]}" "${RUN[@]}" --key-only
  elif [ "$APPLY" = 1 ]; then
    # many hours: a transient unit (not --wait --pipe, which dies with the SSH session); output goes to $LOG
    say "starting $NAME (batch slice, MemoryMax=16G, Nice 15) -> $LOG ; storing the record (--write)"
    systemd-run --unit="$NAME" --collect -p StandardOutput=append:"$LOG" -p StandardError=append:"$LOG"       "${PROPS[@]}" "${RUN[@]}" --write
    say "follow: tail -f $LOG   (one 'replicate timing' line per replicate) / systemctl status $NAME"
  else
    say "DRY-RUN. Would start unit $NAME: ${EOPTS[*]} ${RUN[*]} --write   (batch slice, MemoryMax=16G, log $LOG)"
    say "Check the key first: procedures.sh gate-calibration $LANE $TARGET --key  (must equal the key in the evolve log's not_calibrated line)."
    say "Takes HOURS (7 replicates x (2 x 15 min search + gating of every elite, R=999)); see DEPLOY_PROCEDURES.md section E."
    say "Re-run per lane and target after ANY change to gate/backtest/panel code (gate hash) and after opening a new epoch."
  fi
  ;;
export-arena-table)
  if [ "$APPLY" = 1 ]; then as_svc "$PY" -m mh.fillmodel export-arena-table
  else say "dry run (tool --dry-run: computes, prints, writes nothing)"; as_svc "$PY" -m mh.fillmodel export-arena-table --dry-run; fi
  ;;
seed-corrected)
  if [ "$APPLY" = 1 ]; then as_svc "$PY" seed_new_strategies.py --corrected
  else say "dry run"; as_svc "$PY" seed_new_strategies.py --corrected --dry-run; fi
  ;;
first-histfetch)
  if [ "$APPLY" = 1 ]; then
    [ "$(id -u)" = 0 ] || { echo "need root for systemctl start"; exit 2; }
    systemctl start --no-block v133-evo-mh-histfetch.service
    say "started; follow: journalctl -fu v133-evo-mh-histfetch  /  tail -f $BASE/logs/histfetch.out  (TimeoutStartSec=7200)"
  else
    say "DRY-RUN: would 'systemctl start v133-evo-mh-histfetch.service' (heavy: full incremental backfill; start it off-slot, e.g. right after a :40 rr slot ends)"
    systemctl list-timers 'v133-evo-*' --no-pager 2>/dev/null | head -12 || true
  fi
  ;;
*) echo "unknown subcommand $CMD"; exit 2;;
esac
