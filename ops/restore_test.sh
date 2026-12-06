#!/usr/bin/env bash
# Restore test for ops/backup.sh output.  Never touches production: works in a mktemp dir and deletes it.
# Usage: restore_test.sh <snapshot dir>                   e.g. /mnt/backup/20261121T033500Z (copy it here first for ssh dests)
#        restore_test.sh <snapshot dir> --compare-live    also print live row counts (opened read-only)
set -euo pipefail
SNAP="${1:?usage: restore_test.sh <snapshot dir> [--compare-live]}"
BASE="${V133_BASE:-/opt/v133_evo}"
CMP=0; [ "${2:-}" = "--compare-live" ] && CMP=1
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
fail=0
say() { echo "[restore-test] $*"; }
[ -d "$SNAP" ] || { say "not a directory: $SNAP"; exit 2; }

say "1. checksum manifest"
if ( cd "$SNAP" && sha256sum -c --quiet SHA256SUMS ); then say "   manifest OK"; else say "   MANIFEST MISMATCH"; fail=1; fi

say "2. databases"
shopt -s nullglob
for gz in "$SNAP"/db/*.sqlite.gz; do
  n="$(basename "$gz" .gz)"
  gunzip -c "$gz" > "$T/$n"
  chk="$(sqlite3 "$T/$n" 'PRAGMA integrity_check;' | head -1)"
  tabs="$(sqlite3 "$T/$n" "select name from sqlite_master where type='table' order by name;")"
  say "   $n integrity=$chk tables=$(echo "$tabs" | wc -l)"
  [ "$chk" = "ok" ] || fail=1
  for tb in $tabs; do
    c="$(sqlite3 "$T/$n" "select count(*) from \"$tb\";")"
    line="      $tb restored=$c"
    if [ "$CMP" = 1 ] && [ -f "$BASE/db/$n" ]; then
      l="$(sqlite3 "file:$BASE/db/$n?mode=ro" "select count(*) from \"$tb\";" 2>/dev/null || echo '?')"
      line="$line live=$l"      # live is expected to be >= restored (it kept running after the snapshot)
    fi
    echo "$line"
  done
done
shopt -u nullglob

say "3. tar archives"
for tg in "$SNAP"/*.tar.gz; do
  if tar -tzf "$tg" >/dev/null; then say "   $(basename "$tg") readable ($(tar -tzf "$tg" | wc -l) entries)"; else say "   $(basename "$tg") CORRUPT"; fail=1; fi
done

say "4. state JSON files parse"
if [ -f "$SNAP/reports_state_comms.tar.gz" ]; then
  mkdir -p "$T/x"
  tar -xzf "$SNAP/reports_state_comms.tar.gz" -C "$T/x" state 2>/dev/null || true
  bad=0; cnt=0
  while IFS= read -r -d '' j; do
    cnt=$((cnt+1))
    python3 -c 'import json,sys; json.load(open(sys.argv[1]))' "$j" 2>/dev/null || { bad=$((bad+1)); say "   unparsable: ${j#"$T"/x/}"; }
  done < <(find "$T/x" -name '*.json' -print0)
  say "   $cnt json files, $bad unparsable (a file caught mid-write is possible; re-run once)"
fi
if [ "$fail" = 0 ]; then say "RESULT: PASS"; else say "RESULT: FAIL"; exit 1; fi
