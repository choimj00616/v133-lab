#!/usr/bin/env bash
# Verify the recorded sha256 lists of frozen code (audit I18).  Read-only unless --record-accepted --apply.
# Hash list files (format "<sha256>  <path relative to base>", CRLF tolerated):
#   reports/code_sha256_20261119.txt   reports/terms_v2_sha256.txt      (override: --hashfile F, repeatable)
# Exit: 0 all match (or --warn-only), 1 mismatch/missing, 2 usage/error.  Usable as ExecStartPre= (prefix '-' to
# never block start:  ExecStartPre=-/opt/v133_evo/ops/verify_hashes.sh --quiet).
# Options: --base DIR  --hashfile F  --pin-file F  --accept F  --warn-only  --quiet  --alert  --print-pins
#          --record-accepted [--apply]   write the CURRENT hashes of all mismatching files to the acceptance baseline (dry-run without --apply)
#
# WHERE THE TRUTH LIVES (I18): a hash list stored next to its targets, readable/writable by the same people, proves
# nothing against someone who can edit both.  Keep an off-box copy of the PINS (the sha256 of each hash list, printed by
# --print-pins) - e.g. in the private git remote or your password manager - and pass it back with --pin-file when
# verifying; the check then also fails if a hash list itself was altered.
#
# ACCEPTANCE BASELINE (this upgrade edits hash-frozen files, so ~18 mismatches are expected until the preregistration is amended):
#   --accept F (default $BASE/ops/hash_accepted.txt) holds lines "<sha256>  <path>" = "this CURRENT content of <path> is acknowledged".
#   A mismatching file whose current hash equals the baseline hash is reported ACCEPTED; any further edit is a new mismatch again.
#   After the prereg amendment: verify_hashes.sh --record-accepted            (review the list)
#                               verify_hashes.sh --record-accepted --apply    (writes the baseline; keep a copy off-box too)
#   Path-only lines (no hash) are still honoured as a blanket acceptance (old format) - avoid.
#   --alert : on mismatch post through ops/healthcheck.py --notify (kept until cleared), on success after a failure post --clear.
set -uo pipefail
BASE="${V133_BASE:-/opt/v133_evo}"
HF=(); PIN=""; ACCEPT=""; WARN=0; QUIET=0; ALERT=0; PRINT=0; RECORD=0; APPLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --base) BASE="$2"; shift 2;;
    --hashfile) HF+=("$2"); shift 2;;
    --pin-file) PIN="$2"; shift 2;;
    --accept) ACCEPT="$2"; shift 2;;
    --warn-only) WARN=1; shift;;
    --quiet) QUIET=1; shift;;
    --alert) ALERT=1; shift;;
    --print-pins) PRINT=1; shift;;
    --record-accepted) RECORD=1; shift;;
    --apply) APPLY=1; shift;;
    *) echo "unknown arg $1" >&2; exit 2;;
  esac
done
[ ${#HF[@]} -gt 0 ] || HF=("$BASE/reports/code_sha256_20261119.txt" "$BASE/reports/terms_v2_sha256.txt")
[ -n "$ACCEPT" ] || ACCEPT="$BASE/ops/hash_accepted.txt"
say() { [ "$QUIET" = 1 ] || echo "$*"; }
accepted_hash() {  # path -> accepted sha256 (or "ANY" for a path-only line), empty if none
  [ -f "$ACCEPT" ] || return 0
  tr -d '\r' < "$ACCEPT" | awk -v p="$1" '
    $1==p && NF==1 {print "ANY"; exit}
    NF>=2 { path=$2; sub(/^\*/,"",path); if (path==p) {print $1; exit} }'
}

if [ "$PRINT" = 1 ]; then
  for f in "${HF[@]}"; do sha256sum "$f" | sed "s#$BASE/##"; done
  exit 0
fi
bad=0; msgs=(); newacc=()
for f in "${HF[@]}"; do
  if [ ! -f "$f" ]; then msgs+=("hash list missing: $f"); bad=1; continue; fi
  if [ -n "$PIN" ]; then
    rel="${f#"$BASE"/}"
    want="$(tr -d '\r' < "$PIN" | awk -v r="$rel" '{p=$2; sub(/^\*/,"",p)} p==r {print $1}')"
    have="$(sha256sum "$f" | cut -d' ' -f1)"
    if [ -z "$want" ]; then msgs+=("no pin for $rel in $PIN"); bad=1
    elif [ "$want" != "$have" ]; then msgs+=("HASH LIST ALTERED: $rel (pin $want, now $have)"); bad=1; fi
  fi
  nchk=0
  while IFS= read -r line; do
    line="${line%$'\r'}"
    [ -z "$line" ] && continue
    sum="${line%% *}"; path="${line:66}"
    nchk=$((nchk+1))
    if [ ! -f "$BASE/$path" ]; then msgs+=("MISSING $path"); bad=1; continue; fi
    have="$(sha256sum "$BASE/$path" | cut -d' ' -f1)"
    if [ "$have" != "$sum" ]; then
      acc="$(accepted_hash "$path")"
      if [ "$acc" = "ANY" ] || [ "$acc" = "$have" ]; then
        say "ACCEPTED mismatch: $path"
      else
        msgs+=("MISMATCH $path"); newacc+=("$have  $path"); bad=1
      fi
    fi
  done < <(tr -d '\r' < "$f" | grep -E '^[0-9a-f]{64} [ *]')
  [ "$nchk" -gt 0 ] || { msgs+=("no hash entries parsed in $f"); bad=1; }
  say "checked $(basename "$f"): $nchk entries"
done

if [ "$RECORD" = 1 ]; then
  echo "files whose CURRENT content would be accepted (${#newacc[@]}):"; printf '  %s\n' "${newacc[@]:-}"
  if [ "$APPLY" = 1 ]; then
    { [ -f "$ACCEPT" ] && tr -d '\r' < "$ACCEPT"; printf '%s\n' "${newacc[@]}"; } | awk 'NF' > "$ACCEPT.tmp" && mv "$ACCEPT.tmp" "$ACCEPT"
    echo "wrote $ACCEPT ($(wc -l < "$ACCEPT") lines). Keep an off-box copy."
  else echo "DRY-RUN: nothing written (use --apply after the prereg amendment)"; fi
  exit 0
fi

if [ "$bad" = 0 ]; then
  say "verify_hashes: OK"
  if [ "$ALERT" = 1 ]; then
    PY="$BASE/venv/bin/python"; [ -x "$PY" ] || PY=python3
    "$PY" "$BASE/ops/healthcheck.py" --clear hashes >/dev/null 2>&1 || true
  fi
  exit 0
fi
printf 'verify_hashes: %s\n' "${msgs[@]}" >&2
if [ "$ALERT" = 1 ]; then
  PY="$BASE/venv/bin/python"; [ -x "$PY" ] || PY=python3
  "$PY" "$BASE/ops/healthcheck.py" --key hashes --notify "code hash check FAILED (${#msgs[@]} problem(s)): $(printf '%s; ' "${msgs[@]}" | cut -c1-1500)" || true
fi
[ "$WARN" = 1 ] && exit 0
exit 1
