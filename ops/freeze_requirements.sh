#!/usr/bin/env bash
# Write a pinned requirements lock from the production venv (audit I2).  DRY-RUN by default (prints the diff);
# --apply writes $OUT.  Run as root/owner (the work tree is read-only for service users).
set -euo pipefail
BASE="${V133_BASE:-/opt/v133_evo}"
PY="$BASE/venv/bin/python"
OUT="${OUT:-$BASE/requirements.lock}"
APPLY=0; [ "${1:-}" = "--apply" ] && APPLY=1
TMP="$(mktemp)"; trap 'rm -f "$TMP"' EXIT
{
  echo "# python $("$PY" -c 'import sys; print(sys.version.split()[0])')  frozen $(date -u +%F) from $PY"
  if "$PY" -m pip --version >/dev/null 2>&1; then
    "$PY" -m pip freeze --all
  else   # venv without pip (uv style): read the installed distributions directly
    "$PY" -c '
import importlib.metadata as m
rows = sorted({(d.metadata["Name"] or "").lower(): d.version for d in m.distributions() if d.metadata["Name"]}.items())
for n, v in rows:
    print("%s==%s" % (n, v))
'
  fi
} > "$TMP"
if grep -Eq ' @ |^-e ' "$TMP"; then echo "WARNING: editable/URL installs present - not reproducible from an index:"; grep -E ' @ |^-e ' "$TMP"; fi
echo "packages: $(grep -vc '^#' "$TMP")"
if [ -f "$OUT" ]; then diff -u "$OUT" "$TMP" || true; else echo "(no previous $OUT)"; fi
if [ "$APPLY" = 1 ]; then cp "$TMP" "$OUT" && echo "wrote $OUT"; else echo "DRY-RUN: nothing written (use --apply)"; fi
echo "Tip: for --require-hashes installs generate hashes with pip-compile --generate-hashes."
