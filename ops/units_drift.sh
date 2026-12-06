#!/usr/bin/env bash
# Compare the repo's systemd/ directory (single source of truth) with what is installed under /etc/systemd/system.
# Read-only.  Run on the server:  ops/units_drift.sh [repo systemd dir]   (default /opt/v133_evo/systemd)
# Output: DIFFERS / ONLY-IN-REPO / ONLY-INSTALLED per file or drop-in.  Prevents the I10 drift (old drafts reinstalled).
set -uo pipefail
SRC="${1:-/opt/v133_evo/systemd}"
DST=/etc/systemd/system
rc=0
cd "$SRC" || exit 2
while IFS= read -r f; do
  f="${f#./}"
  if [ ! -e "$DST/$f" ]; then echo "ONLY-IN-REPO   $f"; rc=1
  elif ! diff -q "$f" "$DST/$f" >/dev/null; then echo "DIFFERS        $f"; rc=1; fi
done < <(find . -type f ! -name '*.orig' | sort)
( cd "$DST" && find . -type f \( -name 'v133-*' -o -path './v133-*.d/*' \) | sort ) | while IFS= read -r f; do
  f="${f#./}"; [ -e "$SRC/$f" ] || echo "ONLY-INSTALLED $f"
done
[ "$rc" = 0 ] && echo "no drift for files present in the repo"
exit 0
