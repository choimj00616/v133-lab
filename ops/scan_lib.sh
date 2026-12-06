#!/usr/bin/env bash
# Shared diff scanners (sourced by git_snapshot.sh and apply_agent_branch.sh).  Read the diff from stdin, print offending ADDED lines.
# They consume ALL of stdin on purpose: the old `git diff | grep | grep -q` pattern let `grep -q` exit early, git got SIGPIPE and,
# under `set -o pipefail`, a LARGE diff reported "nothing found".  Callers must capture the output:  hits="$(... | scan_x || true)"
#   ops/scan_lib.sh --self-test      proves detection on a large synthetic diff (and no false hit on a clean one)

scan_secrets() {
  grep -E '^\+' | grep -Ei -e '-----BEGIN [A-Z ]*PRIVATE KEY' -e '[0-9]{8,10}:[A-Za-z0-9_-]{35}' \
    -e '(api[_-]?key|secret|passwd|password|bot[_-]?token)[[:space:]]*[=:][[:space:]]*["'"'"'][A-Za-z0-9/+_=-]{16,}' | sed -E 's/^(.{0,14}).*$/...[masked]/' || true
}

scan_orderapi() {
  grep -E '^\+' | grep -Ei -e '/v5/order' -e 'create_order' -e 'api[_-]?secret' -e 'X-BAPI-SIGN' | cut -c1-120 || true
}

_selftest_diff() {  # $1 = marker line to append after ~300k filler lines ("" = none)
  yes '+    filler = compute(value) + 1  # ordinary added line' | head -n 300000
  [ -n "${1:-}" ] && printf '%s\n' "$1"
  yes '+    more filler' | head -n 1000
}

scan_selftest() {
  local fail=0 hits
  set -o pipefail
  hits="$(_selftest_diff '+TOKEN = "123456789:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"' | scan_secrets || true)"
  if [ -n "$hits" ]; then echo "ok : secret found in large diff"; else echo "FAIL: secret NOT detected in large diff"; fail=1; fi
  hits="$(_selftest_diff '+    url = base + "/v5/order/create"' | scan_orderapi || true)"
  if [ -n "$hits" ]; then echo "ok : order-API keyword found in large diff"; else echo "FAIL: order-API NOT detected in large diff"; fail=1; fi
  hits="$(_selftest_diff '' | scan_secrets || true)$(_selftest_diff '' | scan_orderapi || true)"
  if [ -z "$hits" ]; then echo "ok : clean large diff gives no hit"; else echo "FAIL: false positive on clean diff"; fail=1; fi
  return "$fail"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  if [ "${1:-}" = "--self-test" ]; then scan_selftest; exit $?; fi
  echo "usage: scan_lib.sh --self-test (or source it)"; exit 2
fi
