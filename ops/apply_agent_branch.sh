#!/usr/bin/env bash
# Human review-and-apply step for work done by the unprivileged remote-control agent (audit I1).
# Run as ROOT (the owner), never from the agent.  Default = REVIEW ONLY (nothing is applied).
#   apply_agent_branch.sh <agent/branch>            review: fetch, show commits/stat, policy checks, `git apply --check` against the live tree
#   apply_agent_branch.sh <agent/branch> --merge    same, then asks you to type APPLY and applies the PATCH to the live tree
#   apply_agent_branch.sh --self-test               prove the order-API / secret scanners work on a large synthetic diff
#
# SECURITY DESIGN (why it is built this way): the agent clone (/var/lib/v133-agent/work) and the snapshot repo
# (/var/lib/v133-git/repo.git, owned by v133evo) are both writable by non-root users.  A root `git merge` inside either could run
# hooks / filter drivers / fsmonitor / external diff configured by that user.  So root NEVER runs git inside those repos' work trees:
#   * the branch is fetched into a fresh ROOT-OWNED scratch repo (hooks off, fsck on, protocol.file.allow only for this fetch;
#     server-side upload-pack settings such as packObjectsHook are honoured only from system/global config, not repo config);
#   * the base is the commit that the snapshot repo's `main` points at (read as a plain file, no git run in that repo);
#   * what reaches the live tree is a plain PATCH applied with `git apply` from a directory that is not a repository (reads no repo config).
# The live tree is therefore updated by a reviewed diff only.  The patch is saved under /root/v133_migration/applied/ (undo: git apply -R).
# This script NEVER restarts services.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/scan_lib.sh"
if [ "${1:-}" = "--self-test" ]; then scan_selftest; exit $?; fi
BR="${1:?usage: apply_agent_branch.sh <agent/branch> [--merge] | --self-test}"
MERGE=0; [ "${2:-}" = "--merge" ] && MERGE=1
BASE="${V133_BASE:-/opt/v133_evo}"
GD="${V133_GIT_DIR:-/var/lib/v133-git/repo.git}"
CLONE="${AGENT_CLONE:-/var/lib/v133-agent/work}"
MAINBR="${GIT_BRANCH:-main}"
OUT="${APPLIED_DIR:-/root/v133_migration/applied}"
[ "$(id -u)" = 0 ] || { echo "run as root"; exit 2; }
case "$BR" in agent/*) ;; *) echo "branch must be named agent/<topic>"; exit 2;; esac
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0 GIT_PAGER=cat PAGER=cat
SAFE=(-c core.hooksPath=/dev/null -c core.fsmonitor= -c core.pager=cat -c diff.external= -c protocol.ext.allow=never -c fetch.fsckObjects=true --no-pager)
SCR="$(mktemp -d /root/.v133_review.XXXXXX)"; trap 'rm -rf "$SCR"' EXIT
chmod 0700 "$SCR"
GS() { git "${SAFE[@]}" -C "$SCR/r" "$@"; }

echo "== 1. base commit = snapshot repo's $MAINBR (plain file read)"
HEADFILE="$GD/refs/heads/$MAINBR"
[ -r "$HEADFILE" ] || { echo "no $HEADFILE (packed refs / no snapshot yet?). Run ops/git_snapshot.sh --apply first."; exit 1; }
BASEC="$(tr -d '[:space:]' < "$HEADFILE")"
[[ "$BASEC" =~ ^[0-9a-f]{40}$ ]] || { echo "bad base commit id"; exit 1; }
echo "   $BASEC"
echo "== 2. fetch $BR from the agent clone into a root-owned scratch repo"
git "${SAFE[@]}" init -q "$SCR/r"
GS -c protocol.file.allow=always fetch -q "$CLONE" "+refs/heads/$BR:refs/heads/review"
GS cat-file -e "$BASEC^{commit}" 2>/dev/null || { echo "agent branch does not contain the published base $BASEC: re-clone/refresh the clone from the snapshot repo and rebase."; exit 1; }
echo "   commits on top of base:"; GS log --oneline "$BASEC..review"
[ "$(GS rev-list --count "$BASEC..review")" -gt 0 ] || { echo "no new commits"; exit 1; }
GS merge-base --is-ancestor "$BASEC" review || { echo "branch is not based on the published snapshot (history diverged) - ask the agent to rebase onto it"; exit 1; }
PATCH="$SCR/change.patch"
GS diff --binary --no-ext-diff --no-textconv "$BASEC" review > "$PATCH"
echo "== 3. changed files"
GS diff --stat --no-ext-diff "$BASEC" review
CH="$(GS diff --name-only --no-ext-diff "$BASEC" review)"
echo "== 4. policy checks"
warn=0
for hf in "$BASE/reports/code_sha256_20261119.txt" "$BASE/reports/terms_v2_sha256.txt"; do
  [ -f "$hf" ] || continue
  while IFS= read -r f; do [ -n "$f" ] || continue
    if tr -d '\r' < "$hf" | grep -qE "^[0-9a-f]{64} [ *]$f\$"; then echo "  !! touches hash-frozen file: $f ($(basename "$hf"))"; warn=1; fi
  done <<<"$CH"
done
while IFS= read -r f; do [ -n "$f" ] || continue
  case "$f" in reports/*|db/*|state/*|data/*|systemd/*|ops/*|deploy/*|*.env|.gitattributes) echo "  !! outside src/ analysis/: $f (needs a conscious decision)"; warn=1;; esac
done <<<"$CH"
if grep -qE '^(new file mode|new mode|old mode) 120000' "$PATCH"; then echo "  !! patch contains a symlink: refused"; warn=1; fi
if grep -qE '^GIT binary patch' "$PATCH"; then echo "  !! patch contains binary files (review by hand)"; warn=1; fi
hits="$(scan_orderapi < "$PATCH" || true)"
if [ -n "$hits" ]; then echo "  !! diff mentions order-API / signing keywords - STOP and read it:"; printf '%s\n' "$hits" | head -5 | sed 's/^/     /'; warn=1; fi
hits="$(scan_secrets < "$PATCH" || true)"
if [ -n "$hits" ]; then echo "  !! diff looks like it contains a secret (masked)"; warn=1; fi
echo "== 5. python syntax of changed files (compiled in memory, no .pyc written)"
while IFS= read -r f; do
  case "$f" in *.py)
    if GS show "review:$f" 2>/dev/null | python3 -c 'import sys; compile(sys.stdin.read(), sys.argv[1], "exec")' "$f"; then echo "  ok $f"; else echo "  SYNTAX ERROR $f"; warn=1; fi;;
  esac
done <<<"$CH"
echo "== 6. does the patch apply to the live tree? (git apply --check, run outside any repository)"
( cd "$BASE" && git apply --check --whitespace=nowarn "$PATCH" ) && echo "  applies cleanly" || { echo "  DOES NOT APPLY: the live tree differs from the base commit. Run ops/git_snapshot.sh --apply and have the agent rebase."; warn=1; }
echo
echo "Full diff: less $PATCH   (valid until this script exits; re-run to regenerate)"
echo "Run the relevant tests from the clone yourself (cd $CLONE/src && python test_xxx.py) before applying."
[ "$warn" = 0 ] || echo "WARNINGS above need a decision before --merge."
if [ "$MERGE" != 1 ]; then echo "(review only - nothing applied)"; exit 0; fi
[ "$warn" = 0 ] || echo "(you chose to continue despite warnings)"
read -r -p "Type APPLY to apply this patch to $BASE: " ans
[ "$ans" = "APPLY" ] || { echo "aborted"; exit 1; }
mkdir -p "$OUT"; TSN="$(date -u +%Y%m%dT%H%M%SZ)"
cp "$PATCH" "$OUT/${BR//\//_}_$TSN.patch"
( cd "$BASE" && git apply --whitespace=nowarn "$PATCH" )
echo "applied. Undo: cd $BASE && git apply -R $OUT/${BR//\//_}_$TSN.patch"
echo "New/changed files are owned by root (code stays read-only for services). Services still run the OLD code until restarted deliberately."
echo "The daily git_snapshot commits the change; refresh the agent clone from it. Update hash lists / prereg notes if hash-frozen files changed."
