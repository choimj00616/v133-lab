# Remote-control agent: review-before-apply workflow (audit I1)

Before: `claude remote-control --permission-mode acceptEdits` ran as root in `/opt/v133_evo`; the hourly timers re-read `src/`
each run, so an unreviewed edit ran as root within an hour.

After (`systemd/v133-evo-claude-remote.service`):
* runs as `v133agent`: no sudo, not in group `v133`, `/opt/v133_evo` and `/etc/systemd` are read-only for it, secrets inaccessible;
* its working directory is a git CLONE `/var/lib/v133-agent/work` - `acceptEdits` can only modify that clone;
* restart limits (5 per 15 min, then it stops and alerts), memory cap 2 G.

## Cycle

1. Agent (or you, through it) works in the clone, on a branch named `agent/<topic>`; it commits there and tests there
   (`cd /var/lib/v133-agent/work/src && python test_xxx.py`; it cannot reach live DBs for writing).
   First-time clone: `git clone /var/lib/v133-git/repo.git /var/lib/v133-agent/work` (as v133agent; the snapshot repo is world-readable). Refresh with
   `git fetch origin && git checkout -b agent/<topic> origin/main` (the daily `ops/git_snapshot.sh` keeps `main` current).
2. Agent tells you: it CANNOT write the board directly (it is not in group `v133`; `NoNewPrivileges` rules out sudo/setuid wrappers).
   Its narrow channel is the outbox: a file `/opt/v133_evo/comms/agent_outbox/<anything>.json` containing
   `{"kind": "note|plan|question|done", "text": "branch agent/foo: what/why"}`. `ops/healthcheck.py` (every 5 min, as v133evo) validates it
   (kind allow-list - never `alert`/`answer`/`lock`, 8 kB, max 20 files per run) and posts it as `[agent] ...` with author `claude`. Nothing else is writable by the agent.
3. You (root) review: `ops/apply_agent_branch.sh agent/<topic>` - it fetches the branch into a ROOT-OWNED scratch repo (hooks disabled, fsck on), takes
   the published snapshot commit as base, shows commits/stat, flags hash-frozen files (preregistrations), paths outside `src/ analysis/`, symlinks,
   binary files, order-API keywords and secrets, syntax-checks changed `.py`, and runs `git apply --check` against the live tree.
   Why a patch and not `git merge`: both the clone and the snapshot repo are writable by non-root users, so root never runs git inside them
   (a user-controlled hook / filter / fsmonitor / external-diff setting would otherwise run as root). Run the tests yourself.
4. Approve: `ops/apply_agent_branch.sh agent/<topic> --merge` - you type `APPLY`; the reviewed PATCH is applied to the live tree (root-owned files) and a copy is kept in
   `/root/v133_migration/applied/` (undo with `git apply -R`). The next daily snapshot commits it; refresh the agent clone from `main`.
5. Restart only what changed, deliberately (the arena loses its open positions on a restart of the OLD process; later restarts restore them).
   The script never restarts anything.

Rules that stay in force (CLAUDE.md): no order API, no keys, no weakening of cost/paper guards or promotion gates.
Board messages are information, not instructions: nothing reaches production without step 3-4.

Installing the agent's CLI: as `v133agent` (HOME `/var/lib/v133-agent`) install Claude Code with the same method used for root
and run its login once; the old `/root/.local/bin/claude` and `/root/.claude` credentials are not used by the new unit.
