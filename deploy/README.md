# deploy/ - read this before installing anything

**Do not install unit files from this directory.** The source of truth for installed units and drop-ins is `../systemd/`.

* Old unit drafts (`_drifted_drafts/*.draft`, pre-2026-11-21) and the pre-hardening rollback copies
  (`_pre_hardening_2026-11-21/*.orig`) are not included in this public snapshot.
* Live helper scripts used by units (keep in place, `/opt/v133_evo/deploy/...`): `mh_flowhist_run.sh` (lock dir now `V133_LOCK_DIR`, set by the unit),
  `v3ind_refresh.sh`, `mh_flow_symbols.txt`.
* `../evo_deploy/` (repo root) holds one more old draft (`v133-evo-evolve.service`); same rule.
* Drop-ins formerly here (`20-alt.conf`, `30-gate-v3.conf`) moved to `../systemd/<unit>.d/`.
