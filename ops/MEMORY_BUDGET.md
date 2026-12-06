# Memory budget (audit I7)

Box: 32 GB RAM, 8 vCPU. Numbers below are the `MemoryMax` values in `systemd/` (caps, not measured use).
Measured use per the 2026-11-21 audit: 5-12 GB total, zero OOM kills.

## Always-on services (system.slice, protected by negative OOMScoreAdjust)

| Unit | MemoryMax | OOMScoreAdjust |
|---|---|---|
| collector | 8 G | -600 |
| arena | 6 G | -600 |
| feedrec | 6 G | -400 |
| v133feeder | 8 G | -300 |
| l2rec | 2 G | -400 |
| dashboard | 1 G | 0 |
| comms | 0.25 G | 0 |
| healthcheck / alert@ | 0.25 G each | -200 / +200 |
| **Sum of caps** | **31.25 G** (+0.5) | |

## Batch / research / maintenance (all in `v133-batch.slice`)

| Unit | MemoryHigh | MemoryMax | Runs |
|---|---|---|---|
| mh-rr (V1) | 19 G | 21 G | :10 every 30 min (:40 removed by drop-in) |
| mh-rr-v2 | 19 G | 21 G | :40 every 30 min; waits (<=300 s) for V1 to finish, so never concurrent with it |
| mh-v3ind | 8 G | 10 G | 02:30, 14:30 |
| v3ind-refresh | 5 G | 6 G | 01:55, 13:55 |
| mh-paper@ (1d/4h/1h) and mh-paper-v2@ | - | 8 G each | 02..22 step 4 h, :07 :12 :17 :22 |
| mh-kline-refresh | - | 6 G | every 4 h :02 |
| mh-histfetch / -5tf | - | 4 G / 6 G | 04:50 / every 4 h :20 |
| mh-flowhist | - | 6 G | 11:25, 19:25 |
| flowbackfill | - | 10 G | hourly :20 |
| nullbench / beta | - | 6 G / 8 G | every 6 h :50 / every 2 h :40 |
| backup / git-snapshot / verify-hashes | - | 1 G / 1 G / 0.25 G | nightly |
| claude-remote agent | 1.5 G | 2 G | always on (but OOM victim #1, +800) |
| *disabled, NOT in the slice:* evolve 24 G, discover 14 G (high 12), exittune 10 G (high 8), mh-evolve 18 G | | | timers off. Each exceeds (or nearly fills) the 22 G slice cap, so they were taken out of the slice rather than silently capped; re-enabling any of them needs a deliberate memory review (and never alongside rr) |

Worst realistic simultaneous set (by the slot calendar): one rr (21) + a paper job (8) + kline-refresh/flowbackfill (6-10).
Unit caps alone sum far above 32 GB, so the real protection is below.

## Proposed protection (in `systemd/`)

1. `v133-batch.slice`: `MemoryHigh=19G`, `MemoryMax=22G` for the SUM of everything above. The kernel reclaims/kills inside the
   slice before it can squeeze the always-on set. 32 G - 22 G leaves 10 G for the always-on RSS (they use far less than their caps).
   Because the slice cap (22 G) is above one rr (21 G) nothing that runs today is capped lower than before.
2. `OOMScoreAdjust`: -600/-400/-300 for collector/arena/feedrec/l2rec/feeder, +400..+800 for batch (rr +700), agent +800: if the
   global OOM killer ever fires it picks the batch jobs first.
3. Serialised catch-up after a reboot: `After=` drop-ins for the paper chain + `RandomizedDelaySec`/`FixedRandomDelay` on persistent timers.

## Measure, then tighten (do this after one normal week)

```
# peak memory of the last run of each unit (systemd >= 245, cgroup v2)
for u in $(systemctl list-units --all --plain --no-legend 'v133-evo-*.service' | awk '{print $1}'); do
  printf '%-45s peak=%s\n' $u "$(systemctl show -p MemoryPeak --value $u)"; done
systemctl show v133-batch.slice -p MemoryPeak
```
Then set each always-on `MemoryMax` to ~1.5x its peak and the slice cap to ~1.3x the observed batch-slice peak. Never lower a
cap below an observed peak: an OOM kill in the middle of an rr slot or paper run is a silent partial run.

## Overlaps to be aware of
flowbackfill (hourly :20, 10 G cap) and histfetch-5tf (every 4 h :20, 6 G cap) start while a 28-minute rr slot (:10 -> :38, up to 21 G) is running, and kline-refresh (:02), paper (:07/:12/:17/:22) and nullbench (:50) interleave with it.
They all share the 22 G slice cap, so a heavy rr slot plus a backfill can hit MemoryHigh and be throttled/reclaimed first; the OOM score order (rr +700, backfills +500, paper +400) makes rr the first victim if the global killer fires.
If a measured week shows rr throttling at :20, move flowbackfill/5tf to a non-rr minute (e.g. :45) in the timers rather than raising the cap.
