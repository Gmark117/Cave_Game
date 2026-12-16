# Navigation recovery before the battery restart

Type: evidence · Status: historical record · Date: 2026-10-28 · Last reviewed: 2026-12-16

Status note (2026-12-16): these recovered corrections were committed in
`adae24d` ("Implement weighted route search and validation tests", 2026-11-28).

Completed 2026-10-28 against cleanup commit
`80ac23b4f0898e9dc3898f5b7dda97886008f1cc`.

The previous battery experiment was archived, its 38 modified tracked files
restored, and its 32 untracked files removed. The original 612-test suite passed
before the independent corrections below were recovered. Finite-energy runtime
code and area policy are absent; the original unlimited-energy policy and
future energy contracts remain.

## Archive and prior stopping point

The archive guide (`logs/battery_restart_20261028/README.md`; ignored and not
present in this checkout) describes `snapshot.zip`, `manifest.json`, the binary
tracked diff and the original status.
The ZIP contains 525 files: the complete workspace including ignored logs,
fixtures, saved implementation snapshots, all map assets and local INIs, plus
relevant October 8-14 session histories. Git metadata and bytecode caches are
excluded. Every ZIP entry and its original source was SHA-256 verified before
restoration. Preserve the ignored archive directory during future cleanup.

Extract into a separate directory to inspect the historical battery documents.
The last substantive handoff is `workspace/docs/BATTERY_HANDOFF.md`; the latest
audit is `workspace/docs/BATTERY_AREA_COMMITMENT_20261015.md`.

At that milestone, P1 lease-preparation caching was implemented and exercised,
but the latest ENERGY-on seed-0 run was energy-limited with zero batches and
zero rover departures. The area implementation followed the current dispatch
wave, without persistent regional backlog/completion or multi-wave relocation
commitment. Those policies remained unimplemented. Task-based charging,
staggering, broader continuation and small-view suppression were also unfinished.
The old full suite passed 810 tests; that does not establish policy effectiveness.

## Recovered corrections

1. **Rover routes.** Terrain-aware A* retains progress across 20 ms /
   4,096-iteration passes. Pose, destination, local occupancy/terrain identity and
   versions, and body clearance determine reuse. Only exhausted open sets prove
   unreachability. Incomplete results reserve the target without announcement or
   movement; a complete route still passes existing rendezvous/ACK gates.
   `compute_rover_path()` remains a complete-path list adapter; the optional
   `compute_rover_path_result()` callback exposes structured planning status.
2. **Drone batch routes and retry protection.** Drone-local strict-corner search
   retains its open set across the existing 50 ms / 4,096-iteration passes, with
   at most eight unfinished searches and 256 cached routes. Transit/repositioning
   wait for complete routes while existing service bounds remain authoritative.
   A validated physical batch report can fence an identical failed group at the
   same launch stop and traversability. Owner, order or version-only changes do
   not bypass the fence; changed geometry, stop or lineage permit retry. Ordinary
   work remains eligible. Rejected/replayed reports cannot add duplicate evidence.
3. **Shared targets.** Revalidation can replace the current anchor without its
   sibling-spacing exclusion, preserves work identity and metadata, and retains
   existing authorization while significant successors lack an eligible route.
   Genuine shared resolution requires no significant local successors.

Raw traces expose rover route status/iterations/terrain version, local search
progress IDs, failed-batch recording/reissue decisions and deferred shared-target
revalidation. These are diagnostics, not new work or movement authority.

## Verification and limits

- `python -m unittest discover -s tests -q`: 634 tests pass, 22 above baseline.
- Regressions cover detours beyond the old retry limit, complete-only execution,
  bounded storage, reverse reuse, invalidation, service expiry and token retention;
  physical report rejection/replay, ordinary fallback and permitted retries;
  rover planning deferral/negative-cache/ACK behavior; and shared-target geometry.
- Compilation, whitespace, historical analyzer compatibility and map/local-INI
  preservation are checked separately in the archive's recovery verification.
- No full live mission was run. Live efficiency and FPS improvement are unverified.

Return-energy quotation/optimization, service-route staging caches, all area and
lease-preparation/P1 machinery, repeated-view policy, charging and staggering
were left in the archive. Shipped HIGHWAY, INCIDENTAL_SCAN and
FOCUSED_FRONTIER_BATCH settings remain those of the cleanup baseline. Existing
local INIs are untouched; their former ENERGY section has no runtime consumer.

The [battery rebuild specification](../decisions/BATTERY.md) records the agreed
rules, the new rover return-to-start requirement and the next isolated return-
quotation validation. Accounting and physical integration follow that evidence;
area and charging-policy changes remain separate.
