# Roadmap and Open Actions

Type: reference · Status: current · Last reviewed: 2026-12-16

Single register of next steps, pending decisions, and open code-level findings.
IDs `BAT-*`, `FFB-*`, `SAR-1`, `POI-1` and `OBS-*` were introduced in this file
on 2026-12-16; `D1` originates in the
[cleanup audit](validation/2026-10-09-cleanup-audit.md). Update this file when
an item closes, changes status, or a decision is made.

Status legend: **In progress** · **Agreed, not implemented** · **Pending
decision** · **Planned** · **Observation (unscoped)**.

## Active work

### BAT-1 — Finite-energy exploration logic (drones and rover)
- **Status:** In progress (2026-12-16)
- **Scope:** replace the unlimited runtime policy with real finite energy for
  both drone and rover.
- **Where it plugs in:** `mission/energy.py` (policy contract),
  `DroneMovementController._energy_requires_return` /
  `_coordination_energy_checkpoint_due` / `_prepare_execution_return`,
  `FrontierTaskCoordinator` (`energy_policy`, `_assign_tasks`,
  `_plan_focused_frontier_batches`, `_probe_target`), `DroneRuntimeState`
  (`_battery`), `MissionControl` (`exploration_energy_return`,
  `_perform_exploration_check_in`), `agents/rover.py` (`battery`).
- **Current facts:** runtime passes `EnergyState(..., capacity=100.0,
  unlimited=True)`; `ReserveEnergyPolicy` exists but is unused; no drain,
  charging, or reserve trigger exists. Runtime energy inputs are pixel
  distances, not Wh; there is no px→Wh conversion at the boundary.
- **Agreed rules and evidence:** [BATTERY](decisions/BATTERY.md),
  [battery quote validation](validation/2026-10-28-battery-quote.md).

### FFB-1 — Smart focused-frontier-batch assignment (proximity + battery efficiency)
- **Status:** In progress (2026-12-16)
- **Scope:** make batch formation consider geographic proximity together with
  battery efficiency rather than distance-only tour economics.
- **Where it plugs in:** `FrontierTaskCoordinator._plan_focused_frontier_batches`
  (tour enumeration, avoided-round-trip criterion, detour/service/energy
  limits), `_issue_component_batch` and `_build_spatial_lease`,
  `navigation/return_quote.py` (offline Wh model, not yet wired).
- **Current facts:** tour legs use highway graph cost/distance; the batch
  attachment check feeds `EnergyRequirement` with pixel costs and
  `safety_reserve=0.0`; the highway's geometric `cost` is explicitly not a Wh
  quotation.
- **Related:** FFB-2.

## Agreed, not implemented

### BAT-2 — Energy accounting and physical drain/charging
- **Status:** Agreed in [BATTERY](decisions/BATTERY.md), not implemented.
- **Rules:** 20 Wh drone / 270 Wh rover capacities, 10× acceleration, actual
  movement/rotation/sensor costs, pause-aware elapsed drain (paused time
  freezes drain and charging); charge only physically docked drones (including
  carried) at 18 W stored, simultaneous channels, 90% transfer efficiency, no
  external rover replenishment. Energy disabled by default. Keep the prior
  agreed rates without tuning them to hide routing/planning defects.
- **Dependencies:** BAT-1, return-quote integration (BAT-5).

### BAT-3 — Launch / return / recovery lifecycle and visible outcomes
- **Status:** Agreed in [BATTERY](decisions/BATTERY.md); needs a concrete
  rover collection/home budget before implementation.
- **Rules:** 16 Wh launch floor plus funds for authorized work, complete return
  and a 4 Wh safety margin; a funding check does not debit upfront. The rover
  must collect every drone and close outstanding physical reports, then return
  to the mission start carrying the team. Green success requires exploration
  closure and physical arrival at the start; energy cutoff with safe return is
  an incomplete outcome. Recovery state and specific failure outcomes appear
  in the bottom control-center message area.
- **Preserve:** rendezvous, confirmed-endpoint and universal-ACK rules; no
  invented reports or silent release of airborne work.

### FFB-2 — Wh-aware batch economics
- **Status:** Derived from FFB-1 and the battery rebuild; not separately
  agreed or specified beyond the rebuild notes.
- **Constraint:** a complete, locally validated highway route is an executable
  incumbent priced in Wh (access connectors, polyline, heading changes,
  movement duration, sensing); graph `cost` is not Wh; shorter distance alone
  cannot prove lower energy. Sparse breadcrumbs must be densified, priced and
  executed as that candidate.

## Pending decisions

### BAT-4 — Rover collection and home budget (proposal)
- **Status:** Pending approval; [proposal](decisions/ROVER_RECOVERY_PROPOSAL.md)
  is explicitly not agreed settings.
- **Proposed values:** 60 s airborne sortie from physical launch, 3 s per
  outstanding drone for report/dock handling, 15 s home planning/execution
  overhead, 27 Wh fixed rover safety margin, 1 s maximum budget-checkpoint
  gap, 1 s early-trigger guard (`(10/3600) * (30 + 18*N_docked/0.9)` Wh).
- **Why it blocks:** finite collection cannot be guaranteed from open DFS
  without a finite sortie commitment; the proposal states existing open DFS
  has no proven fixed collection allowance by itself.

### D1 — Combined SLAM display conflict at equal confidence
- **Status:** Confirmed finding, no fix; conflict policy undecided.
- **Detail:** `SlamViewService._render_combined` keeps the strictly higher
  confidence only, so `(FREE, OCCUPIED)` at confidence 1.0 depends on agent
  order; `SlamMap` uses an occupied tie-break. Display-only; agents' local
  maps are unaffected. See [cleanup audit - Separate behavior finding](validation/2026-10-09-cleanup-audit.md).

## Planned (not started)

### SAR-1 — Search & Rescue mission objective
- Selectable in the menu; `build_mission_objective` raises
  `NotImplementedError` so it cannot silently reuse Exploration rules.
- No runtime logic exists.

### POI-1 — POI runtime integration
- `mapping/poi.py` defines `POI`; only tests reference it. Runtime integration
  is deferred (README status: planned).

## Observations (unscoped code-level findings)

These are code observations recorded 2026-12-16 during repo review; none is a
confirmed defect with a reproduction and none is scheduled.

- **OBS-1 — Occupancy is sticky at confidence 1.0.** In
  `SlamMap._mark_uniform_points`, once a cell is `OCCUPIED` at 1.0 a later
  `FREE` observation cannot overwrite it (conservative; corrections never
  happen).
- **OBS-2 — Terrain version inflates.** `fuse_terrain_samples` returns true
  for any valid floor sample, so `TerrainKnowledge.version` advances on every
  scan and the sharing revision gate rarely short-circuits on terrain.
- **OBS-3 — Registry grows monotonically.** `FrontierComponentRegistry` never
  deletes components/work units; `snapshot()` deep-copies the accumulated
  state.
- **OBS-4 — Failures are permanent for the mission.** A pathfinding pool setup
  failure leaves `PathfindingService` permanently not ready; a highway worker
  exception closes the worker for the rest of the mission.
- **OBS-5 — `SlamMap.merge_from` ignores `origin`.** Safe today because only
  full snapshots are merged.
- **OBS-6 — Overloaded budget statuses and reversed partial local routes.**
  `budget_exhausted` covers deadline, expansion cap and zero budget; a reversed
  partial route in `LocalSlamRoutePlanner` would be invalid if a caller
  ignored status.
- **OBS-7 — Cosmetic rover battery and panel roster.** `Rover.battery` is
  decremented per step and unused by policy; the control center draws 8 drone
  and 3 rover rows while only 1 rover is constructed.
