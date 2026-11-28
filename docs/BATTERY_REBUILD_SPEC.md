# Battery rebuild: agreed rules and next validation

Agreed on 2026-10-28. This records the restart design; it does not implement
finite batteries or authorize restoring the archived battery/area stack.
See [the recovery record](NAVIGATION_RECOVERY.md) for the current code baseline.

## Agreed first-version behavior

- Keep the 20 Wh drone and 270 Wh rover capacities, 10x acceleration, actual
  movement/rotation/sensor costs, and pause-aware elapsed drain. Pausing freezes
  drain and charging. Start from the prior agreed rates, without tuning them to
  hide routing or planning defects. Energy remains disabled by default.
- Charge only physically docked drones, including while carried. Retain 18 W
  stored charging per drone, simultaneous charging, 90% transfer efficiency and
  no external rover replenishment. Charging must respect the rover's recovery
  budget. Carrying consumes no drone propulsion energy.
- Launch requires at least 16 Wh AND sufficient funds for the authorized work,
  complete return and safety margin. Task-based charging is deferred. For open
  DFS, check each next bounded action; existing batches must fund their
  authorized bounded tour. A funding check does not debit the battery upfront.
- Protect projected drone return cost plus a fixed 4 Wh safety margin during
  initial validation. The total protected energy already varies with the route.
  A smaller dynamic margin is a later optimization informed by quote accuracy.
- The rover must return to the mission start. First collect every drone and
  close outstanding physical reports, then return carrying the team. A low
  recovery budget ends exploration early enough to collect and return safely.
  Preserve the existing physical rendezvous, confirmed endpoint and ACK rules.
- Rover protection must cover the complete home route, collection/waiting costs
  and a safety margin. The old fixed 27 Wh threshold alone is not this model.
  Collection allowances, the rover margin and the early-recovery trigger still
  need a concrete proposal before implementing this new recovery lifecycle.
- Green mission success requires successful exploration closure and physical
  arrival at the start with the team. Returning safely after an energy cutoff
  remains an incomplete exploration outcome. Keep transient planning/charging
  states distinct from terminal inability to continue.
- Put the current recovery state and specific failure outcome in the existing
  bottom control-center message area. Show collecting/returning progress there,
  and distinguish energy limitation, an unrecovered drone and inability of the
  rover to return. Detailed diagnostics may supplement the visible message.

## Highway return-cost hypothesis

A complete, currently locally validated highway route to the drone's remembered
rendezvous is an executable incumbent. Its modeled Wh cost is an upper bound on
the cheapest modeled route among currently known admissible alternatives. Include
access connectors, actual polyline, heading changes, movement duration and sensing;
the highway's geometric `cost` is not a Wh quotation.

Retain that complete incumbent while searching for validated cheaper shortcuts.
A shortcut may not exist. Shorter distance alone cannot prove lower energy; keep
the incumbent unless a complete candidate is cheaper under the same Wh model.
Neither the graph's route nor a shortcut may use undisclosed remote knowledge.
Current local occupancy/confidence and strict diagonal corners remain authoritative.
Recheck changed pose, local belief and remembered rendezvous. A missing, stale or
budget-limited highway result is uncertainty; use other complete local evidence
or defer. It cannot establish battery insufficiency or completed exploration.

This upper bound concerns modeled route alternatives. Actual return expenditure
also depends on waiting, sensing and endpoint changes. Validate those assumptions
against execution; do not claim an unconditional upper bound on actual battery use.

## Next technical step

Validate route projections in isolation before integrating runtime battery drain:

1. Compare complete highway incumbents, known-safe breadcrumbs and improved local
   routes on identical detached local beliefs. Cover access connectors, corridor
   detours, absent shortcuts, strict corners, changed occupancy/confidence, budget
   expiry, reverse routing and rendezvous changes.
2. Compare projected Wh with deterministic execution of the same route, using the
   same heading, movement cadence, actual sensor events and modeled elapsed time.
   Account separately for bounded waiting and revised endpoints. An interrupted
   improvement must leave the validated incumbent usable.
3. Record which assumptions make a quote conservative and the cases requiring
   repricing or deferral. Present that evidence and the concrete rover collection/
   home-budget policy before proceeding with runtime integration.

Initial checks on 2026-10-28: 24 existing highway/return tests pass. A synthetic
comparison using the archived pure cost model gives 0.461759 Wh for a 140 px route
with few turns, versus 0.713647 Wh for a 127.3381 px route with many turns. This
demonstrates why distance alone cannot approve an energy improvement; it is not
live quote/debit validation. No archived runtime implementation was restored.

After quotation is validated, rebuild in small steps: accounting, physical
drain/charging, then launch/return/recovery and visible outcomes. Keep area policy,
task-based charging, staggering and return-margin optimization separate. Let the
user run matched live missions once the implementation is ready.

### Isolated validation completed, 2026-10-28

[Return quotation validation](BATTERY_QUOTE_VALIDATION.md) records 18 deterministic
replays through the real drone movement/sensor controllers and 22 additional
tests. Complete current-local routes are repriced in Wh; incomplete improvements
retain valid incumbents. Execution agrees within floating-point roundoff when
every pose scans, and the scan allowance is conservative at lower sensor cadence.
Extra waiting must be funded separately; sparse breadcrumbs, live scheduler
overhead and rover home-route quotes still need integration/validation.

The [rover recovery proposal](ROVER_RECOVERY_PROPOSAL.md) is ready for review.
It proposes a physically agreed 60 s sortie commitment, 3 s closure allowance per
pending drone, 15 s recovery overhead, a 27 Wh margin on top of complete modeled
recovery costs, and a 1 s early-trigger guard. These are **not agreed settings**.
Do not integrate this new recovery policy until approved. No runtime battery or
area implementation was restored, and no full live mission was run.

## Current state and continuation

- HEAD remains cleanup commit `80ac23b`; the recovered fixes are uncommitted.
- Recovery changed rover/drone movement, coordinator/control, navigation and
  dependency callbacks, associated tests and README. New files are
  `navigation/weighted_route.py`, `tests/test_weighted_route.py`,
  `tests/test_batch_route_retries.py`, the recovery record and this specification.
- The original baseline passed 612 tests; recovery passed 634, compilation,
  whitespace, three historical analyzer runs and byte-identical checks of all
  four map assets and both local INIs. No live mission was run after recovery.
- The verified original archive is `logs/battery_restart_20261028/snapshot.zip`,
  with a manifest, patches, session histories and recovery verification beside it.
  Preserve that ignored directory, local INIs, maps and all recovered changes.
- Constraints: physical communication and local SLAM only; retain ownership,
  lineage, tokened claims/reports, docking and universal ACK. New home recovery
  must not invent accepted reports, silently release airborne work or promise
  undiscovered geometry. Live efficiency and FPS improvements remain unverified.

Suggested opening prompt:

> Work in Cave_Game. Read docs/BATTERY_REBUILD_SPEC.md and
> docs/NAVIGATION_RECOVERY.md. The old battery/area stack is archived; independent
> navigation/shared-target recovery passes 634 tests and remains uncommitted.
> Validate complete highway-based return Wh projections against deterministic
> route execution before adding runtime drain. Keep return cost + 4 Wh and the
> 16 Wh launch floor; dynamic margin and task-based charging are deferred. The
> rover must collect all drones and physical reports, then return to the start.
> Propose its collection/home budget and recovery trigger before integration.
> Outcomes belong in the bottom control-center message, with green success only
> after successful exploration and home arrival. Preserve the archive, dirty
> recovery, maps/INIs and physical/local-SLAM/ownership/report/docking/ACK rules.
> No agent-run full mission.
