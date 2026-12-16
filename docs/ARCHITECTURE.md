# Cave Game Architecture

Type: reference · Status: current · Last reviewed: 2026-12-16

This guide describes the current frontier-component discovery and local DFS
policy plus the runtime boundaries around it. Settings and their defaults live
in [CONFIGURATION](CONFIGURATION.md); next steps and open findings in
[ROADMAP](ROADMAP.md); the superseded exploration primitives moved to
[history/LEGACY_EXPLORATION_POLICY.md](history/LEGACY_EXPLORATION_POLICY.md).

## Big Picture

```mermaid
flowchart TD
    Main["main.py"] --> Game["Game: menus and mission startup"]
    Game --> Map["MapGenerator: cave and roughness"]
    Game --> Mission["MissionControl: runtime composition"]
    Mission --> Factory["AgentFactory"]
    Factory --> Drone["Drone"]
    Factory --> Rover["Rover: frontier staging worker"]
    Drone --> Movement["DroneMovementController"]
    Mission --> Coordinator["FrontierTaskCoordinator"]
    Mission --> Highway["HighwayService: immutable rover-SLAM graph"]
    Coordinator --> Registry["FrontierComponentRegistry"]
    Coordinator --> Energy["EnergyPolicy"]
    Highway --> Coordinator
    Highway -->|physical check-in snapshot| Movement
    Coordinator --> Movement
    Movement --> DFS["LocalDFSStack"]
    Drone --> Sensor["DroneSensorController"]
    Drone --> State["DroneRuntimeState"]
    Movement --> AStar["PathfindingService: task and home A*"]
    Rover --> RoverAStar["rover-local weighted A*"]
    Sensor --> Slam["private SlamMap"]
    Sensor --> Terrain["private TerrainKnowledge"]
    Mission --> Sharing["TerrainSharingService"]
    Sharing --> Slam
    Sharing --> Terrain
    Mission --> Render["MissionRenderer"]
    State --> Render
    Slam --> Render
    Movement --> UIState["Drone activity snapshot"]
    Rover --> UIState
    UIState --> Render
```

With `[HIGHWAY] mode = observe|active`, long component check-in legs query the
last snapshot physically received by that drone. The route must have exact
current/target endpoints, stay below the circuity cap, and avoid every cell or
diagonal corner that the drone's newer local SLAM confidently marks occupied.
`observe` records the decision and continues through segmented A*. `active`
follows the stored exact polyline, still applying physical collision and rover-
encounter checks at every step, then falls back to segmented A* or the existing
breadcrumb if the advice cannot complete. Other route classes do not use the
highway in this rollout.

`navigation/highway_backbone.py` computes a medial-axis corridor network from
the rover's confidently free cells. Terminal-spur pruning preserves links
between junctions and cycles; bounded geodesic access coverage supplies optional
capillaries. The access-distance setting uses drone LiDAR ranges and defaults
to 2.0. A precomputed cardinal predecessor field attaches arbitrary poses to
branch interiors; nearby visible branches provide additional entry/exit
candidates. Dijkstra includes connector costs, and validated straightening
removes bends before the exact returned path is costed. Those same costs feed
Focused Frontier Batching. The tiled builder remains available only for
offline comparison. Failed or over-budget attempts publish no partial graph;
the previous complete immutable snapshot remains available. Large maps use a
conservative reduced skeleton only if every free component and hole survives.
Narrow bridges and small loops force finer resolution. Lifted chords and the
geodesic access field use the original SLAM pixels, with the same 250 ms budget.

The main thread handles events, sensing, mission status, and rendering. Each
drone has a worker for directive execution and nearby field exchange. Each
rover has a separate movement worker; the primary rover worker drains queued
component check-ins and performs periodic rover exchange so reconciliation and
map merges cannot block the display loop.
Cave generation and drone A* use process-based workers.

`HighwayService` is separate navigation advice. The primary rover worker submits
each newly received SLAM version after physical sharing or check-in. A single
low-priority process performs complete whole-map rebuilds, with only one job
running, at least two wall-clock seconds between submissions, and newer inputs
coalesced. A completed graph replaces the previous graph atomically. There are
no regional graphs or seam links. The yellow
frontier registry reconciles immediately from the submitted snapshot without
scheduling work or acknowledging reports; live claims retain their lineage
blockers. It can therefore lead the overlay while a build is pending.
The legacy `minimum_version_delta` setting remains readable but no longer skips
versions. Unchanged free geometry can reuse a graph with a newer version. Free
additions allow publication of the coherent older input while the next update
is queued; a correction removing any input free cell discards that result.
Unchanged free geometry triggers no periodic rebuild. Jobs retain the 250 ms
build budget. When reduction cannot preserve fine topology, large supported
inputs use native thinning at original resolution. One prepared whole-map
skeleton can survive a failed attempt and be reused only for identical free
geometry, origin, and settings; no partial graph is published. This lets access
field construction finish in one retry of that input before taking the latest
queued additions. A correction removing input free cells cancels the retry.
Incomplete builds keep the last complete immutable snapshot. Patch D
uses bounded graph queries for batch economics. Its wall-clock planning budget
also covers cache hits and a radius-padded lease-preview raster, with reserved
finalization time and singular fallback before authority is mutated. A drone
receives a snapshot only in the physical coordination result and never reads
rover graph state remotely.

For an eligible active highway return, `navigation/return_route.py` compares
against a strictly shorter alternative using only the drone's confidently free
SLAM. It first checks a safe direct path, then an existing complete cached path
with every segment revalidated, then bounded A*. Highway query and comparison
share the 50 ms allowance; search is also capped at 4,096 expansions. An
incomplete comparison retains highway advice, and observe mode keeps its
existing motion. `drone_return_route_compared` records both costs and the chosen
source; a planned saving does not prove an actual mission saving.

`navigation/local_slam_routes.py` bounds the drone-side batch route searches
that formerly repeated full-grid Python Dijkstra for each tour permutation.
Member selection, successor ranking, and provisional economics share a 250 ms
decision deadline and 128-query limit. Individual A* queries are capped at 50 ms
and 4,096 expansions. A versioned cache shares complete routes and their
reversals; changed local SLAM invalidates it. Only complete costs justify local
economic decisions. If optimization is incomplete, member selection retains
the rover's tour order. Claimed transit can follow safe partial progress using
the existing segmented-route retry policy. A planning budget miss is reported
as such rather than proof of unreachability. New
`drone_local_route_planning_completed` events expose time, query/cache counts,
and budget status.

## Startup and Shutdown

1. `main.py` constructs `Game`.
2. The menu builds an immutable `SimulationConfig`.
3. `Game` generates a cave and constructs `MissionControl`.
4. `MissionControl.run()` creates the window-facing runtime, agents,
   pathfinding shared memory, and worker threads.
5. The mission loop updates events, status, sensors, and rendering; sharing and
   rover coordination remain on agent workers.
6. Stop, restart, or exit sets the mission event, releases paused workers,
   joins threads, and shuts down the pathfinding process pool/shared memory.

`MissionControl.__init__()` remains setup-only: the process pool and Pygame
runtime are not started until `_initialize_runtime()`.

## Drone Movement

The production policy executes bounded rover directives. A* handles task,
logical DFS reposition, probe, check-in, and homing transit; exact flown paths
are stored for breadcrumb and return fallback.

```mermaid
flowchart TD
    Tick["Drone.move()"] --> State{"done or homing?"}
    State -->|done| Stop["return"]
    State -->|homing| Home["A* to learned rover endpoint"]
    State -->|active directive| Energy{"must_return checkpoint?"}
    Energy -->|yes| Suspend["serialize DFS and return to rover"]
    Energy -->|no| Kind{"scan, probe, or component?"}
    Kind -->|scan| WaitScan["wait for exact scheduled sensor completion"]
    Kind -->|probe| Probe["A* out, 360 scan, A* or breadcrumb back"]
    Kind -->|component| Route["A* to claimed anchor or follow leader"]
    Route --> WaitScan
    WaitScan --> Successors["extract significant local successors"]
    Successors --> DFS["push child or unwind completed frames in memory"]
    DFS --> Reposition["A* directly to next sibling or sweep anchor"]
    Reposition -->|A* unavailable| Breadcrumb["recorded path to last visited parent"]
    Breadcrumb -->|recovered| DFS
    Breadcrumb -->|unreachable| Suspend
    Reposition -->|reached| DFS
    DFS -->|complete| CheckIn["A* or breadcrumb to physical rover upload"]
    Suspend --> CheckIn
    Probe --> CheckIn
```

`DroneMovementController.activity_snapshot()` projects this state machine into
immutable control-center values. The drone tab shows the active phase (task
transit, frontier scan, DFS reposition, return, reporting, or assignment wait),
and the debug tab includes directive/task/component identity, depth, and target.
Rover snapshots similarly expose position, route remainder, target, battery,
and hold/staging state. Selecting `T` on either agent tab switches the main map
to that agent's own SLAM or terrain knowledge; drone and rover selections are
mutually exclusive.

## Sensing and SLAM

`MissionControl.update_sensors()` calls each `DroneSensorController` on the
main thread. The controller obtains a pose from `PerfectPoseLocalizer` and
casts a 60-degree cone.

`VisionSensor.scan_cone()` returns:

- dense visible free and occupied cells for SLAM;
- sparse ray hits for the vision overlay and roughness sampling.

Dense observations update only the drone's private `SlamMap`. Every visible
free or occupied cell is accepted at uniform confidence `1.0`; occupancy
confidence does not decay with distance inside the cone. Repeating identical
evidence therefore leaves the SLAM version unchanged, while occupied evidence
wins an equal-confidence free/occupied conflict. Terrain samples update the
drone's private `TerrainKnowledge` with their separate distance-weighted
confidence and are recorded in mission terrain telemetry. Terrain roughness
does not influence drone exploration or wall-mapping completion. Uniform
occupancy and scan-local terrain samples use bulk array fusion, and each
`sensor_scan` event reports vision, SLAM, terrain, and total elapsed time.

An unchanged pose and heading is not scanned repeatedly. Movement or heading
change produces a new sensor sequence.

## Sharing

`TerrainSharingService` checks drone pairs on a pause-aware cooldown. A pair
must be close and have cave line of sight. An accepted exchange can merge:

- private terrain knowledge;
- private SLAM knowledge.

Frontier coordinates are derived from a particular SLAM version and are not
shared. When a merge changes a recipient's SLAM, its movement controller is
invalidated and rebuilds local borders on the owning thread before checking
whether empty borders should start homing. The coarse global cache is rebuilt
from the merged map on its bounded cadence.

The mission-wide terrain store remains telemetry/UI state, not a drone
decision source. Sharing is the explicit path by which one drone's local
knowledge reaches another.

The first meaningful exchange in a continuous peer or rover contact starts a
0.75-second simulation-time movement pause. Later exchanges still deliver map
deltas and contact ACKs but do not restart the pause. Contact loss rearms it,
including departures observed between periodic passes by a movement checkpoint.
Overlapping exchanges share the current deadline. `drone_sharing_pause_started`
records each actual pause and its duration; `mission_constructed` identifies
the policy as `once_per_continuous_contact_non_extending`.

### Rover discovery and component coordination

The primary rover owns the authoritative accumulated `SlamMap` and a
`FrontierTaskCoordinator`. At bootstrap, all drones physically check in and
receive disjoint heading subsets whose union is one full 360-degree scan. A
round is bounded by an explicit participant set: every participant must return
one tokened report before the rover reconciles the merged map. If significant
work is insufficient, idle drones receive fixed, separated spokes. Each radial
probe is selected from the rover's known-free connected region, advances by
0.75 sensor range per ring, performs a full-circle scan at its distinct target,
and returns before the next ring. Its exact A* route is computed by the assigned
drone, not by the rover coordinator.
The configured map diagonal bounds the total rings.
Radial rounds exist only in bootstrap. The first reconciled significant
component moves the coordinator permanently into component exploration. Spare
drones can follow leaders at the first component dispatch; that bootstrap
opportunity closes even when every drone received its own task. Deterministic
branch reservations keep the leader off the child a follower claims when the
lineage separates. A follower that sees no branch and no leader movement for
15 seconds reports back instead of waiting beside a stopped leader forever.

`FrontierComponentRegistry` applies the existing significant-frontier filter
to eight-connected geometry. Components below the ordinary size threshold
retain the existing narrow-gateway eligibility when they expose enough
interior unknown support; basin geometry is evidence, never component identity
or a suppression key. Matching precedence is causal report, exact overlap,
then mutually unique proximity. One-to-one matches preserve identity. Splits,
merges, and many-to-many resegmentation create new child identities and retain
explicit parent/child edges; unmatched geometry becomes a root, while missing
geometry becomes dormant before resolution.

Each active geometry is covered with sensor-footprint-spaced anchors. One anchor is
focused work. Multiple anchors become wall-follow sub-arcs only when minimum
wall-contact count, contact ratio, and longest connected wall-run ratio all
pass; otherwise they are open-space sweep anchors. A scan outcome retires only
its claimed work unit. A locally visited DFS successor is reconciled to its
nearest matching anchor, so it cannot suppress an entire wide component.

`FrontierTaskCoordinator` bundles every ready anchor of one component into one
task and assigns the idle team with deterministic maximum-cardinality matching.
One eight-connected pass over rover SLAM rejects targets outside the currently
known traversable region. Deeper lineage and the drone that returned its parent
are preferred before the rover-to-target distance lower bound. The directive
contains no route: the drone computes exact A*, and a failed route is deferred
for that drone and component revision.
Claims carry monotonic tokens and have no wall-clock expiry. A stale directive,
report ID, owner, or token cannot release work. Claims block duplicate work but
do not restrict transit geography. When a claimed parent splits or merges while
another drone still owns it, successor units remain blocked until every causal
parent claim is reported or suspended.

The executor discovers causally related significant frontiers from its own
SLAM and the last sensor footprint, then explores them with `LocalDFSStack`.
A zero-delta directed scan still follows an already visible successor because
the ordinary sensor scheduler may have exposed it moments earlier. Every DFS
frame stores the actual outbound path. Children are visited depth-first, and
completed ancestors unwind in memory. The next sibling or sweep anchor is
reached directly by A*; a recorded path to the last visited parent is a
fallback if that route fails. Final reporting returns to the rover by A* with
the complete outbound history as fallback. The depth and node count are
bounded. The rover converts returned causal geometry into authoritative
lineage; it does not expose global occupancy to local decisions.

When `[INCIDENTAL_SCAN] mode` is `observe` or `active`, eligible component
transit and normal DFS-reposition A* steps periodically inspect only the
drone's local SLAM for small enclosed, wall-adjacent unknown pockets. Open,
occluded, already-visible, rear-facing, oversized, and active-target geometry
is rejected. `observe` records the bounded detector and shadow attempt memory
without rotating. `active` retains the unwalked route suffix, rotates in place,
accepts only a strictly newer exact-pose sensor completion, rebuilds local
frontiers, and resumes the validated suffix; timeout resumes without route or
DFS retry accounting. The overlay never creates work outcomes, claims,
suppression, assistance, or communication state. The shipped mode is `active`;
the configuration constructor fallback remains `off`.

When `[FOCUSED_FRONTIER_BATCH] mode` is `observe` or `active`, the coordinator
runs a second scheduling pass only while every actionable component is in the
registry's focused phase. Maximum-cardinality seed assignment happens first,
so an idle eligible drone receives one seed before any leftover task can be
attached.
Candidate attachments use bounded cached routes from the latest complete
rover-SLAM highway graph, positive avoided round-trip value, and the configured
detour, energy, service, and member caps. The whole pass also has wall-time and
route-query limits. Missing/stale/unreachable advice or budget exhaustion falls
back to ordinary singular scheduling before any batch claim. `observe`
publishes the same quotes and rejection reasons without changing directives,
claims, leases, paths, or RNG state. The shipped mode is `active`;
the configuration constructor fallback remains `off`.

The settings reader still accepts the legacy `[ENDGAME_BATCH]` section, while
new saves use `[FOCUSED_FRONTIER_BATCH]`. The trace analyzer likewise
normalizes historical `*_endgame_batch_*` events to the current focused
frontier batching names.

An active batch keeps every task, component revision, work unit, lineage edge,
and `ClaimLease` token independent. The registry preflights every group and
claims all units together or none. Its run-length-encoded `SpatialLease`
contains non-overlapping member geometry and rover-known connectors, clipped
around other work and active leases. The lease authorizes bounded local
observation only; it is not territorial ownership and cannot retire an
unclaimed rover work unit.

The drone dynamically orders unfinished members from exact routes in its own
SLAM and keeps a separate DFS/outcome/suspension context for each. Significant
new frontiers may be explored provisionally only when their geometry and pose
are inside the lease, locally reachable, unreserved, economically positive,
and within cumulative component, detour, elapsed-service, DFS, low-gain, and
energy bounds. A failed member does not discard completed peers. The drone
returns once through the ordinary physical encounter/docking path and submits
one `COMPONENT_BATCH` report containing a fenced report for every member.

The rover validates the complete outer report before mutation. Malformed
membership, tokens, outcomes, suspensions, causal edges, or lease geometry
reject the whole report and leave every claim and lease active. After that
preflight, applicable, stale, and suspended members are committed
independently, the delivered SLAM is reconciled once, and provisional evidence
may retire only matching work created by that reconciliation. The outer
`report_id` is the replay key, so retrying an accepted report performs no
second mutation. Patch C remains an independent rollout and its waits count
toward an active batch's service budget.

The energy boundary is defined before drain and charging: `EnergyState`,
route-to-task, next-action, route-home, safety reserve, `can_accept`,
`must_return`, and `TaskSuspension`. The current `UnlimitedEnergyPolicy` passes
all work through those hooks. A future finite policy can suspend a claim with
its DFS frames, local SLAM version, remaining work, and actual return path;
reassignment always receives a fresh claim token.

Wall coverage is diagnostic only and never changes the coordinator phase.
After bootstrap, the coordinator begins homing only after every drone has
checked in and docked to the rover and no ready, blocked, claimed, active,
suspended, or follower-held component work remains. Stale waiting check-ins
are removed before each rover-side completion decision unless the drone is
mechanically docked. Docked drones do not move, rotate, run A*, advance DFS, or
sense independently.
An awaiting drone remains docked and is carried at the rover's logical position
through each serialized rover step. A component task, branch follow, or radial
probe performs its existing departure exchange and then releases from the
current rover pose. A rover scan releases in place so its explicit rotation and
sensing can run. A HOME directive completes while the drone stays docked. If the
coordinator finishes while every drone is docked, the rover holds its current
position rather than finishing an already authorized route.
The analyzer reports discovery rounds, registry state and modes, lineage,
claims, per-unit outcomes, suspensions, wait time, and quiescence.

One rover reserves active component staging work and plans through its own
confidently free SLAM. Its body-clear connected region bounds candidates and
routes; service distance, terrain asperity, and wall clearance rank staging.
Each new endpoint is immutable until reached. Endpoint announcements and
acknowledgements move only on verified drone-drone or drone-rover contact, and
the rover cannot depart until all drone acknowledgements have reached it.
Drones distinguish proposals from contact-carried confirmed stops and actual
departure commitments. Universal ACK permits movement but does not broadcast a
new target. The rover records departure on its first movement step; a later
physical contact can carry that evidence to a drone and then to a peer. Newer
departure or arrival evidence advances the recipient's target immediately. A
return in progress stops at its next contact checkpoint and replans while
retaining its report or execution. A returning drone that physically
meets the rover reserves a stop, ends its return route, and queues its report
at that encounter. The queued check-in atomically docks the drone, after which
the rover may resume its retained route and carry it while the report is
processed. An empty-handed check-in uses the same physical predicate at its
current pose and after every route step, so meeting the rover ends that route
and docks immediately. Without stronger evidence an undocked drone returns to
its selected endpoint; finding that endpoint physically empty permits the
existing proposal fallback. Dock sessions emit one
acquisition event and one release summary with carried distance, path, duration,
learned endpoint epochs, and release directive. The trace analyzer separately
reports docking, late-run display coverage,
travel cost, and rover-local knowledge sampled at physical check-ins; display
coverage never enters coordinator decisions.

### Highway advice

The rover builds branching corridor backbones from physically collated SLAM.
Capillarity is bounded by `maximum_access_distance_sensor_ranges`. A single
low-priority process rebuilds complete snapshots, with one job running and
submissions at least two wall-clock seconds apart. New inputs coalesce;
unchanged free geometry needs no rebuild. One exact-map preparation can get
one retry after a budget miss. Free-cell corrections invalidate unsafe retries
and results. Failed attempts retain the previous complete graph. The frontier
registry refreshes immediately, independently of throttled highway publication.
Regional stitching is absent. The tiled builder remains an offline comparison.

Routes intentionally straighten bends only through validated known free space.
An eligible return can select a complete, shorter drone-local comparison route.
Drone delivery still requires verified physical rover check-in. Batch-local
routing caches by SLAM version, with 250 ms/128-query decision allowances and
50 ms/4,096-expansion individual limits. Partial routes cannot supply complete
economic costs; incomplete tour optimization retains the rover's order. Native
build calls can overrun the 250 ms attempt budget before the next check.
The shipped highway mode is `active`; constructor fallbacks remain `off`.

## Pathfinding

`PathfindingService.start()` copies the cave into shared memory and creates a
bounded `ProcessPoolExecutor`. The compatibility `compute_path()` API returns
only complete unweighted 8-neighbor A* routes. Drones use the structured
segment API, which distinguishes complete, capped-progress, unreachable,
invalid-endpoint, and unavailable-resource outcomes. A capped result contains
the best useful path to the current search fringe; escape and homing follow it
before submitting the next segment. `compute_weighted_path()` is used by rover
workers with roughness and confidence costs while every cell outside that
rover's known-free SLAM remains blocked.

Both drone APIs share resource checks, submission, semaphore release, and
error handling in `PathfindingService._submit_path()`, while retaining separate
worker entry points and unavailable-result formats.

Both algorithms prevent diagonal movement through a pair of touching wall
corners. `PathfindingService.shutdown()` closes the pool and unlinks shared
memory.

## Rendering

`MissionRenderer.draw()` composes each frame in this order:

1. static background and SLAM/terrain view;
2. component markers, grey highways at 85% opacity, and travelled paths;
3. drone vision overlays;
4. agent icons;
5. debug text and the control center.

`DroneRenderer` owns a persistent transparent path surface. It draws only path
segments added since the previous frame, so the complete breadcrumb trail is
visible without rebuilding the overlay. There is no separate navigation-graph
overlay. In the occupancy surface, confident free cells are white, occupied
cells are red, and confident free frontier cells bordering unknown SLAM are
yellow. The frontier color uses the same confidence threshold and eight-neighbor
definition as navigation.

Each rover's highway visibility toggle is enabled by default. The renderer
consumes complete snapshots and does not build or query routes while drawing.

## State Ownership

- `CoverageMemory` in `agents/exploration_policy.py` owns local cell/edge
  traversal pressure and exponential decay; movement supplies time and bounds.
- `DroneRuntimeState` owns position, heading, border targets, lifecycle flags,
  visibility flags, ray endpoints, and travelled path history under one lock.
- `SlamMap` owns occupancy, confidence, progress counters, and point-cloud
  state under its own lock.
- `TerrainKnowledge` owns roughness and confidence arrays.
- `PathfindingService` owns A* external resources.
- `MissionControl` is the composition root and mission lifecycle owner.
- Renderers consume detached snapshots and do not mutate simulation state.

## Configuration

Settings, file precedence, defaults and legacy keys live in
[CONFIGURATION](CONFIGURATION.md). Shipped `simulation.default.ini` enables
HIGHWAY, INCIDENTAL_SCAN and FOCUSED_FRONTIER_BATCH; the dataclass
constructors keep all three `off`. A simulation local file, when present,
replaces the shipped file whole-file; audio options merge default then
local. The live navigation settings are the keys in that reference.

## Extension Seams for Finite Energy and Batch Assignment

This section records the seams that exist today; finite drain, charging and
Wh-based assignment are not implemented (see [ROADMAP](ROADMAP.md)).

- `mission/energy.py` defines the policy surface: `EnergyState`,
  `EnergyRequirement`, `EnergyReturnDecision`, `EnergyPolicy.can_accept` /
  `must_return`, `UnlimitedEnergyPolicy` (runtime default) and
  `ReserveEnergyPolicy` (present, unused).
- `FrontierTaskCoordinator.energy_policy` is consulted in `_assign_tasks`,
  `_plan_focused_frontier_batches` and `_probe_target`. The batch planner
  builds `EnergyRequirement(route_to_task_cost=combined_cost / 2,
  next_action_cost=summed task effort, route_home_cost=combined_cost / 2,
  safety_reserve=0.0)` from highway/direct tour costs.
- Executor checkpoints live in `DroneMovementController`:
  `_energy_requires_return`, `_coordination_energy_checkpoint_due` and
  `_prepare_execution_return`. They call the `exploration_energy_return`
  dependency and can suspend a claim through `TaskSuspension`, carrying DFS
  frames, remaining work unit IDs, the actual return path and an
  `EnergyState`. Reassignment receives a fresh claim token.
- `MissionControl.exploration_energy_return` and
  `_perform_exploration_check_in` call the coordinator with
  `EnergyState(remaining_energy=battery, capacity=100.0, unlimited=True)`.
  `DroneRuntimeState._battery` is a fixed 100; `Rover.battery` starts at 2400
  and decrements by 1 per movement step. Neither drives a policy.
- Current coordinator/executor energy inputs are pixel distances and effort
  counts, not Wh. `navigation/return_quote.py` is the validated Wh pricing
  model (`ReturnEnergyRates`, `quote_return_path`, `select_return_quote`) but
  is used only by tests and `tools/validate_return_quotes.py`.
- Focused Frontier Batching economics are formed in
  `_plan_focused_frontier_batches` (tour enumeration, avoided round trip,
  detour/service/energy limits), claimed atomically in
  `_issue_component_batch`, and bounded spatially by `_build_spatial_lease`.
  The highway graph's geometric `cost` is not a Wh quotation.

## Primary Files

- `mission/control.py`: runtime composition and agent-thread entry points.
- `mission/lifecycle.py`: main loop and teardown.
- `agents/drone.py`: per-drone collaborator composition.
- `agents/exploration_policy.py`: private seeded heading choice and local
  coverage-memory accounting.
- `agents/component_explorer.py`: local scan progress and bounded DFS frames.
- `agents/drone_movement.py`: directive execution, exact scans, transit, and
  breadcrumb return.
- `agents/drone_runtime_state.py`: synchronized mutable drone state.
- `mapping/drone_sensor.py`: dense vision-to-SLAM and sparse terrain sampling.
- `mapping/terrain_sharing.py`: proximity-based explicit exchange.
- `mapping/frontier_registry.py`: component identity, lineage, classifier, and
  work units.
- `mission/exploration_coordination.py`: discovery rounds, claims, assignment,
  suspension, and quiescence.
- `mission/energy.py`: unlimited and reserve-aware energy contracts.
- `mapping/exploration_sectors.py`: legacy compatibility implementation used by
  characterization tests, not production composition.
- `navigation/pathfinding.py`: pathfinding resource lifecycle.
- `navigation/astar_pathfinder.py`: shared-memory A* and terrain-weighted A*.
- `navigation/weighted_route.py`: resumable terrain-aware search (rover and
  drone-local batch routing).
- `navigation/highway.py`, `highway_backbone.py`, `highway_worker.py`: rover-SLAM
  corridor backbone, throttled process and immutable snapshots.
- `navigation/local_slam_routes.py`: bounded, versioned drone-local batch
  routing.
- `navigation/return_route.py`: bounded local return alternative.
- `navigation/return_quote.py`: offline Wh return quotation.
- `rendering/highway_renderer.py`, `rendering/sector_renderer.py`,
  `rendering/slam_view.py`, `rendering/slam_renderer.py`: overlays and SLAM
  views.
- `rendering/agent_renderer.py`: breadcrumb paths, vision, and icons.
- `rendering/mission_renderer.py`: frame composition.
- `tools/analyze_runtime_trace.py`: JSONL compatibility normalization, mission
  summaries, and CLI; its existing public metric imports remain available.
- `tools/trace_metrics.py`: structured replay metrics and characterization,
  including historical waypoint/MCTS formats.
