# Legacy Local Exploration Primitives

Type: history · Status: historical (compatibility surface, bypassed in
production) · Recorded: 2026-12-16

Moved verbatim from the former `docs/CODEFLOW.md` (now
[ARCHITECTURE](../ARCHITECTURE.md)). These routines remain as a compatibility
surface for existing characterization tests. They are bypassed whenever the
component coordinator callbacks are wired, which is the normal mission
composition; see the architecture document for the production policy.

### Legacy local exploration primitives

The weighted-random, stagnation, and sector-scoping routines below remain as a
compatibility surface for existing characterization tests. They are bypassed
whenever the component coordinator callbacks are wired, which is the normal
mission composition.

`DroneMovementController.find_new_node()` tests integer headings within half
the sensor FOV on either side of the current heading. With the current sensor,
that is a 60-degree cone. Circular wraparound is handled at north. A heading is
eligible only when both the radius-length look-ahead and the short step are
collision-free. The controller scores each candidate from a bounded local SLAM
window. It groups unknown cells beside confident free space into deterministic
eight-connected components and excludes components below the normal-heading
12-cell size threshold. Wall-touching components form the strict first tier.
Within that tier, normalized continuation alignment and size rank each carry
weight 2 while proximity carries weight 1. If no wall component is actionable,
generic components use size rank at weight 2 and proximity at weight 1. The
distance-band setting is the soft scale for the proximity term. Small
components remain available to the bounded stagnation recovery path rather
than steering every ordinary step.

The controller also maintains a coarse connected-component index over the
assigned portion of local SLAM. It aggregates frontier pixels into configurable 32-pixel
cells and rebuilds at most once per configurable two-second interval when SLAM
has changed. The same strict wall/generic hierarchy and 2:2:1 or 2:1 scoring
select one strategic region. A refreshed cache retains the previous region
when its coarse cells still overlap and its score remains within 0.5 of the
new best score; this prevents small score changes from redirecting the drone
every few seconds. Each region first retains its normal
continuation-first wall representative (or nearest generic representative).
The rover's epoch coordinator gives each drone a disjoint coarse territory.
Small gateways into the same connected interior unknown basin are deduplicated
before partitioning; a border-connected basin cannot rescue a small gateway.
The initial multi-source partition is then seeded and rebalanced from estimated
scan, approach, component-dispersion, and terrain effort. Boundary cells move
only when the move reduces estimated effort variance and both owner territories
remain connected.
Local and global candidates outside that assigned sector are filtered out,
while an outward step at an entered sector boundary is strongly penalized. A
real frontier-cell centroid inside that region, not the
component's possibly explored geometric center, supplies the bearing.
Only targets beyond the bounded local window activate this signal; per-step
work then evaluates one cached bearing rather than every map frontier.
Local evidence remains a lower-weight tactical correction until the target
enters the local window. A separate
vector repels nearby teammates and uses per-drone launch sectors to break the
initial overlap. Shared SLAM immediately refreshes exact runtime frontiers but
does not invalidate the strategic cache before its normal cadence expires.
The one exception is the exhaustion check, which bypasses the cadence when
the cache is older than the current SLAM version.
`RandomDirectionPolicy` samples the resulting weights with a
generator seeded from the mission seed and drone ID; equal weights retain the
old uniform behavior.

Each controller also owns a coarse coverage-memory map. Entering a new coarse
cell increments an exponentially decaying cell record, and crossing a coarse
boundary increments a direction-independent edge record. Candidate headings
project one coverage-cell width ahead and multiply their ordinary exploration
weight by the inverse visit/edge pressure. This makes fresh ground preferable
without turning visited corridors into obstacles. The factor is disabled while
the drone is outside its assignment, and mandatory A* ingress, check-in, and
homing routes never consult it. Motion traces report new/revisited cell entries
and repeated edges; heading traces report the selected pressure and factor.

The selected ten-pixel segment is rasterized and traversed directly. Ordinary
steps do not call A*. Every traversed point goes through
`DroneRuntimeState.move_to()`, which updates position, heading, and the path
history used by rendering.

After sector exhaustion, the drone plans its physical rover rendezvous with
A* by default. A capped partial route is followed and replanned from its new
endpoint. The sector breadcrumb suffix is retained as the safety fallback for
an unavailable or failed route. On arrival it exchanges maps once, then stands
by on a per-drone assignment-ready signal. The signal is checked locally by
the movement loop; no rover callback or map exchange is repeated while the
drone waits. A second exchange immediately before departure downloads any map
updates contributed by later arrivals. The mission renderer draws the coordinator's
detached epoch snapshot between the SLAM and path layers: owner-colored cells,
external territory borders, sector seeds, the rover gateway, and dimmed
territories for drones waiting at the barrier.
Exhaustion requires that the assignment was entered at least once, but does not
require the drone's final position to remain inside it. If an out-of-sector
drone is boxed in before exhaustion confirms, it attempts A* to nearby viable
owned-cell points and then a full-circle direct ingress step. Two complete
failures explicitly abandon the assignment and start rover check-in, preventing
a sector-boundary state from blocking the team barrier indefinitely.

### Cul-de-sac escape

When no look-ahead heading is available, the controller refreshes borders from
the requesting drone's local `SlamSnapshot`:

- a traversable cell must be `FREE` with confidence at or above the configured
  threshold;
- a border is such a cell adjacent to an unknown or low-confidence cell;
- the configured stride bounds the number of stored targets.

The borders are ordered by distance, with already-near cells deprioritized.
The controller asks `MissionControl.compute_path()` for an A* route to the
first viable target. Failed targets receive a short retry cooldown. Complete
routes whose routed/direct distance exceeds `maximum_path_circuity` are
suppressed without execution. A reached target is locally suppressed until
its sampled neighboring frontier geometry changes; this memory survives a new
sector assignment and is pruned or reactivated against current SLAM. At the target,
the drone makes a recovery-only full-circle search for collision-free headings
and rotates toward one before ordinary vision-cone movement resumes. The
chosen exit border remains in runtime state so reorientation cannot be
misread as border exhaustion and trigger premature homing.

### Stagnation recovery

Normal random movement is evaluated in travelled-distance windows using only
sensor-originated newly-known SLAM cells. A productive window leaves the
policy unchanged. When gain falls below the configured cells-per-pixel
threshold, the controller rebuilds local borders and chooses nearby, directly
reachable border cells with unknown neighbors. It rotates exactly toward one
of those unknown cells even when moving along that heading would collide with
the wall. Translation then remains blocked until the sensor has completed that
exact pose once. The request sequence is based on the sensor controller's last
fully published completion rather than the SLAM-side counter, which may advance
slightly earlier during a concurrent scan. A three-second simulation-time
watchdog abandons an unmatched request and restores a movement-safe heading, so
a missed completion cannot immobilize the drone indefinitely.

If no local heading exposes a border, A* may reach the nearest nonsuppressed
border whose target is outside the breadcrumb suffix accumulated over the same
distance window, then uses the same one-scan wall-facing pose. Sensor-local
gain retains the refreshed frontier geometry; zero gain suppresses the
unchanged connected sampled component. Before the scan-only turn, the
controller records the travel heading.
It restores that heading when collision-safe or chooses the safe heading with
the smallest angular deviation. Any global-cache rebuild caused by the scan
uses this travel heading rather than the temporary sensing direction.
Stagnation uses sensor gain only, so sharing and collision evidence cannot hide
a locally unproductive loop.

### Homing

When combined confident occupied SLAM covers every exposed wall pixel,
`MissionControl` starts coordinated homing and records
`team_wall_mapping_complete`. It also starts coordinated homing at the
configured 30-pixel residual tolerance and records
`team_wall_mapping_tolerance_reached`; the absolute tolerance is capped at one
percent of the exposed-wall total. The UI displays 100% only for exact
coverage. Local border exhaustion starts an individual drone's homing after
pending shared or late SLAM changes receive one final local-frontier rebuild.
The global frontier cache remains ordinary-exploration guidance and does not
postpone homing. Homing uses the same A* service to reach `start_pos`. If a search
reaches the fixed expansion cap, the drone follows the best tagged frontier
segment and replans from its endpoint without treating the partial route as
arrival. The drone is marked done only at `start_pos`.

The A* adapter intentionally uses the simulator cave map. That physical
shortcut remains explicit and confined to escape/homing; ordinary wall and
unknown-boundary tracking stays local-SLAM-driven.
