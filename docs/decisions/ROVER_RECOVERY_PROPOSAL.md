# Rover collection and home budget: proposal for approval

Type: decision (proposal) · Status: **pending approval — not agreed settings,
not implemented** · Proposed: 2026-10-28 · Last reviewed: 2026-12-16

Proposed 2026-10-28; **not agreed or implemented**. The
[rebuild spec](BATTERY.md) remains the source of agreed policy.
[Drone quotation evidence](../validation/2026-10-28-battery-quote.md) is isolated
controller validation; rover quotes and this recovery lifecycle still need
their own tests. Decision tracking: `BAT-4` in [ROADMAP](../ROADMAP.md).

## Collection commitment

A finite rover collection allowance cannot guarantee completion if an airborne
drone may explore or wait indefinitely. Open DFS currently has no finite sortie
deadline, and universal ACK/report acceptance has no guaranteed completion time.
An arbitrary fixed Wh threshold cannot fill that gap.

For the first finite-energy version, propose these explicit allowances, all in
**pause-aware simulated seconds**, with the existing 10x energy acceleration:

| Item | Proposed bound | Purpose |
| --- | ---: | --- |
| Airborne sortie | 60 s from physical launch | Bounds remaining work plus complete return to a physically learned endpoint |
| Physical report/dock handling | 3 s per outstanding drone | Conservative serial allowance beyond return arrival; includes the existing 0.75 s sharing pause |
| Home planning/execution overhead | 15 s total | Covers bounded planning, worker and home-departure handling beyond route cadence |
| Fixed rover safety margin | 27 Wh | Initial 10% margin, added to full modeled recovery costs |
| Maximum budget checkpoint gap | 1 s | Limits additional idle/charging expenditure between decisions |

The 60/3/15-second allowances are proposed engineering limits, not measurements
or proven upper bounds from a live mission. Keep them visible in diagnostics.
They must not silently grow on retries or contacts. Their expiry is handled
explicitly below; it never fabricates a report, dock, ACK or successful return.

Agree the sortie deadline and endpoint epoch during physical launch contact.
The drone admits the next bounded action only if its complete action/tour and
return-time bound fit before that deadline, as well as passing the agreed Wh
checks. For focused batches, keep the existing 45 s service cap and fund the
whole authorized tour plus return; require that to fit the sortie deadline.
This adds a finite sortie commitment and needs approval. It does not change
the 16 Wh launch floor, return + 4 Wh protection, or charge toward task-specific
targets. A locally required energy return or the sortie deadline can stop work
without a remote recall message.

The rover derives each airborne deadline from its own physical issue ledger.
It may not inspect a remote drone's current pose, SLAM, battery or search state
to make a quote. Any endpoint transition must preserve confirmed endpoints,
physical announcement, universal ACK and departure evidence. An unacknowledged
proposal cannot become a presumed collection location.

On recovery entry, issue no new exploration work or launches. If stationary,
collect at the current confirmed endpoint. If already traveling, finish only
the previously acknowledged and funded transit to its confirmed next endpoint;
include the entire remaining transit in protection. Preserve any valid physical
report stop. Do not invent a new chase route toward an unseen drone. Ordinary
movement must always protect completion of the current endpoint commitment.

## Protected recovery energy

Let `D_i` be the physically agreed sortie deadline for each airborne drone.
Let `N_pending` count drones with a physical report/dock still outstanding;
include an already present drone whose tokened report is not yet accepted.
Using the rover's current clock, set:

```text
T_collection = max(0, max_i(D_i - now)) + 3 * N_pending

R = Q_committed_transit + Q_home_from_collection_endpoint
    + (10 * 30 / 3600) * (T_collection + 15)
    + 27 Wh
```

The maximum over no airborne deadlines is zero. Parallel drone returns use the
maximum remaining deadline; serial closure allowance uses the sum. The 15 s is
a single allowance over the recovery, not a fresh allowance after every replan.
On entering recovery, fix the absolute collection/closure and overhead deadlines.
Consume the allowances using actual elapsed time; do not extend them on retry.
Before recovery starts, re-evaluate a prospective new launch with its additional
60 s deadline and report allowance, not just the current smaller reserve.

`Q_committed_transit` is zero at a confirmed stop. Both route terms include their
own movement, turns and travel-time idle drain, so the extra time term covers
waiting/handling/overhead only. Initially reserve the full waiting allowance
in addition to transit duration to avoid relying on overlap. The home route
begins with the heading after transit, or the current heading at a stop.

Quote home from the mission's recorded start using **rover-local** occupancy,
clearance and terrain-supported complete routes. A drone highway or a global
cave path is not rover route authority. Terrain weights select a traversable
route; they are not Wh. For the agreed rover model, actual distance/turns and
elapsed time determine energy, with no new terrain-energy multiplier.

The existing rover worker waits `1/15 s` per iteration. Its `speed_factor = 4`
does not set that cadence. For `n` nonzero route steps, distance `d` pixels and
total heading change `theta` degrees, the proposed route-only quotation is:

```text
Q_rover = (10 / 3600) *
          (100 * 0.05 * d + 10 * theta / 90 + 30 * n / 15)
```

The 15 s overhead covers other worker iterations and delays only while they
remain within that explicit bound. Validate this model through actual rover
execution before claiming conservative rover quotations. A cheaper candidate
may replace a complete retained home route only after current local validation
and Wh repricing. Incomplete searches leave the valid incumbent usable.

Example: a 1,000-step cardinal home route with no heading change costs
`19.444444 Wh`. With three newly airborne drones, collection allowance is
`60 + 3*3 = 69 s`, costing `5.75 Wh` of rover idle drain. Adding 15 s overhead
(`1.25 Wh`) and the 27 Wh margin protects **53.444444 Wh**, before any committed
transit. This explains why the former standalone 27 Wh threshold is insufficient.

## Early trigger, charging and uncertainty

At 10x, rover idle consumes `0.083333333 Wh/s`. Three simultaneous 18 W stored
charging channels at 90% efficiency draw another `0.166666667 Wh/s`. A 1 s guard
is therefore **0.25 Wh** with all three channels active; for a different team
size, use `(10/3600) * (30 + 18*N_docked/0.9)` for that second.

Before each launch, exploration move, endpoint proposal/departure or charging
chunk, require its prospective post-action balance to cover the recomputed
complete recovery budget plus this guard. Include that action's time and
transfer costs once. Start collection when the inequality would fail, and
also check it at least once per simulated second. The guard covers intervening
idle/charging only; it is not permission for an unpriced movement or scan.

Only physically docked drones receive charge, including while carried. Fund
all simultaneous channels from the same available balance above protection;
reserve the next chunk's idle drain as well as transfer losses. Charging may
stop at the protected floor and must not spend the recovery margin. No external
replenishment is assumed. Recovery needs no drone propulsion while carried.

For a missing/incomplete home quote, stop adding discretionary commitments,
retain any current validated complete home incumbent, and continue bounded
planning within the reserved time. At launch/staging, absence of complete
recovery evidence means defer, not an energy-insufficiency finding. Reversing
a traveled rover breadcrumb still needs current rover clearance and terrain
validation; it cannot automatically certify home reachability.

A deadline is a limit on the claimed budget guarantee. If a sortie deadline is
missed, stop exploration/charging, show the overdue drone and keep collection
open within the remaining funded closure/overhead allowance. A late valid report
can still close through the normal physical/tokened path. If that allowance
expires or the protected route/margin would be consumed, present a terminal
specific failure and stop further autonomous expenditure. Keep unrecovered
ownership/reports recorded. Do not return without the missing drone or claim
that a timeout satisfied universal ACK. Unexpectedly blocked home geometry is
an explicit inability-to-return outcome if no complete replacement is obtained
within the funded planning allowance; budget expiry alone proves no route defect.

## Lifecycle and bottom control-center message

The recovery state must be separate from the exploration outcome. Exploration
closure alone must not trigger the current lifecycle's final pause: collection
and then the physical trip home still need to execute.

| State / outcome | Example bottom message |
| --- | --- |
| Temporary planning | `Recovery route planning - holding at confirmed stop` |
| Collection | `Collecting drones: 2/3 docked; 1 physical report pending` |
| Home transit | `Returning to start: 3/3 docked; reports closed` |
| Complete exploration and home arrival | Green: `Mission complete - team home` |
| Energy cutoff, team safely home | `Energy limited - team home; exploration incomplete` |
| Collection could not close | `Recovery failed - drone 2 unrecovered` or `physical report pending` |
| Home recovery cannot be funded | `Recovery failed - insufficient energy for home route` |
| No executable home evidence in funded time | `Recovery failed - no validated home route within recovery budget` |

Home departure requires every drone physically docked, all outstanding tokened
reports normally accepted/closed and universal ACK for that movement. Green
success additionally requires exploration closure and actual rover/team arrival
at the original start. A planning/charging wait is a transient state, not a
terminal inability to explore. Stop/failure must not use successful teardown
as evidence of physical recovery.

## Implementation gates after approval

1. Validate rover route costs against deterministic real movement, including
   retained searches, clearance/terrain changes, carried drones, announcement
   and worker delays. Add isolated budget/deadline simulations for the equations.
2. Rebuild accounting and pause-aware physical drain/charging in small steps,
   energy disabled by default, without area/staggering/task-based charge changes.
3. Integrate drone return-quote retention and exact route execution, then the
   approved sortie commitments, rover budget/lifecycle and visible outcomes.
4. Test asynchronous report/ACK/rendezvous and timeout failures before asking the
   user to run matched live missions. Suite success cannot establish live benefit.

Approval must cover the new finite sortie commitment and the proposed collection,
overhead, margin and trigger values. If a 60 s commitment is unwanted, a different
finite collection contract is needed; existing open DFS cannot provide a proven
fixed collection allowance by itself.
