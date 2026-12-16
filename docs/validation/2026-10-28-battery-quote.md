# Isolated return quotation validation, 2026-10-28

Type: evidence · Status: historical record · Date: 2026-10-28 · Last reviewed: 2026-12-16

Status note (2026-12-16): the recovered navigation/shared-target edits and this
validation were committed in `adae24d` ("Implement weighted route search and
validation tests", 2026-11-28); HEAD is no longer `80ac23b`.

This step validates route quotations against deterministic controller execution.
It adds no runtime batteries, energy gates, recovery lifecycle or area policy.

## What was executed

`navigation/return_quote.py` admits complete dense routes only after checking
the endpoints, every cell's current drone-local FREE/confidence support, and
both supporting cells at diagonal corners. It prices the exact path, initial
heading, heading changes, one movement wait per nonzero edge, sensor pose bound
and a separate bounded waiting allowance. Graph `cost` is never used as Wh.
An old quote's path is revalidated and repriced against the supplied current
context; its cached Wh value is never reused. A complete candidate replaces the
incumbent only if it is cheaper in Wh. Equal candidates retain the incumbent.

`tools/validate_return_quotes.py` constructs a real `Drone`, runs its existing
`_follow_path`, and calls the real sensor controller at deterministic ticks.
It observes `move_to` positions/headings, completed `sensor_scan` events and
the existing pause-aware `SimulationClock`. It computes expenditure from those
observed events independently of the quote. No mission loop, worker threads,
runtime battery accounts, window display or settings persistence is started.

The rates are the agreed archived rates, read from the ZIP for comparison:
10x acceleration, 0.05 m/px, 40 W airborne, 3.6 J/m movement, 1.8 J/90 degrees,
0.3 J per actual vision scan. The new immutable rates contain no energy policy.

Reproduce the evidence with:

```powershell
python tools/validate_return_quotes.py --output logs/battery_quote_validation_20261028/controller_replay.json
python -m unittest discover -s tests -p test_return_quote_validation.py -q
python -m unittest discover -s tests -q
```

## Results

Eighteen controller replays compare highway, known-safe breadcrumb and local
routes on identical detached beliefs, with a translated origin `(10, 20)`.
The corridor has an occupied barrier requiring a real detour; its highway route
includes graph edges and access connectors at both ends. Sensor cadences are
240, 60 and 15 Hz; movement cadence is 60 nonzero waypoints per simulated second.
These are isolated scheduling fixtures, not measured mission FPS.

| Geometry / route | Distance px | Rotation degrees | Projected Wh | Observed Wh at 15 Hz sensors |
| --- | ---: | ---: | ---: | ---: |
| Open / highway | 60.000 | 180 | 0.201944444 | 0.164444444 |
| Open / breadcrumb | 140.000 | 270 | 0.461759259 | 0.374259259 |
| Open / local | 60.000 | 180 | 0.201944444 | 0.164444444 |
| Detour / highway | 112.853 | 2745 | 0.446056037 | 0.391056037 |
| Detour / breadcrumb | 140.000 | 270 | 0.461759259 | 0.374259259 |
| Detour / local | 95.782 | 765 | 0.287242725 | 0.241409391 |

At 60 and 240 Hz sensors, every visited pose scans and projected/observed costs
agree within `1.2e-15 Wh` floating-point roundoff. At 15 Hz some poses are skipped,
so the scan allowance makes the quote conservative. The open comparison retains
the highway on a tie; the detour comparison selects the cheaper complete local
route. Returned graph polylines may depend on the installed skeletonization
implementation; the replay verifies the actual returned polyline each time.

Twenty-two new tests also cover:

- Reverse routing and initial-heading wraparound, diagonal cadence, repeated
  waypoints and a zero-distance return.
- A shorter zigzag that costs more Wh and cannot displace a valid incumbent.
- An absent shortcut, actual time/expansion budget expiry and partial/stale/
  unavailable advice, with a valid incumbent retained and executable.
- Changed occupancy/confidence, unknown cells, strict corners, invalid endpoints,
  changed pose/rendezvous, heading/cadence/rate changes and incomplete routes.
- A real sharing wait of three simulated seconds: it costs **0.333333333 Wh**
  extra, without additional static-pose scans. Omitting that allowance underquotes.
- A 120-second wall-clock pause using the real pause-aware clock: no additional
  modeled elapsed drain. No charging accounting exists in this step.
- An early physical-contact stop: partial expenditure is below the full quote,
  but subsequent movement needs fresh endpoint and route evidence.

Verification on this checkout: all **656 tests** pass (634 recovered + 22 new),
compilation and whitespace checks pass. SHA-256 comparisons preserve all 14
protected archive/map/local-INI files and all 16 recovered source/test files.
The manifests and controller replay JSON are in the ignored directory
`logs/battery_quote_validation_20261028/`. Status note (2026-12-16): committed
in `adae24d`; the ignored `logs/` directory is not part of the checkout.

## Conditions and remaining limits

The quote is an upper bound on the cheapest **modeled admissible alternative**
because it prices one complete executable route. It does not establish global
Wh optimality. The local search still optimizes distance and merely supplies
a candidate; pruning alternatives using the incumbent's distance would miss
potentially longer routes with fewer expensive turns.

The deterministic expenditure bound holds under these explicit assumptions:

1. Execution uses exactly the quoted dense polyline and initial heading. Sparse
   breadcrumbs must first become a dense candidate, then be priced **and executed
   as that candidate**. Densifying changes cadence and possibly turns; the quote
   cannot be attached to the original sparse execution.
2. Each nonzero edge takes the quoted wait. Diagonals wait once, not sqrt(2)
   times. Computation, scheduling overruns, contention, sharing and docking/report
   dwell beyond that duration must be separately budgeted and settled using the
   actual pause-aware clock. This step does not bound live scheduling overhead.
3. Perfect localization and no extra scan/reorientation overlay during the return
   imply at most one vision scan per consecutive pose, including the initial pose.
   Static ticks do not rescan. Additional heading changes, localizer drift or
   intermediate exploration need repricing. `SlamConfig.scan_interval` throttles
   terrain sampling, not vision scans; it is not a vision energy bound.
4. Current endpoint/pose and local occupancy/confidence remain compatible. A
   detached snapshot's version identifies the belief used, but is not permission
   to ignore newer local changes. Revalidate before execution and relevant actions.
   An incomplete or invalid replacement never establishes battery insufficiency.
5. Returning to a remembered endpoint is distinct from physical report acceptance
   and docking. A changed endpoint or interrupted return needs fresh evidence and
   a new quotation, with report tokens and ownership retained.

The current runtime highway validator only rejects confidently occupied cells;
it does not require every cell to be locally known FREE. The isolated quotation
deliberately requires the stronger local support specified for this rebuild.
Existing unlimited-energy behavior is unchanged. Sparse breadcrumb integration,
bounded live validation cost and retaining an executable quote in the runtime
return executor still need implementation and verification in a later step.

The archived model's `max(distance, steps)` duration is conservative for dense
diagonals but does not match the executor's actual per-waypoint wait. Its
`steps + 1` scan allowance is supported for the fixed-pose assumptions above;
it cannot cover arbitrary extra reorientations or unbounded waiting.

Keep the 16 Wh launch floor and projected return + 4 Wh margin. This evidence
does not justify reducing the margin. It also does not validate live energy
debits, charging, asynchronous route changes, mission completion, FPS or rover
home-route expenditure. No full live mission was run.

The separate [rover recovery proposal](../decisions/ROVER_RECOVERY_PROPOSAL.md)
makes the remaining budgeting choices concrete for review before runtime
integration.
