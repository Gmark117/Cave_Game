# AGENTS.md — Cave Game

Orientation for AI coding agents working in this repository. Follow it together
with the user's current request. Dates and hashes are point-in-time; verify
state with `git status` and the test suite before relying on them.

## Project

Python 3.12 / Pygame simulation of distributed cave exploration: 1 rover and
3–8 drones, local occupancy SLAM, physical proximity/LOS sharing, rover-owned
frontier coordination with drone-local DFS, optional highway advice and
focused frontier batching. Entry point `main.py` → `game.py` →
`mission/control.py` (composition root). Current architecture reference:
`docs/ARCHITECTURE.md`; settings: `docs/CONFIGURATION.md`; next steps and open
findings: `docs/ROADMAP.md`.

## Commands

```bash
python -m pip install -r requirements.txt      # runtime deps
python main.py                                  # run game (manual)
python -m unittest discover -s tests -v         # full suite (~7 s, 656 tests on 2026-12-16)
python -m unittest tests.test_<module> -v       # focused suite
python -m compileall -q .                       # syntax check
python tools/analyze_runtime_trace.py <trace.jsonl>
```

- Do not start full live missions on your own initiative. They generate map
  assets, run concurrently/asynchronously, and are the user's manual evidence
  runs (`docs/TESTING.md`).
- Tests must never write into `Assets/Map/` or `GameConfig/`. Use temporary
  directories or patch `MapArtifactWriter` / the settings repository. The four
  tracked files in `Assets/Map/` and both `*.default.ini` are preserved.
- `logs/` and `GameConfig/*.local.ini` are ignored runtime output; do not
  commit them and do not assume they exist in a fresh checkout.

## Invariants to preserve

Changes to exploration, coordination or navigation must keep these boundaries
(see `docs/ARCHITECTURE.md` for detail and tests listed in `docs/TESTING.md`):

- **Distributed knowledge.** Agent decisions use only that agent's local SLAM,
  terrain, directive and physically learned endpoint. Mission-global terrain
  and displayed floor coverage are telemetry/UI only. No agent reads the rover
  registry/graph, a peer's live position, or the simulator truth map (the truth
  map is allowed only for collision checks, sensing simulation, communication
  LOS, and drone A* escape/homing).
- **Sharing is the only transfer path.** Proximity + LOS; rover exchange only
  at verified physical contact. Derived frontier coordinates are never shared.
- **Components, claims and lineage.** `ClaimLease` tokens are monotonic and
  token-fenced; reports are accepted at most once by `report_id`; claims never
  own territory and never restrict transit. Lineage blockers protect children
  of live parent claims. The drone computes exact A* routes; directives carry
  no route.
- **Physical reports, docking and rendezvous.** Docking requires verified
  physical contact; docked drones do not move, rotate, plan, DFS or sense
  independently; HOME completes while docked. Report stops reserve the rover;
  universal ACK gates rover departure; team quiescence requires every waiting
  drone docked/checked in and no outstanding work or discovery round.
- **Phases and optional modes.** Exploration phases are monotonic; radial
  probing is bootstrap-only. HIGHWAY, INCIDENTAL_SCAN and
  FOCUSED_FRONTIER_BATCH ship `active` in `GameConfig/simulation.default.ini`
  while their dataclass constructors stay `off`. `observe` modes must not
  change motion, claims, leases, directives or RNG state. Focused batching runs
  only in the registry focused phase; a batch report is preflighted as a whole
  and committed once; provisional observations may retire only work created by
  that reconciliation.
- **Budget and fallback rules.** Keep the documented time/expansion/query
  limits and route fallbacks (highway → local alternative → segmented A* →
  breadcrumb where currently implemented). An incomplete search or budget
  status must not justify battery insufficiency, unreachability or assignment.
- **Energy boundary.** Runtime currently uses `UnlimitedEnergyPolicy` and
  `EnergyState(..., unlimited=True)`. Finite battery work (`BAT-*`,
  `FFB-*` in `docs/ROADMAP.md`) must go through `mission/energy.py` hooks,
  `FrontierTaskCoordinator` assignment/batch checks, and the drone movement
  return checkpoints/suspensions. Do not bypass those seams or invent
  different units silently.
- **Clean boundaries.** `MissionControl` is the composition root; collaborators
  receive dependency bundles from `contracts.py`. Renderers consume detached
  snapshots and never mutate simulation state; the control-center renderer
  owns layout and hit geometry.
- **Legacy surfaces.** `mapping/exploration_sectors.py`, the tiled highway
  builder and the legacy movement primitives remain for characterization
  tests and offline comparison; production is gated to the component policy.
  Preserve legacy config/trace compatibility listed in `CONFIGURATION.md`.

## Tests and documentation

- Tests live in `tests/`, named after the module or subsystem, using
  `unittest`. For behavior changes add focused tests; for refactors add
  characterization coverage first; avoid real sleeps and full cave generation
  in automated tests.
- Documentation rules: every doc has a `Type`/`Status` header; start at
  `docs/README.md`. `docs/validation/` holds dated, immutable evidence records —
  do not rewrite measured numbers. Update `docs/ROADMAP.md` when an item
  changes status. `docs/BASELINE.md` is the last verified snapshot: edit it
  only after re-running the listed checks, and always update its verified date
  and commit. Keep relative links valid; there is no docs checker script.
- Session handoffs are kept outside this repository (global agent rules); do
  not add handoff files here.

## Git

- Make scoped commits; never push. Do not commit unrelated work-in-progress,
  ignored/local config files, generated maps or logs. Check `git status` first.
