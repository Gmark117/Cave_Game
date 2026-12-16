# Cave Game

Cave Game is a distributed-systems simulation built with Pygame. A team of
autonomous drones and one rover explores a procedurally generated cave while
coordinating through limited physical communication, local perception and
explicitly shared mission state. The design goal is realism through constraint:
agents do not start with an omniscient map, terrain is discovered incrementally,
sharing is event-driven, and the visualization consumes the same detached
snapshots the agents use.

## Quick start

Requires Python 3.11+ (verified on 3.12.10), `pip`, and a desktop environment
capable of running Pygame.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

Run the automated suite:

```bash
python -m unittest discover -s tests -v
```

## Current state

- The automated suite passes (656 tests in 62 files, verified 2026-12-16).
  Live-mission figures in the validation records are recorded measurements,
  not a re-verified baseline.
- Exploration is component-based: bootstrap scans and probes, a rover-owned
  frontier registry with lineage, token-fenced claims, drone-local DFS, and
  optional focused batching, highway advice and incidental pocket scans.
- Finite battery is **not implemented**: the runtime uses
  `UnlimitedEnergyPolicy`. Agreed rules and in-progress work are tracked in
  [docs/ROADMAP.md](docs/ROADMAP.md).

| Feature | Status | Notes |
|---|---|---|
| Terrain roughness map | Implemented | Available in the simulation flow |
| Known map visualization | Implemented | Per-agent and combined SLAM/terrain views |
| Distributed map sharing | Implemented | Drone pairs and physical rover rendezvous exchange terrain and SLAM |
| Frontier-component discovery and DFS | Implemented | Rover SLAM drives bounded scan/probe rounds and token-fenced component work |
| Rover docking | Implemented | Checked-in drones are carried with inactive movement and sensing until released or HOME completes them |
| Rover highway network | Implemented, shipped active | Rover-SLAM corridor backbone, physical publication, bounded return advice, grey overlay |
| Incidental Scan | Implemented, shipped active | Bounded drone-local pocket scans during eligible transit |
| Focused Frontier Batching | Implemented, shipped active | Focused-phase multi-component claims, spatial leases and atomic batch reports |
| Battery management | Contract implemented | Unlimited runtime policy; finite energy work in progress (`BAT-*`) |
| Search & Rescue mission logic | Planned | Objective exists in the UI; starting it fails fast |
| POI and path sharing | Planned | POI model exists; runtime integration is deferred |
| Drift modeling | Planned | Not implemented |

## Documentation map

Start at [docs/README.md](docs/README.md) for the full index with document type
and status labels.

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — runtime topology, ownership,
  exploration policy, coordination protocol, navigation and rendering.
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md) — settings files and
  precedence, every field's default and shipped value, legacy keys.
- [docs/TESTING.md](docs/TESTING.md) — test ownership, how to run checks, manual
  smoke checklist and intentional gaps.
- [docs/BASELINE.md](docs/BASELINE.md) — the last verified snapshot: date,
  environment, suite result, shipped settings, asset hashes, what was not
  re-verified.
- [docs/ROADMAP.md](docs/ROADMAP.md) — in-progress, agreed, pending, planned
  work and open code-level findings.
- [docs/decisions/BATTERY.md](docs/decisions/BATTERY.md) — agreed finite-energy
  rules; [docs/decisions/ROVER_RECOVERY_PROPOSAL.md](docs/decisions/ROVER_RECOVERY_PROPOSAL.md)
  — pending rover recovery proposal.
- [docs/validation/](docs/validation/) — dated validation evidence.
- [docs/history/](docs/history/) — superseded designs and rollout protocols.

## Controls

Menus: `Up`/`Down` move, `Left`/`Right` change a selector or slider, `Enter`
confirms or starts, `0-9` edits the seed, `Backspace` goes back (or deletes a
seed digit).

Simulation menu settings: Objective (`Exploration` or `Search and Rescue` —
the latter is not implemented), Cave size (`Small`/`Medium`/`Large`), Seed, and
Drones (3–8).

In a running mission: use a drone or rover tab's `T` button to select that
agent's own map; the LIDAR button switches between occupancy SLAM and terrain
knowledge. `P`/`V` toggle per-agent paths and vision (the rover's `P` toggles
the highway overlay). Mission buttons stop, restart, pause/play, toggle music,
or exit. PAUSE parks every worker at a safe checkpoint and freezes the timer.

## Project layout

| Path | Role |
|---|---|
| `main.py`, `game.py` | Entry point, window, menu and mission transitions |
| `contracts.py` | Dependency bundles and protocols passed to collaborators |
| `config/`, `GameConfig/` | Frozen typed settings, committed defaults and local overrides |
| `mission/` | Composition root, lifecycle, coordination, energy contracts, rendezvous, tracing |
| `agents/` | Drone/rover state, movement controller, component DFS helpers, factory |
| `mapping/` | SLAM and terrain stores, sensing, sharing, frontier registry, sectors |
| `navigation/` | Shared-memory A*, weighted search, highway backbone, local routes, quote model |
| `generation/` | Multiprocessing cave carving, post-processing, roughness, artifact writer |
| `rendering/`, `ui/` | Frame composition, SLAM/highway/component views, menu and control center |
| `asset_config/` | Display, colour, path, media and map-generation constants |
| `tools/` | Offline trace analysis, highway benchmark, return-quote validation |
| `tests/` | `unittest` suite (no window or real cave generation required) |

Cave generation always produces a 1615×1010 raster; the size presets change
worm step/strength/life. With the shipped INI, trace logging is enabled under
`logs/` (ignored). The four tracked files in `Assets/Map/` are generated
snapshots and must be preserved.

## Troubleshooting

- If dependency installation fails, upgrade `pip` first and retry.
- If Pygame audio initialization fails, check that the system audio device is
  available and not locked by another application.
- If `cv2` fails to import, reinstall OpenCV:
  `python -m pip install --force-reinstall opencv-python`.

## License

See `LICENSE`.

## Notes

- This repository is under active development.
- Some modules contain extension points for planned mission logic.
