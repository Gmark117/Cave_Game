# Verified Baseline Snapshot

Type: reference (verified snapshot) · Status: current · Verified on: 2026-12-16

This is the single record of what was actually checked on the date above. It
contains no forward-looking items (see [ROADMAP](ROADMAP.md)) and no evidence
bodies (see `validation/`). Edit it only after re-running the checks; every
edit updates `Verified on` and the commit reference.

## Code and documentation state

- Latest code-bearing commit: `adae24d` "Implement weighted route search and
  validation tests" (2026-11-28).
- Documentation restructured in `b55a5dc` (2026-12-16); this snapshot adds only
  documentation.
- Working tree clean; no local INI files present (`GameConfig/` contains only
  `options.default.ini` and `simulation.default.ini`); no `logs/` directory.

## Environment

| Component | Version |
|---|---|
| Python | 3.12.10 |
| pygame | 2.6.1 (SDL 2.28.4) |
| numpy | 2.5.4 |
| opencv-python (`cv2`) | 5.0.0 |
| scikit-image | 0.26.0 |
| scipy | 1.18.1 |

## Checks run

| Check | Command | Result |
|---|---|---|
| Automated suite | `python -m unittest discover -s tests -q` | **656 tests, OK**, 6.870 s, exit code 0 |
| Test inventory | 62 `tests/test_*.py` files; `def test_` count | 656 |
| Bytecode compilation | `python -m compileall -q .` | exit code 0 |
| Relative links | Ad-hoc scan of `README.md`, `AGENTS.md`, `docs/**/*.md` | 0 broken |
| Whitespace | `git diff --check` | clean |

The suite prints `MapGenerator worker 1 exited with code 2` on stderr; this is
the intentional crash-detection test in `tests/test_mapgen_helpers.py`. The
test result is `OK` and the process exit code is 0.

## Shipped configuration in effect

From `GameConfig/simulation.default.ini` (no local overrides present):

- `[MISSION]`: objective `Exploration`, cave size `Medium`, seed `19`, drones
  `3`, wall completion tolerance `30` px.
- `[SLAM]`: `scan_interval = 0.25`, `scan_rays = 60`, `point_cloud_max_points = 6000`.
- `[HIGHWAY] mode = active`, `[INCIDENTAL_SCAN] mode = active`,
  `[FOCUSED_FRONTIER_BATCH] mode = active` (dataclass constructors keep all
  three `off`).
- `[TRACE] enabled = true`, `directory = logs`, `frame_interval = 1.0`.
- Runtime energy policy is `UnlimitedEnergyPolicy`; finite drain/charging is
  not implemented.

## Tracked map artifacts

SHA-256 recomputed 2026-12-16; all four match the values recorded in the
2026-10-09 cleanup audit.

| File under `Assets/Map/` | SHA-256 |
|---|---|
| `floor.png` | `8F150BC1B838F91EEC2B8E9132E1E9830ED4AF49E1897AAED1ECC08CA91BC45E` |
| `map.png` | `7CA1AF8F6B5F43FA8F6F9E8D6EF77EA1EE74880EE9F8856E811A245382A36CE1` |
| `map_matrix.txt` | `CDED49279DDC06CF3A1626213429F616116F6D3E8CE1CD510DF406775854BE6C` |
| `walls.png` | `E675B56895AA77E3E84A0AA7AE262334E8A4798F2B93E79A65EB5C10F6FCB875` |

## Not verified on this date

- No live mission was run. Mission-duration, FPS and coverage figures in the
  validation records (for example exploration 345.71 s / 97.62% coverage in the
  2026-10-09 audit) are recorded measurements and were not re-verified.
- No manual visual smoke run of the Pygame window, audio or control-center
  layout was performed.
- The ignored archive and logs referenced by older documents
  (`logs/battery_restart_20261028/`, `logs/battery_quote_validation_20261028/`)
  are not present in this checkout.
