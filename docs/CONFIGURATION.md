# Configuration Reference

Type: reference · Status: current · Last reviewed: 2026-12-16

This page is the single reference for runtime settings: where they live, how
they are loaded and saved, every field with its constructor default and shipped
value, and the keys that remain only for compatibility. Behavioral
descriptions belong in [ARCHITECTURE](ARCHITECTURE.md).

## 1. Files and ownership

| File | Committed | Purpose |
|---|---|---|
| `GameConfig/simulation.default.ini` | yes | Shipped simulation settings |
| `GameConfig/options.default.ini` | yes | Shipped audio options |
| `GameConfig/simulation.local.ini` | no (ignored) | User simulation settings written by the menu |
| `GameConfig/options.local.ini` | no (ignored) | User audio options |
| `GameConfig/simulation.ini`, `GameConfig/options.ini` | no (ignored) | Legacy names; readable, not written |

`Assets/Map/` holds generated cave artifacts. The four current files are tracked
in Git even though `Assets/Map/*.png` and `Assets/Map/*.txt` are ignored, so
new generated files are not added automatically. Tests must not write to
`Assets/Map/` or `GameConfig/`; use temporary directories or patched writers.

## 2. Load precedence

**Simulation (`ui/menu/settings_repository.py`)** — first existing file wins:

1. `simulation.local.ini` if it exists;
2. otherwise `simulation.default.ini`.

There is no merge between the two. A missing or malformed section falls back as
a whole to the supplied typed default (`SimulationConfig()`), independently of
other sections. Sections are read into the frozen dataclasses in
`config/simulation_config.py`; types come from dataclass annotations.

**Audio** — `options.default.ini` and `options.local.ini` are read as an
ordered list, so local keys override default keys per key and missing local
keys inherit the shipped value. Hard-coded fallbacks: volume `100`, music `on`,
button `on`. Saving always writes only `options.local.ini`.

## 3. Save behavior

- **Simulation** is saved only when Start Mission is pressed with a non-empty
  seed field. The menu writes human-readable labels (objective name, map-size
  label) and only the live schema; retired sections/keys are dropped.
- **Audio** is saved when leaving the audio screen with Backspace, and whenever
  music is toggled (including the in-mission music button). Volume changes are
  applied live but persist only on the audio-screen save.
- A saved simulation seed of `0` is treated as unset on load and replaced by
  the default seed for the selected cave size (`GameOptions.SEED_DEFAULTS`:
  Small `5`, Medium `19`, Large `837`).
- A partial local simulation file is **not** overlaid on the shipped defaults;
  omitted sections revert to dataclass defaults (which keep HIGHWAY,
  INCIDENTAL_SCAN and FOCUSED_FRONTIER_BATCH `off`).

## 4. Simulation settings

"Default" is the dataclass constructor value in `config/simulation_config.py`.
"Shipped" is the committed `GameConfig/simulation.default.ini` value.

### `[MISSION]` — `MissionConfig`

| Key (INI) | Field | Default | Shipped |
|---|---|---|---|
| `objective` | `objective` | `0` (`Exploration`; index into `GameOptions.MISSION`) | `Exploration` |
| `map_dimension` | `map_dim` | `"MEDIUM"` | `Medium` |
| `seed` | `seed` | `0` | `19` |
| `drones` | `num_drones` | `3` | `3` |
| `wall_completion_tolerance_pixels` | `wall_completion_tolerance_pixels` | `30` | `30` |

Notes: `objective` accepts a label or number; `map_dim` is normalized to
uppercase. `map_dim` selects worm presets only — the raster is always
`Display.FULL_W - Display.LEGEND_WIDTH` × `Display.FULL_H` (1615×1010). Only
`Exploration` is implemented; `Search and Rescue` raises `NotImplementedError`
at mission start.

### `[SLAM]` — `SlamConfig`

| Key | Field | Default | Shipped |
|---|---|---|---|
| `scan_interval` | `scan_interval` | `0.25` | `0.25` |
| `scan_rays` | `scan_rays` | `60` | `60` |
| `point_cloud_max_points` | `point_cloud_max_points` | `6000` | `6000` |

`scan_interval` gates terrain sampling, not vision scans: an unchanged
position/heading is not rescanned at all.

### `[SHARING]` — `SharingConfig`

| Key | Field | Default | Shipped |
|---|---|---|---|
| `drone_interval` | `drone_interval` | `0.5` | `0.5` |
| `pair_cooldown` | `pair_cooldown` | `1.2` | `1.2` |
| `rover_interval` | `rover_interval` | `0.5` | `0.5` |
| `compare_stride` | `compare_stride` | `8` | `8` |
| `min_new_info_ratio` | `min_new_info_ratio` | `0.04` | `0.04` |
| `min_overlap_diff_ratio` | `min_overlap_diff_ratio` | `0.18` | `0.18` |
| `min_roughness_delta` | `min_roughness_delta` | `0.12` | `0.12` |

### `[FRONTIER]` — `FrontierConfig`

| Key | Field | Default | Shipped |
|---|---|---|---|
| `confidence_threshold` | `confidence_threshold` | `0.6` | `0.6` |
| `stride` | `stride` | `4` | `4` |
| `rebuild_cooldown` | `rebuild_cooldown` | `0.25` | `0.25` |
| `minimum_cluster_cells` | `minimum_cluster_cells` | `12` | `12` |
| `minimum_unknown_support_cells` | `minimum_unknown_support_cells` | `64` | `64` |
| `distance_band` | `distance_band` | `16.0` | `16.0` |
| `wall_continuation_weight` | `wall_continuation_weight` | `2.0` | `2.0` |
| `cluster_size_weight` | `cluster_size_weight` | `2.0` | `2.0` |
| `cluster_proximity_weight` | `cluster_proximity_weight` | `1.0` | `1.0` |
| `global_cell_size` | `global_cell_size` | `32` | `32` |
| `global_refresh_interval` | `global_refresh_interval` | `2.0` | `2.0` |
| `global_ownership_weight` | `global_ownership_weight` | `2.0` | `2.0` |
| `maximum_path_circuity` | `maximum_path_circuity` | `4.0` | `4.0` |

### `[EXPLORATION]` — `ExplorationConfig`

| Key | Field | Default | Shipped |
|---|---|---|---|
| `policy` | `policy` | `"random"` | `random` |
| `stagnation_distance` | `stagnation_distance` | `120.0` | `120.0` |
| `stagnation_min_sensor_cells_per_px` | `stagnation_min_sensor_cells_per_px` | `0.5` | `0.5` |
| `wall_direction_bias` | `wall_direction_bias` | `4.0` | `4.0` |
| `unexplored_direction_bias` | `unexplored_direction_bias` | `2.0` | `2.0` |
| `separation_direction_bias` | `separation_direction_bias` | `1.5` | `1.5` |
| `coverage_memory_cell_size` | `coverage_memory_cell_size` | `32` | `32` |
| `coverage_memory_decay_seconds` | `coverage_memory_decay_seconds` | `180.0` | `180.0` |
| `coverage_visit_weight` | `coverage_visit_weight` | `1.5` | `1.5` |
| `coverage_edge_weight` | `coverage_edge_weight` | `2.0` | `2.0` |

`policy` accepts `random`, `wall_region`, `mcts`, or `frontier`, and is
normalized to `random` in `__post_init__`. Production exploration is driven by
the component coordinator; these heading-bias settings remain the policy
surface for the legacy primitives.

### `[INCIDENTAL_SCAN]` — `IncidentalScanConfig`

| Key | Field | Default | Shipped |
|---|---|---|---|
| `mode` | `mode` | `off` | `active` |
| `maximum_attempts_per_directive` | `maximum_attempts_per_directive` | `2` | `2` |
| `maximum_wait_seconds_per_directive` | `maximum_wait_seconds_per_directive` | `6.0` | `6.0` |
| `attempt_timeout_seconds` | `attempt_timeout_seconds` | `3.0` | `3.0` |
| `maximum_rotation_degrees_per_directive` | `maximum_rotation_degrees_per_directive` | `180.0` | `180.0` |
| `distance_cooldown_sensor_ranges` | `distance_cooldown_sensor_ranges` | `1.0` | `1.0` |
| `sample_spacing_sensor_ranges` | `sample_spacing_sensor_ranges` | `0.5` | `0.5` |

Valid modes: `off`, `observe`, `active`.

### `[HIGHWAY]` — `HighwayConfig`

| Key | Field | Default | Shipped | Notes |
|---|---|---|---|---|
| `mode` | `mode` | `off` | `active` | `off` / `observe` / `active` |
| `macro_cell_size` | `macro_cell_size` | `32` | `32` | Legacy; unused by the corridor builder |
| `minimum_version_delta` | `minimum_version_delta` | `1` | `1` | Legacy; refresh follows every version |
| `maximum_build_ms` | `maximum_build_ms` | `250.0` | `250.0` | |
| `maximum_query_ms` | `maximum_query_ms` | `50.0` | `50.0` | |
| `maximum_connector_expansions` | `maximum_connector_expansions` | `4096` | `4096` | |
| `minimum_route_sensor_ranges` | `minimum_route_sensor_ranges` | `2.0` | `2.0` | |
| `maximum_route_circuity` | `maximum_route_circuity` | `3.0` | `3.0` | |
| `maximum_access_distance_sensor_ranges` | `maximum_access_distance_sensor_ranges` | `2.0` | `2.0` | Smaller values add capillaries |

### `[FOCUSED_FRONTIER_BATCH]` — `FocusedFrontierBatchConfig`

| Key | Field | Default | Shipped |
|---|---|---|---|
| `mode` | `mode` | `off` | `active` |
| `maximum_claimed_components` | `maximum_claimed_components` | `3` | `3` |
| `maximum_total_components` | `maximum_total_components` | `4` | `4` |
| `lease_margin_sensor_ranges` | `lease_margin_sensor_ranges` | `1.0` | `1.0` |
| `maximum_detour_sensor_ranges` | `maximum_detour_sensor_ranges` | `2.0` | `2.0` |
| `minimum_avoided_round_trip_sensor_ranges` | `minimum_avoided_round_trip_sensor_ranges` | `0.25` | `0.25` |
| `maximum_service_seconds` | `maximum_service_seconds` | `45.0` | `45.0` |
| `maximum_total_dfs_nodes` | `maximum_total_dfs_nodes` | `48` | `48` |
| `maximum_consecutive_low_gain_scans` | `maximum_consecutive_low_gain_scans` | `2` | `2` |
| `low_gain_maximum_new_cells` | `low_gain_maximum_new_cells` | `1` | `1` |
| `low_gain_maximum_confidence_gain` | `low_gain_maximum_confidence_gain` | `1.0` | `1.0` |
| `maximum_planning_ms` | `maximum_planning_ms` | `250.0` | `250.0` |
| `maximum_route_queries` | `maximum_route_queries` | `128` | `128` |

Valid modes: `off`, `observe`, `active`.

### `[RENDERING]` — `RenderingConfig`

| INI key | Field | Default | Shipped |
|---|---|---|---|
| `slam_point_tail` | `point_tail` | `400` | `400` |
| `slam_refresh_interval` | `refresh_interval` | `0.1` | `0.1` |

The two INI keys are historical aliases; the parser maps them to `point_tail`
and `refresh_interval`.

### `[TRACE]` — `TraceConfig`

| Key | Field | Default | Shipped |
|---|---|---|---|
| `enabled` | `enabled` | `False` | `true` |
| `directory` | `directory` | `"logs"` | `logs` |
| `frame_interval` | `frame_interval` | `1.0` | `1.0` |

With the shipped file, every menu-started mission writes a JSONL trace under
`logs/` (ignored by Git). `enabled` is parsed as a boolean from
`1/true/yes/on`.

## 5. Audio options (`options.*.ini`)

| Key | Values | Default |
|---|---|---|
| `volume` | `0`–`100` | `100` |
| `music` | `on` / `off` | `on` |
| `button` | `on` / `off` | `on` |

## 6. Legacy and compatibility keys

- `[ENDGAME_BATCH]` is read only when `[FOCUSED_FRONTIER_BATCH]` is absent;
  new saves always write the current name.
- Historical rendering keys `slam_point_tail` / `slam_refresh_interval` are
  mapped to the dataclass fields above.
- Retired waypoint and MCTS keys/sections are accepted but ignored on load and
  dropped on the next save.
- `exploration.policy` legacy names (`wall_region`, `mcts`, `frontier`) load
  and normalize to `random`.
- Trace event names from `*_endgame_batch_*` are normalized to
  `*_focused_frontier_batch_*` by the trace analyzer.

## 7. Persistence contract summary

- Sections and keys follow the dataclass field names, except the explicit
  aliases in §4–§6.
- Whole-file precedence for simulation settings; per-key merge for audio.
- Invalid or missing section → whole section falls back to the dataclass
  default; unrelated sections still load.
- Saving writes only live fields, with no merge of local and default files.

## 8. Runtime constants fixed in code (not INI)

These are deliberately not settings; listed so they are not mistaken for
missing configuration:

- Frame target 15 FPS (`MissionControl.delay = 1/15`).
- One rover per mission (`AgentFactory.get_rover_count` returns `1`).
- Sensor cone 60° and 2-cell terrain sampling stride (`DroneSensorController`);
  LiDAR range is `4 × drone.radius` where radius is 40/20/10 px for
  Small/Medium/Large.
- Drone initial battery 100 (never drained); rover initial battery 2400
  (decremented by 1 per movement step, not used by any policy).
- Energy runtime policy is `UnlimitedEnergyPolicy`; energy contracts exist in
  `mission/energy.py` but finite drain/charging is not wired.
