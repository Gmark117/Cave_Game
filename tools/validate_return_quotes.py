"""Replay isolated return polylines through real movement and sensing controllers.

Run: python tools/validate_return_quotes.py --output logs/return_quotes.json
No mission threads, runtime battery accounts, configuration writes or GUI launch.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from agents.drone import Drone
from config.simulation_config import MissionConfig, SimulationConfig, SlamConfig
from mapping.slam_map import FREE, OCCUPIED, SlamSnapshot
from mission.pause_control import SimulationClock
from navigation.highway import build_highway_graph
from navigation.return_quote import ReturnEnergyRates, quote_return_path, select_return_quote
from navigation.return_route import local_return_alternative


@dataclass(frozen=True)
class ExecutionCost:
    completed: bool
    endpoint: tuple[int, int]
    distance_px: float
    turn_degrees: float
    moved_points: int
    scans: int
    elapsed_seconds: float
    wall_seconds: float
    movement_wh: float
    elapsed_wh: float
    scan_wh: float

    @property
    def cost_wh(self):
        return self.movement_wh + self.elapsed_wh + self.scan_wh


def execute_route(slam, path, *, heading=0.0, step_seconds=1 / 60,
                  sensor_period=1 / 60, sharing_seconds=0.0, pause_seconds=0.0,
                  rates=ReturnEnergyRates(), stop_at=None):
    """Observe actual moves, heading deltas, scan completions and simulated time.

    Event accounting is independent of quotation. Sensor ticks run at a fixed
    deterministic cadence within waits. The real sensor controller decides
    whether a tick actually scans. Its SLAM mutations cannot affect the detached
    planning belief. An optional stop models physical endpoint interruption.
    """
    if not math.isfinite(sensor_period) or sensor_period <= 0:
        raise ValueError("sensor cadence must be positive and finite")
    if not path:
        raise ValueError("execution requires a path")
    ox, oy = slam.origin
    if ox < 0 or oy < 0:
        raise ValueError("offline physical fixture requires non-negative origin")
    height, width = slam.occupancy.shape
    cave = np.ones((height + oy + 2, width + ox + 2), dtype=np.uint8)
    cave[oy:oy + height, ox:ox + width] = (slam.occupancy == OCCUPIED)
    wall_time = [0.0]
    clock = SimulationClock(lambda: wall_time[0])
    trace_events = []

    class Trace:
        def record(self, event, **fields):
            trace_events.append((event, fields))

    class Control:
        delay = step_seconds * 4
        terrain_roughness = np.full(cave.shape, 0.4, np.float32)
        terrain_fusion = SimpleNamespace(record_scan=lambda _samples: None)
        runtime_trace = Trace()

        def compute_path(self, _start, _goal):
            raise AssertionError("execution must use only the quoted polyline")

        def simulation_time(self):
            return clock.now()

        def pause_checkpoint(self):
            if pause_seconds and not self.paused_once:
                clock.pause()
                wall_time[0] += pause_seconds
                clock.resume()
                self.paused_once = True
            return True

        def wait_simulation_delay(self, duration):
            end = clock.now() + duration
            while self.next_tick <= end + 1e-12:
                wall_time[0] += max(0.0, self.next_tick - clock.now())
                drone.update_sensors()
                self.next_tick += sensor_period
            wall_time[0] += max(0.0, end - clock.now())
            return True

    settings = SimulationConfig(mission_config=MissionConfig(map_dim="LARGE", seed=0),
                                slam=SlamConfig(scan_rays=5, point_cloud_max_points=50))
    game = SimpleNamespace(sim_settings=settings, width=cave.shape[1],
                           height=cave.shape[0], window=pygame.Surface(cave.shape[::-1]))
    control = Control()
    control.next_tick = sensor_period
    control.paused_once = False
    drone = Drone(game, control, 0, path[0], (255, 0, 0),
                  pygame.Surface((4, 4), pygame.SRCALPHA), cave)
    drone.runtime_state.reorient(heading)
    # reorient takes integer exploration headings; retain the exact quoted pose.
    if drone.snapshot().heading_deg != heading % 360:
        raise ValueError("offline fixture requires an integer initial heading")
    drone.update_sensors()
    observed_distance = observed_turns = 0.0
    observed_moves = 0
    real_move = drone.runtime_state.move_to

    def observe_move(point):
        nonlocal observed_distance, observed_turns, observed_moves
        before = drone.snapshot()
        real_move(point)
        after = drone.snapshot()
        if after.position != before.position:
            observed_moves += 1
            observed_distance += math.dist(before.position, after.position)
            delta = (after.heading_deg - before.heading_deg) % 360
            observed_turns += min(delta, 360 - delta)

    controller = drone.movement_controller
    if sharing_seconds:
        controller.begin_peer_sharing(1, tuple(path[0]))
        controller._sharing_until = clock.now() + sharing_seconds
    with patch.object(drone.runtime_state, "move_to", side_effect=observe_move):
        completed = controller._follow_path(
            path, source="isolated_return_validation",
            stop_when=(None if stop_at is None else lambda: drone.snapshot().position == stop_at),
        )
    scans = sum(event == "sensor_scan" for event, _ in trace_events)
    motion_j = (observed_distance * rates.meters_per_pixel * rates.move_j_per_m
                + observed_turns * rates.turn_j_per_90 / 90)
    scale = rates.acceleration / 3600
    return ExecutionCost(
        completed, drone.snapshot().position, observed_distance, observed_turns,
        observed_moves, scans, clock.now(), wall_time[0], motion_j * scale,
        rates.airborne_w * clock.now() * scale, scans * rates.scan_j * scale,
    )


def fixture_routes(*, corridor=False, origin=(0, 0)):
    """Compare highway, breadcrumb and local routes on one detached belief."""
    occupancy = np.full((64, 80), FREE, np.int8)
    if corridor:
        occupancy[:42, 35:39] = OCCUPIED
    ox, oy = origin
    slam = SlamSnapshot(occupancy, np.ones(occupancy.shape, np.float32),
                        version=7, origin=origin)
    start, goal = (8 + ox, 8 + oy), (68 + ox, 8 + oy)
    graph = build_highway_graph(
        slam, confidence_threshold=0.6, macro_cell_size=8,
        maximum_build_ms=5000, maximum_connector_expansions=20000,
    ).snapshot
    if graph is None:
        raise AssertionError("offline fixture graph did not complete")
    highway = graph.route(start, goal, maximum_query_ms=1000,
                          maximum_connector_expansions=20000)
    if not highway.complete:
        raise AssertionError(f"offline fixture route is {highway.status}")
    breadcrumb = tuple(
        [(8 + ox, y + oy) for y in range(8, 49)]
        + [(x + ox, 48 + oy) for x in range(9, 69)]
        + [(68 + ox, y + oy) for y in range(47, 7, -1)]
    )
    local = local_return_alternative(
        slam, start, goal, confidence_threshold=0.6,
        incumbent_cost=math.inf, maximum_ms=1000, maximum_expansions=20000,
    )
    if not local.complete:
        raise AssertionError(f"offline local search is {local.status}")
    return slam, start, goal, graph, highway, breadcrumb, local


def validation_report():
    rows = []
    for name, corridor in (("open", False), ("corridor_detour", True)):
        slam, start, goal, graph, highway, breadcrumb, local = fixture_routes(
            corridor=corridor, origin=(10, 20))
        selection = select_return_quote(slam, start, goal, heading=270,
                                        step_seconds=1 / 60, highway=highway,
                                        breadcrumb=breadcrumb, alternative=local)
        if selection.quote is None:
            raise AssertionError("fixture has no supported quote")
        for source, path in (("highway", highway.path), ("breadcrumb", breadcrumb),
                             ("local", local.path)):
            quote = quote_return_path(slam, path, start, goal, heading=270,
                                       step_seconds=1 / 60, source=source)
            if quote is None:
                raise AssertionError(f"unsupported fixture: {name}/{source}")
            for cadence in (1 / 240, 1 / 60, 1 / 15):
                actual = execute_route(slam, quote.path, heading=270, sensor_period=cadence)
                if not actual.completed or actual.endpoint != goal:
                    raise AssertionError("quoted execution did not reach endpoint")
                if actual.cost_wh > quote.cost_wh + 1e-10:
                    raise AssertionError("execution exceeded quote")
                rows.append(dict(
                    fixture=name, source=source, selected_source=selection.quote.source,
                    sensor_period=cadence, quote={**asdict(quote), "cost_wh": quote.cost_wh},
                    execution={**asdict(actual), "cost_wh": actual.cost_wh},
                    slack_wh=quote.cost_wh - actual.cost_wh,
                    highway_graph_edges=highway.graph_edges,
                    start_access_connector=start not in graph.network_locations,
                    goal_access_connector=goal not in graph.network_locations,
                ))
    return dict(kind="isolated_controller_replay", rows=rows,
                maximum_underquote_wh=max(0.0, max(-row["slack_wh"] for row in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = validation_report()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(replays=len(report["rows"]),
                          maximum_underquote_wh=report["maximum_underquote_wh"],
                          output=str(args.output) if args.output else None)))


if __name__ == "__main__":
    main()
