"""Battery-rebuild evidence: current local support and observed route expenditure."""

from dataclasses import replace
import math
import unittest

import numpy as np

from mapping.slam_map import FREE, OCCUPIED, UNKNOWN, SlamSnapshot
from navigation.highway import HighwayRoute
from navigation.return_quote import (
    ReturnEnergyRates, quote_return_path, select_return_quote,
)
from navigation.return_route import local_return_alternative
from tools.validate_return_quotes import execute_route, fixture_routes


class ReturnQuoteValidationTests(unittest.TestCase):
    def setUp(self):
        self.slam = SlamSnapshot(np.full((20, 20), FREE, np.int8),
                                 np.ones((20, 20), np.float32), version=1)
        self.path = tuple((x, 2) for x in range(2, 18))

    def quote(self, path=None, slam=None, **kwargs):
        path = self.path if path is None else path
        options = dict(heading=90, step_seconds=1 / 60)
        options.update(kwargs)
        return quote_return_path(self.slam if slam is None else slam, path,
                                  path[0], path[-1], **options)

    def select(self, *, slam=None, start=None, goal=None, **kwargs):
        options = dict(heading=90, step_seconds=1 / 60)
        options.update(kwargs)
        return select_return_quote(self.slam if slam is None else slam,
                                    self.path[0] if start is None else start,
                                    self.path[-1] if goal is None else goal, **options)

    def assert_execution_bounded(self, quote, actual):
        self.assertTrue(actual.completed)
        self.assertEqual(actual.endpoint, quote.path[-1])
        self.assertAlmostEqual(actual.distance_px, quote.distance_px)
        self.assertAlmostEqual(actual.turn_degrees, quote.turn_degrees)
        self.assertAlmostEqual(actual.movement_wh, quote.movement_wh)
        self.assertAlmostEqual(actual.elapsed_wh, quote.elapsed_wh)
        self.assertLessEqual(actual.scans, quote.scan_bound)
        self.assertLessEqual(actual.cost_wh, quote.cost_wh + 1e-10)

    def test_highway_access_connectors_detours_and_breadcrumbs_execute(self):
        for corridor in (False, True):
            slam, start, goal, graph, highway, breadcrumb, local = fixture_routes(
                corridor=corridor, origin=(10, 20))
            if corridor:
                self.assertGreater(highway.graph_edges, 0)
                self.assertGreater(highway.cost, math.dist(start, goal))
                self.assertNotIn(start, graph.network_locations)
                self.assertNotIn(goal, graph.network_locations)
            for source, path in (("highway", highway.path), ("breadcrumb", breadcrumb),
                                 ("local", local.path)):
                quote = quote_return_path(slam, path, start, goal, heading=270,
                                           step_seconds=1 / 60, source=source)
                self.assertIsNotNone(quote)
                self.assertAlmostEqual(quote.distance_px,
                                       sum(math.dist(a, b) for a, b in zip(path, path[1:])))
                for sensor_period in (1 / 240, 1 / 60, 1 / 15):
                    with self.subTest(corridor=corridor, source=source,
                                      sensor_period=sensor_period):
                        actual = execute_route(slam, quote.path, heading=270,
                                               sensor_period=sensor_period)
                        self.assert_execution_bounded(quote, actual)

    def test_all_pose_scans_match_and_slow_sensor_tick_is_conservative(self):
        quote = self.quote()
        fast = execute_route(self.slam, quote.path, heading=90, sensor_period=1 / 240)
        self.assertEqual(fast.scans, quote.scan_bound)
        self.assertAlmostEqual(fast.cost_wh, quote.cost_wh)
        slow = execute_route(self.slam, quote.path, heading=90, sensor_period=1 / 5)
        self.assertLess(slow.scans, quote.scan_bound)
        self.assert_execution_bounded(quote, slow)

    def test_diagonal_motion_waits_once_per_edge_not_once_per_pixel(self):
        path = tuple((x, x) for x in range(2, 18))
        quote = self.quote(path, heading=135)
        actual = execute_route(self.slam, path, heading=135)
        self.assertAlmostEqual(quote.travel_seconds, 15 / 60)
        self.assertAlmostEqual(quote.distance_px, 15 * math.sqrt(2))
        self.assert_execution_bounded(quote, actual)

    def test_reverse_path_reprices_initial_heading_and_executes(self):
        forward = self.quote(heading=90)
        path = tuple(reversed(self.path))
        reverse = self.quote(path, heading=90)
        self.assertEqual(forward.turn_degrees, 0)
        self.assertEqual(reverse.turn_degrees, 180)
        self.assertGreater(reverse.cost_wh, forward.cost_wh)
        self.assert_execution_bounded(reverse, execute_route(self.slam, path, heading=90))

    def test_heading_wraparound_uses_actual_minimum_rotation(self):
        quote = self.quote(heading=359)
        self.assertEqual(quote.turn_degrees, 91)
        self.assert_execution_bounded(quote, execute_route(self.slam, quote.path, heading=359))

    def test_duplicates_and_zero_distance_have_no_extra_motion_or_wait(self):
        repeated = tuple(point for point in self.path for _ in range(2))
        quote = self.quote(repeated)
        self.assertEqual(quote.path, self.path)
        self.assert_execution_bounded(quote, execute_route(self.slam, repeated, heading=90))
        zero = self.quote((self.path[0], self.path[0]))
        actual = execute_route(self.slam, zero.path, heading=90)
        self.assertEqual((zero.travel_seconds, zero.movement_wh, actual.moved_points), (0, 0, 0))
        self.assert_execution_bounded(zero, actual)

    def test_shorter_zigzag_can_cost_more_and_cannot_replace_incumbent(self):
        # Long route: three straight runs, two turns. Shorter: repeated 90-degree
        # changes. Both are dense, supported, executable and share endpoints.
        occupancy = np.full((90, 110), FREE, np.int8)
        slam = SlamSnapshot(occupancy, np.ones(occupancy.shape, np.float32))
        long = tuple([(10, y) for y in range(10, 51)]
                     + [(x, 50) for x in range(11, 71)]
                     + [(70, y) for y in range(49, 9, -1)])
        zigzag = [(10, 10)]
        for _ in range(30):
            x, y = zigzag[-1]
            zigzag.extend(((x + 1, y + 1), (x + 2, y)))
        incumbent = quote_return_path(slam, long, long[0], long[-1], heading=180,
                                      step_seconds=1 / 60, source="highway")
        alternate = quote_return_path(slam, zigzag, long[0], long[-1], heading=180,
                                      step_seconds=1 / 60)
        self.assertLess(alternate.distance_px, incumbent.distance_px)
        self.assertGreater(alternate.cost_wh, incumbent.cost_wh)
        selected = select_return_quote(slam, long[0], long[-1], heading=180,
                                        step_seconds=1 / 60, incumbent=incumbent,
                                        alternative=HighwayRoute("complete", tuple(zigzag)))
        self.assertEqual(selected.quote, incumbent)
        for quote in (incumbent, alternate):
            self.assert_execution_bounded(quote, execute_route(slam, quote.path, heading=180))

    def test_complete_cheaper_local_route_replaces_breadcrumb(self):
        slam, start, goal, _graph, highway, breadcrumb, local = fixture_routes()
        incumbent = quote_return_path(slam, breadcrumb, start, goal, heading=90,
                                      step_seconds=1 / 60, source="breadcrumb")
        result = select_return_quote(slam, start, goal, heading=90, step_seconds=1 / 60,
                                     incumbent=incumbent, highway=highway, alternative=local)
        self.assertEqual(result.status, "complete")
        self.assertLess(result.quote.cost_wh, incumbent.cost_wh)

    def test_absent_shortcut_retains_supported_highway(self):
        highway = HighwayRoute("complete", self.path)
        incumbent = self.select(highway=highway).quote
        alternative = local_return_alternative(
            self.slam, self.path[0], self.path[-1], confidence_threshold=.6,
            incumbent_cost=15, maximum_ms=1000, maximum_expansions=100,
        )
        self.assertEqual(alternative.status, "no_shorter_route")
        self.assertEqual(self.select(incumbent=incumbent, alternative=alternative).quote, incumbent)

    def test_budget_limited_partial_missing_and_stale_advice_retain_incumbent(self):
        incumbent = self.select(highway=HighwayRoute("complete", self.path)).quote
        for status in ("budget_exhausted", "partial_limit", "unavailable", "stale",
                       "unreachable", "no_shorter_route"):
            with self.subTest(status=status):
                incomplete = HighwayRoute(status, self.path[:-1], cost=0)
                selected = self.select(incumbent=incumbent, highway=incomplete,
                                        alternative=incomplete)
                self.assertEqual(selected.quote, incumbent)
                self.assertEqual(len(selected.rejected), 2)
                self.assertEqual(self.select(highway=incomplete).status, "deferred")
        self.assertEqual(self.select(incumbent=incumbent).quote, incumbent)
        self.assertEqual(self.select().status, "deferred")

    def test_real_shortcut_budget_expiry_leaves_detour_executable(self):
        slam, start, goal, _graph, highway, _breadcrumb, _local = fixture_routes(corridor=True)
        incumbent = quote_return_path(slam, highway.path, start, goal, heading=270,
                                      step_seconds=1 / 60, source="highway")
        for ms, expansions in ((0, 1000), (1000, 1)):
            alternative = local_return_alternative(
                slam, start, goal, confidence_threshold=.6, incumbent_cost=math.inf,
                maximum_ms=ms, maximum_expansions=expansions,
            )
            self.assertEqual(alternative.status, "budget_exhausted")
            selected = select_return_quote(slam, start, goal, heading=270,
                                            step_seconds=1 / 60, incumbent=incumbent,
                                            alternative=alternative)
            self.assertEqual(selected.quote, incumbent)
            self.assert_execution_bounded(selected.quote,
                                           execute_route(slam, selected.quote.path, heading=270))

    def test_current_occupancy_and_confidence_override_cached_advice(self):
        incumbent = self.select(highway=HighwayRoute("complete", self.path)).quote
        for occupancy, confidence in ((OCCUPIED, 1), (UNKNOWN, 1), (FREE, .59)):
            slam = replace(self.slam, occupancy=self.slam.occupancy.copy(),
                            confidence=self.slam.confidence.copy(), version=2)
            slam.occupancy[2, 10] = occupancy
            slam.confidence[2, 10] = confidence
            self.assertEqual(self.select(slam=slam, incumbent=incumbent).status, "deferred")
        updated = self.select(slam=replace(self.slam, version=9), incumbent=incumbent).quote
        self.assertEqual(updated.local_version, 9)
        self.assertEqual(updated.cost_wh, incumbent.cost_wh)

    def test_invalid_incumbent_can_fall_back_to_current_safe_breadcrumb(self):
        incumbent = self.select(highway=HighwayRoute("complete", self.path)).quote
        # Even an unchanged version cannot bypass an actual cell revalidation.
        slam = replace(self.slam, occupancy=self.slam.occupancy.copy())
        slam.occupancy[2, 10] = OCCUPIED
        detour = ((2, 2), *tuple((x, 3) for x in range(2, 18)), (17, 2))
        result = self.select(slam=slam, incumbent=incumbent, breadcrumb=detour)
        self.assertEqual(result.quote.source, "breadcrumb")
        self.assertEqual(result.quote.path, detour)
        self.assert_execution_bounded(result.quote, execute_route(slam, detour, heading=90))

    def test_graph_distance_cannot_be_mistaken_for_energy(self):
        for graph_cost in (0, 15, 10000, math.inf):
            result = self.select(highway=HighwayRoute("complete", self.path, graph_cost))
            self.assertEqual(result.quote.cost_wh, self.quote().cost_wh)

    def test_unknown_remote_advice_is_insufficient_even_at_low_confidence_wall(self):
        slam = replace(self.slam, confidence=self.slam.confidence.copy())
        slam.confidence[2, 10] = .1
        # There is no local free-space evidence, even if a remote graph says complete.
        self.assertEqual(self.select(slam=slam, highway=HighwayRoute("complete", self.path)).status,
                         "deferred")

    def test_strict_corner_cells_must_be_currently_supported(self):
        path = ((2, 2), (3, 3))
        for value, confidence in ((OCCUPIED, 1), (UNKNOWN, 0), (FREE, .59)):
            slam = replace(self.slam, occupancy=self.slam.occupancy.copy(),
                            confidence=self.slam.confidence.copy())
            slam.occupancy[2, 3], slam.confidence[2, 3] = value, confidence
            self.assertIsNone(self.quote(path, slam))

    def test_wrong_endpoints_sparse_paths_and_fractional_cells_are_rejected(self):
        for path in (self.path[:-1], tuple(reversed(self.path)),
                     (self.path[0], self.path[-1]), ((2.5, 2), self.path[-1]),
                     ((-1, 2), *self.path[1:])):
            self.assertEqual(self.select(highway=HighwayRoute("complete", path)).status, "deferred")

    def test_pose_rendezvous_heading_cadence_and_rates_require_repricing(self):
        incumbent = self.select(highway=HighwayRoute("complete", self.path)).quote
        self.assertEqual(self.select(start=self.path[1], incumbent=incumbent).status, "deferred")
        self.assertEqual(self.select(goal=(18, 2), incumbent=incumbent).status, "deferred")
        for options in (dict(heading=270), dict(step_seconds=1 / 15),
                        dict(waiting_seconds=3), dict(rates=ReturnEnergyRates(airborne_w=80))):
            updated = self.select(incumbent=incumbent, **options).quote
            self.assertGreater(updated.cost_wh, incumbent.cost_wh)
        new_path = (*self.path, (18, 2))
        updated = self.select(goal=(18, 2), incumbent=incumbent,
                               alternative=HighwayRoute("complete", new_path))
        self.assertEqual(updated.quote.path, new_path)

    def test_bounded_sharing_wait_is_separate_and_static_ticks_do_not_scan_again(self):
        without_wait = self.quote()
        quote = self.quote(waiting_seconds=3)
        actual = execute_route(self.slam, quote.path, heading=90, sharing_seconds=3,
                                sensor_period=1 / 240)
        self.assert_execution_bounded(quote, actual)
        self.assertAlmostEqual(quote.cost_wh - without_wait.cost_wh, 1 / 3)
        self.assertAlmostEqual(actual.cost_wh - without_wait.cost_wh, 1 / 3)
        self.assertEqual(actual.scans, quote.scan_bound)
        self.assertGreater(actual.cost_wh, without_wait.cost_wh)

    def test_pause_uses_real_pause_aware_clock_and_does_not_add_drain(self):
        quote = self.quote()
        actual = execute_route(self.slam, quote.path, heading=90, pause_seconds=120)
        self.assert_execution_bounded(quote, actual)
        self.assertAlmostEqual(actual.wall_seconds - actual.elapsed_seconds, 120)

    def test_early_physical_contact_requires_new_endpoint_evidence(self):
        incumbent = self.quote()
        contact = self.path[6]
        actual = execute_route(self.slam, self.path, heading=90, stop_at=contact)
        self.assertFalse(actual.completed)
        self.assertEqual(actual.endpoint, contact)
        self.assertLess(actual.cost_wh, incumbent.cost_wh)
        self.assertEqual(self.select(start=contact, incumbent=incumbent).status, "deferred")
        remaining = self.path[6:]
        updated = self.select(start=contact, incumbent=incumbent,
                               breadcrumb=remaining)
        self.assertEqual(updated.quote.path, remaining)

    def test_invalid_numeric_context_cannot_create_a_funded_quote(self):
        for kwargs in (dict(heading=math.nan), dict(step_seconds=0),
                       dict(step_seconds=math.inf), dict(waiting_seconds=-1),
                       dict(waiting_seconds=math.nan), dict(confidence_threshold=1.1)):
            with self.assertRaises(ValueError):
                self.quote(**kwargs)
        with self.assertRaises(ValueError):
            ReturnEnergyRates(airborne_w=math.nan)


if __name__ == "__main__":
    unittest.main()
