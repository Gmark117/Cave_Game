"""Budget exhaustion must retain progress and never establish unreachability."""

import math
import unittest

import numpy as np

from navigation.astar_pathfinder import compute_weighted_path, terrain_cost_map
from navigation.pathfinding import PathfindingService
from navigation.weighted_route import WeightedRouteSearch


class WeightedRouteTests(unittest.TestCase):
    def test_unit_service_quotes_use_strict_drone_corner_validation(self):
        grid = np.array([[0, 1], [0, 0]], np.uint8)
        result = WeightedRouteSearch(grid, None, None, (0, 0), (1, 1),
                                     unit_cost=True, strict_corners=True).advance(maximum_ms=1000)
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.path, ((0, 0), (0, 1), (1, 1)))

    def search(self, grid):
        return WeightedRouteSearch(grid, np.full(grid.shape, 0.6),
                                   np.ones(grid.shape), (1, 1),
                                   (grid.shape[1] - 2, grid.shape[0] - 2))

    def test_tiny_passes_retain_progress_until_complete(self):
        grid = np.zeros((24, 30), np.uint8)
        grid[3:21, 14] = 1
        search = self.search(grid)
        iterations = 0
        for _ in range(5000):
            result = search.advance(maximum_ms=1000, maximum_iterations=3)
            self.assertGreaterEqual(result.iterations, iterations)
            self.assertLessEqual(result.iterations - iterations, 3)
            iterations = result.iterations
            if result.status != "partial_limit":
                break
            self.assertEqual(result.path, ())
        self.assertEqual(result.status, "complete")
        self.assertEqual((result.path[0], result.path[-1]), (search.start, search.goal))
        self.assertTrue(all(grid[y, x] == 0 for x, y in result.path))

    def test_zero_time_or_iteration_budget_does_not_consume_the_search(self):
        search = self.search(np.zeros((12, 12), np.uint8))
        for kwargs in ({"maximum_ms": 0}, {"maximum_iterations": 0}):
            result = search.advance(**kwargs)
            self.assertEqual((result.status, result.iterations, result.path), ("partial_limit", 0, ()))
        self.assertEqual(search.advance(maximum_ms=1000).status, "complete")

    def test_disconnected_route_is_unreachable_only_after_exhausting_open_set(self):
        grid = np.zeros((12, 12), np.uint8)
        grid[:, 6] = 1
        search = self.search(grid)
        self.assertEqual(search.advance(maximum_iterations=1).status, "partial_limit")
        self.assertEqual(search.advance(maximum_ms=1000).status, "unreachable")

    def test_invalid_endpoint_and_closed_corners(self):
        grid = np.zeros((3, 3), np.uint8)
        grid[0, 1] = grid[1, 0] = 1
        search = WeightedRouteSearch(grid, grid, np.ones(grid.shape), (0, 0), (2, 2))
        self.assertEqual(search.advance().status, "unreachable")
        self.assertEqual(WeightedRouteSearch(grid, grid, grid, (-1, 0), (2, 2)).advance().status,
                         "invalid_endpoint")

    def test_weighted_route_preserves_terrain_objective(self):
        grid = np.zeros((12, 16), np.uint8)
        roughness = np.zeros(grid.shape)
        roughness[4:8, 2:13] = 1
        confidence = np.ones(grid.shape)
        start, goal = (1, 6), (14, 6)
        legacy = compute_weighted_path(grid, roughness, confidence, start, goal)
        search = WeightedRouteSearch(grid, roughness, confidence, start, goal)
        result = search.advance(maximum_ms=1000, maximum_iterations=10000)
        weights = terrain_cost_map(roughness, confidence)
        def cost(path):
            return sum(math.dist(a, b) * weights[b[1], b[0]] for a, b in zip(path, path[1:]))
        self.assertEqual(result.status, "complete")
        self.assertAlmostEqual(cost(result.path), cost(legacy), places=4)
        self.assertNotIn((6, 6), result.path)

    def test_service_reuses_search_and_restarts_on_any_changed_request_input(self):
        grid = np.zeros((12, 12), np.uint8)
        service = PathfindingService(grid, 1)
        def step(key, start=(1, 1), goal=(10, 10), rover_id=0):
            return service.compute_weighted_path_result(grid, np.ones(grid.shape), start, goal,
                traversability_map=grid, rover_id=rover_id, belief_key=key,
                maximum_ms=1000, maximum_iterations=1)
        self.assertEqual(step((1, 1)).iterations, 1)
        self.assertEqual(step((1, 1)).iterations, 2)
        for key, start, goal in [((2, 1), (1, 1), (10, 10)),
                                 ((2, 2), (1, 1), (10, 10)),
                                 ((2, 2), (2, 1), (10, 10)),
                                 ((2, 2), (2, 1), (9, 10))]:
            self.assertEqual(step(key, start, goal).iterations, 1)
        self.assertEqual(step((2, 2), (2, 1), (9, 10), rover_id=1).iterations, 1)
        self.assertEqual(step((2, 2), (2, 1), (9, 10)).iterations, 2)
        service.shutdown()
        self.assertEqual(step((2, 2), (2, 1), (9, 10)).iterations, 1)


if __name__ == "__main__":
    unittest.main()
