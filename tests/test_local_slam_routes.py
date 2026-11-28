import math
import unittest

import numpy as np

from mapping.slam_map import FREE, OCCUPIED, SlamMap, SlamSnapshot
from navigation.local_slam_routes import LocalSlamRoutePlanner


class LocalSlamRoutePlannerTests(unittest.TestCase):
    def assert_known_free_path(self, slam, path, threshold):
        def check_free(point):
            x, y = point[0] - slam.origin[0], point[1] - slam.origin[1]
            self.assertEqual(slam.occupancy[y, x], FREE)
            self.assertGreaterEqual(slam.confidence[y, x], threshold)
        self.assertTrue(path)
        for point in path:
            check_free(point)
        for a, b in zip(path, path[1:]):
            self.assertEqual(max(abs(a[0] - b[0]), abs(a[1] - b[1])), 1)
            if a[0] != b[0] and a[1] != b[1]:
                check_free((a[0], b[1]))
                check_free((b[0], a[1]))

    def setUp(self):
        self.map = SlamMap(64, 64)
        self.map.merge_from(SlamSnapshot(np.full((64, 64), FREE, np.int8),
                                        np.ones((64, 64), np.float32)))
        self.events = []
        self.clock = 0
        self.planner = LocalSlamRoutePlanner(self.map, .6, now=lambda: self.clock,
                                           trace=lambda name, **fields: self.events.append((name, fields)))

    def test_complete_and_reverse_queries_share_cache_with_exact_cost(self):
        with self.planner.planning("test"):
            first = self.planner.route((2, 2), (40, 20))
            reverse = self.planner.route((40, 20), (2, 2))
            again = self.planner.route((2, 2), (40, 20))
        self.assertTrue(first.complete)
        self.assertIs(first, again)
        self.assertEqual(reverse.path, tuple(reversed(first.path)))
        self.assertAlmostEqual(first.cost, sum(math.dist(a, b) for a, b in zip(first.path, first.path[1:])))
        self.assertEqual((self.events[-1][1]["route_queries"], self.events[-1][1]["route_cache_hits"]), (1, 2))

    def test_new_local_wall_invalidates_previously_cached_path(self):
        first = self.planner.route((2, 2), (40, 2))
        occupancy = np.full((64, 64), -1, np.int8)
        confidence = np.zeros((64, 64), np.float32)
        occupancy[2, 20], confidence[2, 20] = OCCUPIED, 1
        self.map.merge_from(SlamSnapshot(occupancy, confidence))
        second = self.planner.route((2, 2), (40, 2))
        self.assertTrue(second.complete)
        self.assertNotEqual(second.snapshot_version, first.snapshot_version)
        self.assertNotIn((20, 2), second.path)

    def test_query_cap_and_pass_deadline_apply_to_cache_hits_too(self):
        self.planner.MAXIMUM_QUERIES = 2
        with self.planner.planning("test"):
            self.assertTrue(self.planner.route((2, 2), (3, 2)).complete)
            self.assertTrue(self.planner.route((2, 2), (4, 2)).complete)
            self.assertEqual(self.planner.route((2, 2), (5, 2)).status, "budget_exhausted")
            self.clock = .251
            self.assertEqual(self.planner.route((2, 2), (3, 2)).status, "budget_exhausted")
        self.assertEqual(self.events[-1][1]["status"], "budget_exhausted")

    def test_wall_detour_resumes_until_complete_without_executing_partial_prefix(self):
        occupancy = np.full((64, 64), -1, np.int8)
        confidence = np.zeros((64, 64), np.float32)
        occupancy[:40, 28], confidence[:40, 28] = OCCUPIED, 1
        self.map.merge_from(SlamSnapshot(occupancy, confidence))
        self.planner.MAXIMUM_EXPANSIONS = 32
        for passes in range(200):
            with self.planner.planning("detour"):
                route = self.planner.route((16, 16), (40, 16))
            self.assertLessEqual(route.expanded_nodes, 32)
            if route.complete:
                break
            self.assertEqual(route.status, "budget_exhausted")
            self.assertFalse(route.path)
            self.assertTrue(math.isinf(route.cost))
        self.assertGreater(passes, 8)
        self.assertTrue(route.complete)
        self.assertEqual((route.path[0], route.path[-1]), ((16, 16), (40, 16)))
        self.assertGreaterEqual(max(y for x, y in route.path), 40)
        self.assert_known_free_path(self.map.snapshot(point_limit=0), route.path, .6)
        progress = [f for n, f in self.events if n == "drone_local_route_search_advanced"]
        self.assertEqual(len({f["search_id"] for f in progress}), 1)
        self.assertTrue(all(b["iterations"] > a["iterations"] for a, b in zip(progress, progress[1:])))
        self.assertFalse(self.planner.searches)
        self.assertIs(self.planner.route((16, 16), (40, 16)), route)

    def test_retained_search_invalidates_on_wall_pose_goal_and_map_replacement(self):
        occupancy = np.full((64, 64), FREE, np.int8)
        occupancy[:40, 28] = OCCUPIED
        self.map.merge_from(SlamSnapshot(occupancy, np.ones((64, 64), np.float32)))
        self.planner.MAXIMUM_EXPANSIONS = 4
        self.planner.route((16, 16), (40, 16))
        search_id, _, search = next(iter(self.planner.searches.values()))
        self.planner.route((40, 16), (16, 16))
        self.assertEqual(next(iter(self.planner.searches.values()))[0], search_id)
        self.assertGreater(search.iterations, 4)
        self.planner.route((17, 16), (40, 16))
        self.planner.route((16, 16), (41, 16))
        self.assertEqual(len(self.planner.searches), 3)
        occupancy[20, 20] = OCCUPIED
        self.map.merge_from(SlamSnapshot(occupancy, np.ones((64, 64), np.float32)))
        self.planner.route((16, 16), (40, 16))
        self.assertEqual(len(self.planner.searches), 1)
        self.assertNotEqual(next(iter(self.planner.searches.values()))[0], search_id)
        replacement = SlamMap(64, 64)
        replacement.merge_from(SlamSnapshot(np.full((64, 64), FREE, np.int8),
                                             np.ones((64, 64), np.float32)))
        replacement._version = self.map.version
        self.planner.slam_map = replacement
        self.assertTrue(self.planner.route((16, 16), (40, 16)).complete)
        self.assertFalse(self.planner.searches)
        self.planner.threshold = 1.1
        self.assertEqual(self.planner.route((16, 16), (40, 16)).status, "unavailable")

    def test_retained_search_count_is_bounded(self):
        occupancy = np.full((64, 64), FREE, np.int8)
        occupancy[:40, 28] = OCCUPIED
        self.map.merge_from(SlamSnapshot(occupancy, np.ones((64, 64), np.float32)))
        self.planner.MAXIMUM_EXPANSIONS = 4
        self.planner.MAXIMUM_SEARCHES = 2
        for x in range(16, 24):
            self.planner.route((x, 16), (40, 16))
            self.assertLessEqual(len(self.planner.searches), 2)

    def test_audit_sized_detour_completes_with_unchanged_4096_expansion_limit(self):
        occupancy = np.full((400, 400), FREE, np.int8)
        occupancy[:370, 200] = OCCUPIED
        slam = SlamMap(400, 400)
        slam.merge_from(SlamSnapshot(occupancy, np.ones((400, 400), np.float32)))
        planner = LocalSlamRoutePlanner(slam, .7)
        for passes in range(300):
            route = planner.route((100, 100), (300, 100))
            self.assertLessEqual(route.expanded_nodes, 4096)
            if route.complete:
                break
            self.assertFalse(route.path)
        self.assertGreater(passes, 8)
        self.assertTrue(route.complete)
        self.assertGreaterEqual(max(y for x, y in route.path), 370)
        self.assert_known_free_path(slam.snapshot(point_limit=0), route.path, .7)


if __name__ == "__main__":
    unittest.main()
