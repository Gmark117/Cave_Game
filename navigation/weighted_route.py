"""Resumable terrain-aware rover routes on one detached local belief."""

import heapq
import math
import time

import numpy as np

from navigation.astar_pathfinder import (
    DIAG_COST, NEIGHBOR_OFFSETS, PATH_COMPLETE, PATH_INVALID_ENDPOINT,
    PATH_PARTIAL_LIMIT, PATH_UNREACHABLE, PathResult, terrain_cost_map,
)


class WeightedRouteSearch:
    """Keep the open set across bounded passes; never execute a partial route."""

    def __init__(self, traversability, roughness, confidence, start, goal, *,
                 strict_corners=False, unit_cost=False):
        self.grid = np.asarray(traversability, dtype=np.uint8)
        self.start, self.goal = tuple(start), tuple(goal)
        self.height, self.width = self.grid.shape
        self.iterations = 0
        self.result = None
        self.best = self.start
        self.queue = []
        self.strict_corners = strict_corners
        self.unit_cost = unit_cost
        if not self._free(*self.start) or not self._free(*self.goal):
            self.result = PathResult((), PATH_INVALID_ENDPOINT, 0, math.dist(start, goal))
            return
        # The minimum multiplier strengthens the admissible geometric heuristic.
        self.weights = (None if unit_cost
                        else terrain_cost_map(roughness, confidence))
        self.minimum_weight = 1.0 if unit_cost else float(np.min(self.weights[self.grid == 0]))
        self.closed = np.zeros(self.grid.shape, dtype=bool)
        self.parents = np.full(self.grid.shape, -1, dtype=np.int32)
        self.costs = np.full(self.grid.shape, np.inf, dtype=np.float64)
        self.costs[self.start[1], self.start[0]] = 0.0
        self.queue = [(self._heuristic(*self.start), 0.0, self._index(*self.start))]

    def _free(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height and self.grid[y, x] == 0

    def _index(self, x, y):
        return y * self.width + x

    def _heuristic(self, x, y):
        dx, dy = abs(x - self.goal[0]), abs(y - self.goal[1])
        return self.minimum_weight * (dx + dy + (DIAG_COST - 2.0) * min(dx, dy))

    def advance(self, *, maximum_ms=20.0, maximum_iterations=4096):
        """Return cumulative status without losing work when a pass expires."""
        if self.result is not None:
            return self.result
        deadline = time.perf_counter() + max(0.0, maximum_ms) / 1000.0
        stop_at = self.iterations + max(0, maximum_iterations)
        while self.queue:
            if self.iterations >= stop_at or time.perf_counter() >= deadline:
                return PathResult((), PATH_PARTIAL_LIMIT, self.iterations,
                                  math.dist(self.best, self.goal))
            _estimate, _tie, index = heapq.heappop(self.queue)
            self.iterations += 1
            x, y = index % self.width, index // self.width
            if self.closed[y, x]:
                continue
            if (x, y) == self.goal:
                path = []
                while index != -1:
                    px, py = index % self.width, index // self.width
                    path.append((px, py))
                    index = int(self.parents[py, px])
                self.result = PathResult(tuple(reversed(path)), PATH_COMPLETE,
                                         self.iterations, 0.0)
                return self.result
            self.closed[y, x] = True
            if math.dist((x, y), self.goal) < math.dist(self.best, self.goal):
                self.best = (x, y)
            for dx, dy in NEIGHBOR_OFFSETS:
                nx, ny = x + dx, y + dy
                if not self._free(nx, ny) or self.closed[ny, nx]:
                    continue
                # Preserve the existing rover planner's corner rule.
                if dx and dy:
                    sides = (self._free(x + dx, y), self._free(x, y + dy))
                    if not (all(sides) if self.strict_corners else any(sides)):
                        continue
                weight = 1.0 if self.unit_cost else self.weights[ny, nx]
                cost = self.costs[y, x] + (DIAG_COST if dx and dy else 1.0) * weight
                if cost >= self.costs[ny, nx]:
                    continue
                self.costs[ny, nx] = cost
                self.parents[ny, nx] = self._index(x, y)
                heapq.heappush(self.queue, (cost + self._heuristic(nx, ny),
                    -cost if self.unit_cost else 0.0, self._index(nx, ny)))
        self.result = PathResult((), PATH_UNREACHABLE, self.iterations,
                                 math.dist(self.best, self.goal))
        return self.result
