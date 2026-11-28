"""Bounded, versioned route work for drone-local batch decisions."""

from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
import math
import time

import numpy as np

from mapping.slam_map import FREE
from navigation.highway import HighwayRoute
from navigation.astar_pathfinder import PATH_COMPLETE, PATH_PARTIAL_LIMIT
from navigation.weighted_route import WeightedRouteSearch


def bounded_local_planning(source):
    """Share one planning allowance across a batch decision's route queries."""
    def decorate(function):
        @wraps(function)
        def call(controller, execution, *args, **kwargs):
            if execution.directive.kind.value != "component_batch":
                return function(controller, execution, *args, **kwargs)
            with controller._local_slam_planner.planning(source):
                return function(controller, execution, *args, **kwargs)
        return call
    return decorate


class LocalSlamRoutePlanner:
    MAXIMUM_PLANNING_MS = 250.0
    MAXIMUM_QUERIES = 128
    MAXIMUM_QUERY_MS = 50.0
    MAXIMUM_EXPANSIONS = 4096
    MAXIMUM_CACHE_ENTRIES = 256
    MAXIMUM_SEARCHES = 8

    def __init__(self, slam_map, threshold, *, trace=None, now=time.perf_counter):
        self.slam_map = slam_map
        self.threshold = threshold
        self.trace = trace
        self.now = now
        self.snapshot = None
        self.cache = {}
        self.searches = {}
        self.next_search_id = 0
        self.belief_identity = None
        self.active = None

    @contextmanager
    def planning(self, source):
        if self.active is not None:
            yield
            return
        started = self.now()
        state = dict(deadline=started + self.MAXIMUM_PLANNING_MS / 1000,
                     queries=0, cache_hits=0, expanded_nodes=0, budget_exhausted=False)
        self.active = state
        try:
            yield
        finally:
            self.active = None
            if self.trace is not None:
                self.trace("drone_local_route_planning_completed", source=source,
                           elapsed_ms=(self.now() - started) * 1000,
                           route_queries=state["queries"], route_cache_hits=state["cache_hits"],
                           expanded_nodes=state["expanded_nodes"],
                           status="budget_exhausted" if state["budget_exhausted"] else "complete")

    def route(self, start, goal):
        from navigation.return_route import local_return_alternative

        started = self.now()
        state = self.active
        if state is not None and started >= state["deadline"]:
            state["budget_exhausted"] = True
            return HighwayRoute("budget_exhausted")
        identity = (id(self.slam_map), self.slam_map.version, self.threshold)
        if self.snapshot is None or self.belief_identity != identity:
            self.snapshot = self.slam_map.snapshot(point_limit=0)
            self.belief_identity = (id(self.slam_map), self.snapshot.version, self.threshold)
            self.cache.clear()
            self.searches.clear()
        key = (tuple(start), tuple(goal))
        if key in self.cache:
            if state is not None:
                state["cache_hits"] += 1
            return self.cache[key]
        if state is not None:
            if state["queries"] >= self.MAXIMUM_QUERIES:
                state["budget_exhausted"] = True
                return HighwayRoute("budget_exhausted")
            state["queries"] += 1
        deadline = started + self.MAXIMUM_QUERY_MS / 1000
        if state is not None:
            deadline = min(deadline, state["deadline"])
        # A partial prefix that approaches a wall is not route progress. Keep
        # the open set at the exact pose/goal until a complete local route is
        # proven; the executor's service and reserve bounds still apply.
        search_key = tuple(sorted(key))
        retained = self.searches.get(search_key)
        route = None
        if retained is None:
            route = local_return_alternative(
                self.snapshot, key[0], key[1], confidence_threshold=self.threshold,
                incumbent_cost=math.inf, maximum_ms=max(0, (deadline - self.now()) * 1000),
                maximum_expansions=0,
            )
            if route.status == "budget_exhausted" and self.now() < deadline:
                if len(self.searches) >= self.MAXIMUM_SEARCHES:
                    self.searches.pop(next(iter(self.searches)))
                free = ((self.snapshot.occupancy == FREE)
                        & (self.snapshot.confidence >= self.threshold))
                ox, oy = self.snapshot.origin
                search = WeightedRouteSearch(~free, None, None,
                    (key[0][0] - ox, key[0][1] - oy),
                    (key[1][0] - ox, key[1][1] - oy),
                    strict_corners=True, unit_cost=True)
                retained = (self.next_search_id, key, search)
                self.next_search_id += 1
                self.searches[search_key] = retained
        if retained is not None:
            search_id, original_key, search = retained
            previous = search.iterations
            result = search.advance(maximum_ms=max(0, (deadline - self.now()) * 1000),
                                    maximum_iterations=self.MAXIMUM_EXPANSIONS)
            ox, oy = self.snapshot.origin
            path = tuple((x + ox, y + oy) for x, y in result.path)
            if key != original_key:
                path = tuple(reversed(path))
            status = ("complete" if result.status == PATH_COMPLETE else
                      "budget_exhausted" if result.status == PATH_PARTIAL_LIMIT else "unavailable")
            route = HighwayRoute(status, path,
                sum(math.dist(a, b) for a, b in zip(path, path[1:])) if path else math.inf,
                self.snapshot.version, (self.now() - started) * 1000,
                search.iterations - previous)
            if self.trace is not None:
                self.trace("drone_local_route_search_advanced", search_id=search_id,
                    start=original_key[0], goal=original_key[1],
                    slam_version=self.snapshot.version, iterations=search.iterations,
                    expanded_nodes=route.expanded_nodes, status=status)
            if result.status != PATH_PARTIAL_LIMIT:
                del self.searches[search_key]
        if state is not None:
            state["expanded_nodes"] += route.expanded_nodes
            state["budget_exhausted"] |= route.status == "budget_exhausted"
        if route.status != "budget_exhausted":
            if len(self.cache) >= self.MAXIMUM_CACHE_ENTRIES:
                self.cache.clear()
            self.cache[key] = route
            if route.complete or route.status in {"unavailable", "no_shorter_route"}:
                self.cache[(key[1], key[0])] = replace(route, path=tuple(reversed(route.path)))
        return route
