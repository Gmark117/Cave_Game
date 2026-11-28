"""Physical failed-route evidence fences identical focused batches only."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mission.energy import EnergyState
from mission.exploration_coordination import DirectiveKind, TaskSuspension
from tests import test_exploration_coordination as fixtures


class BatchRouteRetryTests(unittest.TestCase):
    def batch(self):
        fixture = fixtures.FrontierTaskCoordinatorTests()
        trace = Mock()
        coordinator = fixture.coordinator(
            drones=2, focused_frontier_batch_mode="active", trace=trace,
            focused_frontier_batch_maximum_detour_sensor_ranges=100,
            focused_frontier_batch_minimum_avoided_round_trip_sensor_ranges=0,
        )
        fixture._install_focused_tasks(coordinator, ((20, 16), (24, 16)))
        coordinator._waiting.discard(1)
        coordinator._schedule(fixtures.known_free_slam())
        directive = coordinator.claim_directive(0).directive
        self.assertEqual(directive.kind, DirectiveKind.COMPONENT_BATCH)
        return coordinator, trace, directive

    def failed_batch(self):
        coordinator, trace, directive = self.batch()
        completed = fixtures.FrontierTaskCoordinatorTests._complete_batch_report(
            directive, report_id=110,
        )
        report = replace(completed, batch_member_reports=tuple(
            replace(item, disposition="budget_exhausted", work_unit_outcomes=(),
                    suspension=TaskSuspension(
                        item.task_id, item.claim_token, 0, "route_planning_budget", (),
                        member.claim.work_unit_ids, (19, 16), ((19, 16), (16, 16)),
                        "breadcrumb", 2, EnergyState(100, 100, unlimited=True),
                    ))
            for item, member in zip(completed.batch_member_reports, directive.batch_members)
        ))
        return coordinator, trace, directive, report

    def test_only_accepted_report_blocks_reissue_across_owner_order_and_version(self):
        coordinator, trace, directive, report = self.failed_batch()
        before = coordinator.snapshot()
        self.assertFalse(coordinator._failed_batch_routes)
        rejected = coordinator.check_in(
            0, fixtures.known_free_slam(version=2), report=replace(report, lease_id=99),
        )
        self.assertFalse(rejected.report_accepted)
        self.assertEqual(coordinator.snapshot().claims, before.claims)
        self.assertEqual(coordinator.snapshot().spatial_leases, before.spatial_leases)
        self.assertFalse(coordinator._failed_batch_routes)
        with patch.object(coordinator, "_reconcile", return_value=None):
            accepted = coordinator.check_in(0, fixtures.known_free_slam(version=2), report=report)
        self.assertTrue(accepted.report_accepted)
        self.assertEqual(coordinator._pending_directives[0].kind, DirectiveKind.COMPONENT_TASK)
        self.assertEqual(len(coordinator.snapshot().claims), 1)
        self.assertFalse(coordinator.snapshot().spatial_leases)
        self.assertTrue({c.token for c in before.claims}.isdisjoint(
            c.token for c in coordinator.snapshot().claims))
        coordinator._last_rover_slam = fixtures.known_free_slam(version=99)
        plan = SimpleNamespace(task_ids=tuple(reversed([m.task.task_id for m in directive.batch_members])))
        self.assertFalse(coordinator._issue_component_batch(1, plan))
        before_replay = coordinator.snapshot()
        replay = coordinator.check_in(0, fixtures.known_free_slam(version=99), report=report)
        self.assertTrue(replay.report_replayed)
        self.assertEqual(coordinator.snapshot(), before_replay)
        self.assertEqual(sum(c.args[0] == "rover_batch_route_failure_recorded"
                             for c in trace.call_args_list), 1)

    def test_changed_geometry_launch_stop_or_lineage_permits_retry(self):
        for change in ("geometry", "stop", "lineage"):
            with self.subTest(change=change):
                coordinator, _, directive, report = self.failed_batch()
                with patch.object(coordinator, "_reconcile", return_value=None):
                    self.assertTrue(coordinator._accept_report(
                        0, directive, report, fixtures.known_free_slam(version=2),
                    )[0])
                coordinator._active_directives.pop(0)
                coordinator._waiting.add(0)
                slam = fixtures.known_free_slam(version=3)
                if change == "geometry":
                    slam.occupancy[2, 2] = 1
                elif change == "stop":
                    coordinator.update_rover_position((16, 15))
                else:
                    coordinator._tasks[0].component_revision += 1
                    coordinator.registry.work_units[0].component_revision += 1
                coordinator._schedule(slam)
                self.assertEqual(coordinator.claim_directive(0).directive.kind, DirectiveKind.COMPONENT_BATCH)

    def test_successful_report_does_not_create_failed_route_evidence(self):
        coordinator, _, directive = self.batch()
        report = fixtures.FrontierTaskCoordinatorTests._complete_batch_report(directive, report_id=111)
        self.assertTrue(coordinator.check_in(0, fixtures.known_free_slam(version=2), report=report).report_accepted)
        self.assertFalse(coordinator._failed_batch_routes)
        self.assertFalse(coordinator._batch_launch_origins)

    def test_failure_uses_delivered_launch_stop_after_rover_moves(self):
        coordinator, _, directive, report = self.failed_batch()
        launch = coordinator.rover_position
        coordinator.update_rover_position((16, 15))
        with patch.object(coordinator, "_reconcile", return_value=None):
            self.assertTrue(coordinator._accept_report(
                0, directive, report, fixtures.known_free_slam(version=2),
            )[0])
        self.assertEqual(next(iter(coordinator._failed_batch_routes.values()))[0], launch)
