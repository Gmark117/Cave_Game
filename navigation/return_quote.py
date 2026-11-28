"""Isolated return quotation for the battery rebuild, without runtime accounts.

Only dense executable routes with current drone-local support are admitted.
The elapsed and scan bounds assume fixed-heading waypoints, perfect localization,
and no unpriced delay or reorientation. Runtime integration is intentionally absent.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from mapping.slam_map import FREE, SlamSnapshot
from navigation.highway import HighwayRoute


Position = tuple[int, int]


@dataclass(frozen=True)
class ReturnEnergyRates:
    """Previously agreed drone rates, kept separate from runtime settings."""

    acceleration: float = 10.0
    meters_per_pixel: float = 0.05
    airborne_w: float = 40.0
    move_j_per_m: float = 3.6
    turn_j_per_90: float = 1.8
    scan_j: float = 0.3

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in vars(self).values()):
            raise ValueError("return rates must be finite and non-negative")


@dataclass(frozen=True)
class ReturnQuote:
    path: tuple[Position, ...]
    source: str
    local_version: int
    heading: float
    step_seconds: float
    distance_px: float
    turn_degrees: float
    movement_wh: float
    elapsed_wh: float
    scan_wh: float
    travel_seconds: float
    waiting_seconds: float
    scan_bound: int

    @property
    def cost_wh(self):
        return self.movement_wh + self.elapsed_wh + self.scan_wh


@dataclass(frozen=True)
class ReturnQuoteSelection:
    status: str
    quote: ReturnQuote | None
    rejected: tuple[tuple[str, str], ...]


def quote_return_path(
    slam: SlamSnapshot, path, start: Position, goal: Position, *, heading: float,
    step_seconds: float, confidence_threshold: float = 0.6,
    waiting_seconds: float = 0.0, source: str = "local",
    rates: ReturnEnergyRates = ReturnEnergyRates(),
) -> ReturnQuote | None:
    """Revalidate and price the exact dense polyline; None means uncertainty.

    Duplicated waypoints do not move, wait, turn or create additional sensor poses.
    Each nonzero dense edge waits once, including diagonal edges. At most one
    scan per visited pose is charged, including the initial pose. Static waiting
    adds airborne drain; extra heading changes require a new quotation.
    """
    if (not math.isfinite(heading) or not math.isfinite(step_seconds)
            or step_seconds <= 0 or not math.isfinite(waiting_seconds)
            or waiting_seconds < 0 or not math.isfinite(confidence_threshold)
            or not 0 <= confidence_threshold <= 1):
        raise ValueError("quote context must have finite heading, positive cadence and valid bounds")
    points = []
    for point in path:
        x, y = point
        if not (math.isfinite(x) and math.isfinite(y) and int(x) == x and int(y) == y):
            return None
        normalized = (int(x), int(y))
        if not points or normalized != points[-1]:
            points.append(normalized)
    if not points or points[0] != tuple(start) or points[-1] != tuple(goal):
        return None
    free = (slam.occupancy == FREE) & (slam.confidence >= confidence_threshold)
    ox, oy = slam.origin
    height, width = free.shape

    def supported(point):
        x, y = point[0] - ox, point[1] - oy
        return 0 <= x < width and 0 <= y < height and bool(free[y, x])

    if any(not supported(point) for point in points):
        return None
    distance = turns = 0.0
    previous_heading = heading % 360.0
    for first, second in zip(points, points[1:]):
        dx, dy = second[0] - first[0], second[1] - first[1]
        if max(abs(dx), abs(dy)) != 1:
            return None
        if dx and dy and not (supported((second[0], first[1]))
                              and supported((first[0], second[1]))):
            return None
        direction = math.degrees(math.atan2(dx, -dy)) % 360.0
        turns += abs((direction - previous_heading + 180.0) % 360.0 - 180.0)
        previous_heading = direction
        distance += math.hypot(dx, dy)
    travel_seconds = (len(points) - 1) * step_seconds
    scale = rates.acceleration / 3600.0
    return ReturnQuote(
        tuple(points), source, slam.version, heading % 360.0, step_seconds,
        distance, turns,
        scale * (distance * rates.meters_per_pixel * rates.move_j_per_m
                 + turns / 90.0 * rates.turn_j_per_90),
        scale * rates.airborne_w * (travel_seconds + waiting_seconds),
        scale * rates.scan_j * len(points),
        travel_seconds, waiting_seconds, len(points),
    )


def select_return_quote(
    slam: SlamSnapshot, start: Position, goal: Position, *, heading: float,
    step_seconds: float, highway: HighwayRoute | None = None,
    breadcrumb=(), alternative: HighwayRoute | None = None,
    incumbent: ReturnQuote | None = None, confidence_threshold: float = 0.6,
    waiting_seconds: float = 0.0, rates: ReturnEnergyRates = ReturnEnergyRates(),
) -> ReturnQuoteSelection:
    """Keep a revalidated incumbent unless a complete candidate is cheaper in Wh.

    Never reuse an old Wh value: changed heading, cadence, rates or wait bounds
    reprice the retained path. Changed endpoints require complete new evidence.
    A graph version is advisory; current local cell/corner support gates admission.
    Incomplete candidates cannot replace an incumbent or prove energy failure.
    """
    candidates = []
    if incumbent is not None:
        candidates.append((incumbent.source, "complete", incumbent.path))
    if highway is not None:
        candidates.append(("highway", highway.status, highway.path))
    if breadcrumb:
        candidates.append(("breadcrumb", "complete", breadcrumb))
    if alternative is not None:
        candidates.append(("local", alternative.status, alternative.path))
    best = None
    rejected = []
    for source, status, path in candidates:
        if status != "complete":
            rejected.append((source, status))
            continue
        quote = quote_return_path(
            slam, path, start, goal, heading=heading, step_seconds=step_seconds,
            confidence_threshold=confidence_threshold, waiting_seconds=waiting_seconds,
            source=source, rates=rates,
        )
        if quote is None:
            rejected.append((source, "unsupported_or_wrong_endpoint"))
        elif best is None or quote.cost_wh < best.cost_wh - 1e-12:
            best = quote
    return ReturnQuoteSelection("complete" if best is not None else "deferred",
                                best, tuple(rejected))
