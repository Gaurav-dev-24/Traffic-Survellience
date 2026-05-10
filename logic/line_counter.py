"""Vehicle IN / OUT line-crossing counter.

Two horizontal counting lines are defined in configuration:

* **ENTRY_LINE** – vehicles crossing this line while moving *downward*
  (increasing Y) are counted as **IN**.
* **EXIT_LINE**  – vehicles crossing this line while moving *downward*
  are counted as **OUT**.

Direction mapping for reversed traffic flow::

    Downward crossing of ENTRY  → IN
    Upward   crossing of ENTRY  → OUT
    Downward crossing of EXIT   → OUT
    Upward   crossing of EXIT   → IN

Double-counting prevention:

    Each track ID is recorded in a per-line ``set`` the first time it
    crosses that line.  The entry for that ID is removed from the set
    once it crosses the *other* line, allowing the same physical vehicle
    to be counted again if it re-enters the monitored zone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config.global_config import CONFIG
from utils.logger import get_logger

logger = get_logger(__name__)

_ALL_CATEGORIES: list[str] = ["2_wheeler", "4_wheeler", "heavy_vehicle"]


# ── Data containers ───────────────────────────────────────────────────────────


@dataclass
class CountEvent:
    """Describes a single line-crossing count event.

    Attributes:
        track_id: Tracker-assigned unique vehicle ID.
        category: Vehicle category string.
        direction: ``"in"`` or ``"out"``.
        line: Which line was crossed – ``"entry"`` or ``"exit"``.
    """

    track_id: int
    category: str
    direction: str
    line: str


@dataclass
class VehicleCounts:
    """Stores cumulative IN / OUT tallies per vehicle category.

    Attributes:
        counts: Nested dict ``{category: {"in": int, "out": int}}``.
    """

    counts: dict[str, dict[str, int]] = field(
        default_factory=lambda: {
            cat: {"in": 0, "out": 0} for cat in _ALL_CATEGORIES
        }
    )

    def increment(self, category: str, direction: str) -> None:
        """Safely increment a counter cell.

        Args:
            category: Vehicle category key.
            direction: ``"in"`` or ``"out"``.
        """
        if category in self.counts and direction in ("in", "out"):
            self.counts[category][direction] += 1

    def to_dict(self) -> dict[str, dict[str, int]]:
        """Return a deep copy of the counts dictionary."""
        return {cat: dict(vals) for cat, vals in self.counts.items()}


# ── Main counter ──────────────────────────────────────────────────────────────


class LineCounter:
    """Stateful vehicle counter based on horizontal line crossings.

    Maintains per-track-ID position history and updates IN/OUT counts
    whenever a tracked vehicle's centroid crosses either the entry or
    the exit line.

    Args:
        entry_coords: ``(x1, y1, x2, y2)`` of the entry line (default from
            ``CONFIG``).  The effective Y-coordinate is the mean of y1 and y2.
        exit_coords: ``(x1, y1, x2, y2)`` of the exit line (default from
            ``CONFIG``).
    """

    def __init__(
            self,
            entry_coords: tuple[int, int, int, int] | None = None,
            exit_coords: tuple[int, int, int, int] | None = None,
    ) -> None:
        ec = entry_coords or CONFIG.ENTRY_LINE_COORDS
        xc = exit_coords or CONFIG.EXIT_LINE_COORDS

        self._entry_y: float = (ec[1] + ec[3]) / 2.0
        self._exit_y: float = (xc[1] + xc[3]) / 2.0

        # Tracks the last-seen centroid Y for each active track ID.
        self._prev_y: dict[int, float] = {}

        # Sets that record track IDs already counted at each line.
        # A track ID is removed from one set when it crosses the other,
        # preventing stale state from blocking re-entry counting.
        self._counted_entry: set[int] = set()
        self._counted_exit: set[int] = set()

        self._vehicle_counts = VehicleCounts()

        logger.info(
            f"LineCounter ready | entry Y={self._entry_y:.0f} | "
            f"exit Y={self._exit_y:.0f}"
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def update(
            self,
            track_id: int,
            center: tuple[float, float],
            category: str,
    ) -> list[CountEvent]:
        """Update the position of a tracked vehicle and check for crossings.

        Args:
            track_id: Unique ByteTrack identifier.
            center: ``(cx, cy)`` centroid of the bounding box in pixels.
            category: Vehicle category string.

        Returns:
            A (possibly empty) list of ``CountEvent`` objects generated
            during this update, one per crossing detected.
        """
        _cx, cy = center
        events: list[CountEvent] = []

        if track_id in self._prev_y:
            prev_y = self._prev_y[track_id]

            # ── Entry line ────────────────────────────────────────────────────
            if self._crossed(prev_y, cy, self._entry_y):
                if track_id not in self._counted_entry:
                    direction = "in" if cy > prev_y else "out"
                    self._counted_entry.add(track_id)
                    self._counted_exit.discard(track_id)
                    self._vehicle_counts.increment(category, direction)
                    event = CountEvent(track_id, category, direction, "entry")
                    events.append(event)
                    logger.debug(
                        f"[ENTRY] id={track_id} | {category} | {direction.upper()}"
                    )

            # ── Exit line ─────────────────────────────────────────────────────
            if self._crossed(prev_y, cy, self._exit_y):
                if track_id not in self._counted_exit:
                    direction = "out" if cy > prev_y else "in"
                    self._counted_exit.add(track_id)
                    self._counted_entry.discard(track_id)
                    self._vehicle_counts.increment(category, direction)
                    event = CountEvent(track_id, category, direction, "exit")
                    events.append(event)
                    logger.debug(
                        f"[EXIT]  id={track_id} | {category} | {direction.upper()}"
                    )

        self._prev_y[track_id] = cy
        return events

    def get_counts(self) -> dict[str, dict[str, int]]:
        """Return the current cumulative count dictionary (deep copy)."""
        return self._vehicle_counts.to_dict()

    def reset(self) -> None:
        """Clear all tracking state and reset counts to zero."""
        self._prev_y.clear()
        self._counted_entry.clear()
        self._counted_exit.clear()
        self._vehicle_counts = VehicleCounts()
        logger.info("LineCounter state reset.")

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _crossed(prev_y: float, curr_y: float, line_y: float) -> bool:
        """Return ``True`` if the centroid moved from one side of ``line_y``
        to the other between the previous and current frame.

        Args:
            prev_y: Centroid Y in the previous frame.
            curr_y: Centroid Y in the current frame.
            line_y: Y-coordinate of the horizontal line.
        """
        return (prev_y < line_y <= curr_y) or (prev_y > line_y >= curr_y)
