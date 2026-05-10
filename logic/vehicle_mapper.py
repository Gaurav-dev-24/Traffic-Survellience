"""YOLO class ID → vehicle category mapping.

``VehicleMapper`` is a thin helper that encapsulates the mapping table
from ``GlobalConfig`` and provides convenience query methods used by
other modules.

The three supported categories mirror the project requirement:

* ``"2_wheeler"``  – bicycles, motorcycles, scooters
* ``"4_wheeler"``  – cars, auto-rickshaws, mini-tempos
* ``"heavy_vehicle"`` – buses, trucks

COCO class IDs used (default mapping)::

    1  → bicycle      → 2_wheeler
    3  → motorcycle   → 2_wheeler
    2  → car          → 4_wheeler
    5  → bus          → heavy_vehicle
    7  → truck        → heavy_vehicle
"""

from __future__ import annotations

from enum import Enum

from config.global_config import CONFIG
from utils.logger import get_logger

logger = get_logger(__name__)


class VehicleCategory(str, Enum):
    """Enumeration of supported vehicle categories.

    Inherits from ``str`` so values can be used directly as dictionary
    keys and in formatted strings without additional casting.
    """

    TWO_WHEELER = "2_wheeler"
    FOUR_WHEELER = "4_wheeler"
    HEAVY_VEHICLE = "heavy_vehicle"


class VehicleMapper:
    """Maps YOLO COCO class IDs to custom vehicle category strings.

    Built from ``CONFIG.VEHICLE_CLASS_MAPPING``; the mapping is
    immutable after construction.

    Example::

        mapper = VehicleMapper()
        category = mapper.get_category(3)   # → "2_wheeler"
        is_veh   = mapper.is_vehicle(99)    # → False
    """

    def __init__(self) -> None:
        self._mapping: dict[int, str] = dict(CONFIG.VEHICLE_CLASS_MAPPING)
        logger.info(
            f"VehicleMapper initialised | "
            f"{len(self._mapping)} class(es) mapped across "
            f"{len(self.all_categories())} categorie(s)."
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def get_category(self, class_id: int) -> str | None:
        """Return the category string for a COCO class ID, or ``None``.

        Args:
            class_id: Integer COCO class ID from YOLO output.

        Returns:
            Category string (e.g. ``"2_wheeler"``) or ``None`` if the
            class is not a tracked vehicle.
        """
        return self._mapping.get(class_id)

    def is_vehicle(self, class_id: int) -> bool:
        """Return ``True`` if the class ID maps to any tracked category.

        Args:
            class_id: Integer COCO class ID.
        """
        return class_id in self._mapping

    def all_vehicle_class_ids(self) -> list[int]:
        """Return all COCO class IDs that are tracked vehicles."""
        return list(self._mapping.keys())

    @staticmethod
    def all_categories() -> list[str]:
        """Return the full list of supported category strings."""
        return [c.value for c in VehicleCategory]
