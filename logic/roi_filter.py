"""Active-side ROI polygon filter.

``ROIFilter`` uses ``cv2.pointPolygonTest`` to decide whether a
detection's *bottom-centre* point falls inside the configured polygon.
Only detections inside the polygon are forwarded to the line counter
and visualiser, effectively limiting counting to one side of the road.

The ROI polygon is defined by ``CONFIG.ROI_POLYGON_POINTS`` as a list
of ``(x, y)`` integer tuples in pixel space.

Example::

    roi = ROIFilter()
    kept = roi.filter(detections)   # list[Detection]
"""

from __future__ import annotations

import cv2
import numpy as np

from config.global_config import CONFIG
from core.detector import Detection
from utils.logger import get_logger

logger = get_logger(__name__)


class ROIFilter:
    """Spatial filter that retains only detections inside the ROI polygon.

    The polygon is constructed once at initialisation from
    ``CONFIG.ROI_POLYGON_POINTS`` and reused for every frame.

    Attributes:
        polygon: Closed ``np.ndarray`` of shape ``(N, 1, 2)`` in the
            format expected by ``cv2.pointPolygonTest``.
    """

    def __init__(self) -> None:
        pts = np.array(CONFIG.ROI_POLYGON_POINTS, dtype=np.int32)
        # Reshape to (N, 1, 2) for OpenCV contour functions
        self._polygon: np.ndarray = pts.reshape((-1, 1, 2))
        logger.info(
            f"ROIFilter initialised | "
            f"{len(CONFIG.ROI_POLYGON_POINTS)} vertices."
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def is_inside(self, point: tuple[float, float]) -> bool:
        """Test whether ``point`` lies inside (or on the edge of) the polygon.

        Args:
            point: ``(x, y)`` pixel coordinate to test.

        Returns:
            ``True`` if the point is inside or on the boundary.
        """
        result = cv2.pointPolygonTest(
            self._polygon, (float(point[0]), float(point[1])),
            measureDist=False
        )
        return result >= 0.0

    def filter(self, detections: list[Detection]) -> list[Detection]:
        """Return only detections whose bottom-centre is inside the ROI.

        Using *bottom-centre* rather than the geometric centre of the
        bounding box anchors the detection to the road surface, which
        is more representative for polygon-based lane filtering.

        Args:
            detections: Full list of ``Detection`` objects from the detector.

        Returns:
            Filtered list containing only in-ROI detections.
        """
        return [d for d in detections if self.is_inside(d.bottom_center)]

    def get_polygon_array(self) -> np.ndarray:
        """Return the polygon as a flat ``(N, 2)`` int32 array for drawing.

        Returns:
            NumPy array suitable for ``cv2.polylines`` / ``cv2.fillPoly``.
        """
        return self._polygon.reshape((-1, 2))
