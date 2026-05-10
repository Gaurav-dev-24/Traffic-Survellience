"""YOLO inference wrapper with integrated ByteTrack tracking.

``Detector`` is the bridge between the raw YOLO ``Results`` object and
the rest of the pipeline.  It runs ``model.track()`` on every frame,
parses the output into strongly-typed ``Detection`` dataclasses, and
discards any class that is not mapped to a vehicle category.

Typical usage::

    model   = ModelLoader.load()
    tracker = Tracker()
    det     = Detector(model, tracker)

    detections: list[Detection] = det.detect_and_track(frame)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

from config.global_config import CONFIG
from core.tracker import Tracker
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Detection:
    """A single vehicle detection with tracking metadata.

    Attributes:
        track_id: Unique integer ID assigned by ByteTrack.
        class_id: COCO class index returned by YOLO.
        category: Human-readable vehicle category (e.g. ``"2_wheeler"``).
        bbox: Bounding-box as ``(x1, y1, x2, y2)`` in pixel coordinates.
        confidence: YOLO detection confidence score (0–1).
    """

    track_id: int
    class_id: int
    category: str
    bbox: tuple[float, float, float, float]
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        """Return the horizontal and vertical centre of the bounding box."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Return the bottom-centre point – used for ROI polygon testing."""
        x1, _y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)


class Detector:
    """Runs YOLO detection + ByteTrack tracking on individual frames.

    Wraps ``model.track()`` and translates ``ultralytics.engine.Results``
    into a clean list of ``Detection`` objects, filtering out any
    classes that are not in ``VEHICLE_CLASS_MAPPING``.

    Args:
        model: A loaded and device-placed ``YOLO`` instance.
        tracker: A configured ``Tracker`` providing the YAML path.
    """

    def __init__(self, model: YOLO, tracker: Tracker) -> None:
        self._model = model
        self._tracker = tracker
        self._vehicle_classes: list[int] = list(
            CONFIG.VEHICLE_CLASS_MAPPING.keys()
        )
        logger.info(
            f"Detector initialised | "
            f"classes: {self._vehicle_classes} | "
            f"conf: {CONFIG.CONFIDENCE_THRESHOLD} | "
            f"iou: {CONFIG.IOU_THRESHOLD}"
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def detect_and_track(self, frame: np.ndarray) -> list[Detection]:
        """Run detection and tracking on a single BGR frame.

        Args:
            frame: A raw BGR NumPy array (H × W × 3).

        Returns:
            A list of ``Detection`` objects (may be empty when no
            vehicles are visible or all detections are below threshold).
        """
        try:
            results = self._model.track(
                source=frame,
                persist=True,
                conf=CONFIG.CONFIDENCE_THRESHOLD,
                iou=CONFIG.IOU_THRESHOLD,
                classes=self._vehicle_classes,
                tracker=self._tracker.yaml_path,
                verbose=False,
            )
        except Exception as exc:
            logger.error(f"model.track() raised an exception: {exc}")
            return []

        return self._parse_results(results)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _parse_results(self, results: list) -> list[Detection]:
        """Parse Ultralytics Results into Detection dataclasses.

        Args:
            results: Raw list returned by ``model.track()``.

        Returns:
            Filtered, typed list of ``Detection`` objects.
        """
        detections: list[Detection] = []

        if not results or results[0].boxes is None:
            return detections

        boxes = results[0].boxes

        # ByteTrack assigns IDs; they are None when no object has been tracked.
        if boxes.id is None:
            return detections

        bboxes = boxes.xyxy.cpu().numpy()
        track_ids = boxes.id.cpu().numpy().astype(int)
        class_ids = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()

        for bbox, track_id, class_id, conf in zip(
                bboxes, track_ids, class_ids, confidences
        ):
            class_id_int = int(class_id)
            category = CONFIG.VEHICLE_CLASS_MAPPING.get(class_id_int)

            if category is None:
                continue

            detections.append(
                Detection(
                    track_id=int(track_id),
                    class_id=class_id_int,
                    category=category,
                    bbox=(
                        float(bbox[0]),
                        float(bbox[1]),
                        float(bbox[2]),
                        float(bbox[3]),
                    ),
                    confidence=float(conf),
                )
            )

        return detections
