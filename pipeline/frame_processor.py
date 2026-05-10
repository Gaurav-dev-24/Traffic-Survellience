"""Per-frame processing pipeline orchestrator.

``FrameProcessor`` is the central coordinator that wires together:

1. **Detection + Tracking** – ``Detector.detect_and_track()``
2. **ROI Filtering**        – ``ROIFilter.filter()``
3. **Line Counting**        – ``LineCounter.update()``
4. **Annotation**           – drawing bounding boxes, lines, overlay

The ``process()`` method accepts a raw BGR frame and returns an
annotated copy alongside the current cumulative counts dictionary.

Annotation layers (rendered in order):
    1. Semi-transparent ROI polygon fill + coloured outline
    2. ENTRY / EXIT count lines with labels
    3. Bounding boxes with category colour, label, track ID, confidence
    4. Semi-transparent count panel (top-left corner)
"""

from __future__ import annotations

import cv2
import numpy as np

from config.global_config import CONFIG
from core.detector import Detection, Detector
from logic.line_counter import LineCounter
from logic.roi_filter import ROIFilter
from utils.logger import get_logger

logger = get_logger(__name__)

_FONT = cv2.FONT_HERSHEY_SIMPLEX

_SHORT_LABEL: dict[str, str] = {
    "2_wheeler": "2W",
    "4_wheeler": "4W",
    "heavy_vehicle": "HV",
}


class FrameProcessor:
    """Orchestrates the complete per-frame processing pipeline.

    Args:
        detector: Configured ``Detector`` instance (YOLO + ByteTrack).
        roi_filter: Configured ``ROIFilter`` for active-side masking.
        line_counter: Stateful ``LineCounter`` for IN/OUT counting.
    """

    def __init__(
            self,
            detector: Detector,
            roi_filter: ROIFilter,
            line_counter: LineCounter,
    ) -> None:
        self._detector = detector
        self._roi_filter = roi_filter
        self._line_counter = line_counter

    # ── Public API ────────────────────────────────────────────────────────────

    def process(
            self, frame: np.ndarray, frame_idx: int
    ) -> tuple[np.ndarray, dict[str, dict[str, int]]]:
        """Run the full pipeline on one frame.

        Args:
            frame: Raw BGR NumPy array (H × W × 3).
            frame_idx: Zero-based frame index (used for periodic logging).

        Returns:
            ``(annotated_frame, counts_dict)`` where ``counts_dict`` has
            the shape ``{category: {"in": int, "out": int}}``.
        """
        # 1 ─ Detect and track
        detections = self._detector.detect_and_track(frame)

        # 2 ─ Keep only in-ROI detections
        filtered = self._roi_filter.filter(detections)

        # 3 ─ Update line counter for each filtered detection
        for det in filtered:
            self._line_counter.update(det.track_id, det.center, det.category)

        # 4 ─ Annotate a copy of the frame (never mutate the original)
        annotated = self._annotate(frame.copy(), filtered)

        counts = self._line_counter.get_counts()

        if frame_idx % 30 == 0:
            total_in = sum(v["in"] for v in counts.values())
            total_out = sum(v["out"] for v in counts.values())
            logger.info(
                f"Frame {frame_idx:>6} | tracked={len(filtered):>3} | "
                f"total IN={total_in} OUT={total_out}"
            )

        return annotated, counts

    # ── Annotation helpers ────────────────────────────────────────────────────

    def _annotate(
            self, frame: np.ndarray, detections: list[Detection]
    ) -> np.ndarray:
        frame = self._draw_roi(frame)
        frame = self._draw_count_lines(frame)
        frame = self._draw_detections(frame, detections)
        frame = self._draw_count_panel(frame)
        return frame

    def _draw_roi(self, frame: np.ndarray) -> np.ndarray:
        """Draw the ROI polygon with a semi-transparent fill + solid outline."""
        pts = np.array(CONFIG.ROI_POLYGON_POINTS, dtype=np.int32)

        # Transparent fill
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], color=(255, 255, 0))
        cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)

        # Solid outline
        cv2.polylines(
            frame,
            [pts],
            isClosed=True,
            color=CONFIG.ROI_COLOR,
            thickness=2,
        )
        return frame

    def _draw_count_lines(self, frame: np.ndarray) -> np.ndarray:
        """Draw the ENTRY and EXIT horizontal count lines."""
        x1e, y1e, x2e, y2e = CONFIG.ENTRY_LINE_COORDS
        x1x, y1x, x2x, y2x = CONFIG.EXIT_LINE_COORDS

        # Entry line
        cv2.line(frame, (x1e, y1e), (x2e, y2e), CONFIG.ENTRY_LINE_COLOR, 2)
        cv2.putText(
            frame, "ENTRY",
            (x1e + 6, y1e - 8),
            _FONT, 0.65, CONFIG.ENTRY_LINE_COLOR, 2, cv2.LINE_AA,
        )

        # Exit line
        cv2.line(frame, (x1x, y1x), (x2x, y2x), CONFIG.EXIT_LINE_COLOR, 2)
        cv2.putText(
            frame, "EXIT",
            (x1x + 6, y1x - 8),
            _FONT, 0.65, CONFIG.EXIT_LINE_COLOR, 2, cv2.LINE_AA,
        )
        return frame

    def _draw_detections(
            self, frame: np.ndarray, detections: list[Detection]
    ) -> np.ndarray:
        """Draw bounding box, category label, track ID, and confidence."""
        for det in detections:
            x1, y1, x2, y2 = (int(v) for v in det.bbox)
            color = CONFIG.BOX_COLORS.get(det.category, (200, 200, 200))
            short = _SHORT_LABEL.get(det.category, "?")
            label = f"{short} #{det.track_id}  {det.confidence:.2f}"

            # Bounding box
            cv2.rectangle(
                frame, (x1, y1), (x2, y2),
                color, CONFIG.LINE_THICKNESS,
            )

            # Label background
            (tw, th), baseline = cv2.getTextSize(
                label, _FONT, CONFIG.FONT_SCALE, 1
            )
            lbl_y1 = max(y1 - th - baseline - 6, 0)
            cv2.rectangle(
                frame,
                (x1, lbl_y1),
                (x1 + tw + 6, y1),
                color, cv2.FILLED,
            )

            # Label text
            cv2.putText(
                frame, label,
                (x1 + 3, y1 - baseline - 2),
                _FONT, CONFIG.FONT_SCALE, (0, 0, 0), 1, cv2.LINE_AA,
            )

            # Bottom-centre anchor dot (aids visual ROI debugging)
            cx, cy = (int(v) for v in det.bottom_center)
            cv2.circle(frame, (cx, cy), 3, color, -1)

        return frame

    def _draw_count_panel(self, frame: np.ndarray) -> np.ndarray:
        """Draw a semi-transparent count panel in the top-left corner."""
        counts = self._line_counter.get_counts()

        pad_x, pad_y = 10, 10
        line_h = 26
        panel_w = 280
        n_rows = len(counts)
        panel_h = 24 + n_rows * line_h + 8

        # Background rectangle
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (pad_x, pad_y),
            (pad_x + panel_w, pad_y + panel_h),
            (20, 20, 20), cv2.FILLED,
        )
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        # Header
        cv2.putText(
            frame, "VEHICLE COUNTS",
            (pad_x + 8, pad_y + 17),
            _FONT, 0.52, (220, 220, 220), 1, cv2.LINE_AA,
        )

        # Per-category rows
        for i, (cat, vals) in enumerate(counts.items()):
            short = _SHORT_LABEL.get(cat, cat)
            row_text = f"{short:>2}:  IN {vals['in']:>4}   OUT {vals['out']:>4}"
            row_y = pad_y + 22 + (i + 1) * line_h
            color = CONFIG.BOX_COLORS.get(cat, (200, 200, 200))
            cv2.putText(
                frame, row_text,
                (pad_x + 8, row_y),
                _FONT, 0.50, color, 1, cv2.LINE_AA,
            )

        return frame
