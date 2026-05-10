"""Global configuration for the Traffic Surveillance System.

All runtime parameters are centralised here. Edit values in this file
to adapt the system to a different camera, model, or road layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class GlobalConfig:
    """Immutable global configuration container.

    Attributes:
        MODEL_PATH: Path or Ultralytics hub name for the YOLO weights.
        CONFIDENCE_THRESHOLD: Minimum detection confidence (0–1).
        IOU_THRESHOLD: NMS IoU threshold (0–1).
        DEVICE: Inference device – "auto", "cpu", or GPU index string e.g. "0".
        INPUT_VIDEO_PATH: Path to the source traffic video.
        OUTPUT_VIDEO_PATH: Destination path for the annotated output video.
        FPS: Output video FPS; set to 0 to inherit from the source video.
        TRACKER_TYPE: Ultralytics tracker name ("bytetrack" or "botsort").
        TRACKER_CONFIG: Path to the tracker YAML config file.
        ROI_POLYGON_POINTS: Polygon vertices defining the active road side (x, y).
        ENTRY_LINE_COORDS: Horizontal entry count-line as (x1, y1, x2, y2).
        EXIT_LINE_COORDS: Horizontal exit count-line as (x1, y1, x2, y2).
        VEHICLE_CLASS_MAPPING: COCO class ID → custom vehicle category.
        LOG_FILE_PATH: Destination path for the rotating log file.
        LOG_LEVEL: Minimum log severity ("DEBUG", "INFO", "WARNING", "ERROR").
        STATS_OUTPUT_PATH: Destination path for the JSON stats file.
        CHART_OUTPUT_PATH: Destination path for the matplotlib bar-chart PNG.
        FONT_SCALE: OpenCV text scale factor.
        LINE_THICKNESS: OpenCV drawing line thickness.
        BOX_COLORS: BGR colour per vehicle category for bounding-box rendering.
        ENTRY_LINE_COLOR: BGR colour for the entry count-line.
        EXIT_LINE_COLOR: BGR colour for the exit count-line.
        ROI_COLOR: BGR colour for the ROI polygon outline.
        OVERLAY_ALPHA: Blend factor for semi-transparent overlays.
    """

    # ── Model ─────────────────────────────────────────────────────────────────
    MODEL_PATH: str = "yolov8n.pt"
    CONFIDENCE_THRESHOLD: float = 0.40
    IOU_THRESHOLD: float = 0.50
    DEVICE: str = "auto"

    # ── Video ─────────────────────────────────────────────────────────────────
    INPUT_VIDEO_PATH: str = "input_video/5.mp4"
    OUTPUT_VIDEO_PATH: str = "output_video/5.mp4"
    FPS: int = 30

    # ── Tracker ───────────────────────────────────────────────────────────────
    TRACKER_TYPE: str = "bytetrack"
    TRACKER_CONFIG: str = "config/bytetrack.yaml"

    # ── ROI Polygon ───────────────────────────────────────────────────────────
    # Default covers the full 1280×720 frame. Restrict to one lane in production.
    ROI_POLYGON_POINTS: List[Tuple[int, int]] = field(
        default_factory=lambda: [
            (0, 200),
            (1280, 200),
            (1280, 720),
            (0, 720),
        ]
    )

    # ── Counting Lines (x1, y1, x2, y2) ──────────────────────────────────────
    ENTRY_LINE_COORDS: Tuple[int, int, int, int] = (0, 360, 1280, 360)
    EXIT_LINE_COORDS: Tuple[int, int, int, int] = (0, 560, 1280, 560)

    # ── Vehicle Class Mapping (COCO class IDs) ────────────────────────────────
    VEHICLE_CLASS_MAPPING: Dict[int, str] = field(
        default_factory=lambda: {
            1: "2_wheeler",  # bicycle
            3: "2_wheeler",  # motorcycle
            2: "4_wheeler",  # car
            5: "heavy_vehicle",  # bus
            7: "heavy_vehicle",  # truck
        }
    )

    # ── Logging ───────────────────────────────────────────────────────────────
    LOG_FILE_PATH: str = "logs/traffic_surveillance.log"
    LOG_LEVEL: str = "INFO"

    # ── Output Paths ──────────────────────────────────────────────────────────
    STATS_OUTPUT_PATH: str = "output_video/stats.json"
    CHART_OUTPUT_PATH: str = "output_video/stats_chart.png"

    # ── Visualisation ─────────────────────────────────────────────────────────
    FONT_SCALE: float = 0.55
    LINE_THICKNESS: int = 2
    BOX_COLORS: Dict[str, Tuple[int, int, int]] = field(
        default_factory=lambda: {
            "2_wheeler": (0, 255, 0),
            "4_wheeler": (0, 165, 255),
            "heavy_vehicle": (0, 0, 255),
        }
    )
    ENTRY_LINE_COLOR: Tuple[int, int, int] = (0, 255, 0)
    EXIT_LINE_COLOR: Tuple[int, int, int] = (0, 0, 255)
    ROI_COLOR: Tuple[int, int, int] = (255, 255, 0)
    OVERLAY_ALPHA: float = 0.35


CONFIG = GlobalConfig()
