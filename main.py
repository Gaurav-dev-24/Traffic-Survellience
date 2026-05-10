"""Traffic Surveillance System – entry point.

Run::

    python main.py

Optionally override input/output paths via environment variables or by
editing ``config/global_config.py`` directly.

Shutdown:
    Press Ctrl+C at any time.  The kill switch ensures the VideoWriter
    is properly released so the partial output video is always saved.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# ── Ensure project root is on sys.path ────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ── Logger must be configured before any other project import ─────────────────
from utils.logger import setup_logger

setup_logger()

from utils.logger import get_logger

logger = get_logger(__name__)

# ── Project imports ───────────────────────────────────────────────────────────
from config.global_config import CONFIG
from core.detector import Detector
from core.model_loader import ModelLoader
from core.tracker import Tracker
from logic.line_counter import LineCounter
from logic.roi_filter import ROIFilter
from logic.vehicle_mapper import VehicleMapper
from pipeline.stats_generator import StatsGenerator
from pipeline.video_writer import VideoWriter
from pipeline.frame_capture import FrameCapture
from pipeline.frame_processor import FrameProcessor
from utils.kill_switch import KillSwitch


def main() -> None:
    """Initialize all components and run the frame-processing loop."""
    logger.info("=" * 60)
    logger.info("  Traffic Surveillance System  –  starting")
    logger.info("=" * 60)
    logger.info(f"  Input  : {CONFIG.INPUT_VIDEO_PATH}")
    logger.info(f"  Output : {CONFIG.OUTPUT_VIDEO_PATH}")
    logger.info(f"  Model  : {CONFIG.MODEL_PATH}")
    logger.info(f"  Tracker: {CONFIG.TRACKER_TYPE}")
    logger.info("=" * 60)

    # ── Kill switch (Ctrl+C / SIGTERM handler) ────────────────────────────────
    kill_switch = KillSwitch()

    # ── Core components ───────────────────────────────────────────────────────
    model = ModelLoader.load()
    tracker = Tracker()
    detector = Detector(model, tracker)

    # ── Logic components ──────────────────────────────────────────────────────
    VehicleMapper()  # Logs mapping info on construction; used inside Detector
    roi_filter = ROIFilter()
    line_counter = LineCounter()

    # ── Pipeline ──────────────────────────────────────────────────────────────
    processor = FrameProcessor(detector, roi_filter, line_counter)

    start_time = time.perf_counter()
    frames_processed = 0

    try:
        with FrameCapture() as capture:
            kill_switch.register_callback(capture.release)

            with VideoWriter(
                    fps=capture.fps,
                    width=capture.width,
                    height=capture.height,
            ) as writer:
                kill_switch.register_callback(writer.release)

                for frame_idx, frame in capture.frames():
                    if kill_switch.should_stop:
                        logger.warning(
                            "Kill switch active – exiting frame loop."
                        )
                        break

                    try:
                        annotated, _counts = processor.process(frame,
                                                               frame_idx)
                        writer.write(annotated)
                        frames_processed += 1

                    except Exception as exc:
                        logger.error(
                            f"Frame {frame_idx} processing error: {exc}. "
                            "Writing raw frame and continuing."
                        )
                        writer.write(frame)
                        frames_processed += 1

    except FileNotFoundError as exc:
        logger.error(str(exc))
        logger.error(
            "Set INPUT_VIDEO_PATH in config/global_config.py and retry."
        )
        sys.exit(1)

    except RuntimeError as exc:
        logger.error(f"Fatal runtime error: {exc}")
        sys.exit(1)

    # ── Final statistics ──────────────────────────────────────────────────────
    elapsed = time.perf_counter() - start_time
    avg_fps = frames_processed / elapsed if elapsed > 0 else 0.0

    logger.info(
        f"Processing complete | "
        f"frames={frames_processed} | "
        f"elapsed={elapsed:.1f}s | "
        f"avg={avg_fps:.1f} FPS"
    )

    final_counts = line_counter.get_counts()
    stats = StatsGenerator(final_counts)
    stats.save_all()

    logger.info("Traffic Surveillance System finished successfully.")


if __name__ == "__main__":
    main()
