"""ByteTrack tracker configuration wrapper.

This module provides a thin abstraction over the Ultralytics ByteTrack
integration.  Rather than scattering tracker YAML path resolution across
the codebase, ``Tracker`` acts as the single source of truth for how
tracking is configured and which YAML file is passed to
``model.track()``.

Example::

    tracker = Tracker()
    results = model.track(
        source=frame,
        persist=True,
        tracker=tracker.yaml_path,
    )
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from config.global_config import CONFIG
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TrackerConfig:
    """Mirrors the key ByteTrack hyper-parameters for documentation purposes.

    The actual values are read from the YAML file; this dataclass is kept
    as an in-code reference and can be used for validation if required.

    Attributes:
        tracker_type: Algorithm identifier ("bytetrack" or "botsort").
        track_high_thresh: High-confidence detection threshold.
        track_low_thresh: Low-confidence detection threshold.
        new_track_thresh: Score required to open a new track.
        track_buffer: Frames to retain a lost track before deletion.
        match_thresh: IoU match threshold for the assignment step.
    """

    tracker_type: str = "bytetrack"
    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    track_buffer: int = 30
    match_thresh: float = 0.8


class Tracker:
    """Resolves and exposes the tracker YAML path used by ``Detector``.

    On instantiation the class checks whether a project-local YAML
    (``config/bytetrack.yaml``) exists and prefers it over the
    Ultralytics package-bundled default.

    Attributes:
        yaml_path: The resolved path string passed to ``model.track()``.
        config: Reference ``TrackerConfig`` dataclass (informational).
    """

    def __init__(self, tracker_config: TrackerConfig | None = None) -> None:
        self._tracker_config = tracker_config or TrackerConfig()
        self._yaml_path = self._resolve_yaml()
        logger.info(
            f"Tracker initialised | type: {self._tracker_config.tracker_type} "
            f"| config: {self._yaml_path}"
        )

    # ── Public API ────────────────────────────────────────────────────────────

    @property
    def yaml_path(self) -> str:
        """YAML path string to pass directly to ``model.track(tracker=…)``."""
        return self._yaml_path

    @property
    def config(self) -> TrackerConfig:
        """Informational reference configuration."""
        return self._tracker_config

    # ── Internal ──────────────────────────────────────────────────────────────

    def _resolve_yaml(self) -> str:
        """Return the best available tracker YAML path.

        Priority:
        1. ``CONFIG.TRACKER_CONFIG`` if the file exists on disk.
        2. Ultralytics bundled default (``"bytetrack.yaml"``).
        """
        custom = Path(CONFIG.TRACKER_CONFIG)
        if custom.exists():
            logger.debug(f"Using project-local tracker config: {custom}")
            return str(custom)

        fallback = f"{CONFIG.TRACKER_TYPE}.yaml"
        logger.debug(
            f"Project-local tracker config not found at '{custom}'. "
            f"Falling back to Ultralytics default: '{fallback}'."
        )
        return fallback
