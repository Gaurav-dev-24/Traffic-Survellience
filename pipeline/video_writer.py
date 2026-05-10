"""Annotated output video writer.

``VideoWriter`` wraps ``cv2.VideoWriter`` with:

* A context manager that guarantees release on exit (including errors).
* Automatic creation of the output directory.
* A ``frames_written`` counter for progress reporting.

Example::

    with VideoWriter(fps=25.0, width=1280, height=720) as writer:
        for annotated_frame in frames:
            writer.write(annotated_frame)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config.global_config import CONFIG
from utils.logger import get_logger

logger = get_logger(__name__)


class VideoWriter:
    """Thin, safe wrapper around ``cv2.VideoWriter``.

    Args:
        fps: Frames-per-second of the output video.
        width: Frame width in pixels.
        height: Frame height in pixels.
        output_path: Destination file path.  Defaults to
            ``CONFIG.OUTPUT_VIDEO_PATH`` when ``None``.
    """

    _FOURCC: str = "mp4v"

    def __init__(
            self,
            fps: float,
            width: int,
            height: int,
            output_path: str | None = None,
    ) -> None:
        self._path: str = output_path or CONFIG.OUTPUT_VIDEO_PATH
        self._fps: float = fps
        self._width: int = width
        self._height: int = height
        self._writer: Optional[cv2.VideoWriter] = None
        self._frames_written: int = 0

    # ── Context manager ───────────────────────────────────────────────────────

    def __enter__(self) -> "VideoWriter":
        self.open()
        return self

    def __exit__(self, *_args: object) -> None:
        self.release()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def open(self) -> None:
        """Initialise the underlying ``cv2.VideoWriter``.

        Creates parent directories automatically.

        Raises:
            RuntimeError: If OpenCV cannot open the writer (e.g. codec
                not available or path not writable).
        """
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*self._FOURCC)
        self._writer = cv2.VideoWriter(
            self._path,
            fourcc,
            self._fps,
            (self._width, self._height),
        )

        if not self._writer.isOpened():
            raise RuntimeError(
                f"cv2.VideoWriter failed to open: '{self._path}'. "
                "Ensure the output directory is writable and the codec is available."
            )

        logger.info(
            f"VideoWriter opened: {self._path} | "
            f"{self._width}×{self._height} @ {self._fps:.2f} FPS"
        )

    def release(self) -> None:
        """Flush and release the VideoWriter resource."""
        if self._writer is not None and self._writer.isOpened():
            self._writer.release()
            logger.info(
                f"VideoWriter released | "
                f"frames written: {self._frames_written} → {self._path}"
            )

    # ── Frame writing ─────────────────────────────────────────────────────────

    def write(self, frame: np.ndarray) -> None:
        """Write a single BGR frame to the output video.

        Silently skips if the writer is not open (e.g. after an error
        during ``open()``), so the main loop does not need to guard
        every call.

        Args:
            frame: BGR NumPy array with dimensions matching those
                supplied to the constructor.
        """
        if self._writer is not None and self._writer.isOpened():
            self._writer.write(frame)
            self._frames_written += 1

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def frames_written(self) -> int:
        """Total frames written since ``open()`` was called."""
        return self._frames_written

    @property
    def output_path(self) -> str:
        """Destination file path as a string."""
        return self._path
