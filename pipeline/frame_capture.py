"""Video frame capture with validation and generator-based iteration.

``FrameCapture`` wraps ``cv2.VideoCapture`` and exposes:

* A context manager (``with FrameCapture() as cap:``) that guarantees
  the underlying capture is released.
* A generator ``frames()`` that yields ``(frame_index, frame)`` pairs
  until the video is exhausted or the capture is closed.
* Read-only properties for FPS, dimensions, and total frame count.

The effective FPS used for output is determined by ``CONFIG.FPS``:
set it to ``0`` to inherit the source video's native FPS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Generator, Optional

import cv2
import numpy as np

from config.global_config import CONFIG
from utils.logger import get_logger

logger = get_logger(__name__)


class FrameCapture:
    """OpenCV VideoCapture wrapper with validation and generator support.

    Args:
        video_path: Path to the input video file.  Defaults to
            ``CONFIG.INPUT_VIDEO_PATH`` when ``None``.

    Raises:
        FileNotFoundError: If the file does not exist on disk.
        RuntimeError: If OpenCV cannot open the video.
    """

    def __init__(self, video_path: str | None = None) -> None:
        self._path: str = video_path or CONFIG.INPUT_VIDEO_PATH
        self._cap: Optional[cv2.VideoCapture] = None

        self._fps: float = 0.0
        self._width: int = 0
        self._height: int = 0
        self._total_frames: int = 0

    # ── Context manager ───────────────────────────────────────────────────────

    def __enter__(self) -> "FrameCapture":
        self.open()
        return self

    def __exit__(self, *_args: object) -> None:
        self.release()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def open(self) -> None:
        """Open the video file and read stream metadata.

        Raises:
            FileNotFoundError: If the path does not exist.
            RuntimeError: If OpenCV fails to open the stream.
        """
        if not Path(self._path).exists():
            raise FileNotFoundError(
                f"Input video not found: '{self._path}'. "
                "Update INPUT_VIDEO_PATH in config/global_config.py."
            )

        self._cap = cv2.VideoCapture(self._path)

        if not self._cap.isOpened():
            raise RuntimeError(
                f"cv2.VideoCapture could not open: '{self._path}'.")

        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(
            f"Video opened: {self._path} | "
            f"{self._width}×{self._height} @ {self._fps:.2f} FPS | "
            f"Total frames: {self._total_frames}"
        )

    def release(self) -> None:
        """Release the VideoCapture resource if it is still open."""
        if self._cap is not None and self._cap.isOpened():
            self._cap.release()
            logger.info("VideoCapture released.")

    # ── Frame access ──────────────────────────────────────────────────────────

    def read_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        """Read and return the next frame.

        Returns:
            ``(True, frame_array)`` on success, ``(False, None)`` at
            end-of-file or on a read error.
        """
        if self._cap is None:
            return False, None

        ret, frame = self._cap.read()
        return ret, frame if ret else None

    def frames(self) -> Generator[tuple[int, np.ndarray], None, None]:
        """Yield ``(frame_index, frame)`` until the video is exhausted.

        Yields:
            Tuples of ``(int, np.ndarray)`` where the integer is the
            zero-based frame index.
        """
        idx = 0
        while True:
            ret, frame = self.read_frame()
            if not ret or frame is None:
                logger.info(f"End of video reached at frame {idx}.")
                break
            yield idx, frame
            idx += 1

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def fps(self) -> float:
        """Effective FPS: config override when non-zero, else source FPS."""
        return float(CONFIG.FPS) if CONFIG.FPS > 0 else self._fps

    @property
    def width(self) -> int:
        """Frame width in pixels."""
        return self._width

    @property
    def height(self) -> int:
        """Frame height in pixels."""
        return self._height

    @property
    def total_frames(self) -> int:
        """Total number of frames in the source video (0 if unknown)."""
        return self._total_frames
