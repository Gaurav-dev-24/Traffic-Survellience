"""Graceful-shutdown handler.

Registers OS signal handlers for SIGINT (Ctrl+C) and SIGTERM so the
pipeline can finish writing the output video and flush all logs before
the process exits.

Usage::

    from utils.kill_switch import KillSwitch

    ks = KillSwitch()
    ks.register_callback(writer.release)

    while not ks.should_stop:
        process_next_frame()
"""

from __future__ import annotations

import signal
import threading
from typing import Callable

from utils.logger import get_logger

logger = get_logger(__name__)


class KillSwitch:
    """Thread-safe graceful-shutdown coordinator.

    Attributes:
        should_stop: ``True`` once a shutdown signal has been received.
    """

    def __init__(self) -> None:
        self._stop_event: threading.Event = threading.Event()
        self._callbacks: list[Callable[[], None]] = []

        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)
        logger.info("KillSwitch armed (SIGINT + SIGTERM).")

    # ── Public API ────────────────────────────────────────────────────────────

    def register_callback(self, callback: Callable[[], None]) -> None:
        """Register a cleanup callable to be invoked on shutdown.

        Args:
            callback: Zero-argument callable (e.g. ``writer.release``).
        """
        self._callbacks.append(callback)

    @property
    def should_stop(self) -> bool:
        """Return ``True`` if a shutdown signal has been received."""
        return self._stop_event.is_set()

    def stop(self) -> None:
        """Programmatically trigger shutdown without a system signal."""
        self._trigger_shutdown(reason="manual stop")

    # ── Internal ──────────────────────────────────────────────────────────────

    def _handle_signal(self, signum: int, _frame: object) -> None:
        self._trigger_shutdown(reason=f"signal {signum}")

    def _trigger_shutdown(self, reason: str) -> None:
        if self._stop_event.is_set():
            return

        logger.warning(
            f"Shutdown initiated [{reason}]. Running cleanup callbacks…")
        self._stop_event.set()

        for cb in self._callbacks:
            try:
                cb()
            except Exception as exc:
                logger.error(f"Cleanup callback raised an exception: {exc}")

        logger.info("All cleanup callbacks completed.")
