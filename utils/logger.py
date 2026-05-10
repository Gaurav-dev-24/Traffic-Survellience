"""Centralised logging setup using Loguru.

Call ``setup_logger()`` once at application startup (in main.py) before
importing any other module that uses ``get_logger()``.

Usage::

    from utils.logger import setup_logger, get_logger

    setup_logger()
    logger = get_logger(__name__)
    logger.info("System started.")
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from loguru import logger as _loguru_logger


def setup_logger() -> None:
    """Configure the global Loguru logger with console and rotating file sinks.

    Must be called once at the very start of ``main.py`` before any other
    module emits log records.
    """
    # Import here to avoid circular import at module-load time.
    from config.global_config import CONFIG

    log_path = Path(CONFIG.LOG_FILE_PATH)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    _loguru_logger.remove()

    _loguru_logger.add(
        sys.stdout,
        level=CONFIG.LOG_LEVEL,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{extra[name]}</cyan> - "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    _loguru_logger.add(
        str(log_path),
        level=CONFIG.LOG_LEVEL,
        format=(
            "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
            "{extra[name]} - {message}"
        ),
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        enqueue=True,
    )


def get_logger(name: str) -> Any:
    """Return a Loguru logger instance bound with the calling module name.

    Args:
        name: Typically ``__name__`` of the calling module.

    Returns:
        A Loguru logger bound with ``name`` as extra context.
    """
    return _loguru_logger.bind(name=name)
