"""
Centralized logging configuration for Neighborhood Intelligence.

Called ONCE at application startup. All module loggers (getLogger(__name__))
inherit configuration from the root logger set up here.

Why a separate module instead of logging.basicConfig():
- basicConfig() is a one-shot function: only the first call has any effect.
  In a multi-module project, you can't reliably control logging from multiple places.
- This module gives us a single, explicit entry point for all logging config.
- We can add structured logging, remote sinks, or per-module overrides here
  without touching any other module.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path

from ni.config import LoggingConfig

# Format: "2024-01-15 14:32:01,456 [ni.ingest.camera_stream] INFO: message"
_LOG_FORMAT = "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(config: LoggingConfig) -> None:
    """
    Configure the root logger. Call this exactly once at application startup.

    Sets up:
    - Console handler (always): outputs to stderr so stdout stays clean for data
    - Rotating file handler (if config.file is set): caps log size automatically

    Args:
        config: LoggingConfig from AppConfig (level, optional file path)
    """
    level = getattr(logging, config.level.upper(), logging.INFO)

    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)

    handlers: list[logging.Handler] = []

    # Console handler — always present
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    handlers.append(console)

    # Rotating file handler — only if a log file path is configured
    if config.file:
        log_path = Path(config.file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        # 10MB per file, keep 5 backups → max 60MB total log storage
        file_handler = logging.handlers.RotatingFileHandler(
            filename=log_path,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)

    # Configure the ROOT logger — all module loggers inherit from this
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()  # remove any handlers set by earlier basicConfig() calls
    for handler in handlers:
        root_logger.addHandler(handler)

    # Quiet down noisy third-party libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)

    logger = logging.getLogger(__name__)
    logger.info(
        f"Logging initialized: level={config.level.upper()}, "
        f"file={config.file or 'disabled'}"
    )
