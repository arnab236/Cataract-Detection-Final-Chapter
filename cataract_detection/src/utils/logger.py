"""Lightweight training logger writing to both console and a timestamped file."""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime


def get_logger(
    name: str = "cataract",
    log_dir: str = "outputs/logs",
    level: int = logging.INFO,
) -> logging.Logger:
    """Create (or fetch) a logger that streams to console and a file.

    The file is named with the current timestamp so successive runs do not
    overwrite each other.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers if called multiple times.
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    # File handler
    os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fh = logging.FileHandler(os.path.join(log_dir, f"train_{stamp}.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.propagate = False
    return logger
