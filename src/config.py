"""Project paths, defaults, and logging configuration."""

from __future__ import annotations

import logging
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
RAW_DATA_DIR: Path = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR: Path = PROJECT_ROOT / "data" / "processed"
DEFAULT_CUSTOMERS: int = 100_000
DEFAULT_PRODUCTS: int = 10_000
DEFAULT_ORDERS: int = 1_000_000
DEFAULT_RANDOM_SEED: int = 42


def configure_logging(level: int = logging.INFO) -> None:
    """Configure consistent console logging for command-line scripts."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

