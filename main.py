"""Generate e-commerce data and save the outputs as Parquet files."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from time import perf_counter

from src import config
from src.data_generator import SyntheticDataGenerator

LOGGER = logging.getLogger(__name__)


def format_file_size(size_bytes: int) -> str:
    """Format a file size in bytes as a readable MiB value."""
    mib = size_bytes / (1024 * 1024)
    return f"{mib:,.2f} MiB"


def main() -> int:
    """Generate all datasets, save Parquet files, and report runtime and sizes."""
    config.configure_logging()
    start_time = perf_counter()
    output_files: dict[str, Path] = {
        "customers": config.RAW_DATA_DIR / "customers.parquet",
        "products": config.RAW_DATA_DIR / "products.parquet",
        "orders": config.RAW_DATA_DIR / "orders.parquet",
    }

    try:
        config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        generator = SyntheticDataGenerator(
            customer_count=config.DEFAULT_CUSTOMERS,
            product_count=config.DEFAULT_PRODUCTS,
            order_count=config.DEFAULT_ORDERS,
            seed=config.DEFAULT_RANDOM_SEED,
        )
        customers, products, orders = generator.generate_all()

        datasets = {
            "customers": customers,
            "products": products,
            "orders": orders,
        }
        for name, dataframe in datasets.items():
            dataframe.to_parquet(output_files[name], index=False)
            LOGGER.info("Saved %s data to %s", name, output_files[name])

        elapsed_seconds = perf_counter() - start_time
        print(f"Generation and save time: {elapsed_seconds:.2f} seconds")
        print("Parquet file sizes:")
        for name, path in output_files.items():
            print(f"  {name}: {format_file_size(path.stat().st_size)} ({path})")
        return 0
    except Exception:
        LOGGER.exception("E-commerce data generation or Parquet writing failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
