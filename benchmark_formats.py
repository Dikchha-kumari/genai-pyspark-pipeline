"""Benchmark CSV, XLSX, Parquet, ORC, and Feather file formats."""

from __future__ import annotations

import gc
import logging
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.orc as orc

from src.config import PROJECT_ROOT, configure_logging

LOGGER = logging.getLogger(__name__)
ROW_COUNT = 500_000
CPU_TDP_WATTS = 65.0
BYTES_PER_MB = 1_000_000


@dataclass(frozen=True)
class OperationMetrics:
    """Timing and peak traced memory for one read or write operation."""

    elapsed_seconds: float
    cpu_seconds: float
    peak_memory_bytes: int


@dataclass(frozen=True)
class FormatMetrics:
    """Benchmark results for one file format."""

    file_size_bytes: int
    write: OperationMetrics
    read: OperationMetrics

    @property
    def peak_memory_bytes(self) -> int:
        """Return the larger traced-memory peak from read or write."""
        return max(self.write.peak_memory_bytes, self.read.peak_memory_bytes)

    @property
    def cpu_seconds(self) -> float:
        """Return combined write and read process CPU time."""
        return self.write.cpu_seconds + self.read.cpu_seconds

    @property
    def energy_wh(self) -> float:
        """Estimate energy in Wh from CPU time and the configured TDP."""
        return self.cpu_seconds * CPU_TDP_WATTS / 3600


def create_dataframe(row_count: int = ROW_COUNT, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic synthetic DataFrame with the requested columns."""
    if row_count < 1:
        raise ValueError("row_count must be positive")

    rng = np.random.default_rng(seed)
    categories = np.array(["Electronics", "Clothing", "Home", "Sports", "Books"])
    ids = np.arange(1, row_count + 1, dtype=np.int64)
    return pd.DataFrame(
        {
            "id": ids,
            "name": [f"Customer {value:06d}" for value in ids],
            "email": [f"customer{value:06d}@example.com" for value in ids],
            "amount": np.round(rng.uniform(1.0, 5_000.0, size=row_count), 2),
            "date": pd.Timestamp("2024-01-01")
            + pd.to_timedelta(rng.integers(0, 1_096, size=row_count), unit="D"),
            "category": rng.choice(categories, size=row_count),
        }
    )


def measure_operation(operation: Callable[[], object]) -> tuple[OperationMetrics, object]:
    """Measure wall time, process CPU time, and tracemalloc peak for an operation."""
    gc.collect()
    tracemalloc.start()
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    try:
        result = operation()
        elapsed = time.perf_counter() - wall_start
        cpu_seconds = time.process_time() - cpu_start
        _, peak_memory = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return (
        OperationMetrics(
            elapsed_seconds=elapsed,
            cpu_seconds=cpu_seconds,
            peak_memory_bytes=peak_memory,
        ),
        result,
    )


def benchmark_format(
    name: str,
    path: Path,
    dataframe: pd.DataFrame,
    writer: Callable[[pd.DataFrame, Path], None],
    reader: Callable[[Path], object],
) -> FormatMetrics:
    """Write and read a DataFrame using one format and collect its metrics."""
    LOGGER.info("Benchmarking %s", name)
    write_metrics, _ = measure_operation(lambda: writer(dataframe, path))
    file_size_bytes = path.stat().st_size
    read_metrics, read_result = measure_operation(lambda: reader(path))

    if isinstance(read_result, pd.DataFrame):
        rows_read = len(read_result)
    elif isinstance(read_result, pa.Table):
        rows_read = read_result.num_rows
    else:
        raise TypeError(f"Reader for {name} returned unsupported type: {type(read_result)}")
    if rows_read != len(dataframe):
        raise ValueError(f"{name} round-trip row mismatch: expected {len(dataframe)}, got {rows_read}")

    del read_result
    LOGGER.info("Completed %s benchmark (%d bytes)", name, file_size_bytes)
    return FormatMetrics(file_size_bytes, write_metrics, read_metrics)


def print_comparison(results: dict[str, FormatMetrics]) -> None:
    """Print a formatted metrics table and file-size savings versus CSV."""
    csv_size = results["CSV"].file_size_bytes
    headings = (
        "Format", "Size (MB)", "Write (s)", "Read (s)", "Peak Mem (MB)",
        "CPU (s)", "Energy (Wh)", "Size Saved vs CSV",
    )
    rows: list[tuple[str, ...]] = []

    for name, metrics in results.items():
        size_saving = (csv_size - metrics.file_size_bytes) / csv_size * 100
        rows.append(
            (
                name,
                f"{metrics.file_size_bytes / BYTES_PER_MB:,.2f}",
                f"{metrics.write.elapsed_seconds:,.2f}",
                f"{metrics.read.elapsed_seconds:,.2f}",
                f"{metrics.peak_memory_bytes / BYTES_PER_MB:,.2f}",
                f"{metrics.cpu_seconds:,.2f}",
                f"{metrics.energy_wh:,.4f}",
                f"{size_saving:+.1f}%",
            )
        )

    widths = [
        max(len(headings[index]), *(len(row[index]) for row in rows))
        for index in range(len(headings))
    ]
    header = " | ".join(value.ljust(widths[index]) for index, value in enumerate(headings))
    divider = "-+-".join("-" * width for width in widths)
    print(header)
    print(divider)
    for row in rows:
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def run_benchmarks(output_dir: Path, row_count: int = ROW_COUNT) -> dict[str, FormatMetrics]:
    """Run every requested format benchmark and return the collected results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dataframe = create_dataframe(row_count)
    LOGGER.info("Created benchmark DataFrame with %d rows", len(dataframe))

    formats: tuple[tuple[str, str, Callable[[pd.DataFrame, Path], None], Callable[[Path], object]], ...] = (
        (
            "CSV", ".csv",
            lambda frame, path: frame.to_csv(path, index=False),
            lambda path: pd.read_csv(path),
        ),
        (
            "XLSX", ".xlsx",
            lambda frame, path: frame.to_excel(path, index=False, engine="xlsxwriter"),
            lambda path: pd.read_excel(path, engine="openpyxl"),
        ),
        (
            "Parquet (fastparquet)", ".parquet",
            lambda frame, path: frame.to_parquet(path, index=False, engine="fastparquet"),
            lambda path: pd.read_parquet(path, engine="fastparquet"),
        ),
        (
            "ORC (pyarrow)", ".orc",
            lambda frame, path: orc.write_table(pa.Table.from_pandas(frame, preserve_index=False), path),
            lambda path: orc.ORCFile(path).read(),
        ),
        (
            "Feather (pyarrow)", ".feather",
            lambda frame, path: feather.write_feather(frame, path),
            lambda path: feather.read_table(path),
        ),
    )

    results: dict[str, FormatMetrics] = {}
    for name, extension, writer, reader in formats:
        results[name] = benchmark_format(
            name=name,
            path=output_dir / f"benchmark{extension}",
            dataframe=dataframe,
            writer=writer,
            reader=reader,
        )

    print(f"\nBenchmark results for {row_count:,} rows (file sizes use decimal MB):")
    print_comparison(results)
    print("\nPeak memory is the larger tracemalloc peak from a write or read operation.")
    print("Energy is an estimate based on process CPU time and a 65 W TDP.")
    print("tracemalloc reports Python-tracked allocations; native library memory may not be included.")
    return results


def main() -> None:
    """Configure logging and run the five-format benchmark."""
    configure_logging()
    run_benchmarks(PROJECT_ROOT / "data" / "benchmark")


if __name__ == "__main__":
    main()
