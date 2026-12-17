"""Run the e-commerce sales analytics against generated Parquet data."""

from __future__ import annotations

import logging
import time

from src import config
from src.spark_analytics import SalesAnalytics

LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Load source Parquet datasets, run each analysis, and print timings."""
    config.configure_logging()
    analytics = SalesAnalytics()

    try:
        spark = analytics.create_spark_session()
        customers_path = config.RAW_DATA_DIR / "customers.parquet"
        products_path = config.RAW_DATA_DIR / "products.parquet"
        orders_path = config.RAW_DATA_DIR / "orders.parquet"

        LOGGER.info("Loading customer, product, and order Parquet datasets")
        customers_df = analytics.load_parquet(customers_path)
        products_df = analytics.load_parquet(products_path)
        orders_df = analytics.load_parquet(orders_path)

        print("\nTop customers by revenue:")
        start_time = time.perf_counter()
        analytics.top_customers_by_revenue(orders_df, products_df, n=10).show()
        print(f"Execution time: {time.perf_counter() - start_time:.2f} seconds")

        print("\nSales by category:")
        start_time = time.perf_counter()
        analytics.sales_by_category(orders_df, products_df).show()
        print(f"Execution time: {time.perf_counter() - start_time:.2f} seconds")

        print("\nMonthly revenue trends:")
        start_time = time.perf_counter()
        analytics.monthly_trends(orders_df, products_df).show()
        print(f"Execution time: {time.perf_counter() - start_time:.2f} seconds")
    finally:
        analytics.stop()


if __name__ == "__main__":
    main()
