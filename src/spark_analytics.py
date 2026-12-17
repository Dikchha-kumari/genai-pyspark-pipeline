"""PySpark analytics for synthetic e-commerce sales data."""

from __future__ import annotations

import logging
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

LOGGER = logging.getLogger(__name__)


class SalesAnalytics:
    """Load e-commerce Parquet data and calculate sales summaries with Spark."""

    def __init__(self, spark: SparkSession | None = None) -> None:
        """Initialize the analytics helper with an optional Spark session."""
        self.spark = spark

    def create_spark_session(self) -> SparkSession:
        """Create or return a local Spark session configured for 4 GB and Kryo."""
        if self.spark is not None:
            return self.spark

        LOGGER.info("Creating local Spark session for sales analytics")
        self.spark = (
            SparkSession.builder.appName("ecommerce-sales-analytics")
            .master("local[*]")
            .config("spark.driver.memory", "4g")
            .config("spark.executor.memory", "4g")
            .config("spark.sql.adaptive.enabled", "true")
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
            .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
            .getOrCreate()
        )
        return self.spark

    def load_parquet(self, path: str | Path) -> DataFrame:
        """Load a Parquet file or directory using this instance's Spark session."""
        spark = self.create_spark_session()
        parquet_path = str(path)
        LOGGER.info("Loading Parquet data from %s", parquet_path)
        return spark.read.parquet(parquet_path)

    @staticmethod
    def _orders_with_revenue(orders_df: DataFrame, products_df: DataFrame) -> DataFrame:
        """Join orders to product prices and add a calculated revenue column."""
        return (
            orders_df.join(
                products_df.select("product_id", "price", "category"),
                on="product_id",
                how="inner",
            )
            .withColumn(
                "revenue",
                F.col("quantity").cast("double") * F.col("price").cast("double"),
            )
        )

    def top_customers_by_revenue(
        self,
        orders_df: DataFrame,
        products_df: DataFrame,
        n: int = 10,
    ) -> DataFrame:
        """Return the top N customers ranked by total order spend."""
        if n < 1:
            raise ValueError("n must be at least 1")

        LOGGER.info("Calculating the top %d customers by revenue", n)
        return (
            self._orders_with_revenue(orders_df, products_df)
            .groupBy("customer_id")
            .agg(F.round(F.sum("revenue"), 2).alias("total_spend"))
            .orderBy(F.desc("total_spend"))
            .limit(n)
        )

    def sales_by_category(
        self,
        orders_df: DataFrame,
        products_df: DataFrame,
    ) -> DataFrame:
        """Return revenue and units sold, grouped by product category."""
        LOGGER.info("Calculating sales by product category")
        return (
            self._orders_with_revenue(orders_df, products_df)
            .groupBy("category")
            .agg(
                F.round(F.sum("revenue"), 2).alias("total_revenue"),
                F.sum("quantity").alias("units_sold"),
            )
            .orderBy(F.desc("total_revenue"))
        )

    def monthly_trends(
        self,
        orders_df: DataFrame,
        products_df: DataFrame,
    ) -> DataFrame:
        """Return monthly revenue and month-over-month growth percentage.

        The first month has a null growth value because there is no previous
        month for comparison. A zero-revenue previous month also yields null.
        """
        LOGGER.info("Calculating monthly revenue trends")
        monthly_revenue = (
            self._orders_with_revenue(orders_df, products_df)
            .withColumn("month", F.date_trunc("month", F.to_timestamp("order_date")))
            .groupBy("month")
            .agg(F.sum("revenue").alias("monthly_revenue"))
        )
        month_window = Window.orderBy(F.col("month"))
        with_previous_month = monthly_revenue.withColumn(
            "previous_month_revenue",
            F.lag("monthly_revenue").over(month_window),
        )
        return (
            with_previous_month.withColumn(
                "revenue_growth_pct",
                F.when(
                    F.col("previous_month_revenue").isNotNull()
                    & (F.col("previous_month_revenue") != 0),
                    F.round(
                        (F.col("monthly_revenue") - F.col("previous_month_revenue"))
                        / F.col("previous_month_revenue")
                        * 100,
                        2,
                    ),
                ),
            )
            .select("month", "monthly_revenue", "revenue_growth_pct")
            .orderBy("month")
        )

    def stop(self) -> None:
        """Stop this instance's Spark session if one has been created."""
        if self.spark is not None:
            LOGGER.info("Stopping sales analytics Spark session")
            self.spark.stop()
            self.spark = None
