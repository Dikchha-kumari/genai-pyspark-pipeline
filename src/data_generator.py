"""Create synthetic e-commerce customer, product, and order DataFrames."""

from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker
from tqdm import tqdm

from src.config import RAW_DATA_DIR, configure_logging

LOGGER = logging.getLogger(__name__)
PRODUCT_CATEGORIES: tuple[str, ...] = ("Electronics", "Clothing", "Home", "Sports", "Books")


class SyntheticDataGenerator:
    """Generate reproducible synthetic e-commerce data with NumPy and Faker."""

    def __init__(
        self,
        customer_count: int = 100_000,
        product_count: int = 10_000,
        order_count: int = 1_000_000,
        seed: int = 42,
        progress: bool = True,
    ) -> None:
        """Set row counts, random seed, and whether to display progress bars."""
        if min(customer_count, product_count, order_count) < 1:
            raise ValueError("customer_count, product_count, and order_count must all be positive")
        self.customer_count = customer_count
        self.product_count = product_count
        self.order_count = order_count
        self.seed = seed
        self.progress = progress
        self.rng = np.random.default_rng(seed)
        self.fake = Faker()
        self.fake.seed_instance(seed)

    def generate_customers(self) -> pd.DataFrame:
        """Generate customers with normally distributed ages and Faker profiles."""
        LOGGER.info("Generating %d customers", self.customer_count)
        ages = np.clip(np.rint(self.rng.normal(loc=35, scale=12, size=self.customer_count)), 18, 90).astype(np.int16)
        first_names: list[str] = []
        last_names: list[str] = []
        emails: list[str] = []
        cities: list[str] = []
        countries: list[str] = []
        for _ in tqdm(range(self.customer_count), desc="Customers", disable=not self.progress):
            first_names.append(self.fake.first_name())
            last_names.append(self.fake.last_name())
            emails.append(self.fake.unique.email())
            cities.append(self.fake.city())
            countries.append(self.fake.country())

        names = [f"{first} {last}" for first, last in zip(first_names, last_names)]
        registration_offsets = self.rng.integers(0, 365 * 6, size=self.customer_count)
        registration_dates = pd.Timestamp("2025-01-01") - pd.to_timedelta(registration_offsets, unit="D")
        frame = pd.DataFrame(
            {
                "customer_id": np.arange(1, self.customer_count + 1, dtype=np.int64),
                "name": names,
                "email": emails,
                "age": ages,
                "city": cities,
                "country": countries,
                "registration_date": registration_dates,
            }
        )
        LOGGER.info("Generated customer DataFrame with %d rows", len(frame))
        return frame

    def generate_products(self) -> pd.DataFrame:
        """Generate products with requested categories, prices, stock, and ratings."""
        LOGGER.info("Generating %d products", self.product_count)
        names: list[str] = []
        for _ in tqdm(range(self.product_count), desc="Products", disable=not self.progress):
            names.append(f"{self.fake.word().title()} {self.fake.word().title()}")
        frame = pd.DataFrame(
            {
                "product_id": np.arange(1, self.product_count + 1, dtype=np.int64),
                "name": names,
                "category": self.rng.choice(PRODUCT_CATEGORIES, size=self.product_count),
                "price": np.round(self.rng.uniform(10, 500, size=self.product_count), 2),
                "stock": self.rng.integers(0, 1_001, size=self.product_count),
                "rating": np.round(self.rng.uniform(1, 5, size=self.product_count), 1),
            }
        )
        LOGGER.info("Generated product DataFrame with %d rows", len(frame))
        return frame

    @staticmethod
    def _pareto_customer_probabilities(customer_count: int) -> np.ndarray:
        """Return rank-based Pareto probabilities tuned so the top fifth gets 80%."""
        ranks = np.arange(1, customer_count + 1, dtype=np.float64)
        top_count = max(1, int(np.ceil(customer_count * 0.2)))
        low, high = 0.0, 10.0
        for _ in range(60):
            exponent = (low + high) / 2
            weights = np.power(ranks, -exponent)
            if weights[:top_count].sum() / weights.sum() < 0.8:
                low = exponent
            else:
                high = exponent
        weights = np.power(ranks, -(low + high) / 2)
        return weights / weights.sum()

    def generate_orders(self, customers: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
        """Generate orders, assigning about 80% of orders to the top 20% of customers.

        Orders are sampled in chunks so tqdm can report progress without a slow
        Python-level loop over every row. Customer and product IDs are drawn from
        the supplied DataFrames, preserving their key relationships.
        """
        if customers.empty or products.empty:
            raise ValueError("customers and products must not be empty")
        if "customer_id" not in customers or "product_id" not in products:
            raise ValueError("customers must contain customer_id and products must contain product_id")
        LOGGER.info("Generating %d orders using a Pareto customer distribution", self.order_count)
        customer_ids = customers["customer_id"].to_numpy()
        product_ids = products["product_id"].to_numpy()
        probabilities = self._pareto_customer_probabilities(len(customer_ids))
        cumulative = np.cumsum(probabilities)
        order_id_parts: list[np.ndarray] = []
        customer_id_parts: list[np.ndarray] = []
        product_id_parts: list[np.ndarray] = []
        quantity_parts: list[np.ndarray] = []
        date_parts: list[np.ndarray] = []
        chunk_size = 100_000
        start_date = np.datetime64("2023-01-01")
        chunk_starts = range(0, self.order_count, chunk_size)
        for start in tqdm(chunk_starts, total=(self.order_count + chunk_size - 1) // chunk_size, desc="Orders", disable=not self.progress):
            size = min(chunk_size, self.order_count - start)
            sampled_customer_rows = np.searchsorted(cumulative, self.rng.random(size), side="right")
            sampled_customer_rows = np.minimum(sampled_customer_rows, len(customer_ids) - 1)
            order_id_parts.append(np.arange(start + 1, start + size + 1, dtype=np.int64))
            customer_id_parts.append(customer_ids[sampled_customer_rows])
            product_id_parts.append(self.rng.choice(product_ids, size=size))
            quantity_parts.append(self.rng.integers(1, 11, size=size, dtype=np.int8))
            date_parts.append(start_date + self.rng.integers(0, 730, size=size).astype("timedelta64[D]"))

        frame = pd.DataFrame(
            {
                "order_id": np.concatenate(order_id_parts),
                "customer_id": np.concatenate(customer_id_parts),
                "product_id": np.concatenate(product_id_parts),
                "quantity": np.concatenate(quantity_parts),
                "order_date": np.concatenate(date_parts),
            }
        )
        LOGGER.info("Generated order DataFrame with %d rows", len(frame))
        return frame

    def generate_all(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Generate and return customer, product, and order DataFrames in that order."""
        customers = self.generate_customers()
        products = self.generate_products()
        orders = self.generate_orders(customers, products)
        return customers, products, orders


def main() -> None:
    """Generate the default or requested data sizes and write CSV files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--customers", type=int, default=100_000)
    parser.add_argument("--products", type=int, default=10_000)
    parser.add_argument("--orders", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    configure_logging()
    generator = SyntheticDataGenerator(args.customers, args.products, args.orders, args.seed)
    customers, products, orders = generator.generate_all()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    customers.to_csv(args.output_dir / "customers.csv", index=False)
    products.to_csv(args.output_dir / "products.csv", index=False)
    orders.to_csv(args.output_dir / "orders.csv", index=False)
    LOGGER.info("Wrote generated CSV files to %s", args.output_dir)


if __name__ == "__main__":
    configure_logging()
    main()
