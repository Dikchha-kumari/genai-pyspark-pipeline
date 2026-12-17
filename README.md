# E-commerce Data Pipeline

A small Python project that creates reproducible synthetic customer, product, and order data, then uses PySpark to calculate business summaries.

## Project layout

```text
genai-pyspark-pipeline/
├── data/
│   ├── processed/             # Spark CSV output directories
│   └── raw/                   # Generated input CSV files
├── notebooks/                 # Jupyter notebooks
├── src/
│   ├── __init__.py
│   ├── config.py              # Project paths and defaults
│   ├── data_generator.py      # Synthetic CSV generation
│   └── spark_analytics.py     # PySpark analysis
├── tests/                     # Test scripts
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

Use Python 3.10 or newer and Java 17 for local PySpark development. From the repository root, install dependencies into your virtual environment:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you do not have a virtual environment yet, create one with `python -m venv venv` first.

## Generate sample data

```powershell
.\venv\Scripts\python.exe -m src.data_generator
```

This writes `customers.csv`, `products.csv`, and `orders.csv` to `data/raw/`. Defaults are 1,000 customers, 100 products, and 5,000 order lines. Change sizes or the seed as needed:

```powershell
.\venv\Scripts\python.exe -m src.data_generator --customers 2000 --products 150 --orders 10000 --seed 7
```

Each order row represents one product line. It includes a customer, product, order date, quantity, unit price, and status.

## Run the analysis

After generating data, run:

```powershell
.\venv\Scripts\python.exe -m src.spark_analytics
```

The analysis includes monthly completed-order revenue, revenue and units sold by product, revenue by customer country, and customer lifetime revenue. Results are written as Spark CSV output directories under `data/processed/`. Spark creates a directory per result with a part file and a schema metadata file.

Both commands accept `--help` for all options. Generated data and analysis outputs are ignored by Git.
