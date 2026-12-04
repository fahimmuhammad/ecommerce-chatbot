"""Build data/products.db (SQLite) from the Flipkart products sample.

Source: "Flipkart Products" by PromptCloud (20,000 products crawled in 2016), published on
Kaggle under CC BY-SA 4.0. Download flipkart_com-ecommerce_sample.csv and run:

    python -m shopbot.build_db path/to/flipkart_com-ecommerce_sample.csv
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "products.db"

SCHEMA = """
CREATE TABLE products (
    product_id     TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    brand          TEXT,
    category       TEXT NOT NULL,
    subcategory    TEXT,
    product_type   TEXT,
    retail_price   REAL,
    sale_price     REAL,
    discount_pct   REAL,
    rating         REAL,
    description    TEXT,
    url            TEXT
);
CREATE INDEX idx_products_category ON products(category, subcategory);
CREATE INDEX idx_products_brand ON products(brand COLLATE NOCASE);
CREATE INDEX idx_products_price ON products(sale_price);
"""


def _tree(raw: str) -> list[str]:
    try:
        path = json.loads(raw)[0]
    except (ValueError, IndexError, TypeError):
        return []
    return [p.strip() for p in path.split(">>")]


def _clean_text(s) -> str | None:
    if not isinstance(s, str):
        return None
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def build(csv_path: str | Path, db_path: str | Path = DB_PATH) -> dict:
    df = pd.read_csv(csv_path)
    n_raw = len(df)
    df = df.drop_duplicates("pid").dropna(subset=["pid", "product_name"])
    tree = df["product_category_tree"].map(_tree)
    out = pd.DataFrame(
        {
            "product_id": df["pid"],
            "name": df["product_name"].map(_clean_text),
            "brand": df["brand"].map(_clean_text),
            "category": tree.str[0],
            "subcategory": tree.str[1],
            "product_type": tree.str[2],
            "retail_price": pd.to_numeric(df["retail_price"], errors="coerce"),
            "sale_price": pd.to_numeric(df["discounted_price"], errors="coerce"),
            "rating": pd.to_numeric(df["product_rating"], errors="coerce"),
            "description": df["description"].map(_clean_text).str.slice(0, 400),
            "url": df["product_url"],
        }
    )
    out = out.dropna(subset=["category", "sale_price"])
    out["category"] = out["category"].str.strip()
    # ~200 rows have a one-level "tree" that is just the product name: drop those
    counts = out["category"].value_counts()
    out = out[out["category"].isin(counts[counts >= 10].index)]
    # sale price above retail price is a data error: fall back to retail
    bad = out["retail_price"].notna() & (out["sale_price"] > out["retail_price"])
    out.loc[bad, "sale_price"] = out.loc[bad, "retail_price"]
    out["discount_pct"] = ((1 - out["sale_price"] / out["retail_price"]) * 100).round(1)

    db_path = Path(db_path)
    db_path.unlink(missing_ok=True)
    with sqlite3.connect(db_path) as con:
        con.executescript(SCHEMA)
        out.to_sql("products", con, if_exists="append", index=False)
        con.execute("VACUUM")
    return {"rows_in_csv": n_raw, "rows_in_db": int(len(out)), "sale_price_fixed": int(bad.sum())}


if __name__ == "__main__":
    print(build(sys.argv[1]))
