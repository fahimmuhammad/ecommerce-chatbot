import sqlite3

import pandas as pd
import pytest

from shopbot.config import DATA
from shopbot.sql import UnsafeSQLError, answer_products, extract_sql, run_query


def test_extract_sql_from_tags_and_code_fences():
    assert extract_sql("Sure!\n<SQL>SELECT 1;</SQL>") == "SELECT 1"
    assert extract_sql("```sql\nSELECT name FROM products\n```") == "SELECT name FROM products"


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM products",
        "UPDATE products SET sale_price = 1",
        "DROP TABLE products",
        "SELECT 1; DROP TABLE products",
        "WITH x AS (SELECT 1) DELETE FROM products",
        "ATTACH DATABASE '/tmp/evil.db' AS evil",
        "PRAGMA writable_schema = 1",
    ],
)
def test_writes_and_tricks_are_blocked(sql):
    with pytest.raises(UnsafeSQLError):
        run_query(sql)


def test_runaway_query_is_stopped():
    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
        run_query("SELECT COUNT(*) FROM products a, products b, products c")


def test_rows_are_capped():
    assert len(run_query("SELECT name FROM products")) == 50


def test_gold_eval_queries_run_and_return_rows():
    cases = pd.read_csv(DATA / "sql_eval.csv")
    for gold in cases["gold_sql"]:
        assert len(run_query(gold)) > 0, gold


def test_answer_products_retries_after_an_error(fake_llm):
    llm = fake_llm(
        [
            "<SQL>SELECT nam FROM products</SQL>",  # bad column
            "<SQL>SELECT name, sale_price FROM products WHERE product_type = 'Sports Shoes' ORDER BY sale_price LIMIT 3</SQL>",
            "The cheapest is ETHICS Running Shoes at ₹298.",
        ]
    )
    res = answer_products("cheapest sports shoes", llm)
    assert res.attempts == 2 and "no such column" in res.errors[0]
    assert len(res.rows) == 3 and res.rows["sale_price"].is_monotonic_increasing
    # the error is fed back to the model, and the rows reach the answer prompt
    assert "no such column" in llm.calls[1]["user"]
    assert "ETHICS Running Shoes" in llm.calls[2]["user"]
    # the schema prompt lists the real categories
    assert "Footwear" in llm.calls[0]["system"]
