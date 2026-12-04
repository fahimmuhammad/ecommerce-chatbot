"""Text-to-SQL product search over the SQLite catalogue, with read-only, sandboxed execution."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field

import pandas as pd

from .config import DB_PATH
from .llm import ChatModel

MAX_ROWS = 50
MAX_VM_STEPS = 5_000_000  # aborts runaway queries (about a second of work)

SCHEMA_DOC = """Table products (one row per product, prices in Indian rupees):
- product_id TEXT primary key
- name TEXT: full product title, usually starts with the brand, e.g. "Asics Gel-Kayano 22 Running Shoes"
- brand TEXT: brand name, NULL for about 30% of products (then the brand is only in name)
- category TEXT: top level, one of: {categories}
- subcategory TEXT: second level, e.g. "Men's Footwear", "Women's Clothing", "Wrist Watches"
- product_type TEXT: third level, e.g. "Casual Shoes", "Sports Shoes", "Heels", "Kurtas & Kurtis"
- retail_price REAL: list price (MRP)
- sale_price REAL: price after discount, the price the customer pays
- discount_pct REAL: discount in percent, 0 to 100
- rating REAL: average customer rating 1 to 5, NULL when the product has no ratings
- description TEXT: short product description
- url TEXT: product page"""

SYSTEM = """You translate shopping questions into one SQLite SELECT query.
{schema}

Rules:
- Return only the query, wrapped in <SQL></SQL> tags. No explanation.
- Always SELECT name, brand, sale_price, retail_price, discount_pct, rating, url (plus anything else asked for), unless the question asks for a count or an average.
- Match text with LIKE and % wildcards; SQLite LIKE is case-insensitive for ASCII.
- When filtering by brand, use (brand LIKE '%x%' OR name LIKE 'x%') because brand can be NULL.
- "under", "below", "cheaper than" a price refers to sale_price.
- Sort by what the question implies (cheapest: sale_price ASC; best rated: rating DESC with rating IS NOT NULL; biggest discount: discount_pct DESC).
- Add LIMIT 10 unless the question asks for a specific number or an aggregate.

Examples:
Q: Show me Nike sports shoes under 3000
<SQL>SELECT name, brand, sale_price, retail_price, discount_pct, rating, url FROM products WHERE category = 'Footwear' AND product_type = 'Sports Shoes' AND (brand LIKE '%nike%' OR name LIKE 'nike%') AND sale_price < 3000 ORDER BY sale_price ASC LIMIT 10</SQL>
Q: How many women's watches cost more than 5000 rupees?
<SQL>SELECT COUNT(*) AS n_products FROM products WHERE subcategory = 'Wrist Watches' AND name LIKE '%women%' AND sale_price > 5000</SQL>
"""

ANSWER_SYSTEM = """You are a shopping assistant. Using only the query results given, answer the customer's
question in one to three short sentences. Mention product names and prices (₹) from the results.
If there are no results, say nothing matched and suggest loosening the filters. Never invent products."""

_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}


class UnsafeSQLError(ValueError):
    pass


def extract_sql(text: str) -> str:
    m = re.search(r"<SQL>(.*?)</SQL>", text, flags=re.S | re.I)
    if m:
        sql = m.group(1)
    else:  # some models answer with a ```sql block instead
        m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
        sql = m.group(1) if m else text
    return sql.strip().rstrip(";").strip()


def _authorizer(action, *_):
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


def connect_readonly(db_path=DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    con.set_authorizer(_authorizer)
    return con


def run_query(sql: str, db_path=DB_PATH) -> pd.DataFrame:
    """Run one SELECT on a read-only connection. The authorizer rejects anything but reads,
    sqlite3 rejects multiple statements, and a progress handler stops runaway queries."""
    if not re.match(r"^\s*(SELECT|WITH)\b", sql, flags=re.I):
        raise UnsafeSQLError("Only SELECT queries are allowed")
    con = connect_readonly(db_path)
    steps = {"n": 0}

    def guard():
        steps["n"] += 1000
        return 1 if steps["n"] > MAX_VM_STEPS else 0

    con.set_progress_handler(guard, 1000)
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description]
        return pd.DataFrame(cur.fetchmany(MAX_ROWS), columns=cols)
    except (sqlite3.DatabaseError, sqlite3.ProgrammingError) as err:
        if "not authorized" in str(err) or "one statement at a time" in str(err):
            raise UnsafeSQLError(str(err)) from err
        raise
    finally:
        con.close()


def categories(db_path=DB_PATH) -> list[str]:
    con = connect_readonly(db_path)
    try:
        return [r[0] for r in con.execute("SELECT DISTINCT category FROM products ORDER BY category")]
    finally:
        con.close()


@dataclass
class SQLResult:
    question: str
    sql: str
    rows: pd.DataFrame
    answer: str
    attempts: int = 1
    errors: list[str] = field(default_factory=list)


def generate_sql(question: str, llm: ChatModel, db_path=DB_PATH, error_hint: str | None = None) -> str:
    system = SYSTEM.format(schema=SCHEMA_DOC.format(categories=", ".join(categories(db_path))))
    user = f"Q: {question}"
    if error_hint:
        user += f"\nYour previous query failed with: {error_hint}\nWrite a corrected query."
    return extract_sql(llm.complete(system, user))


def answer_products(question: str, llm: ChatModel, db_path=DB_PATH, max_attempts: int = 2) -> SQLResult:
    """Generate SQL, run it safely, retry once with the error message, then summarise the rows."""
    errors: list[str] = []
    sql, rows = "", pd.DataFrame()
    for attempt in range(1, max_attempts + 1):  # noqa: B007 (used after the loop)
        sql = generate_sql(question, llm, db_path, errors[-1] if errors else None)
        try:
            rows = run_query(sql, db_path)
            break
        except UnsafeSQLError:
            raise
        except sqlite3.Error as err:
            errors.append(str(err))
    else:
        return SQLResult(question, sql, rows, "Sorry, I couldn't build a working search for that. Try rephrasing.",
                         max_attempts, errors)  # fmt: skip
    preview = rows.drop(columns=["url"], errors="ignore").head(20).to_csv(index=False)
    answer = llm.complete(ANSWER_SYSTEM, f"Question: {question}\nQuery results (CSV):\n{preview or '(no rows)'}")
    return SQLResult(question, sql, rows, answer, attempt, errors)
