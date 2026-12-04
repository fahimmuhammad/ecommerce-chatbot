"""Execution-accuracy evaluation of text-to-SQL: run the model's query and the gold query and
compare the results (as sets of values, so column order and naming don't matter).

Needs an LLM key, e.g.  GROQ_API_KEY=... python scripts/eval_sql.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shopbot.config import LLMSettings  # noqa: E402
from shopbot.llm import OpenAICompatibleLLM  # noqa: E402
from shopbot.sql import generate_sql, run_query  # noqa: E402


def result_key(df: pd.DataFrame):
    """Compare names for listings, the single value for aggregates."""
    if df.empty:
        return frozenset()
    col = "name" if "name" in df.columns else df.columns[0]
    vals = df[col].tolist()
    return frozenset(round(v) if isinstance(v, float) else v for v in vals)


def main():
    llm = OpenAICompatibleLLM(LLMSettings.from_env())
    cases = pd.read_csv(ROOT / "data" / "sql_eval.csv")
    rows = []
    for q, gold in zip(cases["question"], cases["gold_sql"], strict=True):
        expected = result_key(run_query(gold))
        try:
            sql = generate_sql(q, llm)
            got = result_key(run_query(sql))
            ok, err = got == expected, None
        except Exception as e:  # invalid SQL counts as a miss
            sql, ok, err = locals().get("sql", ""), False, str(e)
        rows.append({"question": q, "correct": ok, "sql": sql, "error": err})
        print(("✓" if ok else "✗"), q, "|", sql, flush=True)
        time.sleep(2)  # stay under free-tier rate limits
    acc = sum(r["correct"] for r in rows) / len(rows)
    report = {"model": llm.settings.model, "questions": len(rows), "execution_accuracy": round(acc, 3), "cases": rows}
    (ROOT / "reports" / "sql_eval.json").write_text(json.dumps(report, indent=2))
    print(f"Execution accuracy: {acc:.1%} ({llm.settings.model})")


if __name__ == "__main__":
    main()
