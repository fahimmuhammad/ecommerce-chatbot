"""End-to-end sample conversation: route + LLM answer for a few typical messages.
Writes reports/bot_samples.json. Needs an LLM key (GROQ_API_KEY)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shopbot.chat import ShopBot  # noqa: E402
from shopbot.config import LLMSettings  # noqa: E402
from shopbot.llm import OpenAICompatibleLLM  # noqa: E402

MESSAGES = [
    "Hi there!",
    "How long does a refund take?",
    "Can I pay with cash when the parcel arrives?",
    "Show me Puma casual shoes under 2500",
    "Which wrist watches have the biggest discount?",
    "How many products are in the Footwear category?",
    "What is the capital of France?",
]


def main():
    bot = ShopBot(OpenAICompatibleLLM(LLMSettings.from_env()))
    out = []
    for m in MESSAGES:
        r = bot.reply(m)
        out.append({"message": m, "route": r.route, "answer": r.text, "sql": r.sql,
                    "rows": None if r.rows is None else len(r.rows)})  # fmt: skip
        print(f"[{r.route}] {m}\n  SQL: {r.sql}\n  {r.text[:300]}\n", flush=True)
        time.sleep(2)
    (ROOT / "reports" / "bot_samples.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
