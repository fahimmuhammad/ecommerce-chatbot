"""The chatbot: route each message, then hand it to the FAQ, product-search or small-talk handler."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .config import DB_PATH
from .faq import FAQHit, FAQStore, answer_faq
from .llm import ChatModel
from .router import build_router
from .sql import UnsafeSQLError, answer_products

SMALL_TALK_SYSTEM = """You are ShopSmart's friendly shopping assistant. Reply in one or two sentences.
You can answer store policy questions (returns, delivery, payments) and search the product catalogue
(clothing, footwear, watches, jewellery, mobile accessories and more). Do not answer unrelated topics."""

OUT_OF_SCOPE = (
    "I can help with ShopSmart orders, policies and products, but not with that. "
    "Try asking about returns, delivery, or something like 'running shoes under ₹2000'."
)


NO_KEY = "Product search writes SQL with an LLM. Add a free Groq API key in the sidebar to use it."
GREETING = "Hi! I'm ShopSmart's assistant. Ask me about returns, delivery and payments, or search for products."


@dataclass
class BotReply:
    route: str
    confidence: float | None
    text: str
    sql: str | None = None
    rows: pd.DataFrame | None = None
    faq_hits: list[FAQHit] = field(default_factory=list)


class ShopBot:
    def __init__(self, llm: ChatModel | None, db_path=DB_PATH, router=None, faq_store: FAQStore | None = None):
        self.llm = llm
        self.db_path = db_path
        self.router = router or build_router()
        self.faq = faq_store or FAQStore()

    def route(self, message: str) -> tuple[str, float | None]:
        choice = self.router(message)
        if choice.name is None or choice.name == "off_topic":
            return "out_of_scope", choice.confidence
        return choice.name, choice.confidence

    def reply(self, message: str) -> BotReply:
        route, conf = self.route(message)
        if route == "faq":
            if self.llm is None:  # retrieval-only mode: return the closest FAQ answer as is
                hits = self.faq.search(message)
                return BotReply(route, conf, hits[0].answer, faq_hits=hits)
            text, hits = answer_faq(message, self.faq, self.llm)
            return BotReply(route, conf, text, faq_hits=hits)
        if self.llm is None and route in ("product_search", "small_talk"):
            text = NO_KEY if route == "product_search" else GREETING
            return BotReply(route, conf, text)
        if route == "product_search":
            try:
                res = answer_products(message, self.llm, self.db_path)
            except UnsafeSQLError:
                return BotReply(route, conf, "I can only look up products, not change anything.")
            return BotReply(route, conf, res.answer, sql=res.sql, rows=res.rows)
        if route == "small_talk":
            return BotReply(route, conf, self.llm.complete(SMALL_TALK_SYSTEM, message, temperature=0.5))
        return BotReply(route, conf, OUT_OF_SCOPE)
