"""Semantic routing: decide whether a message is a policy question (FAQ), a product search
(text-to-SQL) or small talk, by similarity to example utterances. No LLM call is needed to
route, so routing is fast, free and deterministic."""

from __future__ import annotations

import json

from semantic_router import IndexedRouter, Route

from .config import DATA
from .embeddings import MiniLMEncoder

FAQ = Route(
    name="faq",
    utterances=[
        "What is your return policy?",
        "How do I return an item?",
        "When will I get my refund?",
        "Can I exchange shoes for another size?",
        "I received a damaged product",
        "How long does delivery take?",
        "Is shipping free?",
        "Do you deliver to my area?",
        "How do I track my order?",
        "Can I cancel my order?",
        "Which payment methods do you accept?",
        "Do you have cash on delivery?",
        "Is EMI available?",
        "Money got deducted but the order failed",
        "How do I use a coupon code?",
        "What do I get with the membership?",
        "Does this come with a warranty?",
        "How do I download the invoice?",
        "How can I contact customer care?",
        "I forgot my password",
        "How do I delete my account?",
        "Do you ship outside India?",
        "Can I change the delivery address?",
        "Are your products original?",
    ],
)

PRODUCTS = Route(
    name="product_search",
    utterances=[
        "Show me running shoes under 2000",
        "Do you have Puma sneakers?",
        "Cheapest wrist watch for men",
        "Best rated women's kurtas",
        "I want formal shoes in size for office",
        "List laptop accessories below 500 rupees",
        "Which phone covers have the biggest discount?",
        "How many sarees do you sell?",
        "Find gold plated necklaces",
        "What is the average price of heels?",
        "Show casual shoes from Adidas",
        "Any kids' t-shirts on sale?",
        "Top 5 most expensive watches",
        "Do you sell coffee mugs?",
        "Bedsheets with more than 50% off",
        "Looking for a backpack for college",
        "Show me Titan watches between 2000 and 5000",
        "What sports shoes do you have for women?",
        "Car accessories under 300",
        "Find a gift for my wife, maybe a bracelet",
        "Are there any power banks?",
        "Recommend some perfumes",
    ],
)

SMALL_TALK = Route(
    name="small_talk",
    utterances=[
        "Hi",
        "Hello there",
        "Good morning",
        "How are you?",
        "Who are you?",
        "What can you do?",
        "Thanks a lot",
        "Thank you, that helped",
        "Bye",
        "You are great",
        "Are you a bot?",
        "Help",
    ],
)

# A guard route: questions the shop assistant should politely decline. Without it, any
# question has to land on one of the three routes above.
OFF_TOPIC = Route(
    name="off_topic",
    utterances=[
        "What's the score of the football match?",
        "Who will win the election?",
        "Tell me about the history of Rome",
        "Solve this maths problem for me",
        "Write an essay on climate change",
        "What's the population of China?",
        "Give me a recipe for pasta",
        "Which stocks should I buy?",
        "What's the temperature tomorrow?",
        "Explain how black holes form",
        "Help me with my homework",
        "Suggest a TV series",
        "What's the meaning of life?",
        "Who is the richest person in the world?",
        "Write some code in JavaScript",
    ],
)

ROUTES = [FAQ, PRODUCTS, SMALL_TALK, OFF_TOPIC]
CALIBRATION_PATH = DATA / "router_calibration.json"


def build_router(threshold: float | None = None, aggregation: str | None = None) -> IndexedRouter:
    """Router with the threshold and aggregation tuned by scripts/eval_router.py, when saved."""
    tuned = json.loads(CALIBRATION_PATH.read_text()) if CALIBRATION_PATH.exists() else {}
    if threshold is None:
        threshold = tuned.get("threshold")
    aggregation = aggregation or tuned.get("aggregation", "max")
    return IndexedRouter(
        encoder=MiniLMEncoder(), routes=ROUTES, top_k=5, aggregation=aggregation, confidence_threshold=threshold
    )
