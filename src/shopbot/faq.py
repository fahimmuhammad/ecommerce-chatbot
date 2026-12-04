"""FAQ handler: retrieve the closest FAQ entries from Chroma, then let the LLM answer only from them."""

from __future__ import annotations

from dataclasses import dataclass

import chromadb
import pandas as pd

from .config import FAQ_PATH
from .embeddings import minilm
from .llm import ChatModel

SYSTEM = """You are ShopSmart's customer support assistant.
Answer the customer's question using ONLY the FAQ entries provided.
If the entries do not contain the answer, say you don't have that information and suggest contacting support.
Be brief and friendly: two or three sentences, no headings."""


@dataclass
class FAQHit:
    question: str
    answer: str
    similarity: float


class FAQStore:
    def __init__(self, faq_path=FAQ_PATH, client=None):
        self.df = pd.read_csv(faq_path)
        client = client or chromadb.EphemeralClient()
        self.collection = client.get_or_create_collection(
            "faq", embedding_function=minilm(), configuration={"hnsw": {"space": "cosine"}}
        )
        if self.collection.count() == 0:
            # embed question + answer so paraphrases of either side match
            self.collection.add(
                ids=[f"faq-{i}" for i in self.df.index],
                documents=(self.df["question"] + " " + self.df["answer"]).tolist(),
                metadatas=[{"question": q, "answer": a} for q, a in zip(self.df["question"], self.df["answer"], strict=True)],
            )

    def search(self, query: str, k: int = 3) -> list[FAQHit]:
        res = self.collection.query(query_texts=[query], n_results=k)
        return [
            FAQHit(m["question"], m["answer"], round(1 - d, 4))
            for m, d in zip(res["metadatas"][0], res["distances"][0], strict=True)
        ]


def answer_faq(query: str, store: FAQStore, llm: ChatModel, k: int = 3) -> tuple[str, list[FAQHit]]:
    hits = store.search(query, k)
    context = "\n\n".join(f"Q: {h.question}\nA: {h.answer}" for h in hits)
    answer = llm.complete(SYSTEM, f"FAQ entries:\n{context}\n\nCustomer question: {query}")
    return answer, hits
