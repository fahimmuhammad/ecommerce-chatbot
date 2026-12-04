"""Sentence embeddings with all-MiniLM-L6-v2 run through ONNX Runtime (no PyTorch).

The same model embeds the FAQ in Chroma and the router's example utterances, so the app
needs one small download (~80 MB, cached after the first run) and no embedding API key.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from semantic_router.encoders import DenseEncoder


@lru_cache(maxsize=1)
def minilm() -> ONNXMiniLM_L6_V2:
    return ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])


def embed(texts: list[str]) -> np.ndarray:
    return np.asarray(minilm()(list(texts)), dtype=np.float32)


class MiniLMEncoder(DenseEncoder):
    """semantic-router encoder backed by the local MiniLM model."""

    name: str = "all-MiniLM-L6-v2 (ONNX)"
    type: str = "local_onnx"
    score_threshold: float = 0.3

    def __call__(self, docs: list[str]) -> list[list[float]]:
        return embed(docs).tolist()
