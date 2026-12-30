"""Embedding providers.

- fastembed: local ONNX model (BAAI/bge-small-en-v1.5, 384-d). Free, CPU-only, ~130MB download.
  Default, because it costs nothing and works fine in a 2-core Codespace.
- hf: Hugging Face router feature-extraction (sentence-transformers/all-MiniLM-L6-v2, 384-d).
  Uses HF monthly credits, which are small on free accounts.
- hashing: a deterministic bag-of-words feature-hashing embedder. Not semantic at all, which
  makes it a useful lexical *baseline* in retrieval evals, and lets tests run offline.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx

from docsentry.config import Settings


class Embedder(Protocol):
    dim: int
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


_TOKEN = re.compile(r"[a-z0-9]+")


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HashingEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _TOKEN.findall(text.lower())
        grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
        return _normalize(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FastEmbedEmbedder:
    def __init__(self, model: str, dim: int):
        try:
            import onnxruntime as ort

            # 3 = errors only. Hides the harmless "GetPciBusId" GPU-probe warning on GPU-less VMs.
            ort.set_default_logger_severity(3)
        except Exception:  # noqa: BLE001 - cosmetic only
            pass
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("pip install 'docsentry[local-embeddings]' (fastembed) first") from exc
        self.model = TextEmbedding(model)
        self.dim = dim
        self.name = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # bge models want a passage prefix-free document and an instruction-prefixed query
        return [list(map(float, v)) for v in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        q = f"Represent this sentence for searching relevant passages: {text}"
        return [float(v) for v in next(iter(self.model.embed([q])))]


class HFRouterEmbedder:
    URL = "https://router.huggingface.co/hf-inference/models/{model}/pipeline/feature-extraction"

    def __init__(self, settings: Settings, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        if not settings.hf_token:
            raise RuntimeError("HF_TOKEN not set")
        self.url = self.URL.format(model=model)
        self.headers = {"Authorization": f"Bearer {settings.hf_token}"}
        self.client = httpx.Client(timeout=60)
        self.dim = settings.embeddings_dim
        self.name = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 32):
            resp = self.client.post(self.url, headers=self.headers, json={"inputs": texts[i : i + 32]})
            resp.raise_for_status()
            out.extend(resp.json())
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_embedder(settings: Settings) -> Embedder:
    provider = settings.embeddings_provider
    if provider == "hashing":
        return HashingEmbedder(settings.embeddings_dim)
    if provider == "fastembed":
        return FastEmbedEmbedder(settings.embeddings_model, settings.embeddings_dim)
    if provider == "hf":
        return HFRouterEmbedder(settings)
    raise ValueError(f"Unknown EMBEDDINGS_PROVIDER={provider!r}")
