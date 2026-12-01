"""Gemini embeddings with batching, retry and tracing. Vectors are L2-normalised (cosine == dot)."""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

import numpy as np
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_exponential

from .config import cfg
from .tracing import Tracer

BATCH = 32


class MissingApiKey(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _client():
    if not cfg().google_api_key:
        raise MissingApiKey("GOOGLE_API_KEY is not set on the server, so embeddings cannot be computed.")
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=f"models/{cfg().embedding_model}", google_api_key=cfg().google_api_key)


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, min=2, max=30), reraise=True,
       retry=retry_if_not_exception_type(MissingApiKey))
def _raw_embed(texts: list[str], kind: str) -> list[list[float]]:
    """The only function that talks to the embedding API (monkeypatched in tests)."""
    client = _client()
    if kind == "query":
        return [client.embed_query(t) for t in texts]
    return client.embed_documents(texts)


def embed(texts: list[str], kind: str = "document", *, tracer: Tracer | None = None,
          parent_id: str | None = None, on_progress: Callable[[int, int], None] | None = None) -> np.ndarray:
    out: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i + BATCH]
        if tracer:
            with tracer.span("embedding", f"embed_{kind}", parent_id=parent_id, model=cfg().embedding_model,
                             input={"n_texts": len(batch), "first_text": batch[0][:200]}) as sp:
                vecs = _raw_embed(batch, kind)
                sp.set_usage(sum(len(t) for t in batch) // 4, 0, estimated=True)  # ~4 chars/token
                sp.set_output({"n_vectors": len(vecs), "dim": len(vecs[0]) if vecs else 0})
        else:
            vecs = _raw_embed(batch, kind)
        out += vecs
        if on_progress:
            on_progress(min(i + BATCH, len(texts)), len(texts))
    arr = np.asarray(out, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms == 0, 1, norms)
