"""Turning text into vectors, and scoring passages against a query.

Dense embeddings and reranking come from Hugging Face Text Embeddings Inference (TEI) servers,
so the API and workers load no neural models. BM25 sparse vectors are computed in-process with
FastEmbed: they're token statistics, and Qdrant applies the IDF weighting.
"""

import hashlib
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import httpx
from pydantic import BaseModel, FiniteFloat, StrictInt, TypeAdapter, ValidationError

from lecture_rag.chunks import Chunk

if TYPE_CHECKING:
    from fastembed import SparseEmbedding, SparseTextEmbedding

# Qwen3-Embedding works best with a task instruction on the query (not on the passages, so
# changing it doesn't mean re-embedding anything).
QUERY_INSTRUCTION = "Instruct: Retrieve the lecture passage answering the question.\nQuery:"


class SparseVector(BaseModel):
    indices: list[int]
    values: list[float]


class EmbeddedChunk(Chunk):
    dense: list[float]
    sparse: SparseVector


class ChunkEmbeddings(BaseModel):
    """The embed stage's output (cached)."""

    chunks: list[EmbeddedChunk]


class DenseEncoder(Protocol):
    @property
    def model_id(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SparseEncoder(Protocol):
    @property
    def model_id(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]: ...

    def embed_query(self, text: str) -> SparseVector: ...


class Reranker(Protocol):
    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        """A relevance score for each text, in the order given."""
        ...


class TEIEmbedder:
    """Qwen3-Embedding-0.6B served by TEI (infra/compose.yaml, or infra/modal/embeddings.py).

    On a laptop CPU, TEI embeds about 95 tokens a second, so a batch of 8 chunks takes around
    30 seconds; the timeout leaves room for a busy server.

    Requests go one at a time on CPU due to overlapping-request errors (ADR 0008). On GPU
    a bounded number may be in flight so TEI can batch them on the server.
    `headers` go with every request, e.g. Modal's proxy auth.

    A passage longer than the server takes (its --max-batch-tokens) is refused rather than cut
    short: the stage cache keys embeddings by model, not by server, so a truncated vector would
    be reused as if whole. A question is cut short instead.
    """

    def __init__(
        self,
        url: str,
        batch_size: int = 8,
        timeout_s: float = 300,
        transport: httpx.BaseTransport | None = None,
        headers: Mapping[str, str] | None = None,
        *,
        concurrency: int = 1,
        cache_size: int = 128,
        cache_ttl_s: int = 300,
    ) -> None:
        if concurrency < 1 or batch_size < 1 or min(cache_size, cache_ttl_s) < 0:
            raise ValueError("Invalid embedding batch, concurrency or cache settings")
        self._batch_size = batch_size
        self._http = httpx.Client(
            base_url=url, timeout=timeout_s, transport=transport, headers=headers
        )
        self._model_id: str | None = None
        self._slots = threading.BoundedSemaphore(concurrency)
        self._cache_size = cache_size
        self._ttl = cache_ttl_s
        self._cache: OrderedDict[bytes, tuple[float, list[float]]] = OrderedDict()
        self._cache_lock = threading.Lock()
        # Equal questions share a lock even on GPU. Keep the lock count bounded.
        self._queries = [threading.Lock() for _ in range(64)]

    @property
    def model_id(self) -> str:
        """The served model and revision, e.g. "Qwen/Qwen3-Embedding-0.6B@97b0c61". Read from
        the server, so a model change in Compose also changes the embedding cache key."""
        if self._model_id is None:
            response = self._http.get("/info")
            response.raise_for_status()
            info = response.json()
            self._model_id = f"{info['model_id']}@{str(info.get('model_sha') or '')[:7]}"
        return self._model_id

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors += self._embed(texts[start : start + self._batch_size], truncate=False)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Cache vectors only, scoped to this encoder. Permissions and search always run."""
        prompt = QUERY_INSTRUCTION + text
        if not self._ttl or not self._cache_size:
            return self._embed([prompt], truncate=True)[0]
        key = hashlib.sha256(prompt.encode()).digest()
        with self._queries[key[0] % len(self._queries)]:
            with self._cache_lock:
                entry = self._cache.pop(key, None)
                if entry is not None and time.monotonic() < entry[0]:
                    self._cache[key] = entry
                    return entry[1].copy()
            vector = self._embed([prompt], truncate=True)[0]
            with self._cache_lock:
                self._cache[key] = (time.monotonic() + self._ttl, vector.copy())
                if len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
            return vector

    def close(self) -> None:
        with self._cache_lock:
            self._cache.clear()
        self._http.close()

    def _embed(self, texts: Sequence[str], truncate: bool) -> list[list[float]]:
        with self._slots:
            response = self._http.post(
                "/embed", json={"inputs": list(texts), "normalize": True, "truncate": truncate}
            )
        response.raise_for_status()
        vectors: list[list[float]] = response.json()
        if len(vectors) != len(texts) or any(not v for v in vectors):
            raise httpx.DecodingError("Embedding server returned an incomplete batch")
        return vectors


class _Rank(BaseModel):
    index: StrictInt
    score: FiniteFloat


_RANKS = TypeAdapter(list[_Rank])


class TEIReranker:
    """A cross-encoder (bge-reranker-v2-m3) served by TEI. It reads the query and passage
    together, so it's slower than comparing embeddings but much sharper."""

    # TEI's default --max-client-batch-size.
    batch_size = 32

    def __init__(
        self,
        url: str,
        timeout_s: float = 120,
        transport: httpx.BaseTransport | None = None,
        *,
        concurrency: int = 1,
    ) -> None:
        if concurrency < 1:
            raise ValueError("Reranker concurrency must be positive")
        self._slots = threading.BoundedSemaphore(concurrency)
        self._http = httpx.Client(base_url=url, timeout=timeout_s, transport=transport)

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        scores = [0.0] * len(texts)
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            with self._slots:
                response = self._http.post(
                    "/rerank", json={"query": query, "texts": batch, "truncate": True}
                )
            response.raise_for_status()
            try:
                ranked = _RANKS.validate_json(response.content)
            except ValidationError as error:
                raise httpx.DecodingError("Invalid reranker scores") from error
            if sorted(item.index for item in ranked) != list(range(len(batch))):
                raise httpx.DecodingError("Expected one reranker score per passage")
            for item in ranked:
                scores[start + item.index] = item.score
        return scores

    def close(self) -> None:
        self._http.close()


class BM25Encoder:
    """BM25 term weights from FastEmbed's "Qdrant/bm25" (English stemming and stopwords).

    The model files (a few kB) are downloaded from Hugging Face on first use, not when the
    encoder is created, so the API starts without network access.
    """

    model_id = "Qdrant/bm25"

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._cache_dir = cache_dir
        self._model: SparseTextEmbedding | None = None
        self._lock = threading.Lock()

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return [_sparse(e) for e in self._load().passage_embed(list(texts))]

    def embed_query(self, text: str) -> SparseVector:
        return _sparse(next(iter(self._load().query_embed(text))))

    def _load(self) -> "SparseTextEmbedding":
        with self._lock:
            if self._model is None:
                from fastembed import SparseTextEmbedding

                cache_dir = str(self._cache_dir) if self._cache_dir else None
                self._model = SparseTextEmbedding(self.model_id, cache_dir=cache_dir)
            return self._model


def _sparse(embedding: "SparseEmbedding") -> SparseVector:
    return SparseVector(
        indices=[int(i) for i in embedding.indices], values=[float(v) for v in embedding.values]
    )


def embed_chunks(
    chunks: Sequence[Chunk],
    dense: DenseEncoder,
    sparse: SparseEncoder,
    *,
    previous: Sequence[EmbeddedChunk] = (),
) -> ChunkEmbeddings:
    """Reuse only vectors for identical encoder inputs from the same model revisions."""
    vectors = {chunk.text: (chunk.dense, chunk.sparse) for chunk in previous}
    missing = list(dict.fromkeys(chunk.text for chunk in chunks if chunk.text not in vectors))
    if missing:
        encoded = zip(dense.embed_documents(missing), sparse.embed_documents(missing), strict=True)
        vectors.update(zip(missing, encoded, strict=True))
    # IDs, timestamps and slide references always come from the current timeline.
    return ChunkEmbeddings(
        chunks=[
            EmbeddedChunk(
                **chunk.model_dump(), dense=vectors[chunk.text][0], sparse=vectors[chunk.text][1]
            )
            for chunk in chunks
        ]
    )
