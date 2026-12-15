"""Hybrid search with reranking (blueprint section 5).

Dense vectors find passages that mean the same thing in other words; BM25 finds the exact
technical terms. Their top candidates are fused by reciprocal rank, then a cross-encoder
reranks the fused list. The other modes exist so the retrieval eval can compare them.
"""

import re
import uuid
from collections.abc import Sequence
from enum import StrEnum

from lecture_rag.encoders import DenseEncoder, Reranker, SparseEncoder
from lecture_rag.index import Hit, SearchIndex


class SearchMode(StrEnum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    # Hybrid, then the reranker reorders the candidates.
    RERANK = "rerank"


class Searcher:
    def __init__(
        self,
        index: SearchIndex,
        dense: DenseEncoder,
        sparse: SparseEncoder,
        reranker: Reranker,
        candidates: int = 30,
        rrf_k: int = 60,
        *,
        adaptive: bool = False,
        rerank_depth: int | None = None,
    ) -> None:
        self.index = index
        self.dense = dense
        self.sparse = sparse
        self.reranker = reranker
        # Keep both retrieval pools intact when reducing cross-encoder work.
        self.candidates = candidates
        self.rerank_depth = candidates if rerank_depth is None else rerank_depth
        # The constant from the RRF paper (Cormack et al., 2009); Qdrant's default is 2.
        self.rrf_k = rrf_k
        self.adaptive = adaptive

    def search_course(
        self, query: str, *, lecture_ids: Sequence[uuid.UUID], limit: int, mode: SearchMode
    ) -> list[Hit]:
        """Alternate evidence for two explicit questions within the same readable course."""
        parts = re.split(
            r"(?:\?\s+|\s+and\s+)(?=(?:who|what|where|when|why|how|which)\b)",
            query,
            maxsplit=1,
            flags=re.I,
        )
        if len(parts) == 1 or limit < 2 or not all(part.strip() for part in parts):
            return self.search(query, lecture_ids=lecture_ids, limit=limit, mode=mode)
        ranked = [
            self.search(part, lecture_ids=lecture_ids, limit=limit, mode=mode) for part in parts
        ]
        unique: dict[tuple[uuid.UUID, str], Hit] = {}
        for rank in range(limit):
            for hits in ranked:
                if rank < len(hits):
                    hit = hits[rank]
                    unique.setdefault((hit.lecture_id, hit.segment_id), hit)
        return list(unique.values())[:limit]

    def search(
        self,
        query: str,
        *,
        lecture_ids: Sequence[uuid.UUID] | None = None,
        limit: int = 6,
        mode: SearchMode = SearchMode.RERANK,
    ) -> list[Hit]:
        """The `limit` best passages, optionally only from some lectures. Scores are only
        comparable within one mode."""
        if mode is SearchMode.DENSE:
            return self.index.dense(self.dense.embed_query(query), lecture_ids, limit)
        if mode is SearchMode.BM25:
            return self.index.sparse(self.sparse.embed_query(query), lecture_ids, limit)
        hits = self.index.hybrid(
            self.dense.embed_query(query),
            self.sparse.embed_query(query),
            lecture_ids,
            limit=max(limit, self.rerank_depth) if mode is SearchMode.RERANK else limit,
            candidates=self.candidates,
            rrf_k=self.rrf_k,
        )
        if mode is SearchMode.HYBRID:
            return hits
        if len(hits) < 2:
            return hits[:limit]
        if self.adaptive:
            hits = _shortlist(hits, limit)
        scores = self.reranker.rerank(query, [hit.text for hit in hits])
        ranked = sorted(zip(hits, scores, strict=True), key=lambda pair: pair[1], reverse=True)
        return [hit.model_copy(update={"score": score}) for hit, score in ranked[:limit]]


def _shortlist(hits: list[Hit], limit: int) -> list[Hit]:
    """Trim only at a clear drop in fused support, keeping at least 2x the requested depth.

    In two-way RRF, dropping from two matching lists to one typically halves the score.
    Flat rankings get the full reranker budget. Opt in after testing retrieval quality.
    """
    for i in range(max(2 * limit, 2), len(hits)):
        if hits[i].score < 0.75 * hits[i - 1].score:
            return hits[:i]
    return hits
