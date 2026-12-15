"""Measure BGE on fixed candidate lists so embedding time never enters its latency."""

import statistics
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from pydantic import BaseModel

from lecture_evals.golden import GoldenQuestion
from lecture_evals.performance import percentiles
from lecture_evals.suites.retrieval import K, Segment, is_relevant
from lecture_rag.encoders import Reranker
from lecture_rag.index import Hit


@dataclass(frozen=True)
class Case:
    question: str
    passages: list[str]
    relevant: list[bool]


def prepare(question: GoldenQuestion, hits: Sequence[Hit]) -> Case:
    return Case(
        question=question.question,
        passages=[hit.text for hit in hits],
        relevant=[
            is_relevant(Segment.model_validate(hit, from_attributes=True), question.spans)
            for hit in hits
        ],
    )


class Result(BaseModel):
    depth: int
    clients: int
    questions: int
    latency_ms: dict[str, float]
    requests_per_s: float
    recall_at_5: float
    mrr_at_10: float


def benchmark(model: Reranker, cases: Sequence[Case], depth: int, clients: int) -> Result:
    if depth < 1 or not cases or any(len(case.passages) < depth for case in cases):
        raise ValueError("Need at least the requested number of candidates for every question")

    def measure(case: Case) -> tuple[float, int]:
        batch = case.passages[:depth]
        start = time.perf_counter()
        scores = model.rerank(case.question, batch)
        elapsed_ms = (time.perf_counter() - start) * 1000
        if len(scores) != depth:
            raise ValueError("Incomplete reranker response")
        order = sorted(range(depth), key=lambda i: -scores[i])
        rank = next((n for n, i in enumerate(order[:K], 1) if case.relevant[i]), 0)
        return elapsed_ms, rank

    with ThreadPoolExecutor(max_workers=clients) as pool:
        # Warm connections before the timed pass. Time each request from a free client.
        list(pool.map(measure, cases[:clients]))
        start = time.perf_counter()
        rows = list(pool.map(measure, cases))
        seconds = time.perf_counter() - start
    return Result(
        depth=depth,
        clients=clients,
        questions=len(rows),
        latency_ms=percentiles([ms for ms, _ in rows]),
        requests_per_s=len(rows) / seconds,
        recall_at_5=statistics.fmean(0 < rank <= 5 for _, rank in rows),
        mrr_at_10=statistics.fmean(1 / rank if rank else 0 for _, rank in rows),
    )
