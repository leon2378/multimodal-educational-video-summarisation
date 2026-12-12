"""Count requests rather than gate elapsed time on shared runners."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import httpx
import pytest

from lecture_rag.encoders import TEIEmbedder


def test_equal_queries_share_one_request_and_do_not_share_mutable_lists() -> None:
    calls = 0

    def answer(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=[[1.0, 2.0]])

    model = TEIEmbedder("http://tei", concurrency=4, transport=httpx.MockTransport(answer))
    with ThreadPoolExecutor(8) as pool:
        vectors = list(pool.map(model.embed_query, ["same"] * 32))
    vectors[0].clear()
    assert vectors[1:] == [[1.0, 2.0]] * 31
    assert model.embed_query("same") == [1.0, 2.0]
    assert calls == 1
    model.close()


def test_lru_expiry_disable_and_retry() -> None:
    calls = 0

    def answer(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503)
        return httpx.Response(200, json=[[float(calls)]])

    transport = httpx.MockTransport(answer)
    model = TEIEmbedder("http://tei", cache_size=2, cache_ttl_s=5, transport=transport)
    with patch("lecture_rag.encoders.time.monotonic", return_value=1):
        with pytest.raises(httpx.HTTPStatusError):
            model.embed_query("a")
        assert [model.embed_query(q)[0] for q in "abacb"] == [2, 3, 2, 4, 5]
    with patch("lecture_rag.encoders.time.monotonic", return_value=6):
        assert model.embed_query("b") == [6]
    other = TEIEmbedder("http://tei", cache_size=0, transport=transport)
    assert other.embed_query("b") != other.embed_query("b")
    model.close()
    other.close()


def test_gpu_allows_distinct_requests_to_reach_the_server_together() -> None:
    both = threading.Barrier(2, timeout=5)

    def answer(request: httpx.Request) -> httpx.Response:
        both.wait()
        return httpx.Response(
            200, json=[[float(len(t))] for t in json.loads(request.content)["inputs"]]
        )

    model = TEIEmbedder("http://tei", concurrency=2, transport=httpx.MockTransport(answer))
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(model.embed_query, ["fast", "longer"])
    assert a[0] + 2 == b[0]
    model.close()
