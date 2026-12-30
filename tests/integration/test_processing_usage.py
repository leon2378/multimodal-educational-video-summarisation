"""Actual model operations through Temporal and Postgres, with the offline fake model."""

import threading
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.settings import ModelSettings

from lecture_llm.agents import LectureLLM
from lecture_llm.pricing import PRICES
from tests.integration.helpers import wait_for

pytestmark = pytest.mark.integration


@pytest.fixture
def priced_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(PRICES, "fake-llm", PRICES["gemini-3.5-flash-lite"])


def test_stop_after_model_call_keeps_charge_without_publication(
    processing_client: TestClient,
    processed_lecture: str,
    priced_model: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = processing_client
    url = f"/v1/lectures/{processed_lecture}"
    finished, release = threading.Event(), threading.Event()
    original = LectureLLM.plan_chapters

    def pause(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        finished.set()
        assert release.wait(30)
        return result

    monkeypatch.setattr(LectureLLM, "plan_chapters", pause)
    run = client.post(f"{url}/process?refresh=chapters").json()
    try:
        assert finished.wait(30)
        assert client.post(f"{url}/runs/{run['id']}/cancel").status_code == 202
    finally:
        release.set()
    assert wait_for(client, processed_lecture)["status"] == "failed"
    saved = client.get(f"{url}/runs").json()[0]
    assert saved["llm_usage"] is None
    assert saved["spend"]["requests"] == 1
    assert saved["spend"]["by_purpose"]["chapters"] > 0


def test_partial_draft_retry_charges_only_actual_calls(
    processing_client: TestClient,
    processed_lecture: str,
    priced_model: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = processing_client
    url = f"/v1/lectures/{processed_lecture}"
    original = FunctionModel.request
    interrupted = False

    async def fail_first_overview(
        self: FunctionModel,
        messages: list[ModelMessage],
        settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ModelResponse:
        nonlocal interrupted
        if not interrupted and params.output_tools[0].parameters_json_schema["title"] == "Overview":
            interrupted = True
            raise RuntimeError("interrupted overview")
        return await original(self, messages, settings, params)

    monkeypatch.setattr(FunctionModel, "request", fail_first_overview)
    assert client.post(f"{url}/process?refresh=draft_notes").status_code == 202
    assert wait_for(client, processed_lecture)["status"] == "ready"
    run = client.get(f"{url}/runs").json()[0]
    spend = run["spend"]
    assert spend["requests"] == 3  # Two fresh chapters and one completed overview.
    assert spend["unknown"] == 1
    assert spend["by_purpose"]["chapter_note"] > 0
    assert spend["retry_cost_usd"] == spend["by_purpose"]["overview"] > 0
    assert spend["cost_usd"] == pytest.approx(sum(spend["by_purpose"].values()))

    assert client.post(f"{url}/process").status_code == 202
    assert wait_for(client, processed_lecture)["status"] == "ready"
    warm = client.get(f"{url}/runs").json()[0]
    assert warm["llm_usage"] == run["llm_usage"]
    assert warm["spend"]["requests"] == warm["spend"]["unknown"] == warm["spend"]["cost_usd"] == 0
