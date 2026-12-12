"""The small part of the HTTP API shared by demo and evaluation clients."""

from collections.abc import Iterator
from typing import Any, Protocol


class Response(Protocol):
    def json(self) -> Any: ...

    def raise_for_status(self) -> object: ...


class Api(Protocol):
    """An httpx client for the API, or FastAPI's TestClient."""

    def get(self, url: str) -> Response: ...

    def post(self, url: str, *, json: Any = None) -> Response: ...


def json_body(response: Response) -> Any:
    response.raise_for_status()
    return response.json()


def iter_lectures(api: Api) -> Iterator[dict[str, Any]]:
    """Visit every page, even when a whole page is private or still processing."""
    limit = 100
    seen: set[str] = set()
    while True:
        page: list[dict[str, Any]] = json_body(
            api.get(f"/v1/lectures?limit={limit}&offset={len(seen)}")
        )
        for lecture in page:
            if lecture["id"] in seen:
                raise RuntimeError("Repeated lecture ID. Check the API version and try again.")
            seen.add(lecture["id"])
            yield lecture
        if len(page) < limit:
            return
