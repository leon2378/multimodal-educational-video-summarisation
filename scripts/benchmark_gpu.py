"""Time an isolated upload through searchable notes. Needs Python 3.12+, Docker and NVIDIA."""

import argparse
import getpass
import hashlib
import http.client
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "evals/datasets/golden-qa/mit-6.0001-lecture-10.json"
WEIGHTS = "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"
API = "127.0.0.1"
QUESTION = "What counts as a primitive operation when counting steps?"


def verify(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Wrong SHA-256 for {path.name}")


def request(path, body=None, *, port=8000, method=None, headers=None):
    conn = http.client.HTTPConnection(API, port, timeout=120)
    try:
        if isinstance(body, dict):
            body = json.dumps(body).encode()
            headers = {"Content-Type": "application/json"}
        conn.request(method or ("POST" if body is not None else "GET"), path, body, headers or {})
        response = conn.getresponse()
        data = response.read()
        if not 200 <= response.status < 300:
            raise RuntimeError(f"HTTP {response.status} for {path.partition('?')[0]}")
        return json.loads(data) if data and port == 8000 else None
    finally:
        conn.close()


def benchmark(video: Path, lecture: dict) -> dict:
    request("/readyz")
    start = time.perf_counter()
    created = request(
        "/v1/lectures",
        {
            "title": lecture["title"],
            "filename": video.name,
            "content_type": "video/mp4",
            "attribution": lecture["attribution"],
            "licence": lecture["licence"],
            "size_bytes": video.stat().st_size,
        },
    )
    path = "/v1/lectures/" + str(uuid.UUID(created["lecture"]["id"]))
    upload = created["upload"]
    url = urlsplit(upload["url"])
    if url.scheme != "http" or url.hostname not in {"localhost", API} or url.port != 8333:
        raise ValueError("Expected the local SeaweedFS endpoint")
    with video.open("rb") as stream:
        headers = {
            **upload["headers"],
            "Host": url.netloc,
            "Content-Length": str(video.stat().st_size),
        }
        request(url.path + "?" + url.query, stream, port=8333, method="PUT", headers=headers)
    request(path + "/complete-upload", method="POST")
    submitted = time.perf_counter()
    info = request(path + "/process", method="POST")
    print("Uploaded. Processing one public lecture with Gemini.", flush=True)
    polling = time.monotonic() + 2700
    while time.monotonic() < polling:
        row = request(path)
        if row["status"] == "ready":
            break
        if row["status"] in {"failed", "cancelled", "canceled"}:
            raise RuntimeError("Processing failed. Check GPU availability and local Gemini access.")
        time.sleep(0.5)
    else:
        raise TimeoutError("The lecture did not become ready within 45 minutes")
    ready = time.perf_counter()
    if row["content_hash"] != lecture["video_sha256"]:
        raise ValueError("Unexpected ingested video")
    run = next(r for r in request(path + "/runs") if r["id"] == info["id"])
    notes = request(path + "/notes")["notes"]
    query = urlencode({"q": QUESTION, "lecture_id": row["id"]})
    before = time.perf_counter()
    found = request("/v1/search?" + query)
    elapsed = time.perf_counter() - before
    if not notes["tldr"].strip() or not notes["chapters"] or not found["hits"]:
        raise ValueError("Missing notes or evidence")
    if found["mode"] != "rerank" or not {"asr", "embed", "index"} <= {
        s["stage"] for s in run["stages"]
    }:
        raise ValueError("Expected the GPU stack with ASR, embedding, indexing and reranking")
    if any(s["cached"] for s in run["stages"]):
        raise ValueError("Unexpected stage cache hit in a fresh stack")
    return {
        "video_sha256": row["content_hash"],
        "duration_s": row["duration_s"],
        "upload_s": round(submitted - start, 3),
        "process_to_ready_s": round(ready - submitted, 3),
        "upload_to_ready_s": round(ready - start, 3),
        "poll_interval_s": 0.5,
        "search_ms": round(elapsed * 1000, 2),
        "hits": len(found["hits"]),
        "chapters": len(notes["chapters"]),
        "stages": run["stages"],
        "gemini": run["llm_usage"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media", type=Path, default=ROOT / "data/lectures")
    parser.add_argument("--models", type=Path, default=ROOT / "data/models")
    parser.add_argument(
        "--run", action="store_true", help="Build services and make paid Gemini calls"
    )
    args = parser.parse_args()
    lecture = json.loads(VIDEO.read_text(encoding="utf-8"))["lecture"]
    video = args.media / lecture["video"]
    models = args.models.resolve()
    verify(video, lecture["video_sha256"])
    verify(models / "faster-whisper-large-v3-turbo/model.bin", WEIGHTS)
    project = "lecture-test-" + uuid.uuid4().hex[:12]
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env["TEI_GPU_TAG"] = subprocess.check_output(  # noqa: S603
        [sys.executable, str(ROOT / "ml/bench/src/lecture_bench/tei.py")], text=True, env=env
    ).strip()
    env.update(RERANK_DEPTH="20", EMBEDDING_BATCH_SIZE="16", TEST_MODELS=models.as_posix())
    with TemporaryDirectory() as tmp:
        # The CPU worker alone receives the provider key. Ignore any project .env here.
        empty = Path(tmp) / "empty.env"
        empty.touch()
        overlay = Path(tmp) / "test.yaml"
        overlay.write_text(
            """
services:
  api:
    image: lecture-test/api:local
    env_file: !reset []
    environment:
      DAILY_LLM_BUDGET_USD: "1"
  migrate:
    image: lecture-test/api:local
    env_file: !reset []
  cpu-worker:
    image: lecture-test/cpu:local
    env_file: !reset []
    environment:
      GEMINI_API_KEY:
      SLIDE_READER: routed
      LLM_MODEL: google:gemini-3.5-flash-lite
  gpu-worker:
    image: lecture-test/gpu:local
    env_file: !reset []
    environment:
      WHISPER_BATCH_SIZE: "8"
    volumes: !override
      - type: bind
        source: ${TEST_MODELS}
        target: /app/data/models
        read_only: true
""",
            encoding="utf-8",
        )
        cmd = [
            "docker",
            "compose",
            "--env-file",
            str(empty),
            "-p",
            project,
            "-f",
            "infra/compose.yaml",
            "-f",
            "infra/compose.gpu.yaml",
            "-f",
            str(overlay),
            "--profile",
            "app",
            "--profile",
            "gpu",
        ]

        def compose(*parts):
            subprocess.run([*cmd, *parts], cwd=ROOT, check=True, env=env)  # noqa: S603

        compose("config", "--quiet")
        print("Inputs verified. Compose validated. TEI build", env["TEI_GPU_TAG"], flush=True)
        if not args.run:
            return
        subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], check=True)  # noqa: S607
        key = os.getenv("GEMINI_API_KEY") or getpass.getpass(
            "Gemini API key for this test (hidden input): "
        )
        if not key.strip():
            raise SystemExit("Key required. No services started.")
        started = time.perf_counter()
        compose("build", "api", "cpu-worker", "gpu-worker")
        try:
            compose("up", "-d", "--no-build", "--wait", "--wait-timeout", "900", "embeddings")
            env["GEMINI_API_KEY"] = key.strip()
            compose(
                "up",
                "-d",
                "--no-build",
                "--wait",
                "--wait-timeout",
                "900",
                "api",
                "cpu-worker",
                "gpu-worker",
                "reranker",
            )
            setup = time.perf_counter() - started
            result = benchmark(video, lecture)
            result.update(setup_s=round(setup, 2), tei=env["TEI_GPU_TAG"])
            folder = ROOT / "data/bench"
            folder.mkdir(exist_ok=True, parents=True)
            out = folder / f"{project}.json"
            out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print("Report", out)
            print(json.dumps(result, indent=2), flush=True)
        finally:
            env.pop("GEMINI_API_KEY", None)
            # Only this invocation's fresh, randomly named Compose project.
            compose("down", "--volumes")


if __name__ == "__main__":
    main()
