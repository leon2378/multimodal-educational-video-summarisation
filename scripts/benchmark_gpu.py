"""Time an isolated GPU upload or replay saved Lecture 10 passages without a Gemini key."""

import argparse
import getpass
import hashlib
import http.client
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "evals/datasets/golden-qa/mit-6.0001-lecture-10.json"
WEIGHTS = "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"
API = "127.0.0.1"
QUESTION = "What counts as a primitive operation when counting steps?"
GEMINI_MODEL = "gemini-3.5-flash-lite"


class CheckFailed(RuntimeError):
    """An error whose public message never contains the provider response."""


def classify_error(detail: str) -> str:
    """Use fixed messages only. Provider exceptions can contain keys, URLs and prompts."""
    reasons = (
        (r"no sample slide detected", "The sampler found no slide in the first six minutes."),
        (r"empty slide reading", "Gemini returned no usable slide content."),
        (r"empty speech transcript", "Whisper returned no text for the sample."),
        (r"GPU worker not configured for CUDA", "The speech worker did not select CUDA."),
        (
            r"could not select device driver|nvidia-container-cli|no cuda-capable device",
            "Docker could not attach an NVIDIA GPU to the speech worker.",
        ),
        (
            r"invalid mount config|bind source path does not exist|mounts denied",
            "Docker could not mount the verified video or Whisper files.",
        ),
        (
            r"api_key_invalid|api key (?:is )?(?:not valid|invalid|expired)|invalid api key|"
            r"unauthenticated|llmconfigerror|no llm configured|status.code.?[:= ]+401",
            "Gemini credential missing, expired or rejected. Check the key and its project.",
        ),
        (
            r"api_key_.*blocked|permission_denied|service_disabled|access_not_configured|"
            r"forbidden|country.*not supported|status.code.?[:= ]+403",
            "Gemini access denied. Check project access, API restrictions and region.",
        ),
        (
            r"resource_exhausted|quota|rate limit|too many requests|status.code.?[:= ]+429",
            "Gemini quota or rate limit reached. Check the project's usage before retrying.",
        ),
        (
            r"model.*not found|not_found.*model|not supported for generatecontent|"
            r"status.code.?[:= ]+404",
            "Gemini model unavailable for this project or API version.",
        ),
        (
            r"cuda.*out of memory|out of memory.*cuda|cublas_status_alloc_failed",
            "GPU allocation failed. Check available VRAM.",
        ),
        (
            r"libcudnn|libcublas|cudnn_status|cublas_status|cuda failed|cuda error|cuda driver|"
            r"ctranslate2|no speech model",
            "Speech worker or CUDA runtime failure. Check the GPU worker and CUDA libraries.",
        ),
        (
            r"unexpectedmodelbehavior|validationerror|output validation",
            "Model output or application data failed validation.",
        ),
        (r"invalid_argument|bad request", "Gemini rejected the request parameters."),
        (r"certificate_verify_failed|sslerror", "TLS certificate verification failed."),
        (r"timeout|timed out|deadline exceeded", "A request or processing step timed out."),
        (
            r"connection refused|connecterror|network is unreachable|name resolution",
            "Could not reach a required service.",
        ),
        (r"unavailable|high demand|overloaded", "A required service reported it was unavailable."),
        (r"filenotfounderror|no such file or directory", "A required file was missing."),
        (r"permissionerror|permission denied", "A worker could not access a required resource."),
    )
    for pattern, message in reasons:
        if re.search(pattern, detail, re.I):
            return message
    for kind in (
        "ModelHTTPError",
        "ClientError",
        "ServerError",
        "ModuleNotFoundError",
        "ImportError",
        "TypeError",
        "KeyError",
        "AttributeError",
        "ValueError",
        "OSError",
        "RuntimeError",
    ):
        if kind in detail:
            return f"Worker raised {kind}. No more specific cause was identified."
    return "Unclassified failure. Check the completed stages and the service status."


def check_gemini(key: str) -> None:
    """Check model visibility before downloads. Send no lecture, prompt or generation request."""
    if (
        not key
        or not key.isascii()
        or not key.isprintable()
        or " " in key
        or '"' in key
        or "'" in key
    ):
        raise CheckFailed("Enter only the API key, without quotes or spaces.")
    conn = http.client.HTTPSConnection("generativelanguage.googleapis.com", timeout=20)
    try:
        conn.request("GET", f"/v1beta/models/{GEMINI_MODEL}", headers={"x-goog-api-key": key})
        response = conn.getresponse()
        data = response.read(65536)
        if response.status != 200:
            reason = classify_error(
                f"status_code: {response.status} " + data.decode("utf-8", errors="replace")
            )
            raise CheckFailed(f"Gemini model check returned HTTP {response.status}. {reason}")
        try:
            model = json.loads(data)
        except ValueError:
            raise CheckFailed("Unexpected Gemini model metadata response.") from None
        if not isinstance(model, dict) or model.get("name") != f"models/{GEMINI_MODEL}":
            raise CheckFailed("Gemini did not return the requested model.")
    except (OSError, http.client.HTTPException) as error:
        raise CheckFailed(
            "Could not check Gemini from this computer. " + classify_error(str(error))
        ) from None
    finally:
        conn.close()


def record_failure(project: str, phase: str, reason: str, stages: list | None = None) -> None:
    folder = ROOT / "data/bench"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"failure-{project}.json"
    known = {
        "probe",
        "audio",
        "asr",
        "slides",
        "ocr",
        "read_slides",
        "timeline",
        "embed",
        "index",
        "chapters",
        "draft_notes",
        "notes",
        "save",
        "persist",
        "finish",
    }
    completed = [
        {"stage": s["stage"], "seconds": s["seconds"]}
        for s in stages or []
        if isinstance(s, dict)
        and s.get("stage") in known
        and isinstance(s.get("seconds"), (int, float))
    ]
    report = {"phase": phase, "reason": reason, "completed": completed}
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Diagnostic report", path, flush=True)
    print(json.dumps(report, indent=2), flush=True)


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


def search(lecture_id: str, question: str, mode: str = "rerank") -> tuple[float, int]:
    query = urlencode({"q": question, "lecture_id": lecture_id, "mode": mode})
    before = time.perf_counter()
    found = request("/v1/search?" + query)
    elapsed = (time.perf_counter() - before) * 1000
    if found["mode"] != mode or not found["hits"]:
        raise ValueError("Unexpected search mode or empty results")
    return elapsed, len(found["hits"])


def search_passes(lecture_id: str, questions: list[str]) -> list[dict]:
    """Use fresh HTTP connections throughout. Only the API can reuse query embeddings."""
    if not questions or len(set(questions)) != len(questions) or QUESTION in questions:
        raise ValueError("Expected distinct questions separate from the first search")

    def elapsed_ms(question: str) -> float | None:
        try:
            return search(lecture_id, question)[0]
        except (OSError, http.client.HTTPException, RuntimeError, ValueError, KeyError, TypeError):
            return None

    rows = []
    for clients in (4, 4, 1, 8):
        with ThreadPoolExecutor(max_workers=clients) as pool:
            start = time.perf_counter()
            times = sorted(t for t in pool.map(elapsed_ms, questions) if t is not None)
            seconds = time.perf_counter() - start
        row = {
            "pass": "repeat" if rows else "first",
            "clients": clients,
            "requests": len(questions),
            "errors": len(questions) - len(times),
            "successful_per_s": round(len(times) / max(seconds, 1e-9), 2),
        }
        if times:
            for p in (50, 95, 99):
                row[f"p{p}_ms"] = round(times[math.ceil(len(times) * p / 100) - 1], 2)
        rows.append(row)
        print(row, flush=True)
    return rows


def benchmark(video: Path, lecture: dict, project: str) -> tuple[str, dict]:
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
            try:
                runs = request(path + "/runs")
                failed = next((r for r in runs if r["id"] == info["id"]), {})
            except (OSError, RuntimeError, ValueError, http.client.HTTPException):
                failed = {}
            reason = classify_error(str(failed.get("error") or ""))
            record_failure(project, "processing", reason, failed.get("stages"))
            raise CheckFailed(reason)
        time.sleep(0.5)
    else:
        raise TimeoutError("The lecture did not become ready within 45 minutes")
    ready = time.perf_counter()
    if row["content_hash"] != lecture["video_sha256"]:
        raise ValueError("Unexpected ingested video")
    run = next(r for r in request(path + "/runs") if r["id"] == info["id"])
    notes = request(path + "/notes")["notes"]
    if not notes["tldr"].strip() or not notes["chapters"]:
        raise ValueError("Missing notes")
    if not {"asr", "embed", "index"} <= {s["stage"] for s in run["stages"]}:
        raise ValueError("Expected ASR, embedding and indexing")
    if any(s["cached"] for s in run["stages"]):
        raise ValueError("Unexpected stage cache hit in a fresh stack")
    return row["id"], {
        "source": "upload",
        "video_sha256": row["content_hash"],
        "duration_s": row["duration_s"],
        "upload_s": round(submitted - start, 3),
        "process_to_ready_s": round(ready - submitted, 3),
        "upload_to_ready_s": round(ready - start, 3),
        "poll_interval_s": 0.5,
        "chapters": len(notes["chapters"]),
        "stages": run["stages"],
        "gemini": run["llm_usage"],
    }


def check_workers(cmd: list[str], env: dict[str, str], video: Path, key: str, project: str) -> None:
    """Probe the exact worker images before starting the embedding and reranking servers."""
    code = (ROOT / "scripts/check_worker.py").read_bytes()
    checks = {}
    for worker, label in (("cpu-worker", "Gemini slide reading"), ("gpu-worker", "Whisper CUDA")):
        print(f"Checking {label}...", flush=True)
        started = time.perf_counter()
        # Compose passes only the CPU worker the key. Never print a provider traceback.
        worker_env = env.copy()
        worker_env.pop("GEMINI_API_KEY", None)
        if worker == "cpu-worker":
            worker_env["GEMINI_API_KEY"] = key
        try:
            result = subprocess.run(  # noqa: S603
                [
                    *cmd,
                    "run",
                    "--rm",
                    "--no-deps",
                    "-T",
                    "--volume",
                    f"{video.resolve().as_posix()}:/app/benchmark-lecture.mp4:ro",
                    worker,
                    "python",
                    "-",
                    worker,
                ],
                cwd=ROOT,
                env=worker_env,
                input=code,
                capture_output=True,
                timeout=240,
                check=False,
            )
        except subprocess.TimeoutExpired:
            reason = "The isolated check timed out after four minutes."
        else:
            if result.returncode == 0 and b"WORKER_CHECK_PASSED" in result.stdout.splitlines():
                checks[label] = round(time.perf_counter() - started, 2)
                print(f"{label} passed in {checks[label]} s.", flush=True)
                continue
            detail = (result.stderr + b"\n" + result.stdout).decode(errors="replace")
            reason = f"Exit {result.returncode}. " + classify_error(detail)
        record_failure(project, label, reason)
        raise CheckFailed(f"{label} failed. {reason}")
    folder = ROOT / "data/bench"
    folder.mkdir(exist_ok=True, parents=True)
    summary = folder / f"checks-{project}.json"
    summary.write_text(json.dumps({"passed_seconds": checks}, indent=2) + "\n", encoding="utf-8")
    print("Worker checks", summary, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-key",
        action="store_true",
        help="Check Gemini model metadata only, unless paired with another test",
    )
    parser.add_argument(
        "--check-workers",
        action="store_true",
        help="Read one public slide with Gemini (paid) and transcribe 30 seconds on CUDA",
    )
    parser.add_argument(
        "--cache-models",
        action="store_true",
        help="Keep public Qwen and BGE model downloads between tests",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT / "data/bench/tei-models",
        help="Dedicated Qwen and BGE directory used with --cache-models",
    )
    parser.add_argument(
        "--passages",
        type=Path,
        help="Start the same stack and index saved Lecture 10 JSON instead of uploading (no key)",
    )
    parser.add_argument(
        "--profile-search",
        action="store_true",
        help="Compare concurrent reranked searches and isolate first-use BM25 in a fresh API",
    )
    parser.add_argument(
        "--preload-bm25", action="store_true", help="Load BM25 before the API starts serving"
    )
    parser.add_argument("--media", type=Path, default=ROOT / "data/lectures")
    parser.add_argument("--models", type=Path, default=ROOT / "data/models")
    parser.add_argument(
        "--run", action="store_true", help="Build services and make paid Gemini calls"
    )
    args = parser.parse_args()
    if args.passages and (args.check_key or args.check_workers or args.run):
        parser.error(
            "--passages runs without Gemini and cannot be combined with paid modes or key checks"
        )
    if args.profile_search and not (args.run or args.passages):
        parser.error("--profile-search needs --run or --passages")
    return args


def provider_key(args: argparse.Namespace, project: str) -> str:
    key = ""
    if args.check_key or args.check_workers or args.run:
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if key:
            print("Using GEMINI_API_KEY from the process environment.", flush=True)
        else:
            if not sys.stdin.isatty():
                raise SystemExit("Use an interactive terminal for hidden key input.")
            key = getpass.getpass("Gemini API key for this test (hidden input): ").strip()
        if args.check_key:
            try:
                check_gemini(key)
            except CheckFailed as error:
                record_failure(project, "Gemini model check", str(error))
                raise
            print(
                "Gemini model metadata accessible. No generation requested by this check.",
                flush=True,
            )
        if not key:
            raise SystemExit("Key required. No services started.")
    return key


def compose_command(
    args: argparse.Namespace, tmp: str, project: str, env: dict[str, str]
) -> list[str]:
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
      PRELOAD_BM25: "${BENCHMARK_PRELOAD_BM25}"
  migrate:
    image: lecture-test/api:local
    env_file: !reset []
  cpu-worker:
    image: lecture-test/cpu:local
    env_file: !reset []
    environment:
      GEMINI_API_KEY:
      BENCHMARK_PROJECT: ${BENCHMARK_PROJECT}
      SLIDE_READER: routed
      LLM_MODEL: google:${BENCHMARK_MODEL}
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
    env["BENCHMARK_MODEL"] = GEMINI_MODEL
    env["BENCHMARK_PRELOAD_BM25"] = str(args.preload_bm25).lower()
    if args.cache_models:
        weights = args.cache_dir.resolve()
        if args.run or args.passages:
            weights.mkdir(parents=True, exist_ok=True)
        env["BENCHMARK_TEI"] = weights.as_posix()
        with overlay.open("a", encoding="utf-8") as config:
            for service in ("embeddings", "reranker"):
                config.write(
                    f"  {service}:\n"
                    "    volumes: !override\n"
                    "      - type: bind\n"
                    "        source: ${BENCHMARK_TEI}\n"
                    "        target: /data\n"
                )
    return [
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


def main() -> None:
    args = parse_args()
    project = "lecture-test-" + uuid.uuid4().hex[:12]
    key = provider_key(args, project)
    if args.check_key and not (args.run or args.check_workers):
        return
    start_stack = bool(args.run or args.passages)
    dataset = json.loads(VIDEO.read_text(encoding="utf-8"))
    lecture = dataset["lecture"]
    video = args.media / lecture["video"]
    models = args.models.resolve()
    if args.passages:
        passages = json.loads(args.passages.read_text(encoding="utf-8"))
        if not isinstance(passages, list) or not passages:
            raise SystemExit("Expected a nonempty list of saved passages")
        payload = json.dumps(passages, sort_keys=True).encode()
        models.mkdir(parents=True, exist_ok=True)
    else:
        verify(video, lecture["video_sha256"])
        verify(models / "faster-whisper-large-v3-turbo/model.bin", WEIGHTS)
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env["TEI_GPU_TAG"] = subprocess.check_output(  # noqa: S603
        [sys.executable, str(ROOT / "ml/bench/src/lecture_bench/tei.py")], text=True, env=env
    ).strip()
    env.update(
        RERANK_DEPTH="20",
        EMBEDDING_BATCH_SIZE="16",
        TEST_MODELS=models.as_posix(),
        EMBEDDING_CONCURRENCY="4",
        RERANKER_CONCURRENCY="4",
        BENCHMARK_PROJECT=project,
    )
    with TemporaryDirectory() as tmp:
        cmd = compose_command(args, tmp, project, env)

        def compose(*parts, stdin=None):
            subprocess.run(  # noqa: S603
                [*cmd, *parts], cwd=ROOT, check=True, env=env, input=stdin
            )

        compose("config", "--quiet")
        print("Inputs verified. Compose validated. TEI build", env["TEI_GPU_TAG"], flush=True)
        if not start_stack and not args.check_workers:
            return
        subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],  # noqa: S607
            check=True,
            env=env,
        )
        started = time.perf_counter()
        if start_stack:
            compose("build", "api", "cpu-worker", "gpu-worker")
        else:
            compose("build", "cpu-worker", "gpu-worker")
        built = time.perf_counter()
        try:
            probe_s = 0.0
            if args.check_workers:
                before_checks = time.perf_counter()
                check_workers(cmd, env, video, key, project)
                probe_s = time.perf_counter() - before_checks
                if not args.run:
                    return
            up = ("up", "-d", "--no-build", "--wait", "--wait-timeout", "900")
            before_tei = time.perf_counter()
            compose(*up, "embeddings")
            embeddings_ready = time.perf_counter()
            if args.run:
                env["GEMINI_API_KEY"] = key
            compose(*up, "api", "cpu-worker", "gpu-worker", "reranker")
            env.pop("GEMINI_API_KEY", None)
            ready = time.perf_counter()
            if args.passages:
                lecture_id = str(uuid.uuid4())
                print("Indexing saved passages in the disposable stack.", flush=True)
                seed = (ROOT / "scripts/seed_search.py").read_text(encoding="utf-8")
                compose("exec", "-T", "cpu-worker", "python", "-c", seed, lecture_id, stdin=payload)
                result = {
                    "source": "saved_passages",
                    "passages": len(passages),
                    "passages_sha256": hashlib.sha256(payload).hexdigest(),
                    "seed_s": round(time.perf_counter() - ready, 2),
                }
                request("/readyz")
            else:
                lecture_id, result = benchmark(video, lecture, project)
            first, hits = search(lecture_id, QUESTION)
            repeat, _ = search(lecture_id, QUESTION)
            result.update(
                search_ms=round(first, 2),
                repeat_search_ms=round(repeat, 2),
                hits=hits,
                setup_s=round(ready - started - probe_s, 2),
                build_s=round(built - started, 2),
                embeddings_start_s=round(embeddings_ready - before_tei, 2),
                stack_start_s=round(ready - embeddings_ready, 2),
                tei=env["TEI_GPU_TAG"],
                cache_models=args.cache_models,
                preload_bm25=args.preload_bm25,
            )
            if args.check_workers:
                result["worker_checks_s"] = round(probe_s, 2)
            folder = ROOT / "data/bench"
            folder.mkdir(exist_ok=True, parents=True)
            out = folder / f"{project}.json"

            def save() -> None:
                out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

            save()
            print("Report", out, flush=True)
            if args.profile_search:
                questions = [
                    "In this lecture, " + q["question"]
                    for q in dataset["questions"]
                    if q["spans"] and q["kind"] != "structure"
                ]
                result["rerank"] = search_passes(lecture_id, questions)
                save()
                # Keep the index and GPU services. Only the API gets a fresh filesystem.
                compose(*up, "--no-deps", "--force-recreate", "api")
                request("/readyz")
                result["fresh_api_ms"] = {
                    mode: [round(search(lecture_id, QUESTION, mode)[0], 2) for _ in range(2)]
                    for mode in ("bm25", "rerank")
                }
                save()
            print(json.dumps(result, indent=2), flush=True)
            if any(row["errors"] for row in result.get("rerank", [])):
                raise CheckFailed("Search benchmark had failed requests. See the report.")
        finally:
            env.pop("GEMINI_API_KEY", None)
            # Only this invocation's fresh, randomly named Compose project.
            compose("down", "--volumes")


if __name__ == "__main__":
    try:
        main()
    except CheckFailed as error:
        raise SystemExit(str(error)) from None
