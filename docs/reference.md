# Developer reference

[Quick start](../README.md#quick-start) · [API](#api-walkthrough) · [Commands](#commands) · [Project layout](#project-layout) · [Cloud setup](#cloud-setup)

## API walkthrough

Start the [local stack](../README.md#quick-start) with sign-in off. Run the following commands
in Bash with `curl`, `jq` and a file called `lecture.mp4` in the current directory.
The [interactive API docs](http://localhost:8000/docs) list all endpoints.

### Upload and process

```bash
API=http://localhost:8000/v1
created=$(curl -fsS "$API/lectures" -H 'Content-Type: application/json' \
  -d '{"title":"Test lecture","filename":"lecture.mp4","content_type":"video/mp4"}')
ID=$(jq -er '.lecture.id' <<<"$created")
UPLOAD_URL=$(jq -er '.upload.url' <<<"$created")
curl -fsS -X PUT -H 'Content-Type: video/mp4' --data-binary @lecture.mp4 "$UPLOAD_URL"
curl -fsS -X POST "$API/lectures/$ID/complete-upload"
curl -fsS -X POST "$API/lectures/$ID/process"
curl -fsSN "$API/lectures/$ID/events"
```

The event stream closes when processing finishes. Check `lecture_status` in the final
event. If it is `failed`, inspect `GET /v1/lectures/{id}/runs` for the error.

### Read, search and ask

Once the lecture is `ready`, use the same shell to fetch its notes and ask a question.

```bash
curl -fsS "$API/lectures/$ID/notes" | jq
curl -fsSG "$API/search" --data-urlencode 'q=why are constants ignored' --data-urlencode "lecture_id=$ID"
curl -fsSN "$API/lectures/$ID/ask" -H 'Content-Type: application/json' \
  -d '{"question":"Why do we ignore constants in big O notation?"}'
```

- `GET /v1/lectures?limit=100&offset=0` lists visible lectures, newest first. The default
  limit is 50. Increase the offset by the page size until you get a shorter page.
- `GET /v1/lectures/{id}/transcript`, `/slides` and `/timeline` expose the material behind the notes.
- `POST /v1/lectures/{id}/upload-parts` takes the file size and returns URLs for missing parts.
  The browser uses [resumable uploads](adr/0012-resumable-uploads-in-parts.md) with 16 MiB parts by default.
- `POST /v1/lectures/from-url` accepts a [video link](adr/0011-lectures-from-any-link.md).
  Use material you have permission to download. The source site may restrict access.
- Search accepts `mode=dense`, `bm25`, `hybrid` or `rerank`.
- Answers stream `start`, `sources` and `delta` events, then `done` or `error`.
  Pass `thread_id` for follow-ups. Use `POST /v1/feedback` to rate an answer.
- Create a course with `POST /v1/courses` and set `course_id` on a lecture.
  Search with `course_id` or ask via `POST /v1/courses/{id}/ask`.

## Sign-in and quotas

Local sign-in is off by default. Enable [Clerk](adr/0009-clerk-sign-in-and-quotas.md) by setting
`AUTH_ISSUER`, `AUTH_AUTHORIZED_PARTIES` (the web origin), `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY`,
`CLERK_SECRET_KEY` and `ADMIN_USERS` in `.env`, then run `make app`. The API verifies session
tokens with the issuer's public keys.

| | Without an account | Signed in | Admin |
|---|---|---|---|
| Read and search the public lectures | yes | yes | yes |
| Ask questions | no | 30 a day, 5 a minute | no limit |
| Upload lectures, private to you | no | 3 a day, up to 1 GB each | no limit |
| Make courses | no | private ones | public ones too |
| Make a lecture public | no | no | yes |
| Delete a lecture | no | your own | any |

The API serializes question and upload reservations for each account. See the
[operations guide](study-and-operations.md) for stage refreshes and cancellation.

For standard accounts, the shared LLM budget defaults to $2 per UTC day. Once reached, new
questions, uploads and processing requests receive HTTP 429 until 00:00 UTC. Concurrent
requests can exceed the budget. Admins and the local user bypass these checks.

## Observability

Run `make observability`, set `OTEL_ENDPOINT=http://otel-lgtm:4318` in `.env` and recreate
the services with `make app gpu-worker`. [Grafana](http://localhost:3001) shows time to
first token, answer duration, cost, processing time per lecture-hour, feedback, stage cache
hits and eval runs. The GPU worker also reports sampled memory and utilisation through NVML
when available. See [performance and evaluation](performance.md) for measurement details.
Configure `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` for
[LLM traces in Langfuse](adr/0006-opentelemetry-to-grafana-and-langfuse.md).

## Commands

Run `make help` from the repository root to see all targets.

| Command | What it does |
|---|---|
| `make speech-model` | Download the speech model into `data/models/` and check it |
| `make up` / `make down` / `make reset` | Start services / stop services / **stop and delete data volumes** |
| `make app` / `make gpu-worker` | Build and run the API, web app and CPU worker / speech recognition and the reranker |
| `make api` / `make worker` / `make web` | Run the API, a CPU worker or the web app on the host |
| `make process video=... title=...` | Run the pipeline on a local file |
| `make openapi` | Regenerate the web app's typed API client |
| `make eval` / `make eval-retrieval` | Run the eval suites and check the thresholds / score search only |
| `make perf` | Measure first and repeat searches on a prepared stack without chat calls |
| `make observability` | Grafana with traces, metrics and logs |
| `make detector-data` / `make detector-train` / `make bench` | Label frames and train the frame detector / benchmark the models |
| `uv run lecture-bench rerank --depths 10 20 30 --clients 1 4` | Compare BGE latency and quality on [fixed candidate lists](performance.md#reproduce-the-gpu-tests) |
| `make modal-model` / `make modal` | The speech model into Modal / deploy to Modal's GPUs |
| `make cloud-base` / `make cloud-secrets` / `make cloud-seed` | Set up the demo in Google Cloud |
| `make deploy tag=...` / `make destroy` | Make the demo's VM for a release, or delete it |
| `make migrate` / `make revision m="..."` | Apply migrations / make one after changing the models |
| `make test-unit` | Run Python unit tests without the Docker services |
| `make check` | Lint, check formatting, run mypy and run Python tests |
| `make audit` | Audit locked Python dependencies, including extras |
| `make fmt` | Format the Python code and apply automatic lint fixes |

## Project layout

```mermaid
flowchart TD
  web["Next.js"] -->|"API calls and streams"| api["FastAPI"]
  web -->|"Direct uploads"| store["Object storage"]
  api --> db["Postgres"]
  api --> temporal["Temporal"]
  temporal --> cpu["CPU worker"]
  temporal --> gpu["GPU worker"]
  cpu --> store
  gpu --> store
  cpu --> gemini["Gemini"]
  cpu --> index["Qdrant"]
  api --> index
  api --> gemini
```

```
apps/api/            FastAPI service: routes, schemas, sign-in, quotas, the demo's export and load
apps/web/            Next.js web app, with a typed client generated from openapi.json
packages/core/       settings, models, migrations, storage, the timeline and notes formats
packages/perception/ media, slide detection, OCR, speech recognition, downloads from links
packages/llm/        Pydantic AI agents: reading slides, chapters, notes, answers
packages/pipeline/   stages, the stage cache, a local runner, the Temporal workflow and workers
packages/rag/        chunks, embeddings, the Qdrant index, hybrid search
evals/               eval suites, datasets, thresholds, the Gemini baseline
ml/                  the frame detector and the speed benchmarks
prompts/             versioned prompts
infra/               Compose files, Dockerfiles, Grafana, Caddy, Modal and Terraform
tests/               unit tests, and integration tests on real services in containers
docs/                architecture, results, blueprint, ADRs and screenshots
```

Integration tests start real Postgres, SeaweedFS, Temporal and Qdrant with testcontainers and
drive the whole flow through the API. CI also lints, type-checks, builds the web app and the
images, and audits the dependencies.

## Design decisions

| Decision | Reason |
|---|---|
| Route slides with a rule | Routing F1 was 0.85 for the rule and 0.79 for the trained detector. |
| Rerank on a GPU | Reranking 30 passages took 77 seconds on the laptop CPU. |
| Play uploaded MP4s with range requests | The sample lectures support seeking without separate renditions. Other codecs can need transcoding. |
| Store lecture IDs in the search index | Lectures can move between courses without rebuilding the index. |
| Cache stages across evaluations | The runner can reuse transcription, OCR and LLM output when only retrieval changes. |
| Create the cloud VM per session | The bucket retains the demo material between sessions. |

See the [architecture decisions](adr/README.md) for the alternatives and measurements.

## Cloud setup

Set up the Google Cloud CLI, Terraform and a Modal account before starting.

1. `gcloud auth login` and `gcloud auth application-default login`. Copy
   `infra/terraform/cloud.tfvars.example` to `cloud.tfvars` and name your project in it. Set a
   budget alert on its billing account.
2. Run `make cloud-base` to enable the APIs and create the state bucket, media bucket, secrets,
   network and deploy access.
3. Authenticate with `uv run --package lecture-pipeline --extra modal modal token new`,
   run `make modal-model` once, then `make modal`. Create a proxy auth token for the
   embedding server in Modal's dashboard.
4. Copy `infra/cloud.env.example` to `infra/cloud.env`, fill it in (Gemini, Clerk, Modal) and run
   `make cloud-secrets`.
5. With the local stack running and the lectures processed, `make cloud-seed` copies ready public
   lectures and their cached results to the bucket. Reprocess them locally after changing a
   stage to avoid paying for cache misses on the VM.
6. On GitHub, add the repository variables `CLERK_PUBLISHABLE_KEY` and, from `make cloud-base`'s
   outputs, `GCP_PROJECT_ID`, `GCP_REGION`, `GCP_WORKLOAD_IDENTITY_PROVIDER` and `GCP_DEPLOYER`.
   Push a tag. Once its release has run, make the three `lecture-summariser-*` packages public.

### Check an export before uploading

With the local API running, choose a new or empty directory.

```bash
uv run lecture-demo export data/demo-preview
jq '.lectures[] | {title, course, sha256}' data/demo-preview/demo/lectures.json
```

The exporter writes videos once per hash and extension. It verifies cache keys and follows
inputs back to the exported videos. Only referenced audio and slide images accompany the
JSON. A video shared by a public and a private lecture has one content-addressed cache.
Check that every public lecture is intended for the demo, especially with sign-in off.

`make cloud-seed` creates a fresh temporary export for each run and uploads the manifest last.
It does not delete unrelated bucket objects, including files from older exports. Review those
separately before reusing a bucket. See [ADR 0010](adr/0010-on-demand-demo-on-google-cloud-and-modal.md).
