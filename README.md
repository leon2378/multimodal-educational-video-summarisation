# Lecture Summariser

[![ci](https://github.com/leon2378/multimodal-educational-video-summarisation/actions/workflows/ci.yml/badge.svg)](https://github.com/leon2378/multimodal-educational-video-summarisation/actions/workflows/ci.yml)
[![eval gate](https://github.com/leon2378/multimodal-educational-video-summarisation/actions/workflows/eval.yml/badge.svg)](https://github.com/leon2378/multimodal-educational-video-summarisation/actions/workflows/eval.yml)
[![release](https://img.shields.io/github/v/tag/leon2378/multimodal-educational-video-summarisation?sort=semver&label=release)](https://github.com/leon2378/multimodal-educational-video-summarisation/tags)

Turn a lecture recording into searchable study notes, slides, a synchronised transcript and
a quiz. Ask a question about one lecture or a whole course, then click a citation such as
`[L2 12:34]` to play the relevant passage.

[Quick start](#quick-start) · [Results](#results) · [Performance](docs/performance.md) · [Architecture](docs/architecture.md) · [API and commands](docs/reference.md) · [Design decisions](docs/adr/README.md)

![Video, chapter bar and slides alongside study notes](docs/screenshots/02-lecture-notes.png)

## Quick start

The full stack uses Docker Compose, Make, an NVIDIA GPU for speech recognition and reranking,
and a [Gemini API key](https://aistudio.google.com/apikey). On Windows, enable Docker Desktop's
WSL2 integration and clone into the Linux filesystem. To run tests without a GPU, skip to
[development](#run-it-locally).

```bash
git clone https://github.com/leon2378/multimodal-educational-video-summarisation.git lecture-summariser
cd lecture-summariser
cp -n .env.example .env
```

Uncomment `GEMINI_API_KEY` in `.env` and set its value. The first run downloads the 1.6 GB
speech model and several GB of container images and other models.

```bash
make speech-model up app gpu-worker
```

Open [the library](http://localhost:3000) and drop in an MP4 or paste a video link.
Local sign-in is off, so lectures are public within the local stack. Use material you can
share with the configured model provider. Run `make down` to stop the services and keep the data.

## Features

- Upload directly to storage and resume an interrupted transfer, or import a supported link with yt-dlp.
- Read notes, slides and the transcript while indexing finishes. Jump to a cited moment in the video.
- Practise missed questions and spaced flashcards. Export Markdown or Anki, or print to PDF.
- Read a local PDF or PowerPoint alongside the lecture and explore concepts shared across a course.
- Search speech and slide text with `Ctrl+K`. Combine keyword and embedding search with optional reranking.
- Ask follow-up questions with streamed answers. A course timestamp that matches multiple lectures
  needs a lecture label before it becomes a link.
- Enable [Clerk and quotas](docs/reference.md#sign-in-and-quotas) for private uploads and public demos.

## Screenshots

| | |
|:---:|:---:|
| ![Ask about a lecture](docs/screenshots/08-ask.png)<br>Ask about a lecture: each citation plays the video from there | ![A slide with its formulas in place](docs/screenshots/04-slide-formulas.png)<br>A slide as the vision model read it, with its formulas, code and figure |
| ![Ask a course](docs/screenshots/09-course-ask.png)<br>Ask a whole course: citations name the lecture | ![Search the library](docs/screenshots/06-search.png)<br>Search what was said and shown, from Ctrl+K |
| ![The transcript](docs/screenshots/03-transcript.png)<br>The transcript follows playback | ![The quiz](docs/screenshots/05-quiz.png)<br>A quiz, each answer linked to where it's taught |
| ![The library](docs/screenshots/01-library.png)<br>The library | ![Search a course](docs/screenshots/07-course-search.png)<br>Search across a course's lectures |

The lectures are MIT OpenCourseWare's 6.0001, Fall 2016 (CC BY-NC-SA 4.0).

## Results

In a [five-lecture evaluation](docs/results.md#five-lecture-evaluation), hybrid search
found relevant evidence in the top five for **164 of 165** questions. Q&A scored **177/180**
on answerable questions. **165 of 177** attempted answers cited evidence near a reference
timestamp. These results use draft labels from one course and an automated judge.

The [v0.6.9 measurements](docs/results.md) use MIT 6.0001 Lecture 10, a 51-minute recording.
They describe a single lecture. The answer judge has yet to be calibrated against human grades.

| Measure | Result |
|---|---|
| Speech recognition | 2.8% word error rate against human captions |
| Study notes | 9 of 10 checkable concepts cited within 10 seconds |
| Slide text | Word F1 of 0.86 against the slide PDF |
| Retrieval | Recall@5 of 0.97 with hybrid search and 1.00 with reranking on 33 questions |
| Answers | Judge scores of 1.00 for correctness and faithfulness. All three unanswerable questions declined |
| Citations | 1.00 within retrieved material and 0.97 near the reference answer |
| LLM cost | About $0.04 to process the lecture and $0.0015 per answer at the measured prices |

The [baseline comparison](docs/results.md) covers single-call Gemini, OCR routing,
frame detection and CPU/GPU benchmarks. CI evaluates hybrid retrieval without the GPU reranker.

### Local GPU processing

On an [RTX 5070 Laptop GPU](docs/performance.md#rtx-5070-laptop-gpu), a local test processed
all 51 minutes of Lecture 10 from upload to searchable study notes in **72.61 s**.
That [single run](docs/performance.md#time-an-upload-through-searchable-notes) included
transcription, OCR, Gemini slide readings and notes, embeddings and indexing. All 13 stages
ran without cached results. Setup and the first search were timed separately.

An earlier experiment timed only the work through passage creation. Overlapping transcription
with slide processing took 62.46 s, compared with 68.04 s sequentially. Both runs produced
the same 47 passages and timestamps.

### Five-lecture OCR comparison

The [OCR comparison](docs/performance.md#five-lecture-ocr-comparison) runs on five
full MIT 6.0001 recordings without a Gemini key. The initial mean word F1 was **0.769**
for default detection and **0.762** for the optional title-change detector. These results
measure OCR alone. The Lecture 10 study notes above also use vision for difficult slides.

### Search latency

With the local GPU stack and 47 saved Lecture 10 passages, the first reranked search
took about **2.4 s** in two runs. [Preloading BM25](docs/performance.md#first-search-latency)
moved keyword model initialisation to API startup and brought the first search down to
**310–442 ms** in two more runs. This is opt-in with `PRELOAD_BM25=true`.

In a [four-client CPU test](https://github.com/leon2378/multimodal-educational-video-summarisation/actions/runs/49186651649),
the median hybrid search took **1,737 ms** on the first pass and **34 ms** when the same
33 questions were repeated. The API reused query embeddings and checked permissions and
searched the index on every request. All 66 searches returned hits. New questions still
need inference. On an RTX 5070 Laptop GPU, [BGE reranking](docs/performance.md#hybrid-reranking)
of 20 fused passages took **166 ms** at one client, down from **243 ms** for 30.
Both depths found evidence in the top five for all 33 questions on Lecture 10.

## How it works

Temporal runs speech recognition alongside slide detection. OCR handles text-only slides.
The vision model receives only the images selected for a second reading.

```mermaid
flowchart TD
  video(["Video"]) --> asr["Speech recognition faster-whisper, GPU"]
  video --> detect["Slide detection"] --> ocr["OCR, every slide"]
  ocr -- "text only" --> readings["Slide readings"]
  ocr -- "figures, annotations, tables, code" --> vlm["Vision LLM"] --> readings
  asr --> timeline["Aligned speech and slides"]
  readings --> timeline
  timeline --> chapters["Chapters"] --> notes["Notes, formulas, quiz"]
  timeline --> vectors["Embeddings"]
  notes --> preview["Study materials available"]
  preview --> index["Index for search"]
  vectors --> index
  index --> ready["Search and Q&A available"]
```

Each stage caches its output by input, model, parameters and version. Changing a notes prompt
can reuse the transcript, slides and timeline. For Q&A, the API checks citation times against
retrieved passages and, for one lecture, the chapter starts. This verifies where a citation
points. The [answer evaluation](#evals) separately checks whether the evidence supports the claim.

| Component | Built with |
|---|---|
| **Web** | Next.js 16, shadcn/ui, KaTeX |
| **API** | FastAPI, SQLAlchemy and Alembic on Postgres, Clerk |
| **Processing** | Temporal, faster-whisper, PyAV, RapidOCR, Pydantic AI with Gemini |
| **Search** | Qdrant, Text Embeddings Inference (Qwen3-Embedding-0.6B, bge-reranker-v2-m3), BM25 |
| **Infrastructure** | Docker Compose, SeaweedFS, Terraform on Google Cloud, Modal GPUs, GitHub Actions |
| **Quality** | eval suites with an LLM judge, OpenTelemetry, Grafana, Langfuse |
| **ML** | RF-DETR frame detector, ONNX Runtime and TensorRT benchmarks |

See the [system architecture](docs/architecture.md), [project layout](docs/reference.md#project-layout)
and [architecture decisions](docs/adr/README.md) for the service boundaries and trade-offs.

## Run it locally

With [uv](https://docs.astral.sh/uv/) and Make, run the Python checks without a GPU,
a Gemini key or a running Docker daemon.

Pillow builds from a pinned upstream revision containing the fix for CVE-2026-137940.
Use WSL2 on Windows or follow [Pillow's Windows build instructions](https://github.com/python-pillow/Pillow/blob/b84e834402f600a61bfd386497a88cd73ddea0c1/winbuild/build.rst)
for a native build. On Debian or Ubuntu, install the build dependencies before the first `uv sync`.

```bash
sudo apt-get install build-essential libjpeg-dev zlib1g-dev libfreetype-dev
```

```bash
uv sync --locked
make lint typecheck test-unit
```

For development, `make install` also sets up Git hooks. With Docker running, `make check`
includes integration tests against Postgres, SeaweedFS, Temporal and Qdrant. Use `make audit`
for the dependency audit.

| Task | Command |
|---|---|
| Run backing services | `make up` |
| Start the API, web app and CPU worker | `make app` |
| Start speech recognition and the reranker | `make gpu-worker` |
| Run a service on the host | `make api`, `make worker` or `make web` |
| Regenerate the typed web client | `make openapi` |
| Process a local file in the GPU container | `make process video=data/lectures/lecture.mp4 title="Lecture"` |

For the web app outside Docker use Node 24 and the pnpm version in
[package.json](apps/web/package.json). From `apps/web` run `pnpm install --frozen-lockfile`,
`pnpm run typecheck`, `pnpm test` and `pnpm build`.

[API walkthrough](docs/reference.md#api-walkthrough) · [All commands](docs/reference.md#commands) · [Grafana and Langfuse](docs/reference.md#observability) · [Settings](.env.example)

## Evals

The standard gate runs five suites against MIT 6.0001 Lecture 10 using the
[evaluation datasets](evals/datasets) and [thresholds](evals/thresholds.json).

| Suite | What it checks |
|---|---|
| `retrieval` | Recall@5, MRR@10 and nDCG@10 against 33 questions with answer spans |
| `answers` | Correctness, faithfulness, citations and refusals across 39 questions, including three about lecture structure and three unanswerable questions |
| `asr` | Word error rate, technical terms and real-time factor against human captions |
| `notes` | Concept timestamps and chapter boundaries |
| `slides` | Word precision, recall and F1 against the slide PDF |
| `summary` (opt-in) | Gemini grades coverage of six topics against the captions and flags unsupported claims |

```bash
uv run lecture-process VIDEO.mp4 --preflight  # inspect local cache without inference
uv run lecture-eval --prepare --gate     # fetch missing media, process and score
make eval                                # score an already prepared stack
make perf                                # compare first and repeat searches without chat calls
uv run lecture-eval --suites asr,notes    # run selected suites
```

The [evaluation workflow](.github/workflows/eval.yml) runs on relevant changes and on Mondays.
Each job inspects the restored cache before scoring. It stops if processing might need Gemini
unless the operator selected `allow_paid_processing` or authorized the exact commit as described
in the [benchmark instructions](docs/performance.md#five-lecture-benchmark).
The local `--cache-only` option requires cached processing stages. Q&A and grading still use
the configured model. `--reviewed-only` rejects draft question sets before preparation.
It uses `GEMINI_API_KEY` and can incur API charges. A cached run has taken about nine minutes
and $0.12 in Gemini calls. Reports go to `data/evals/` and run summaries to Postgres.

The optional [five-lecture benchmark](docs/performance.md#five-lecture-benchmark) runs Q&A,
retrieval, notes and summary grading on Lectures 1, 3, 6, 10 and 12. The four new question
sets are AI-authored drafts based on the captions. All five sets await independent review.

## Deploying the demo

Complete the [one-time cloud setup](docs/reference.md#cloud-setup) first. A version tag builds
and scans the images for GHCR. The demo runs on one Google Cloud VM with GPU work on Modal.

```bash
make cloud-seed          # upload ready public lectures and their verified cache entries
make deploy tag=v0.6.9   # example release
make destroy             # remove the VM and uploaded originals after the session
```

The storage bucket persists. Seeding uses a fresh snapshot and keeps unrelated objects
in place. [Preview the export](docs/reference.md#check-an-export-before-uploading) before
seeding a shared environment. The [deployment decision](docs/adr/0010-on-demand-demo-on-google-cloud-and-modal.md)
covers costs and the startup sequence.

## Status

The [study and operations guide](docs/study-and-operations.md) covers targeted reruns,
stopping a job, adaptive playback and the optional retrieval and quality settings.
The [capacity guide](docs/adr/0013-worker-capacity.md) describes worker limits and load tests.
Performance and quality measurements above apply to the configurations tested. The trained
frame detector remains experimental. See [known limitations](docs/architecture.md#known-limitations).

## Data and licensing

- `make speech-model` downloads faster-whisper large-v3-turbo (MIT licence) at a pinned
  revision. The embedding model and the reranker (both Apache-2.0) download into a Docker
  volume on first start, pinned in `infra/compose.yaml`.
- Lecture videos never go in git. MIT OpenCourseWare material is CC BY-NC-SA 4.0: each lecture
  records its licence and attribution, and the demo is non-commercial.
