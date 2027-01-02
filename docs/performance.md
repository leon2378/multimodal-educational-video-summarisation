# Performance and evaluation

Use a running local stack with sign-in off. Record the commit, CPU or GPU, model revisions,
client count, search mode and cache state with each result. A fresh question, a second search
for the same text and a second upload of the same video exercise different caches.

## Measurements

See [RTX 5070 Laptop GPU](#rtx-5070-laptop-gpu) for the local speech, OCR and retrieval runs.

These two CPU runs used MIT 6.0001 Lecture 10, hybrid search and Gemini for answers and
grading. Both ran retrieval before Q&A. The second run introduced the query cache, chapter
parallelism, slide and timestamp changes, and reused slide text in answer prompts.
It predates the shorter embedding instruction and the passage budget.

| Measure | [Baseline](https://github.com/leon2378/multimodal-educational-video-summarisation/actions/runs/49030708162) | [First optimisation run](https://github.com/leon2378/multimodal-educational-video-summarisation/actions/runs/49032243704) |
|---|---:|---:|
| Hybrid median after dense search, 33 questions | 340 ms | 9 ms |
| Hybrid Recall@5 / MRR@10 | 0.97 / 0.84 | 0.97 / 0.86 |
| Server first token, median / p95 | 0.9 / 1.0 s | 0.5 / 1.0 s |
| Server answer duration, median | 1.0 s | 0.7 s |
| Mean input and output tokens per answer | 4,885 | 4,506 |
| Judge correctness / faithfulness | 1.00 / 1.00 | 1.00 / 1.00 |
| Valid / on-target citations | 1.00 / 0.97 | 1.00 / 0.97 |
| Checkable concepts within 10 seconds | 9 of 12 | 9 of 9 |
| Slide word F1 | 0.85 | 0.84 |

Dense retrieval had already embedded 33 of the 39 questions. The 9 ms median shows the
effect of reuse. It says little about new questions. The judge is the same model as the
answerer. It has yet to be calibrated against human grades. Generated concepts changed
between runs and slide F1 fell by 0.01. One lecture cannot establish a general quality gain.

In the second run, four clients also sent a separate set of 33 differently worded questions
through the same API. Each pass finished before the next started.

| Hybrid pass | Errors | p50 | p95 | p99 | Successful requests/s |
|---|---:|---:|---:|---:|---:|
| First | 0 | 2,099.51 ms | 2,272.61 ms | 2,991.90 ms | 1.90 |
| Repeat | 0 | 34.13 ms | 41.69 ms | 42.02 ms | 114.81 |

CPU embedding requests queue behind each other. The p99 here is the slowest of 33 requests.
These samples include client time and queueing. The baseline reused all 11 processing stages
and finished in 15 s. The second run reused five, took 255 s, and spent 242 s embedding the
updated timeline. Comparing those durations would mix different workloads.

## Reproduce the checks

From the repository root, start the [local stack](../README.md#quick-start) and run
`uv sync --locked`. If the evaluation lecture is missing, `uv run lecture-eval --prepare --gate`
downloads the specified media and processes it. Processing, Q&A and grading can incur Gemini
charges. The commands below use a ready lecture and make no chat calls.

```bash
make perf
uv run python -m lecture_evals.performance --clients 4 --rounds 3 --repeat-p95-ms 500
uv run python -m lecture_evals.performance --clients 4 --rounds 2 --repeat-clients 1 2 8 --out data/evals/concurrency.json
uv run lecture-eval --suites retrieval --modes dense,bm25,hybrid --gate
```

The benchmark looks up the newest ready lecture matching the video hash. It prefixes each
question with “In this lecture,” to avoid inheriting entries from the quality suite. Restart
the API or wait out the TTL between trials if the first pass needs to miss the cache.
Use `--clients 1` for single-user latency and `--mode rerank` with a running GPU reranker.
`--repeat-clients` adds one pass per distinct client count after the main workload. The
same questions go through the API, including Qdrant, and may reuse cached query vectors.
Compare those passes with the main repeat, keeping the cache large enough for the set.
The repeat p95 budget also covers these additional passes. The JSON stores them separately
in `repeat_search`. No additional passes run by default.
Save each trial with a different `--out` path.

- `data/evals/performance.json` includes errors, throughput, nearest-rank latency percentiles,
  and successful processing runs. Cold, mixed and warm refer to zero, some and all cacheable
  stages reused. For each successful run, `elapsed_s` measures from start to finish and
  `real_time_factor` divides that time by the lecture duration. Check `stage_seconds` and
  `cached_names` for slide reading, chapter planning, note generation and indexing.
  Some stages overlap, so adding their times would overstate latency. The full cost per video hour includes
  the original cost of reused LLM work. It is unsuitable for estimating the new bill on a retry.
- CI fails on failed requests, empty results or a repeat p95 above 500 ms. This allows room
  for runner variation above the observed 42 ms. First-pass and Gemini times are reported
  separately. The [quality bounds](../evals/thresholds.json) still apply.
- The default suite order now asks questions before the retrieval suite. Answer reports in
  `data/evals/answers/` include the first non-whitespace text and completion times measured
  by the HTTP client, plus server timings, token counts and estimated USD per answer. Use a
  fresh API process to measure new questions. CI uploads the JSON in `eval-reports`.

For a mixed workload, install k6 locally, set `LECTURE_ID` to the prepared Lecture 10 UUID
from `GET /v1/lectures`, and run the following command.

```bash
k6 run -e LECTURE_ID="$LECTURE_ID" -e CLIENTS=4 -e P95_MS=2500 ml/bench/search.js
```

This optional script uses only the API on 127.0.0.1. It cycles through the 33 questions
three times and checks all 99 requests for non-empty hits. Its p95 spans the whole run.

## Library covers

Library and course cards request a cover when a ready lecture comes within 300 pixels
of the viewport. Cards requested together share a `GET /v1/lectures/covers` call with
up to 100 repeated `lecture_id` parameters. The API selects the first image by slide ID
for each readable, ready lecture in one query. It omits missing or unavailable covers.
The client caches the result per lecture, refreshes stale links on remount or focus,
and asks for a new URL once if the image fails to load.

| Five visible cards | Full decks at `d15cedc` | Covers |
|---|---:|---:|
| Metadata requests | 5 | 1 |
| Database reads | 10 | 1 |
| Signed URLs | 163 | 5 |
| Uncompressed response bytes | 221,664 | 2,080 |

The counts cover slide metadata for MIT 6.0001 Lectures 1, 3, 6, 10 and 12. The lecture
list and the five JPEG downloads are unchanged. Opening a ready lecture now starts its
full deck request during navigation. For Lecture 10 this adds one request and 29,757
bytes on the first visit from the library. Repeat visits reuse the deck for the same
lecture revision. On navigation, signed slide links refresh after half their lifetime
or 30 minutes, whichever comes first. A new revision also refreshes notes and transcript.

In 11 local Chrome visits per version, median time from navigation to all five loaded
covers fell from 342 to 262 ms. Time from clicking Lecture 10 to seeing its slide count
rose from 54 to 65 ms. These runs used production web builds, local SQLite fixtures,
saved JPEGs and mocked ancillary endpoints. Network and storage latency will vary.

## Reprocessing a lecture

An exact embedding cache hit still uses the original timeline key. When the timeline
changes, the worker checks one prior embedding artifact for the same video, encoder
revisions, chunking settings and refresh revision. It encodes each new passage once.
Only identical input text can reuse vectors. The new timeline supplies all citation
times, slide references and segment IDs. A partial reuse still counts as a stage miss
in `cached_names`.

The small `artifacts/embed-reuse/` entries each hold a timeline key. The first run
seeds one even on an existing cache hit. A missing hint or unreadable previous entry
means a full encode. Forcing an embedding refresh starts a new namespace, and retries
can reuse the refreshed result.

For repeat ingest, each worker remembers up to 256 source keys in memory. It checks
object metadata, including size and a version ID or strong ETag, then verifies the
local bytes against their SHA-256. A link import can seed this lookup when the upload
marker matches. A different worker or a worker restart can require another download.
The limit applies to the lookup table. Disk cleanup remains a separate operation.

### Cached speech during transcription

The [speech worker](architecture.md#processing-phase-2b) checks the transcript cache
on a separate queue. It can return a hit while another lecture is transcribing.
Inference still runs one job at a time. A miss costs an extra Temporal activity and
storage lookup. The regular activity checks again before loading audio bytes.

These local medians compare `aa13c59` with the separate queue. Each case ran three
times with the API, Temporal, Postgres, SeaweedFS, Qdrant and test models. A forced
transcription held the inference slot for four seconds in the busy case.

| Cached lecture | Shared queue | Separate queue |
|---|---:|---:|
| Idle worker, request to ready | 1.62 s | 1.58 s |
| Refresh embeddings only, request to ready | 1.62 s | 1.58 s |
| Busy worker, request to ready | 5.22 s | 1.59 s |
| Busy worker, ASR schedule to start | 3,818 ms | 1.9 ms |

The API probe polled every 500 ms. Queue times come from Temporal history. A lookup
on a forced miss took a median 48 ms including scheduling. Run
`uv run pytest tests/integration/test_processing.py -k cached_transcript` with Docker
to verify a second lecture can finish before the blocked transcription is released.

In a separate local test, a fresh GPU transcription of MIT 6.0001 Lecture 10 occupied
the slot. Five simultaneous cache hits for Lectures 1, 3, 6, 10 and 12 returned in
a median 164 ms with the new queue, down from 49.69 s. Idle hits took 25 ms in both
runs. This test used Temporal, local files and the speech stage alone. The blocking
job took 49.64 s and 31.50 s respectively. Its duration varied between runs, so only
the ability to finish **before** that job is evidence of the queue improvement.
All five cached transcripts, word times and 254 passages matched. Offline BM25 with
saved OCR returned identical top-five results for 165 questions, with 157 hits.

Cold recognition remains expensive. Five fresh processes per device on a Core Ultra 9
290HX Plus and RTX 5070 Laptop GPU gave median recognition times of 638 s on CPU
and 55 s on GPU. The two series overlapped on the same machine. They used the
pinned large-v3-turbo model, default precision per device, batch 8 and beam 5.
Lecture 1 exceeded 5% word error on both devices (5.45% CPU, 5.49% GPU). The other
four stayed below 3.4%, and technical term recall exceeded 98% throughout. The
queue change keeps the speech model, settings and cache keys unchanged.

## Settings

These are set in [the environment](../.env.example). Recreate the affected services after
changing them. Compare each change against the same lecture and question set.

| Variable | Default | Effect |
|---|---:|---|
| `QUERY_CACHE_SIZE` / `QUERY_CACHE_TTL_S` | 128 / 300 | Maximum vectors per encoder and lifetime in seconds. Zero for either disables reuse. |
| `EMBEDDING_CONCURRENCY` | 1 CPU, 4 GPU API | Maximum requests in flight per encoder. Keep CPU serial due to [TEI behaviour](adr/0008-where-the-models-run.md). |
| `EMBEDDING_BATCH_SIZE` | 8, GPU Compose 16 | Passages per indexing request, from 1 to 32. An existing explicit value takes precedence. |
| `ADAPTIVE_RERANK` | false | Trim candidates at a score drop over 25% after twice the requested depth. Measure rerank Recall@5 and MRR before enabling. |
| `RERANK_DEPTH` | 30, GPU Compose API 20 | Send 1–30 fused passages to BGE, keeping at least the requested result count. Both first-stage retrievers still fetch up to 30 each. |
| `RERANKER_CONCURRENCY` | 1, GPU Compose API 4 | Allow 1–16 in-flight BGE requests per process. Lower this to limit contention on a shared GPU. |
| `WHISPER_BATCH_SIZE` | 8 | Speech windows per batch, from 1 to 32. Try smaller batches for less GPU memory. This changes the transcription cache key. |
| `WHISPER_KEEP_LOADED` | true | The local speech worker keeps one model between jobs. False releases it after each transcription at the cost of another load. |
| `PIPELINE_PARALLEL_ASR` | true | Overlap speech recognition with slide detection and OCR for local CUDA CLI runs. CPU runs are sequential. Temporal already overlaps these stages. |
| `PIPELINE_CHAPTER_CONCURRENCY` | 2 | Draft up to this many chapters at once in the local CLI (1–8). Set to 1 for serial calls or a tight provider quota. |
| `QA_PASSAGES` / `QA_PASSAGE_CHARS` | 6 / 16000 | Retrieve up to six ranked matches. For one lecture, allow four more context passages, including up to two deeper matches for comparisons or initial conditions. Keep whole passages within the soft budget and at least three when available. Zero disables the character limit. |
| `QA_HISTORY_TURNS` | 3 | Number of complete exchanges to include. |
| `WORKER_CHAPTER_CONCURRENCY` | 2 | Shared chapter drafting threads per worker, from 1 to 8. Set to 1 for serial drafts. |

The API stores query vectors in memory under hashed keys. Each request still checks access
and searches the current index. The character budget covers rendered passages, including
timestamps and slide text. A larger budget can increase input token costs. An explicit
`QA_PASSAGE_CHARS` in an existing environment still takes precedence. The outline,
conversation and short reading cues are separate. The cues use the fitted passages
and issue no additional model requests. Course answers retain all ranked matches without timeline
expansion. To inspect GPU utilisation, sampled memory peaks, cost and latency
percentiles, enable [observability](reference.md#observability).

Updated routed readings, drafts and note assembly use new stage versions. Reprocessing can
recompute downstream stages once. For a prewarmed public demo, reprocess the public lectures
and [preview the export](reference.md#check-an-export-before-uploading) before seeding.
Only the assembled drafts travel with the public snapshot. Individual chapter cache entries
remain local to the processing store.

## RTX 5070 Laptop GPU

These measurements use [the benchmarked revision](https://github.com/leon2378/multimodal-educational-video-summarisation/tree/20dbf76869d7c4cd70699d63afcaadbc045fcac6)
and the checksum-verified MIT 6.0001 Lecture 10 video and captions on Windows with Docker Desktop.
The laptop had a Core Ultra 9 290HX Plus, 12,231 MiB of GPU memory and driver 621.47.
The worker used faster-whisper 1.2.1, CTranslate2 4.8.2 and the pinned large-v3-turbo weights.

| Full 51 min 26 s video | Sequential | Concurrent speech and slides |
|---|---:|---:|
| File hash, probe and audio extraction | 4.43 s | 5.07 s |
| Speech recognition including model load | 46.64 s | 57.39 s |
| Slide detection and OCR | 16.96 s | 20.04 s |
| Wall time through passage creation | 68.04 s | 62.46 s |

The second run combined a CPU bright-pixel count with concurrent CUDA speech recognition.
Each run used an empty stage cache, OCR-only slide readings and INT8/FP16 speech recognition.
Both produced identical slide spans and identical text and time ranges for all 47 passages.
Individual stages took longer when they shared the machine. Overlap saved 5.58 s overall
in this single paired comparison. File caching and GPU clock changes may affect repeat runs.
The timer excludes container start, downloads, embedding, indexing and all Gemini work.

### Speech precision

Each variant ran once in a separate container. Load includes the warm-up on one second of
silence. Recognition includes VAD, beam size 5, batch size 8 and word timestamps. The error
rate compares 9,516 normalised reference words. Memory is the increase over the idle GPU
reading sampled by the worker. The figures are rounded to the nearest MiB.

| CUDA compute type | Load | Warm recognition | GPU memory | Word error rate | Term recall |
|---|---:|---:|---:|---:|---:|
| `float16` | 19.09 s | 29.80 s | 3,275 MiB | 2.80% | 99.57% |
| `int8_float16` | 21.49 s | 27.81 s | 2,317 MiB | 2.93% | 99.14% |
| `int8` | 20.89 s | 28.60 s | 2,317 MiB | 2.93% | 99.14% |

Keep the automatic CUDA choice of `int8_float16` for lower memory use. Try
`WHISPER_COMPUTE_TYPE=float16` when transcription accuracy takes priority.

### Speech batch size

The follow-up used the same audio and captions, with one fresh container per batch size.
All three `int8_float16` runs produced 9,479 words, 2.93% word error rate and 99.14% term
recall. The memory column shows the peak increase above idle during the speech test.

| Batch size | Load and warm-up | Warm recognition | Added GPU memory |
|---:|---:|---:|---:|
| 8 | 21.09 s | 27.91 s | 2,317 MiB |
| 16 | 20.72 s | 26.96 s | 3,501 MiB |
| 24 | 20.42 s | 25.96 s | 4,715 MiB |

Batch 24 saved 1.95 s over batch 8 and used an extra 2.34 GiB. Keep the default of 8
when sharing the GPU with the embedding and reranking services. For dedicated transcription,
try `WHISPER_BATCH_SIZE=24` if the GPU has room. These runs measured speech in isolation.

### Lecture embeddings

The OCR and speech passes produced 47 passages of 91–834 tokens each, totalling 16,865
tokens. Qwen3-Embedding-0.6B ran in FP16 on TEI 1.9.4, build `120`. The same passages were
embedded three times per client batch size in rotating order, after warming up with batch 8.
All corresponding vectors had a cosine similarity of at least 0.99999 to the warm-up pass.

| Passages per request | Median time for all passages | Tokens/s |
|---:|---:|---:|
| 4 | 891 ms | 18,923 |
| 8 | 745 ms | 22,628 |
| 16 | 690 ms | 24,449 |

Batch 16 improved throughput by 8.0% over batch 8. The GPU overlay sets the indexing
worker to 16. The server's internal token budget stays at 4,096. The CPU default stays at 8.
For comparison, the earlier 32 short Q&A windows showed a 25.8% gain on the same device.

### BGE reranking

Qwen dense search put relevant evidence in the first five results for 32 of 33 content
questions (MRR@10 0.861). The pinned BGE-reranker-v2-m3 service then rescored the same
dense candidate lists in FP16. The client measured one request per question per setting
after a warm-up, including HTTP on localhost. It excluded embedding and candidate lookup.

| Candidates | Clients | Median | p95 | Requests/s | Recall@5 | MRR@10 |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1 | 88.8 ms | 102.4 ms | 11.12 | 32/33 | 0.909 |
| 20 | 1 | 163.8 ms | 170.0 ms | 6.11 | 33/33 | 0.939 |
| 30 | 1 | 232.9 ms | 242.6 ms | 4.28 | 33/33 | 0.939 |
| 30 | 4 | 900.1 ms | 977.3 ms | 4.38 | 33/33 | 0.939 |

At one client, 20 dense candidates reduced median latency by 29.7% compared with 30.

### Hybrid reranking

The [follow-up](https://github.com/leon2378/multimodal-educational-video-summarisation/tree/466cf3f09120f5378aa0601bac127a80d25fc3b9)
used the same 47 passages and 33 questions. In-memory Qdrant combined up to 30 results
each from Qwen and BM25 with reciprocal rank fusion (k = 60). Before reranking,
32 of 33 questions had a relevant passage in the top five and MRR@10 was 0.872.

Each timed pass sent the first 20 or 30 passages from the same fused lists to BGE.
Times include the local HTTP request after warm-up and exclude retrieval and answer generation.

| Candidates | Clients | Median | p95 | Requests/s | Recall@5 | MRR@10 |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1 | 166.5 ms | 174.8 ms | 6.02 | 33/33 | 0.939 |
| 30 | 1 | 242.7 ms | 253.0 ms | 4.16 | 33/33 | 0.939 |
| 20 | 4 | 608.0 ms | 701.8 ms | 6.37 | 33/33 | 0.939 |
| 30 | 4 | 910.0 ms | 993.4 ms | 4.29 | 33/33 | 0.939 |

With 20 candidates, median reranking time fell by 31.4% for one client and 33.2% for four.
The first relevant passage ranked first for 29 questions and second for four in every pass.
This comparison covers one lecture. Check retrieval quality on other lectures and course-wide
questions before assuming the same result.

The GPU Compose API now defaults to 20. If your `.env` sets `RERANK_DEPTH=30`, that override
still applies. Remove the line to use the GPU default and recreate the API with `make app`.

### Reproduce the GPU tests

Run the [local GPU stack](../README.md#quick-start) with Lecture 10 ready, its original video
and captions in `data/lectures` and the speech weights installed. Use an idle machine.

```bash
uv run lecture-bench asr --variants cuda:float16,cuda:int8_float16,cuda:int8
uv run lecture-bench asr --variants cuda:int8_float16 --batches 8 16 24
uv run lecture-bench embeddings --batches 4 8 16
uv run lecture-bench rerank --source dense --depths 10 20 30 --clients 1 4
uv run lecture-bench rerank --source hybrid --depths 10 20 30 --clients 1 4
```

The speech benchmark starts a fresh transcriber for each compute type and batch size.
It warms up on silence, then measures the same FLAC and scores against the same captions.
Compare warm time, memory increase, WER and term recall in `data/bench/asr-*.json`.
Batch size defaults to 8. A larger batch can change the transcript and its cache key.

The rerank command retrieves candidates once for each of the 33 content questions. It times
only the BGE request, including the local HTTP round trip. It reports nearest-rank latencies,
throughput, Recall@5 and MRR@10 in `data/bench/rerank-*.json`. The benchmark contacts TEI
directly using the requested client count. The normal API uses `RERANKER_CONCURRENCY`.
Choose a depth no larger than the available candidate lists. The benchmark uses the prepared
index, whose text can differ from the OCR-only run above.

For the CLI comparison, use separate empty `PIPELINE_STORE` directories and run
`make process` with `PIPELINE_PARALLEL_ASR` set to false and then true in the environment
file. Compare `elapsed_s` in the run JSON. Stage durations overlap. The CLI also generates
notes, so these full CLI runs need an LLM key and can incur charges.

To isolate chapter drafting, hold speech and slide settings fixed and compare
`PIPELINE_CHAPTER_CONCURRENCY=1` and `2` with separate caches. Check `draft_notes`,
`chapter_concurrency`, total elapsed time and request counts. Each thread creates a
client only for an uncached chapter. The overview still receives chapters in plan order.
Changing the concurrency alone reuses any existing drafts. The Temporal worker keeps its
separate `WORKER_CHAPTER_CONCURRENCY` limit.

### Time an upload through searchable notes

On 16 December 2026, one RTX 5070 Laptop GPU run took **72.612 s** from starting the
upload to observing searchable study notes for MIT 6.0001 Lecture 10 (3,085.72 s).
Upload took 0.798 s and processing took 71.814 s. The video hash matched, all 13 stages
ran without stage cache hits and the notes contained four chapters. The readiness poll
ran every 0.5 s. These timings include local HTTP and polling overhead.

| Selected stage | Seconds |
|---|---:|
| Audio extraction | 3.34 |
| Slide detection | 6.58 |
| OCR | 9.30 |
| Gemini slide reading | 12.17 |
| Whisper transcription | 57.26 |
| Embedding | 2.83 |
| Drafting notes | 7.94 |
| Indexing | 0.24 |

Speech and slide work overlapped. Adding the rows would overstate wall time.
Gemini 3.5 Flash-Lite used 77,064 input and 5,220 output tokens across eight pipeline
requests, estimated at US$0.0362. Setup including model downloads took 503.17 s, the
optional worker checks took 28.88 s and the first reranked search returned six hits
in 3,004.92 ms. Those three measurements and the separate Gemini probe cost are excluded
from the upload time and pipeline cost. The search verified that evidence was available.
It did not score the notes or generate an answer.

Use Python 3.12 or later and Docker with NVIDIA support. Leave the local service ports
free. Put Lecture 10 in `data/lectures` and the pinned Whisper model in `data/models`.
The first command verifies both file hashes and the Compose configuration. The second
checks model metadata without generating text. The last command makes **paid Gemini
calls** for one sample slide and one full public lecture.

```bash
python scripts/benchmark_gpu.py
python scripts/benchmark_gpu.py --check-key
python scripts/benchmark_gpu.py --check-workers --run --cache-models --profile-search
```

Enter the key at the hidden prompt or use the process environment variable `GEMINI_API_KEY`.
The benchmark ignores the project `.env` and passes the key only to the CPU worker.
`--check-workers` can run separately to read a slide and transcribe 30 seconds on CUDA.
Check failures and processing errors use fixed diagnostic messages. Reports go under
`data/bench/`. The runner tears down its temporary project and volumes. With
`--cache-models`, the public Qwen and BGE downloads survive in `data/bench/tei-models`
or a dedicated path supplied with `--cache-dir`. The first run can still download weights.

### Cached startup and GPU search

To exercise the same services without a Gemini key, use saved Lecture 10 passages.
The input is a local JSON array with `text`, `start` and `end` in seconds for each passage.
Use the exact embedded text, including slide text. For example, given the output of
`lecture_rag.chunks.build_chunks`, save
`[dict(text=c.text, start=c.start_s, end=c.end_s) for c in chunks]` as JSON.
Keep the passages private. The temporary CPU worker embeds them into a fresh Qdrant
collection and registers a searchable lecture in an empty database. This skips
transcription, Gemini and notes. Index preparation is timed separately.

```bash
python scripts/benchmark_gpu.py --passages data/bench/passages.json --cache-models --profile-search
python scripts/benchmark_gpu.py --passages data/bench/passages.json --cache-models --profile-search --preload-bm25
```

Two baseline runs used the same 47 OCR-based passages as the earlier local test. The first rebuilt
images and took 268.63 s to set up, including 158.79 s of build time. The second reused
Docker layers and the Qwen and BGE downloads. It took **71.26 s** to set up, comprising
4.19 s for the build, 31.07 s to start Qwen and 35.99 s to bring up the other services.
Index preparation took another 4.45 s. These are individual observations. Host file caches,
model downloads and Docker layer reuse can all affect startup.

The second run sent 33 distinct content questions through the local API. The prefix
“In this lecture,” keeps the queries distinct from the initial timing probe. Each request
opens a new HTTP connection. Every pass waits for the previous pass to finish. Search
checks lecture access, retrieves from Qdrant and reranks up to 20 passages with BGE.
Repeat passes can reuse the API's cached query embeddings. All 132 requests returned hits.

| Clients | Pass | Median | p95 | p99 | Successful requests/s |
|---:|---|---:|---:|---:|---:|
| 4 | New questions | 739 ms | 828 ms | 829 ms | 5.31 |
| 4 | Repeat | 625 ms | 715 ms | 719 ms | 6.20 |
| 1 | Repeat | 185 ms | 210 ms | 210 ms | 5.41 |
| 8 | Repeat | 1,299 ms | 1,390 ms | 1,454 ms | 5.99 |

The API allowed four concurrent reranker requests. Eight clients roughly doubled median
latency with no throughput gain in this test. With only 33 requests per pass, nearest-rank
p99 is the slowest observation. These short runs do not measure sustained capacity.

### First search latency

The two first reranked queries took 2,410 and 2,401 ms. Repeating the same question
took 192 and 196 ms. To isolate the cost of starting the keyword encoder, the benchmark
recreated just the API after each workload, keeping Qdrant and both GPU servers running.
BM25 alone took 2,144 and 2,196 ms on first use, then 17 and 18 ms. The next reranked
query took 368 and 396 ms. This points to lazy FastEmbed initialisation, including
downloading BM25 files into the new API container, as the main source of the delay.

`PRELOAD_BM25=true` in the API environment moves that initialisation before the API
accepts requests. It uses the same sparse encoder as search. It leaves the dense query
cache empty and makes no calls to the GPU servers. A failed download logs a warning
and allows a later search to retry. The default is off so the API can start offline.
The isolated benchmark ignores `.env`, so use `--preload-bm25` for that comparison.

| Preload | Docker layers | Setup including build | First reranked search | Immediate repeat |
|---|---|---:|---:|---:|
| Off | Rebuilt | 268.63 s | 2,410 ms | 192 ms |
| Off | Cached | 71.26 s | 2,401 ms | 196 ms |
| On | Rebuilt | 154.09 s | 442 ms | 193 ms |
| On | Cached | 71.14 s | 310 ms | 180 ms |

With preloading enabled, the first BM25-only query after recreating the API took
37 and 40 ms. All 528 workload searches across the four runs returned hits. This
checks availability and latency only. The passages and question set cover one lecture.

The two cached setups finished within 0.12 s of each other. The API starts alongside
other services, so the setup timer can hide time spent loading the keyword model.
The measurements show a drop in first-search latency on this laptop. They do not
establish a startup speedup or a change in steady-state throughput.

## Slide detection memory

On a slide cache miss, the worker keeps the current representative frame and matches
revisits using small hashes and optional title masks. Each completed span appends one
quality-90 JPEG to a private temporary file. A revisit updates the offset for that slide.
Only the final JPEG for each ID reaches object storage. The file closes on completion,
failure or cancellation. A cache hit skips frame sampling and temporary storage.

Allow temporary space for all spans, including revisits. Use a disk-backed temporary
directory on memory-constrained workers. A memory-backed filesystem charges these bytes
to memory too. The 200-slide synthetic deck below used 32.2 MiB of temporary space.
Metadata still grows with the deck. The separate `detect_slides` interface used by the
training tools continues to return all original images.

| Unique 1080p slides | Peak increase at `a9febcf` | Peak increase with streaming | Stage time before | Stage time after |
|---:|---:|---:|---:|---:|
| 24 | 199.6 MiB | 25.5 MiB | 0.33 s | 0.36 s |
| 100 | 801.7 MiB | 25.7 MiB | 1.44 s | 1.33 s |
| 200 | 1,594.1 MiB | 25.8 MiB | 2.77 s | 2.64 s |

Each value is the median of three fresh Windows processes with Python 3.13 and Pillow 13.
Peak increase is the process high-water mark minus its working set after a one-slide
warm-up. The 200-slide total process peak fell from 1,703.4 to 135.3 MiB. The timing
samples are too small to establish a speedup.

The test fed the default slide stage two consecutive samples per slide. Each slide used
a 40 × 70 grid from NumPy's `default_rng(0)`, setting draws below 0.22 to 24 and the rest
to 255, then scaling to 1920 × 1080 with nearest-neighbour sampling and converting to RGB.
The stage included generation, detection, JPEG encoding and a store that hashed each
upload. It excluded video decoding, networking, OCR and other worker activities. Cache
keys, deck metadata and every JPEG digest matched the baseline.

## Five-lecture OCR comparison

The [first run](https://github.com/leon2378/multimodal-educational-video-summarisation/actions/runs/49545523820)
compared two detectors on MIT 6.0001 recordings before the heading and column changes.
Each pass sampled one frame per second and ran the pipeline's OCR against the matching PDF.
The detailed detector checks for replaced title text. It remains opt-in.

| Lecture | Default slides | Untitled | Default word F1 | Detailed slides | Detailed word F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 36 | 11 | 0.746 | 36 | 0.746 |
| 3 | 37 | 20 | 0.668 | 37 | 0.664 |
| 6 | 39 | 6 | 0.858 | 40 | 0.854 |
| 10 | 24 | 0 | 0.824 | 24 | 0.824 |
| 12 | 27 | 3 | 0.747 | 29 | 0.723 |
| Mean by lecture | | | **0.769** | | **0.762** |

Run `uv run python scripts/benchmark_slides.py --download` to fetch missing public files,
verify them against the [manifest](../ml/detector/datasets/lectures.json) and write
`data/bench/slide-comparison.json`. Omit the flag for a local run. No API key is needed.
The [Slide benchmark workflow](../.github/workflows/slides.yml) also runs the comparison.

### Upright text and editor line numbers

On the same 163 default-detector frames, the OCR reader now keeps lines upright, removes
verified sequences of editor line numbers and suppresses tiny, uncertain toolbar text.
The detector still straightens angled text. The reader assumes an upright recording and
can miss text printed upside down. The number check needs at least five aligned consecutive
rows with evidence of code fused to the numbers. It can miss short or interrupted gutters.

| Lecture | Slides | Word F1 at e9650d1 | Updated word F1 | Vision candidates before | After |
|---|---:|---:|---:|---:|---:|
| 1 | 36 | 0.7462 | 0.7447 | 26 | 26 |
| 3 | 37 | 0.6685 | 0.7174 | 30 | 29 |
| 6 | 39 | 0.8583 | 0.8606 | 24 | 23 |
| 10 | 24 | 0.8237 | 0.8252 | 14 | 14 |
| 12 | 27 | 0.7474 | 0.7493 | 16 | 16 |

In this local comparison, mean word F1 across lectures rose from 0.7688 to 0.7794.
Mean precision rose from 0.7667 to 0.7752 and recall from 0.8141 to 0.8253. The default
routing policy would send 108 of 163 frames to vision, down from 110. All frames count
toward OCR scores, including those candidates. Neither pass called Gemini.

Lecture 3 includes side-by-side code and terminal windows. Removing editor numbers
restored identifiers such as `word` in `19word = input(...)`. Lecture 1 regressed slightly.
On two of its frames the new reading recovered angled annotations about console output
and assignment that the reference PDF text omits.

Each detected slide is scored against its best matching PDF page. Several frames can match
the same page and the video can include material absent from the PDF. This score measures
word overlap. It cannot establish title accuracy, reading order or slide boundary recall.
All five videos come from one course.

## Five-lecture benchmark

See the [measured results and limitations](results.md#five-lecture-evaluation) for each lecture.

The standard CI gate still uses MIT 6.0001 Lecture 10. To run Q&A, retrieval, notes and
summary grading on Lectures 1, 3, 6, 10 and 12, start the [eval workflow](../.github/workflows/eval.yml)
manually with `five=true` or include `[x] Run the five-lecture benchmark` in the description
when opening a pull request from a branch in this repository. Later pushes use the standard
gate unless you add `[x] Benchmark commit <full SHA>` to the PR description before pushing
that specific commit. The expanded run also checks ASR and slides on Lecture 10, the only lecture where
CI enforces quality thresholds. It uses `GEMINI_API_KEY` and can incur additional charges.
Each job uploads its full reports and unrounded scores in `metrics.json`. The expanded
run fails if any requested benchmark suite is missing.

To inspect all five caches without spending Gemini credits, select `preflight` on a manual
run or put `[x] Preflight commit <full SHA>` in the PR description before pushing that commit.
This takes precedence over all benchmark and processing options. Each job reads only the
restored cache and the pinned configuration. It reports any comparable historical model usage
for the same lecture. It never uploads cache contents or starts the evaluation stack.

Each scoring job's preflight reads the restored object store and prints the stage keys, hits, misses
and unresolved dependencies. A missing paid stage stops the job before scoring. To allow
reprocessing on a manual run, select `allow_paid_processing`. For a PR update, add the line
`[x] Allow paid processing <full SHA>` for the exact commit. A repository-wide
`ALLOW_PAID_PROCESSING=true` variable also permits cold runs. The five-lecture selection
controls the number of lectures. It does not authorize a cache rebuild.

The answer judge uses the same fitted passages and outline as generation. Reports record a
digest, material revision, playable citations and issued markers. `processing.json` reports the
submitted run's actual spend, including retry costs and unknown operations. Answer and summary
reports identify judge costs separately. Use `--fixtures-dir` outside the report tree to save
private evidence and raw text deltas locally. `--reviewed-only` requires a reviewed dataset.
For an older report without evidence, `python -m lecture_evals.review compare REPORT SHEET
--verdict-only` compares correctness grades alone.

Each [question set](../evals/datasets/golden-qa) contains 33 questions with evidence spans
for retrieval, three about lecture structure and three the lecture cannot answer. Q&A uses
all 39. The new labels for Lectures 1, 3, 6 and 12 are AI-authored drafts based on MIT
OpenCourseWare captions. They await independent human review against the recordings.

To run Lecture 3 on the [local stack](../README.md#quick-start), pair its question set
with the matching [caption metadata](../evals/datasets/captions).

```bash
uv run lecture-eval \
  --golden evals/datasets/golden-qa/mit-6.0001-lecture-03.json \
  --captions evals/datasets/captions/mit-6.0001-lecture-03.json \
  --prepare --suites answers,retrieval,notes,summary --modes dense,bm25,hybrid --pause 2
```

The optional `summary` suite asks Gemini to compare the overview and chapter summaries
with the timed captions. The score averages six topics from the caption metadata, with
one point for correct coverage, half for partial coverage and zero for wrong or absent
coverage. Gemini flags unsupported claims separately for review. A slide may contain
information missing from the captions.

## Broader validation

The [lecture manifest](../ml/detector/datasets/lectures.json) identifies 12 videos and PDFs
from one MIT course. Place the original PDFs in `data/lectures` and process the matching videos
through the API before scoring. Scoring itself makes no paid calls.

```bash
uv run python -m lecture_evals.corpus --pdf-dir data/lectures --minimum 5
```

The command verifies PDF hashes and reports per-lecture word F1, untitled slides, missing
inputs and the unweighted mean in `data/evals/corpus.json`. It exits unsuccessfully below
the requested count. For another subject pass `--manifest` with matching video and PDF hashes
and a per-entry `footer` pattern (use an empty string for none). For retrieval and Q&A
on another subject, supply a reviewed `--golden` dataset for each lecture.

To calibrate the judge, set `REPORT` to an individual answers JSON file. Export a fresh
grading sheet and give the reviewer the source lecture and reference answers independently
of the model's grades.

```bash
uv run python -m lecture_evals.review export "$REPORT" data/evals/grades.json
# Fill in the ratings before comparing.
uv run python -m lecture_evals.review compare "$REPORT" data/evals/grades.json
```

For each entry, set `verdict` to `correct`, `partly`, `wrong` or `declined`, and `supported`
to a JSON boolean indicating whether the evidence supports the answer. Leave the questions,
answers, IDs and order unchanged. Comparison checks the report hash and completeness, then
reports verdict and support agreement separately. Keep raw grading sheets private.
