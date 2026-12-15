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
| `QA_PASSAGES` / `QA_PASSAGE_CHARS` | 6 / 6000 | Retrieve up to six passages. For one lecture keep a ranked prefix of whole passages, retaining at least three when available. Zero characters disables the soft limit. |
| `QA_HISTORY_TURNS` | 3 | Number of complete exchanges to include. |
| `WORKER_CHAPTER_CONCURRENCY` | 2 | Shared chapter drafting threads per worker, from 1 to 8. Set to 1 for serial drafts. |

The API stores query vectors in memory under hashed keys. Each request still checks access
and searches the current index. The character budget covers rendered passages, including
timestamps and slide text. The outline and conversation are separate. Course answers retain
all selected passages. To inspect GPU utilisation, sampled memory peaks, cost and latency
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

Start Docker Desktop with GPU support. Put Lecture 10 in `data/lectures` and the pinned
Whisper model in `data/models`. The first command checks the file hashes and Compose
configuration. The second builds a separate stack and makes paid Gemini calls for one
public lecture. Leave the usual local service ports free.

```bash
python scripts/benchmark_gpu.py
python scripts/benchmark_gpu.py --run
```

Supply the key through the process environment or hidden terminal prompt. The CPU worker
uses it for routed slide readings and notes. The benchmark checks for uncached stages,
the ingested file hash, nonempty notes and a successful reranked search. It writes
`data/bench/lecture-test-*.json` and tears down only its own temporary project and volumes.
Setup and the first search are timed separately. Upload-to-ready time includes local
transfer, transcription, slides, notes, embeddings and indexing, with up to one poll
interval (0.5 seconds) plus request time before readiness is observed.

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

Each detected slide is scored against its best matching PDF page. Several frames can match
the same page and the video can include material absent from the PDF. This score measures
word overlap. It cannot establish title accuracy, reading order or slide boundary recall.
All five videos come from one course. Only Lecture 10 has the question set used for Q&A.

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
and a per-entry `footer` pattern (use an empty string for none). Use a separate reviewed
`--golden` dataset for retrieval and Q&A. The CI scores above cover only Lecture 10.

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
