# Performance and evaluation

Use a running local stack with sign-in off. Record the commit, CPU or GPU, model revisions,
client count, search mode and cache state with each result. A fresh question, a second search
for the same text and a second upload of the same video exercise different caches.

## Measurements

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
uv run lecture-eval --suites retrieval --modes dense,bm25,hybrid --gate
```

The benchmark looks up the newest ready lecture matching the video hash. It prefixes each
question with “In this lecture,” to avoid inheriting entries from the quality suite. Restart
the API or wait out the TTL between trials if the first pass needs to miss the cache.
Use `--clients 1` for single-user latency and `--mode rerank` with a running GPU reranker.
Save each trial with a different `--out` path.

- `data/evals/performance.json` includes errors, throughput, nearest-rank latency percentiles,
  and successful processing runs. Cold, mixed and warm refer to zero, some and all cacheable
  stages reused. Processing time is elapsed wall time. The full cost per video hour includes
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
| `EMBEDDING_BATCH_SIZE` | 8 | Passages per indexing request, from 1 to 32. |
| `ADAPTIVE_RERANK` | false | Trim candidates at a score drop over 25% after twice the requested depth. Measure rerank Recall@5 and MRR before enabling. |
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
