# Worker capacity and workload isolation

## Decision

Use one API process and one CPU worker per CPU embedding pair. The Makefile selects
`infra/compose.cpu.yaml` on CPU or with `GPU=`. Query traffic uses port 8081 and the
worker uses 8085. Both reuse the downloaded model volume but hold separate in-memory
copies. One request per process protects the CPU server from overlapping calls. Replicating
a process against the same CPU endpoint breaks that assumption. GPU Compose continues to
use a shared GPU server. The CI evaluation uses a separate stack with sequential phases.

Start with four CPU activity slots, four LLM activities, two parallel chapter calls per
worker and one speech activity per GPU worker. Set `WORKER_AUTOSCALE=true` to let Temporal
vary CPU activity slots from one to `WORKER_CPU_CONCURRENCY` with CPU and memory targets
of 75%. This controls work inside one process. It does not provision machines or replicate
LLM or GPU workers.

Make and the benchmark query the first NVIDIA GPU's compute capability. They select
the corresponding [TEI 1.9.4 build](https://github.com/huggingface/text-embeddings-inference/blob/v1.9.4/.github/workflows/matrix.json).
For example, RTX 50-series devices with compute capability 12.0 use the experimental
`120-1.9.4` image. For direct Docker Compose commands set `TEI_GPU_TAG` in your shell
first. The same override works on mixed-GPU machines. The published measurements
were taken on a different card. Verify the selected tag and benchmark on the target host.

## Capacity checks

1. Benchmark the same prepared lecture with `make perf`. Record first-pass and repeated
   search separately. Monitor question latency, task-queue wait, activity durations and
   GPU memory in Grafana.
2. On a compatible NVIDIA host with spare VRAM and Docker, compare
   `uv run lecture-bench embeddings --batches 4 8 16`. The command starts isolated TEI
   servers on 8083 and 8084. It checks each GPU vector against its CPU reference. Compare
   Recall@5 and memory before increasing `EMBEDDING_BATCH_SIZE`. Keep the default if a
   batch is refused or alignment drops below 0.98.
3. For each queue, estimate concurrent activities as peak lectures per hour times mean
   total seconds of work on that queue per lecture, divided by 3600. Divide by 0.7 for
   illustrative 30% headroom and round up. Check queue wait under load before changing
   limits. Additional model slots can increase rate limits and billing pressure.
4. On a disposable local stack, the mixed smoke test makes four searches, one paid Q&A
   request and one temporary upload without processing. It deletes only the temporary
   lecture. The Q&A thread remains. Use a small MP4 and a ready lecture ID. Six requests
   are a smoke test, not enough for a stable percentile estimate.

```sh
k6 run -e LECTURE_ID="$ID" -e CLIP="$PWD/sample.mp4" -e ALLOW_PAID_QA=yes ml/bench/mixed.js
```

The eval workflow can run this check against its temporary services using a generated
clip. Select the mixed traffic option on a manual run, or put the checked line
`[x] Run the mixed traffic check` in a same-repository PR description before an
eval-triggering push. Each opted-in run generates one extra paid answer. Scheduled
evaluations and merges leave it off.

## Cache housekeeping

Stop the worker that owns the directory. Inspect the dry run first.

```sh
uv run python -m lecture_pipeline.media_cache /tmp/lecture-media --days 14
```

Append `--delete` only after confirming the directory and list. Cleanup uses modification
time, skips symlinks and temporary downloads, and never traverses directories. The originals
and shared stage artifacts remain in object storage. Deleting shared stage objects needs a
separate reachability check across all lectures and active workflows.
