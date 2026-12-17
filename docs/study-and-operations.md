# Study and processing controls

## While a lecture is processing

Open the lecture as usual. A completed save makes the transcript, slides, notes and quiz
available together. The banner disappears once search and Q&A are ready. Fast indexing
may finish before you see the banner.

In **Quiz**, reveal a card and mark it remembered or due again. A miss returns in ten
minutes. A success starts at one day and doubles up to 90 days. Mark a quiz question
**Review later** to practise just those questions. Progress is local to this browser,
account, lecture and deck revision. Clearing site data clears progress.

In **Notes**, download Markdown, use **Print / PDF** to save a PDF through the print
dialog or export a tab-separated Anki import file. Translation uses the browser's
Translator API when supported. Choose the source and target language codes. A language
pack may download on first use. Whisper detects the spoken language by default, or set
`WHISPER_LANGUAGE` on the speech worker. **Translate transcript** keeps the original
text and its playback links visible alongside the translation. Translations stay in the
tab and leave indexed evidence unchanged.

Below the player, open a PDF or PPTX as a local reference. The file stays in the tab and
is excluded from search and Q&A. PowerPoint displays slide text in numeric file order.
Export rearranged slides, diagrams or animation-heavy presentations as PDF for fidelity.
On a course with at least two ready lectures, expand **Concepts shared across lectures**.
Each exact shared term links to its timestamps across accessible lectures.

## Stop or refresh

Choose **Stop after current stage** from the lecture menu. The API accepts
`POST /v1/lectures/{lecture_id}/runs/{run_id}/cancel` from the owner or an admin. A delayed
signal cannot cancel a later run. In-flight activities can finish and cost money. Once index
replacement starts it finishes normally. Earlier stops appear as failed runs with a
cancellation message so the existing retry control works.

On a ready lecture, choose **Process again** and select a stage. The API also accepts
`POST /v1/lectures/{lecture_id}/process?refresh=embed`. Supported stages are
`asr`, `slides`, `ocr`, `read_slides`, `timeline`, `chapters`, `draft_notes`, `notes` and
`embed`. A fresh stage gets an isolated cache key. Dependent stages whose inputs change
run again. A successful refresh persists for that lecture. Processing without a refresh
reuses unchanged stages and replaces the search index. Concurrent starts return the active
run. To regenerate the model's prose choose `draft_notes`. The `notes` stage assembles it.

## Experiments

| Setting | Where | Effect |
|---|---|---|
| `CHUNK_OVERLAP_WORDS=24` | CPU worker | Include a short preceding sentence in retrieval on the same slide. Keep citation ranges and transcript text unchanged. |
| `DETAILED_SLIDES=true` | CPU and LLM workers | Split stable replacements near the title and route uncertain formula text to vision. May increase cost. |
| `QA_VERIFY_CLAIMS=true` | API | Check the streamed answer against cited evidence. The extra call has a 20-second timeout. Warnings remain in the conversation. |
| `WORKER_AUTOSCALE=true` | CPU worker | Adapt concurrent activity slots within the configured ceiling. |

Recreate the appropriate services after changing settings. Process the lecture again for
changes to chunking or slide detection. Record latency and quality with each switch changed
independently. The ordinary evaluation uses the default settings.

## Evaluation across lectures

Pass a directory of question sets, one JSON file per lecture. The command below checks
all five MIT 6.0001 lectures against the same thresholds and writes separate reports.
A failing lecture fails the combined gate. With all five lectures indexed locally,
retrieval makes no Gemini calls.

```sh
uv run lecture-eval --golden evals/datasets/golden-qa --suites retrieval --modes hybrid --gate
```

Use `--suites retrieval,answers` to include paid generation and grading. Use `--prepare`
only for trusted datasets with reviewed media sources. For notes and summary grading,
pair each question set with its caption metadata as in the
[five-lecture benchmark](performance.md#five-lecture-benchmark). The four new sets
await human review. Evaluating another course requires its own labelled questions.

For a local single-user database, export up to 100 recent thumbs-down search questions for
one matching lecture into an untracked review file. The command excludes signed-in threads,
full answers, reasons and identities. Queries can still contain personal information.

```sh
uv run python -m lecture_evals.feedback evals/datasets/golden-qa/mit-6.0001-lecture-10.json data/review/candidates.json
```

Remove private text, check each question against the recording, supply the correct answer
and timestamp spans, or record a genuinely unanswerable question with no answer or spans.
The loader rejects files marked `needs-review`. Change this status only after checking
every label.

## Optional adaptive playback

With FFmpeg, package a trusted public file into an existing output directory.

```sh
mkdir -p data/hls
bash scripts/package-hls.sh data/lectures/public.mp4 data/hls
```

Serve the generated directory at `/hls/<video SHA-256>/` on the web origin, with playlist
and MPEG-TS content types. Set `NEXT_PUBLIC_HLS=true` when building the web app. Browsers
with native HLS can choose between 360p and 720p. The original signed video remains the
fallback. No file is published automatically. Keep this static route exclusive to material
cleared for public redistribution. Remove its files when withdrawing a recording or changing
its visibility. Making a database row private cannot revoke static media.
