// Run against the built Next app. No database, account or model calls in this test.
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const { chromium } = require("playwright-core");

const id = "00000000-0000-4000-8000-000000000001";
const run = "00000000-0000-4000-8000-000000000002";
const lecture = {
  id, title: "Recursion", visibility: "public", owner_id: null, course_id: null,
  status: "processing", source_filename: "lecture.mp4", source_url: null, size_bytes: 128,
  duration_s: 60, content_type: "video/mp4", content_hash: null, licence: null, attribution: null,
  created_at: "2026-10-10T12:00:00Z", updated_at: "2026-10-10T12:00:00Z",
};
const notes = {
  tldr: "Functions can call themselves.", chapters: [], formulas: [],
  concepts: [{ term: "Recursion", definition: "Calling the same function.", at_s: 5 }],
  quiz: [{ question: "What stops recursion?", answer: "A base case.", at_s: 20 }],
};

async function test(page) {
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.setDefaultTimeout(12000);
  // Exercise the translation controls without downloading a browser language pack.
  await page.addInitScript(() => {
    Object.defineProperty(window, "Translator", {
      configurable: true,
      value: { create: async () => ({ translate: async (line) => "Translated " + line }) },
    });
  });
  await page.route("http://localhost:8000/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    const headers = { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*" };
    if (route.request().method() === "OPTIONS") return route.fulfill({ headers, status: 204 });
    if (path.endsWith("/events")) {
      const event = { lecture_status: "processing", run_id: run, progress: {
        status: "running", running: ["embed"], done: [{ stage: "save", seconds: 1, cached: false }],
      }};
      return route.fulfill({ headers, contentType: "text/event-stream", body: "data: " + JSON.stringify(event) + "\n\n" });
    }
    const data = {
      ["/v1/lectures/" + id]: lecture,
      ["/v1/lectures/" + id + "/transcript"]: [
        { index: 0, start_s: 5, end_s: 10, text: "Base case" },
        { index: 1, start_s: 10, end_s: 20, text: "Return value" },
      ],
      ["/v1/lectures/" + id + "/notes"]: { notes, run_id: run, model: "test" },
      ["/v1/lectures/" + id + "/media"]: { url: "data:video/mp4;base64,AAAA" },
      "/v1/lectures": [lecture], "/v1/me": { signed_in: true, auth: false, admin: true, user: null, quotas: null },
      "/readyz": { database: "ok" },
    };
    return route.fulfill({ headers, json: data[path] ?? [] });
  });
  await page.goto("http://127.0.0.1:3000/lectures/" + id);
  await page.getByText(notes.tldr).waitFor();
  const ask = page.getByRole("tab", { name: "Ask" });
  assert.equal(await ask.isDisabled(), true);
  await page.getByRole("tab", { name: "Transcript" }).click();
  await page.getByText("Translate transcript", { exact: true }).click();
  await page.getByRole("button", { name: "Translate", exact: true }).click();
  await page.getByText("Translated Return value", { exact: true }).waitFor();
  await page.getByRole("button", { name: "Clear", exact: true }).click();
  assert.equal(await page.getByText("Translated Return value", { exact: true }).count(), 0);
  await page.getByRole("tab", { name: "Quiz" }).click();
  await page.getByText(/Flashcards · 2 due/).click();
  await page.getByText("Reveal card", { exact: true }).click();
  await page.getByText("Remembered", { exact: true }).click();
  await page.getByText("Show answer", { exact: true }).click();
  await page.getByText("Review later", { exact: true }).click();
  await page.getByText(/Practise missed/).click();
  await page.getByText("Show answer", { exact: true }).waitFor();

  lecture.status = "ready";
  await page.reload();
  await page.getByText(notes.tldr).waitFor();
  assert.equal(await ask.isEnabled(), true);
  const download = page.waitForEvent("download");
  await page.getByText("Export Anki").click();
  assert.match((await download).suggestedFilename(), /-anki\.txt$/);
  await page.getByText(/Read a PDF/).click();
  const buffer = execFileSync("python3", ["-c", [
    "import io,sys,zipfile",
    "buf=io.BytesIO()",
    "with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:",
    " for i in [2,1]: z.writestr(f'ppt/slides/slide{i}.xml',f'<r xmlns:a=\"urn:test\"><a:p><a:t>Topic {i}</a:t></a:p></r>')",
    "sys.stdout.buffer.write(buf.getvalue())",
  ].join("\n")]);
  await page.locator('input[accept=".pdf,.pptx"]').setInputFiles({
    name: "example.pptx", mimeType: "application/vnd.openxmlformats-officedocument.presentationml.presentation", buffer,
  });
  await page.getByText("Topic 1").waitFor();
  assert.deepEqual(await page.getByText(/^Topic \d$/).allTextContents(), ["Topic 1", "Topic 2"]);
  await page.getByRole("tab", { name: "Quiz" }).click();
  await page.getByText(/Flashcards · 1 due/).waitFor();
  await testCovers(page);
  assert.deepEqual(errors, []);
}

async function testCovers(page) {
  // The last ready card starts well beyond the viewport and its 300px preload margin.
  const cards = Array.from({ length: 24 }, (_, i) => ({
    ...lecture, id: id.slice(0, -2) + String(i + 1).padStart(2, "0"), title: "Lecture " + (i + 1),
    status: i < 2 || i === 23 ? "ready" : "processing",
  }));
  const batches = [], decks = [];
  const image = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==";
  await page.route("http://localhost:8000/v1/**", async (route) => {
    if (route.request().method() !== "GET") return route.fallback();
    const url = new URL(route.request().url());
    const headers = { "Access-Control-Allow-Origin": "*" };
    if (url.pathname === "/v1/lectures") return route.fulfill({ headers, json: cards });
    if (url.pathname === "/v1/lectures/covers") {
      const ids = url.searchParams.getAll("lecture_id");
      batches.push(ids.sort());
      const urls = Object.fromEntries(ids.map((key) => [key, image]));
      // Simulate an expired link. Only the affected card should ask for a new URL.
      if (batches.length === 1) urls[id] = "data:image/gif;base64,AAAA";
      return route.fulfill({ headers, json: { urls, expires_in_s: 3600 } });
    }
    if (url.pathname.endsWith("/slides")) {
      decks.push(url.pathname);
      const slides = [1, 2].map((n) => ({
        slide_id: n, image_url: image, title: "Frame " + n, first_seen_s: n * 5,
        spans: [{ start_s: n * 5, end_s: n * 5 + 5 }], text_parts: [], latex_not_in_text: [],
        text: "", latex: [], figure_description: "", code: "", reader: "ocr",
      }));
      return route.fulfill({ headers, json: slides });
    }
    return route.fallback();
  });

  await page.goto("http://127.0.0.1:3000/");
  const link = (card) => page.locator(`a[href="/lectures/${card.id}"]`);
  const loaded = (card) => link(card).locator(`img[src="${image}"]`).waitFor();
  await Promise.all([loaded(cards[0]), loaded(cards[1])]);
  assert.deepEqual(batches, [[id, cards[1].id], [id]]);
  await link(cards.at(-1)).scrollIntoViewIfNeeded();
  await loaded(cards.at(-1));
  assert.deepEqual(batches.slice(2), [[cards.at(-1).id]]);
  assert.deepEqual(decks, []);
  await Promise.all([page.waitForResponse(`**/${id}/slides`), link(cards[0]).click()]);
  await page.getByText(notes.tldr).waitFor();
  await page.getByRole("button", { name: /^Frame 2, from / }).waitFor();
  await page.goBack();
  await link(cards[0]).click();
  await page.getByRole("button", { name: /^Frame 2, from / }).waitFor();
  assert.deepEqual(decks, [`/v1/lectures/${id}/slides`]);
}

(async () => {
  const browser = await chromium.launch({ channel: "chrome" });
  try {
    await test(await browser.newPage());
  } finally {
    await browser.close();
  }
})().catch((error) => { console.error(error); process.exitCode = 1; });
