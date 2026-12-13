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
  assert.deepEqual(errors, []);
}

(async () => {
  const browser = await chromium.launch({ channel: "chrome" });
  try {
    await test(await browser.newPage());
  } finally {
    await browser.close();
  }
})().catch((error) => { console.error(error); process.exitCode = 1; });
