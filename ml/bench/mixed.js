// A single bounded, local-only round. Requires a dedicated stack, a tiny MP4 and a ready lecture.
import http from "k6/http";
import { check, fail } from "k6";
import { Trend } from "k6/metrics";

const base = "http://127.0.0.1:8000/v1";
const id = __ENV.LECTURE_ID ?? "";
const uuid = /^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/i;
if (!uuid.test(id) || __ENV.ALLOW_PAID_QA !== "yes" || !__ENV.CLIP) {
  throw new Error("Set LECTURE_ID, CLIP and ALLOW_PAID_QA=yes on a disposable local stack");
}
const clip = open(__ENV.CLIP, "b");
if (!clip.byteLength || clip.byteLength > 16 * 1024 * 1024) throw new Error("Use a small MP4 (up to 16 MiB)");
const question = "What is the main idea?";
const optionsFor = (name) => ({ timeout: "90s", redirects: 0, tags: { name } });
const post = (path, body, name) => http.post(base + path, JSON.stringify(body), {
  ...optionsFor(name), headers: { "Content-Type": "application/json" },
});
const first = new Trend("answer_first_token_ms", true);
const scenario = (exec, vus) => ({ executor: "per-vu-iterations", vus, iterations: 1, maxDuration: "3m", exec });

export const options = {
  scenarios: { browse: scenario("search", 4), study: scenario("ask", 1), ingest: scenario("upload", 1) },
  thresholds: {
    checks: ["rate==1"],
    http_req_failed: ["rate==0"],
    "http_req_duration{name:search}": ["p(95)<5000"],
    iterations: ["count==6"],
  },
};

export function search() {
  const result = http.get(base + "/search?lecture_id=" + id + "&q=main%20idea", optionsFor("search"));
  check(result, { "search returned evidence": (r) => r.status === 200 && r.json("hits").length > 0 });
}

export function ask() {
  const result = post("/lectures/" + id + "/ask", { question }, "answer");
  const events = String(result.body).split("\n")
    .filter((line) => line.startsWith("data: ")).map((line) => JSON.parse(line.slice(6)));
  const done = events.find((event) => event.type === "done");
  if (done?.answer?.first_token_ms != null) first.add(done.answer.first_token_ms);
  check(result, { "stream completed": () => Boolean(done) && events.some((event) => event.type === "delta") });
}

export function upload() {
  const created = post("/lectures", {
    title: "Disposable load test", filename: "sample.mp4", content_type: "video/mp4", size_bytes: clip.byteLength,
  }, "create");
  if (created.status !== 201) fail("Could not create temporary lecture");
  const { lecture, upload } = created.json();
  if (!uuid.test(lecture.id) || lecture.id === id) fail("Unexpected temporary lecture ID");
  const path = "/lectures/" + lecture.id;
  try {
    if (!/^http:\/\/(?:127\.0\.0\.1|localhost):8333\//.test(upload.url)) fail("Use local SeaweedFS");
    const sent = http.put(upload.url, clip, { ...optionsFor("put"), headers: upload.headers });
    if (sent.status !== 200) fail("Upload failed");
    const completed = post(path + "/complete-upload", {}, "complete");
    check(completed, { "clip uploaded": (r) => r.status === 200 && r.json("status") === "uploaded" });
  } finally {
    const removed = http.del(base + path, null, optionsFor("cleanup"));
    check(removed, { "temporary lecture removed": (r) => r.status === 204 });
  }
}
