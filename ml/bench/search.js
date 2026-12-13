// k6 run -e LECTURE_ID=<local UUID> ml/bench/search.js
// Search a prepared local lecture. No uploads or model-generated answers.
import { check } from "k6";
import exec from "k6/execution";
import http from "k6/http";

const id = __ENV.LECTURE_ID || "";
const clients = Number(__ENV.CLIENTS || 4);
const p95 = Number(__ENV.P95_MS || 2500);
if (!/^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/i.test(id)) {
  throw new Error("Set LECTURE_ID to a ready lecture UUID on localhost");
}
if (!Number.isInteger(clients) || clients < 1 || clients > 32 || !Number.isFinite(p95) || p95 <= 0) {
  throw new Error("Use 1–32 CLIENTS and a positive P95_MS");
}

const questions = JSON.parse(open("../../evals/datasets/golden-qa/mit-6.0001-lecture-10.json"))
  .questions.filter((q) => q.spans.length > 0 && q.kind !== "structure")
  .map((q) => q.question);

export const options = {
  vus: clients,
  iterations: 3 * questions.length,
  maxDuration: "10m",
  thresholds: {
    checks: ["rate==1"],
    http_req_failed: ["rate==0"],
    http_req_duration: [`p(95)<${p95}`],
    iterations: [`count==${3 * questions.length}`],
  },
  summaryTrendStats: ["med", "p(95)", "p(99)", "max"],
};

export default function () {
  const question = questions[exec.scenario.iterationInTest % questions.length];
  const response = http.get(
    `http://127.0.0.1:8000/v1/search?mode=hybrid&lecture_id=${id}&q=${encodeURIComponent(question)}`,
    { redirects: 0, timeout: "90s", tags: { name: "hybrid search" } },
  );
  check(response, {
    "returned hits": (r) => {
      if (r.status !== 200) return false;
      try {
        const hits = r.json("hits");
        return Array.isArray(hits) && hits.length > 0;
      } catch {
        return false;
      }
    },
  });
}
