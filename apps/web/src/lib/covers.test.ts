import { afterEach, describe, expect, it, vi } from "vitest";

describe("requestCover", () => {
  afterEach(() => vi.unstubAllGlobals());

  async function setup() {
    const fetch = vi.fn(async (request: Request) => {
      const url = new URL(request.url);
      expect(url.pathname).toBe("/v1/lectures/covers");
      const ids = url.searchParams.getAll("lecture_id");
      const urls = Object.fromEntries(ids.filter((id) => id !== "gone").map((id) => [id, "/" + id]));
      return Response.json({ urls, expires_in_s: 90 });
    });
    vi.stubGlobal("fetch", fetch);
    vi.resetModules();
    const { requestCover } = await import("./covers");
    const load = (id: string) => requestCover(id, new AbortController().signal);
    const batches = () => fetch.mock.calls.map(([request]) => new URL(request.url).searchParams.getAll("lecture_id"));
    return { requestCover, load, batches, fetch };
  }

  it("signs each distinct ID once, matches by ID and allows unavailable cards", async () => {
    const { load, batches } = await setup();
    const results = await Promise.all(["a", "gone", "b", "a"].map(load));
    expect(batches()).toEqual([["a", "gone", "b"]]);
    expect(results.map((cover) => cover.url)).toEqual(["/a", null, "/b", "/a"]);
    expect(results[0]?.expiresInS).toBe(90);
  });

  it("skips cancelled cards and splits large groups at the API limit", async () => {
    const { requestCover, load, batches } = await setup();
    const controller = new AbortController();
    const cancelled = requestCover("cancelled", controller.signal);
    controller.abort();
    const ids = Array.from({ length: 101 }, (_, i) => String(i));
    const results = Promise.all(ids.map(load));
    await expect(cancelled).rejects.toMatchObject({ name: "AbortError" });
    expect(await results).toHaveLength(101);
    expect(batches()).toEqual([ids.slice(0, 100), ["100"]]);
  });

  it("propagates errors to each query and starts a fresh request on retry", async () => {
    const { fetch, load, batches } = await setup();
    fetch.mockResolvedValueOnce(Response.json({ detail: "Unavailable" }, { status: 503 }));
    const errors = await Promise.allSettled([load("a"), load("b")]);
    for (const error of errors) expect(error).toMatchObject({ status: "rejected", reason: { status: 503 } });
    await expect(load("b")).resolves.toMatchObject({ url: "/b" });
    expect(batches()).toEqual([["a", "b"], ["b"]]);
  });
});
