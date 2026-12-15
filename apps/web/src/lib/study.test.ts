import { expect, it } from "vitest";

import { anki, deckKey, schedule, sharedConcepts } from "./study";

it("schedules missed cards sooner and caps remembered intervals", () => {
  const first = schedule(undefined, true, 0);
  expect(first.due).toBe(86_400_000);
  expect(schedule(first, false, 100)).toEqual({ days: 0, due: 600100 });
  expect(schedule(first, true, 0).days).toBe(2);
  expect(schedule({ days: 64, due: 0 }, true, 0).days).toBe(90);
  expect(deckKey(["A"])).not.toBe(deckKey(["B"]));
});

it("keeps each question or concept on one two-field Anki row", () => {
  const data = anki({
    chapters: [], formulas: [], tldr: "",
    concepts: [{ term: "A\tB", definition: "C\nD", at_s: 0 }],
    quiz: [{ question: "Why?", answer: "A < B", at_s: 30 }],
  });
  expect(data).toBe("#separator:tab\n#html:false\nA B\tC D\nWhy?\tA < B\n");
});

it("connects exact concept names once per lecture and preserves timestamps", () => {
  const concept = { term: "Big O", definition: "Growth", at_s: 12 };
  const first = { id: "a", title: "One", concepts: [concept, concept] };
  expect(sharedConcepts([first])).toEqual([]);
  const second = { id: "b", title: "Two", concepts: [{ ...concept, term: "big  O", at_s: 7 }] };
  expect(sharedConcepts([first, second])[0]?.links.map((link) => link.time)).toEqual([12, 7]);
});
