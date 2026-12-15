import type { StudyNotes } from "./api";

export interface Review {
  due: number;
  days: number;
}

export function schedule(previous: Review | undefined, remembered: boolean, now: number): Review {
  if (!remembered) return { days: 0, due: now + 10 * 60_000 };
  const days = Math.min(90, Math.max(1, (previous?.days ?? 0) * 2));
  return { days, due: now + days * 86_400_000 };
}

// Keep progress separate for revised decks without writing lecture text to local storage.
export function deckKey(items: unknown): string {
  let hash = 2166136261;
  for (const c of JSON.stringify(items)) hash = Math.imul(hash ^ c.charCodeAt(0), 16777619);
  return (hash >>> 0).toString(36);
}

export function cards(notes: StudyNotes) {
  return [
    ...notes.concepts.map((c) => ({ front: c.term, back: c.definition, time: c.at_s })),
    ...notes.quiz.map((q) => ({ front: q.question, back: q.answer, time: q.at_s })),
  ];
}

export function anki(notes: StudyNotes): string {
  const cell = (text: string) => text.replace(/[\t\r\n]+/g, " ").trim();
  const rows = cards(notes).map(({ front, back }) => [cell(front), cell(back)].join("\t"));
  return ["#separator:tab", "#html:false", ...rows, ""].join("\n");
}

export interface LectureConcepts {
  id: string;
  title: string;
  concepts: StudyNotes["concepts"];
}

export function sharedConcepts(lectures: LectureConcepts[]) {
  type Destination = { id: string; title: string; time: number };
  const byTerm = new Map<string, { term: string; links: Destination[] }>();
  for (const { id, title, concepts } of lectures) {
    const seen = new Set<string>();
    for (const concept of concepts) {
      const key = concept.term.normalize("NFKC").toLowerCase().trim().replace(/\s+/g, " ");
      if (!key || seen.has(key)) continue;
      seen.add(key);
      const entry = byTerm.get(key) ?? { term: concept.term, links: [] };
      entry.links.push({ id, title, time: concept.at_s });
      byTerm.set(key, entry);
    }
  }
  return [...byTerm.values()]
    .filter(({ links }) => links.length > 1)
    .sort((a, b) => b.links.length - a.links.length || a.term.localeCompare(b.term));
}
