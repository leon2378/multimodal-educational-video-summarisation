"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { Button } from "@/components/ui/button";
import { api, type Lecture, type StudyNotes, unwrap } from "@/lib/api";
import { lectureHref } from "@/lib/scope";
import { cards, type LectureConcepts, type Review, schedule, sharedConcepts } from "@/lib/study";
import { formatTime } from "@/lib/timeline";

import { TimeChip, useStoredState } from "./common";

export function Flashcards({ deck, notes, onSeek }: {
  deck: string;
  notes: StudyNotes;
  onSeek: (seconds: number) => void;
}) {
  const [progress, store] = useStoredState<Record<number, Review>>("review:" + deck, {});
  const [revealed, reveal] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 30_000);
    return () => clearInterval(timer);
  }, []);
  const items = cards(notes);
  const due = items.map((card, index) => ({ ...card, index }))
    .filter(({ index }) => (progress[index]?.due ?? 0) <= now);
  const card = due[0];
  if (!items.length) return null;

  function rate(index: number, remembered: boolean) {
    const time = Date.now();
    store({ ...progress, [index]: schedule(progress[index], remembered, time) });
    setNow(time);
    reveal(false);
  }

  return (
    <details className="mx-5 mt-5 rounded-xl border bg-brand-soft/50 p-4">
      <summary className="cursor-pointer text-sm font-semibold">Flashcards · {due.length} due</summary>
      {card ? (
        <div className="mt-3 grid gap-3 text-sm" aria-live="polite">
          <p className="font-medium">{card.front}</p>
          {revealed ? <>
            <p>{card.back} <TimeChip seconds={card.time} onSeek={onSeek} /></p>
            <div className="flex flex-wrap gap-2">
              <Button size="sm" variant="outline" onClick={() => rate(card.index, false)}>Again in 10 min</Button>
              <Button size="sm" onClick={() => rate(card.index, true)}>Remembered</Button>
            </div>
          </> : <Button size="sm" variant="outline" onClick={() => reveal(true)}>Reveal card</Button>}
        </div>
      ) : (
        <p className="mt-2 text-sm" role="status">
          Next review {new Date(Math.min(...items.map((_, i) => progress[i]?.due ?? now))).toLocaleString()}
        </p>
      )}
      <p className="mt-3 text-xs text-muted-foreground">Progress is saved in this browser.</p>
    </details>
  );
}

/** Only fetch notes when requested. Three readers bound the work for a large course. */
export function ConceptMap({ lectures }: { lectures: Pick<Lecture, "id" | "title" | "status">[] }) {
  const [open, setOpen] = useState(false);
  const [graph, setGraph] = useState<ReturnType<typeof sharedConcepts>>();
  const [missing, setMissing] = useState(0);
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    const { signal } = controller;
    const pending = lectures.filter((item) => item.status === "ready").entries();
    const results: LectureConcepts[] = [];
    let failed = 0;
    setGraph(undefined);
    setMissing(0);
    async function reader() {
      for (const [index, lecture] of pending) {
        if (signal.aborted) return;
        try {
          const { notes } = unwrap(await api.GET("/v1/lectures/{lecture_id}/notes", {
            params: { path: { lecture_id: lecture.id } }, signal,
          }));
          results[index] = { id: lecture.id, title: lecture.title, concepts: notes.concepts };
        } catch {
          failed++;
        }
      }
    }
    void Promise.all([reader(), reader(), reader()]).then(() => {
      if (!signal.aborted) {
        setGraph(sharedConcepts(results.filter(Boolean)));
        setMissing(failed);
      }
    });
    return () => controller.abort();
  }, [lectures, open]);

  return (
    <details className="rounded-xl border bg-card p-4" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary className="cursor-pointer font-medium">Concepts shared across lectures</summary>
      {open && <div className="mt-3 grid gap-4 text-sm" aria-live="polite">
        {!graph && <p>Connecting lecture notes…</p>}
        {missing > 0 && <p>{missing} lectures could not be read.</p>}
        {graph?.length === 0 && <p>No shared terms in the available notes.</p>}
        {graph?.map(({ term, links }) => (
          <div key={term} className="grid gap-2">
            <strong>{term}</strong>
            <ul className="ml-2 grid gap-2 border-l-2 pl-4">
              {links.map((link) => <li key={link.id}>
                <Link className="text-brand-ink hover:underline" href={lectureHref(link.id, link.time)}>
                  {link.title} · {formatTime(link.time)}
                </Link>
              </li>)}
            </ul>
          </div>
        ))}
      </div>}
    </details>
  );
}
