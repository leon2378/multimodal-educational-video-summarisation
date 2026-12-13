"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { type StudyNotes } from "@/lib/api";
import { notesToMarkdown } from "@/lib/notes";
import { slideTexts } from "@/lib/presentation";

export function Materials() {
  const [file, setFile] = useState<File>();
  const [pdf, setPDF] = useState("");
  const [slides, setSlides] = useState<string[]>([]);
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    let url = "";
    setPDF("");
    setSlides([]);
    setError("");
    if (!file) return;
    const load = async (source: File) => {
      if (/\.pptx$/i.test(source.name)) {
        const result = await slideTexts(source);
        if (active) setSlides(result);
      } else if ((await source.slice(0, 5).text()) === "%PDF-") {
        if (!active) return;
        url = URL.createObjectURL(source.slice(0, source.size, "application/pdf"));
        setPDF(url);
      } else throw new Error("Unsupported file");
    };
    void load(file).catch(() => {
      if (active) setError("Use a PDF or a smaller, unencrypted PPTX. Export image-heavy slides to PDF.");
    });
    return () => {
      active = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [file]);
  return (
    <details className="rounded-xl border bg-card p-4 text-sm">
      <summary className="cursor-pointer font-medium">Read a PDF or presentation alongside this lecture</summary>
      <p className="mt-2 text-xs text-muted-foreground">
        Files stay in this tab. PowerPoint shows slide text in file order, up to 24 MiB and 300 slides.
      </p>
      <div className="my-3 flex flex-wrap items-center gap-2">
        <label className="cursor-pointer rounded-md border px-3 py-2 font-medium hover:bg-muted">
          Choose document
          <input className="sr-only" type="file" accept=".pdf,.pptx" onChange={(event) => {
            setFile(event.target.files?.[0]);
            event.target.value = "";
          }} />
        </label>
        {file && <><span className="flex-1 truncate">{file.name}</span>
          <Button variant="ghost" size="sm" onClick={() => setFile(undefined)}>Close</Button></>}
      </div>
      {error && <p role="alert">{error}</p>}
      {pdf && <>
        <iframe title="Lecture reference" className="h-[65dvh] w-full rounded-lg" src={pdf} />
        <a className="underline" target="_blank" rel="noopener noreferrer" href={pdf}>Open PDF</a>
      </>}
      {!!slides.length && <ol className="grid max-h-[65dvh] gap-3 overflow-y-auto">
        {slides.map((text, index) => (
          <li key={index} className="rounded-lg border p-4">
            <strong>Slide {index + 1}</strong>
            <p className="mt-2 whitespace-pre-wrap">{text || "No text on this slide."}</p>
          </li>
        ))}
      </ol>}
    </details>
  );
}

interface BrowserTranslator {
  create(config: { sourceLanguage: string; targetLanguage: string; signal: AbortSignal }):
    Promise<{ translate: (text: string) => Promise<string> }>;
}

export function TranslateNotes({ notes, title }: { notes: StudyNotes; title: string }) {
  const blocks = useMemo(() => notesToMarkdown(notes, title).split("\n\n"), [notes, title]);
  return <TranslateText label="notes" blocks={blocks} />;
}

export function TranslateText({ label, blocks, onTranslated }: {
  label: "notes" | "transcript";
  blocks: string[];
  onTranslated?: (lines: string[]) => void;
}) {
  const [source, setSource] = useState("en");
  const [target, setTarget] = useState("es");
  const [result, setResult] = useState("");
  const [busy, setBusy] = useState(false);
  const pending = useRef<AbortController | null>(null);
  useEffect(() => {
    setResult("");
    onTranslated?.([]);
    return () => pending.current?.abort();
  }, [blocks, onTranslated]);

  function reset() {
    setResult("");
    onTranslated?.([]);
  }
  async function translate() {
    const api = (window as Window & { Translator?: BrowserTranslator }).Translator;
    if (!api) {
      setResult("This browser does not offer on-device translation.");
      return;
    }
    reset();
    setBusy(true);
    const controller = new AbortController();
    pending.current = controller;
    try {
      const model = await api.create({ sourceLanguage: source, targetLanguage: target, signal: controller.signal });
      const translated: string[] = [];
      for (const block of blocks) {
        if (controller.signal.aborted) return;
        translated.push(block.trim() ? await model.translate(block) : "");
      }
      if (controller.signal.aborted) return;
      if (onTranslated) {
        onTranslated(translated);
        setResult("Translation shown beneath each original line.");
      } else {
        setResult(translated.join("\n\n"));
      }
    } catch {
      if (!controller.signal.aborted) setResult("Translation unavailable. Check the languages and browser support.");
    } finally {
      controller.abort();
      setBusy(false);
    }
  }
  return (
    <details className="mt-3 text-sm">
      <summary className="cursor-pointer font-medium">Translate {label}</summary>
      <p className="mt-2 text-xs text-muted-foreground">Use language codes such as en, hi, es or fr. Your browser may download a language model.</p>
      <div className="my-3 flex flex-wrap items-end gap-3">
        <label>From <input className="w-14 rounded border bg-background p-1" value={source} disabled={busy}
          maxLength={12} onChange={(e) => { setSource(e.target.value); reset(); }} /></label>
        <label>To <input className="w-14 rounded border bg-background p-1" value={target} disabled={busy}
          maxLength={12} onChange={(e) => { setTarget(e.target.value); reset(); }} /></label>
        {busy ? <Button size="xs" onClick={() => pending.current?.abort()}>Cancel</Button> :
          <Button size="xs" disabled={!source || !target || source === target} onClick={() => void translate()}>Translate</Button>}
        {result && <Button size="xs" variant="ghost" onClick={reset}>Clear</Button>}
      </div>
      <p role="status" className="whitespace-pre-wrap">{busy ? "Translating…" : result}</p>
    </details>
  );
}
