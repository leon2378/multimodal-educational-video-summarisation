// Read slide text only. Never execute embedded content or load remote relationships.
const limit = 24 * 1024 * 1024;
const decoder = new TextDecoder();

async function inflate(compressed: Uint8Array<ArrayBuffer>, method: number, expected: number) {
  if (method === 0 && compressed.length === expected) return decoder.decode(compressed);
  if (method !== 8) throw new Error("Unsupported compression");
  const reader = new Blob([compressed]).stream().pipeThrough(new DecompressionStream("deflate-raw")).getReader();
  const output = new Uint8Array(expected);
  let position = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      output.set(value, position);
      position += value.length;
    }
  } finally {
    await reader.cancel();
  }
  if (position !== expected) throw new Error("Incomplete slide");
  return decoder.decode(output);
}

export async function slideTexts(file: Blob): Promise<string[]> {
  if (file.size > limit) throw new Error("Presentation too large");
  const buffer = await file.arrayBuffer();
  const data = new DataView(buffer);
  const word = (offset: number) => data.getUint16(offset, true);
  const dword = (offset: number) => data.getUint32(offset, true);
  let end = data.byteLength - 22;
  const low = Math.max(0, end - 65535);
  while (end >= low && dword(end) !== 0x06054b50) end--;
  if (end < low) throw new Error("Not a PPTX");
  let cursor = dword(end + 16);
  let budget = limit;
  const slides: { number: number; text: string }[] = [];
  for (let count = word(end + 10); count > 0; count--) {
    if (dword(cursor) !== 0x02014b50) throw new Error("Missing directory entry");
    const offset = dword(cursor + 42);
    const method = word(cursor + 10);
    const size = dword(cursor + 20);
    const expected = dword(cursor + 24);
    const name = decoder.decode(new Uint8Array(buffer, cursor + 46, word(cursor + 28)));
    cursor += 46 + word(cursor + 28) + word(cursor + 30) + word(cursor + 32);
    const match = /^ppt\/slides\/slide(\d+)\.xml$/.exec(name);
    if (!match) continue;
    budget -= size + expected;
    if (budget < 0 || slides.length >= 300 || dword(offset) !== 0x04034b50) throw new Error("Invalid deck");
    const start = offset + 30 + word(offset + 26) + word(offset + 28);
    const xml = await inflate(new Uint8Array(buffer, start, size), method, expected);
    if (/<!DOCTYPE/i.test(xml)) throw new Error("External definitions unsupported");
    const doc = new DOMParser().parseFromString(xml, "application/xml");
    if (doc.querySelector("parsererror")) throw new Error("Malformed slide");
    const lines = [...doc.getElementsByTagNameNS("*", "p")].map((p) =>
      [...p.getElementsByTagNameNS("*", "t")].map((t) => t.textContent).join(""),
    );
    slides.push({ number: Number(match[1]), text: lines.filter(Boolean).join("\n") });
  }
  if (!slides.length) throw new Error("No slides");
  return slides.sort((a, b) => a.number - b.number).map((slide) => slide.text);
}
