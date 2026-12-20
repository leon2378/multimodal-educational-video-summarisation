import { api, unwrap } from "./api";

type Cover = { url: string | null; expiresInS: number };
type Card = {
  id: string;
  signal: AbortSignal;
  resolve: (cover: Cover) => void;
  reject: (error: unknown) => void;
};

const MAX_COVERS = 100;
let pending: Card[] = [];

/** Group cards entering the viewport together. Only the pending requests are shared.
 * TanStack Query caches each result under its own lecture key. */
export function requestCover(id: string, signal: AbortSignal): Promise<Cover> {
  return new Promise((resolve, reject) => {
    if (!pending.length) setTimeout(flush, 0);
    pending.push({ id, signal, resolve, reject });
  });
}

function flush() {
  const cards = pending;
  pending = [];
  const active = cards.filter(({ signal, reject }) => {
    if (signal.aborted) reject(signal.reason);
    return !signal.aborted;
  });
  for (let i = 0; i < active.length; i += MAX_COVERS) {
    void load(active.slice(i, i + MAX_COVERS));
  }
}

async function load(cards: Card[]) {
  const ids = [...new Set(cards.map((card) => card.id))];
  try {
    // Cancelling one query must not cancel the other cards' request.
    const { urls, expires_in_s } = unwrap(
      await api.GET("/v1/lectures/covers", { params: { query: { lecture_id: ids } } }),
    );
    for (const card of cards) {
      card.resolve({ url: urls[card.id] ?? null, expiresInS: expires_in_s });
    }
  } catch (error) {
    for (const card of cards) card.reject(error);
  }
}
