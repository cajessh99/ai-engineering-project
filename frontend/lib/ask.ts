// Client for the FastAPI backend's POST /ask endpoint, in its streaming mode.

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

// Must match the limits in main.py.
export const MAX_QUESTION_CHARS = 4000;
const MAX_HISTORY_TURNS = 100;
const MAX_HISTORY_CHARS = 400_000;

export type Turn = { role: "user" | "assistant"; content: string };

/** What an answer used, sent by the backend with the `done` event. */
export type AnswerStats = {
  model: string;
  tokens_used: number;
  usage: {
    input_tokens: number;
    output_tokens: number;
    cache_creation_input_tokens: number;
    cache_read_input_tokens: number;
  };
  latency_ms: number;
  /** Estimated US dollars; null if the backend doesn't know the model's price. */
  cost_usd: number | null;
};

export type AskEvent =
  | { type: "text"; text: string }
  | ({ type: "done" } & AnswerStats)
  | { type: "error"; message: string };

/** Keep the newest exchanges that fit the backend's history limits. */
export function fitHistory(turns: Turn[]): Turn[] {
  const fitted: Turn[] = [];
  let chars = 0;
  // Walk back one user/assistant pair at a time so roles keep alternating.
  for (let i = turns.length - 2; i >= 0; i -= 2) {
    const pairChars = turns[i].content.length + turns[i + 1].content.length;
    if (fitted.length + 2 > MAX_HISTORY_TURNS || chars + pairChars > MAX_HISTORY_CHARS) break;
    fitted.unshift(turns[i], turns[i + 1]);
    chars += pairChars;
  }
  return fitted;
}

async function errorMessage(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail) && body.detail[0]?.msg) return body.detail[0].msg;
  } catch {
    // Not JSON; fall through to the status line.
  }
  return `The server returned an error (${res.status}).`;
}

/**
 * Ask a question and yield the answer as it streams in. The last event is
 * `done` or `error`; if the stream ends without either, the connection dropped.
 * Aborting `signal` stops the request (the fetch rejects with an AbortError).
 */
export async function* ask(
  question: string,
  history: Turn[],
  signal: AbortSignal,
): AsyncGenerator<AskEvent> {
  const res = await fetch(`${API_URL}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history, stream: true }),
    signal,
  });
  if (!res.ok || !res.body) {
    yield { type: "error", message: await errorMessage(res) };
    return;
  }

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) return;
      buffer += value;
      let end: number;
      while ((end = buffer.indexOf("\n\n")) !== -1) {
        const raw = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        for (const line of raw.split("\n")) {
          if (line.startsWith("data: ")) yield JSON.parse(line.slice(6)) as AskEvent;
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}
