// Thin client for the mini-vLLM server. In development Vite proxies these
// paths to the backend; in production the server (or nginx) serves both.
export const API_BASE = import.meta.env.VITE_API_URL || "";

export async function fetchStats(signal) {
  const res = await fetch(`${API_BASE}/stats`, { signal });
  if (!res.ok) throw new Error(`stats: HTTP ${res.status}`);
  return res.json();
}

/**
 * Stream a completion. `messages` selects the chat endpoint, `prompt` the
 * plain completion endpoint. Calls onText(delta) for every piece of text and
 * resolves with { finishReason, usage, ttftMs, totalMs }.
 */
export async function streamCompletion({ messages, prompt, params, signal, onText }) {
  const chat = Array.isArray(messages);
  const started = performance.now();
  const res = await fetch(`${API_BASE}/v1/${chat ? "chat/completions" : "completions"}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ...params,
      ...(chat ? { messages } : { prompt }),
      stream: true,
      stream_options: { include_usage: true },
    }),
    signal,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.error?.message ?? `HTTP ${res.status} ${res.statusText}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let ttftMs = null;
  let finishReason = null;
  let usage = null;

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split("\n\n");
    buffer = events.pop();
    for (const event of events) {
      if (!event.startsWith("data: ")) continue;
      const data = event.slice(6);
      if (data === "[DONE]") continue;
      const payload = JSON.parse(data);
      if (payload.error) throw new Error(payload.error.message);
      if (payload.usage) usage = payload.usage;
      const choice = payload.choices?.[0];
      if (!choice) continue;
      const text = chat ? choice.delta?.content : choice.text;
      if (text) {
        if (ttftMs === null) ttftMs = performance.now() - started;
        onText?.(text);
      }
      if (choice.finish_reason) finishReason = choice.finish_reason;
    }
  }
  return { finishReason, usage, ttftMs, totalMs: performance.now() - started };
}

/**
 * Send many prompts as ONE streaming request (the completions endpoint takes
 * a list). Browsers cap parallel connections per host at about six, so this
 * is the only way to put more requests than that into the engine at once.
 * Calls onFinish() each time one of the prompts completes.
 */
export async function streamBurst({ prompts, params, signal, onFinish }) {
  const res = await fetch(`${API_BASE}/v1/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...params, prompt: prompts, stream: true }),
    signal,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.error?.message ?? `HTTP ${res.status} ${res.statusText}`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split("\n\n");
    buffer = events.pop();
    for (const event of events) {
      if (!event.startsWith("data: ") || event.slice(6) === "[DONE]") continue;
      if (JSON.parse(event.slice(6)).choices?.[0]?.finish_reason) onFinish?.();
    }
  }
}
