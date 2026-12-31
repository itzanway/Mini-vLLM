import { useEffect, useRef, useState } from "react";
import { streamCompletion } from "../api.js";

const DEFAULTS = { max_tokens: 128, temperature: 0.8, top_p: 0.95 };

const SUGGESTIONS = {
  chat: ["Explain continuous batching in two sentences.", "Write a haiku about GPUs.", "What is a KV cache?"],
  text: ["The future of AI inference is", "Once upon a time, in a data center far away,", "Continuous batching works by"],
};

function Slider({ label, value, min, max, step, onChange }) {
  return (
    <label className="param">
      <span className="param-label">{label}<b>{value}</b></span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={e => onChange(Number(e.target.value))} />
    </label>
  );
}

function ResponseMeta({ meta }) {
  if (!meta) return null;
  const parts = [];
  const tokens = meta.usage?.completion_tokens;
  if (tokens != null) parts.push(`${tokens} tokens`);
  if (meta.ttftMs != null) parts.push(`first token ${Math.round(meta.ttftMs)} ms`);
  if (tokens > 1 && meta.ttftMs != null && meta.totalMs > meta.ttftMs) {
    parts.push(`${((tokens - 1) / ((meta.totalMs - meta.ttftMs) / 1000)).toFixed(1)} tokens/s`);
  }
  const cached = meta.usage?.prompt_tokens_details?.cached_tokens;
  if (cached) parts.push(`${cached} of ${meta.usage.prompt_tokens} prompt tokens from prefix cache`);
  const reason = { stop: "finished", length: "hit token limit", stopped: "stopped" }[meta.finishReason];
  if (reason) parts.push(reason);
  return <div className="msg-meta">{parts.join(" · ")}</div>;
}

export default function Playground({ stats }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [params, setParams] = useState(DEFAULTS);
  const [streaming, setStreaming] = useState(false);
  const [showParams, setShowParams] = useState(false);
  const abortRef = useRef(null);
  const scrollRef = useRef(null);
  const inputRef = useRef(null);

  const online = Boolean(stats);
  const chat = stats?.chat ?? false;

  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

  const patchLast = patch =>
    setMessages(m => {
      const next = [...m];
      const last = next[next.length - 1];
      next[next.length - 1] = { ...last, ...(typeof patch === "function" ? patch(last) : patch) };
      return next;
    });

  const send = async text => {
    const prompt = (text ?? input).trim();
    if (!prompt || streaming || !online) return;
    setInput("");
    setStreaming(true);

    const turns = [...messages.filter(m => !m.error), { role: "user", text: prompt }];
    setMessages([...messages, { role: "user", text: prompt }, { role: "assistant", text: "", pending: true }]);

    const controller = new AbortController();
    abortRef.current = controller;
    const started = performance.now();
    let ttftMs = null;
    try {
      const meta = await streamCompletion({
        ...(chat
          ? { messages: turns.map(m => ({ role: m.role, content: m.text })) }
          : { prompt }),
        params,
        signal: controller.signal,
        onText: delta => {
          if (ttftMs === null) ttftMs = performance.now() - started;
          patchLast(last => ({ text: last.text + delta }));
        },
      });
      patchLast({ pending: false, meta });
    } catch (err) {
      if (controller.signal.aborted) {
        // The server aborts the request and frees its KV blocks on disconnect.
        patchLast({ pending: false, meta: { finishReason: "stopped", ttftMs, totalMs: performance.now() - started } });
      } else {
        patchLast({ pending: false, error: true, text: err.message || "Request failed." });
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
      inputRef.current?.focus();
    }
  };

  const onKeyDown = e => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  };

  return (
    <section className="playground">
      <header className="pg-head">
        <div>
          <h1>Playground</h1>
          <p>
            {!online
              ? "Not connected."
              : chat
                ? "Chat with the model through its chat template."
                : "This is a plain language model: it continues the text you give it."}
          </p>
        </div>
        <div className="pg-actions">
          <button className="btn" aria-expanded={showParams} onClick={() => setShowParams(v => !v)}>
            Sampling
          </button>
          <button className="btn" onClick={() => setMessages([])} disabled={streaming || messages.length === 0}>
            Clear
          </button>
        </div>
      </header>

      {showParams && (
        <div className="params">
          <Slider label="Max tokens" value={params.max_tokens} min={16} max={512} step={16}
            onChange={v => setParams(p => ({ ...p, max_tokens: v }))} />
          <Slider label="Temperature" value={params.temperature} min={0} max={2} step={0.1}
            onChange={v => setParams(p => ({ ...p, temperature: v }))} />
          <Slider label="Top-p" value={params.top_p} min={0.05} max={1} step={0.05}
            onChange={v => setParams(p => ({ ...p, top_p: v }))} />
          <button className="btn btn-quiet" onClick={() => setParams(DEFAULTS)}>Reset</button>
        </div>
      )}

      <div className="pg-scroll" ref={scrollRef}>
        {messages.length === 0 ? (
          <div className="pg-empty">
            <h2>{online ? stats.model : "mini-vLLM"}</h2>
            <p>
              {online
                ? "Send a prompt and watch the engine panel: your request joins the running batch on the next step."
                : "Start the server to begin."}
            </p>
            {online && (
              <div className="suggestions">
                {SUGGESTIONS[chat ? "chat" : "text"].map(s => (
                  <button key={s} className="chip" onClick={() => send(s)}>{s}</button>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="thread">
            {messages.map((m, i) => (
              <article key={i} className={`msg msg-${m.role}${m.error ? " msg-error" : ""}`}>
                <div className="msg-role">{m.role === "user" ? "You" : m.error ? "Error" : "Model"}</div>
                <div className="msg-body">
                  {m.text}
                  {m.pending && <span className="caret" aria-hidden="true" />}
                  {m.pending && !m.text && <span className="msg-wait">waiting for a batch slot…</span>}
                </div>
                <ResponseMeta meta={m.meta} />
              </article>
            ))}
          </div>
        )}
      </div>

      <form className="composer" onSubmit={e => { e.preventDefault(); send(); }}>
        <textarea
          ref={inputRef}
          rows={2}
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder={chat ? "Message the model…" : "Write the beginning of a text…"}
          aria-label="Prompt"
          disabled={!online}
        />
        <div className="composer-row">
          <span className="hint">Enter to send · Shift+Enter for a new line</span>
          {streaming ? (
            <button type="button" className="btn btn-danger" onClick={() => abortRef.current?.abort()}>Stop</button>
          ) : (
            <button type="submit" className="btn btn-primary" disabled={!online || !input.trim()}>Send</button>
          )}
        </div>
      </form>
    </section>
  );
}
