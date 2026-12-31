import { useState, useEffect, useRef, useCallback } from "react";

const API_BASE = import.meta.env.VITE_API_URL || "";

function Sparkline({ data, color, height = 40 }) {
  if (!data || data.length < 2) return <div style={{ height }} />;
  const max = Math.max(...data, 1);
  const pts = data.map((v, i) => {
    const x = (i / (data.length - 1)) * 100;
    const y = height - (v / max) * (height - 4) - 2;
    return `${x},${y}`;
  }).join(" ");
  return (
    <svg width="100%" height={height} viewBox={`0 0 100 ${height}`} preserveAspectRatio="none">
      <polyline points={pts} fill="none" stroke={color} strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function Gauge({ pct, color, label, value }) {
  const r = 36, circ = 2 * Math.PI * r, dash = (pct / 100) * circ;
  return (
    <div className="gauge-wrap">
      <svg width="88" height="88" viewBox="0 0 88 88">
        <circle cx="44" cy="44" r={r} fill="none" stroke="rgba(255,255,255,0.06)" strokeWidth="6" />
        <circle cx="44" cy="44" r={r} fill="none" stroke={color} strokeWidth="6"
          strokeDasharray={`${dash} ${circ}`} strokeLinecap="round"
          transform="rotate(-90 44 44)" style={{ transition: "stroke-dasharray 0.4s ease" }} />
        <text x="44" y="48" textAnchor="middle" fill="white" fontSize="11" fontWeight="700">{pct}%</text>
      </svg>
      <div className="gauge-label">{label}</div>
      <div className="gauge-value">{value}</div>
    </div>
  );
}

function StatCard({ title, value, unit, spark, accent }) {
  return (
    <div className="stat-card" style={{ "--accent": accent }}>
      <div className="stat-title">{title}</div>
      <div className="stat-value">{value}{unit && <span className="stat-unit"> {unit}</span>}</div>
      {spark && <Sparkline data={spark} color={accent} />}
    </div>
  );
}

function ChatMessage({ role, text, streaming, error }) {
  return (
    <div className={`msg msg-${role}${error ? " msg-error" : ""}`}>
      <div className="msg-tag">{role === "user" ? "YOU" : "MODEL"}</div>
      <div className="msg-text">{text}{streaming && <span className="cursor">▌</span>}</div>
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [stats, setStats] = useState(null);
  const [history, setHistory] = useState({ tps: [], queue: [], batch: [], mem: [] });
  const chatEndRef = useRef(null);

  useEffect(() => {
    const poll = async () => {
      try {
        const res = await fetch(`${API_BASE}/stats`);
        if (!res.ok) return;
        const s = await res.json();
        setStats(s);
        setHistory(h => ({
          tps:   [...h.tps.slice(-40),   s.generation_tokens_per_second],
          queue: [...h.queue.slice(-40),  s.num_requests_waiting],
          batch: [...h.batch.slice(-40),  s.num_requests_running],
          mem:   [...h.mem.slice(-40),    s.kv_cache_usage_pct],
        }));
      } catch (_) {
        setStats(null);
      }
    };
    poll();
    const id = setInterval(poll, 1000);
    return () => clearInterval(id);
  }, []);

  useEffect(() => { chatEndRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);

  const submit = useCallback(async () => {
    const prompt = input.trim();
    if (!prompt || streaming) return;
    setInput(""); setStreaming(true);
    const convo = [...messages.filter(m => !m.error), { role: "user", text: prompt }];
    setMessages([...messages, { role: "user", text: prompt }, { role: "model", text: "", streaming: true }]);

    const finish = patch => setMessages(m => {
      const u = [...m];
      u[u.length - 1] = { ...u[u.length - 1], streaming: false, ...patch };
      return u;
    });

    // Chat models get the whole conversation through their chat template;
    // plain language models (GPT-2) just continue the prompt.
    const chat = stats?.chat ?? false;
    const sampling = { max_tokens: 256, temperature: 0.8, top_p: 0.9, stream: true };
    const body = chat
      ? { ...sampling, messages: convo.map(m => ({ role: m.role === "user" ? "user" : "assistant", content: m.text })) }
      : { ...sampling, prompt };

    try {
      const res = await fetch(`${API_BASE}/v1/${chat ? "chat/completions" : "completions"}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => null);
        finish({ text: `Error ${res.status}: ${err?.error?.message ?? res.statusText}`, error: true });
        return;
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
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
          if (payload.error) { finish({ text: `Error: ${payload.error.message}`, error: true }); continue; }
          const choice = payload.choices?.[0];
          const text = chat ? choice?.delta?.content : choice?.text;
          if (text) {
            setMessages(m => {
              const u = [...m], last = u[u.length - 1];
              u[u.length - 1] = { ...last, text: last.text + text };
              return u;
            });
          }
        }
      }
      finish({});
    } catch {
      finish({ text: "Connection error — is the backend running?", error: true });
    } finally { setStreaming(false); }
  }, [input, streaming, messages, stats]);

  const handleKey = e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); } };
  const fmtBytes = b => b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)} GB` : `${Math.round(b / 2 ** 20)} MB`;
  const slots = stats?.max_num_seqs ?? 8;

  return (
    <div className="root">
      <header className="header">
        <div className="header-logo">
          <span className="logo-icon">⚡</span>
          <span className="logo-text">mini<b>vLLM</b></span>
        </div>
        <div className="header-badge">
          <span className={`badge-dot ${stats ? "online" : "offline"}`} />
          {stats ? `${stats.model} · ${stats.device}` : "Connecting…"}
        </div>
      </header>
      <main className="main-layout">
        <section className="chat-panel">
          <div className="chat-messages">
            {messages.length === 0 && (
              <div className="chat-empty">
                <div className="empty-icon">🧠</div>
                <div className="empty-title">Custom Inference Engine</div>
                <div className="empty-sub">
                  {stats ? stats.model : "The model"} served with continuous batching and a paged KV cache.<br />
                  {stats && !stats.chat ? "This is a plain language model: it continues your text." : "Type a prompt to begin."}
                </div>
              </div>
            )}
            {messages.map((m, i) => <ChatMessage key={i} role={m.role} text={m.text} streaming={m.streaming} error={m.error} />)}
            <div ref={chatEndRef} />
          </div>
          <div className="chat-input-row">
            <textarea className="chat-input" rows={2} value={input}
              onChange={e => setInput(e.target.value)} onKeyDown={handleKey}
              placeholder="Shift+Enter for newline · Enter to send" disabled={streaming} />
            <button className={`send-btn ${streaming ? "sending" : ""}`}
              onClick={submit} disabled={streaming || !input.trim()}>
              {streaming ? "⏳" : "▶"}
            </button>
          </div>
        </section>
        <aside className="dashboard">
          <div className="dash-title"><span>◈</span> Engine Internals</div>
          {stats && (
            <div className="gauge-row">
              <Gauge pct={stats.kv_cache_usage_pct} color="#4ade80" label="KV cache"
                value={`${stats.kv_cache_blocks} blocks × ${stats.kv_cache_block_size} tok · ${fmtBytes(stats.kv_cache_bytes)}`} />
              <Gauge pct={stats.prefix_cache_hit_rate_pct} color="#a78bfa" label="Prefix cache hits"
                value={stats.prefix_cache_enabled ? `${stats.prefix_cache_blocks} blocks cached` : "disabled"} />
            </div>
          )}
          <div className="stat-grid">
            <StatCard title="Tokens / sec" value={stats?.generation_tokens_per_second ?? "—"} spark={history.tps} accent="#60a5fa" />
            <StatCard title="Waiting" value={stats?.num_requests_waiting ?? "—"} unit="req" spark={history.queue} accent="#f472b6" />
            <StatCard title="Running" value={stats?.num_requests_running ?? "—"} unit="req" spark={history.batch} accent="#fb923c" />
            <StatCard title="Total tokens" value={stats?.generation_tokens_total?.toLocaleString() ?? "—"} accent="#a78bfa" />
            <StatCard title="Mean TTFT" value={stats ? Math.round(stats.mean_time_to_first_token_s * 1000) : "—"} unit="ms" accent="#4ade80" />
            <StatCard title="Preemptions" value={stats?.num_preemptions ?? "—"} accent="#f87171" />
          </div>
          <div className="dash-explainer">
            <div className="explainer-title">Continuous Batching</div>
            <div className="explainer-body">
              {Array.from({ length: slots }).map((_, i) => {
                const active = i < (stats?.num_requests_running ?? 0);
                return <div key={i} className={`slot ${active ? "slot-active" : "slot-idle"}`}>{active ? "▶" : "·"}</div>;
              })}
            </div>
            <p className="explainer-desc">
              Each slot is one sequence in the running batch (<code>--max-num-seqs</code>). When a sequence finishes, the next waiting request takes its slot on the very next step.
            </p>
          </div>
          {stats && (
            <div className="uptime">
              ⏱ Uptime {Math.floor(stats.uptime_seconds / 60)}m {Math.round(stats.uptime_seconds % 60)}s
            </div>
          )}
        </aside>
      </main>
    </div>
  );
}