import { useRef, useState } from "react";
import { streamBurst } from "../api.js";
import TimeChart from "./TimeChart.jsx";

const HISTORY = 60;

const fmtInt = n => (n ?? 0).toLocaleString("en-US");
const fmtCompact = n =>
  n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e4 ? `${(n / 1e3).toFixed(1)}K` : fmtInt(n);
const fmtBytes = b => (b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)} GB` : `${Math.round(b / 2 ** 20)} MB`);
const fmtUptime = s => {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${m}m` : m ? `${m}m ${Math.floor(s % 60)}s` : `${Math.floor(s)}s`;
};

function Section({ title, aside, children }) {
  return (
    <section className="card">
      <header className="card-head">
        <h2>{title}</h2>
        {aside && <span className="card-aside">{aside}</span>}
      </header>
      {children}
    </section>
  );
}

function Meter({ label, pct, detail }) {
  const clamped = Math.min(Math.max(pct, 0), 100);
  return (
    <div className="meter">
      <div className="meter-head">
        <span>{label}</span>
        <b>{clamped.toFixed(clamped > 0 && clamped < 10 ? 1 : 0)}%</b>
      </div>
      <div className="meter-track" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={clamped}>
        <div className="meter-fill" style={{ width: `${clamped}%` }} />
      </div>
      <div className="meter-detail">{detail}</div>
    </div>
  );
}

function Tile({ label, value, unit, hint }) {
  return (
    <div className="tile" title={hint}>
      <div className="tile-label">{label}</div>
      <div className="tile-value">{value}{unit && <span className="tile-unit"> {unit}</span>}</div>
    </div>
  );
}

const LOAD_PROMPTS = [
  "The history of the steam engine begins",
  "In distributed systems, consensus means",
  "A recipe for a simple tomato soup:",
  "The three most important rules of typography are",
  "Once upon a time, in a data center far away,",
  "The difference between a process and a thread is",
  "Notes from the expedition, day 14:",
  "To understand attention in transformers, first",
];

/** Fires a burst of concurrent requests so batching is visible on the charts. */
function LoadGenerator({ stats }) {
  const [count, setCount] = useState(16);
  const [active, setActive] = useState(0);
  const [error, setError] = useState(null);
  const abortRef = useRef(null);

  const run = async () => {
    const controller = new AbortController();
    abortRef.current = controller;
    setError(null);
    setActive(count);
    try {
      await streamBurst({
        prompts: Array.from({ length: count }, (_, i) => LOAD_PROMPTS[i % LOAD_PROMPTS.length]),
        params: { max_tokens: 64, temperature: 0.8, ignore_eos: true },
        signal: controller.signal,
        onFinish: () => setActive(n => Math.max(n - 1, 0)),
      });
    } catch (err) {
      if (!controller.signal.aborted) setError(err.message);
    } finally {
      abortRef.current = null;
      setActive(0);
    }
  };

  const busy = active > 0;
  return (
    <div className="loadgen">
      <p>
        Send a burst of concurrent requests (64 tokens each) and watch them share the batch:
        {" "}{stats.max_num_seqs} run at once, the rest wait their turn.
      </p>
      {error && <p className="loadgen-error">Burst failed: {error}</p>}
      <div className="loadgen-row">
        <label>
          Requests
          <select value={count} onChange={e => setCount(Number(e.target.value))} disabled={busy}>
            {[4, 8, 16, 32].map(n => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>
        {busy ? (
          <button className="btn" onClick={() => abortRef.current?.abort()}>Cancel ({active} left)</button>
        ) : (
          <button className="btn btn-primary" onClick={run}>Send burst</button>
        )}
      </div>
    </div>
  );
}

export default function EnginePanel({ stats, history }) {
  if (!stats) {
    return (
      <aside className="engine">
        <div className="card empty-card">
          <h2>Engine offline</h2>
          <p>Waiting for the server. Start it with <code>mini-vllm serve gpt2</code>.</p>
        </div>
      </aside>
    );
  }

  const running = stats.num_requests_running;
  const waiting = stats.num_requests_waiting;
  const finished = stats.requests_finished ?? {};
  const completed = (finished.stop ?? 0) + (finished.length ?? 0);
  const slotTokens = stats.kv_cache_blocks * stats.kv_cache_block_size;

  return (
    <aside className="engine">
      <Section title="Throughput" aside={`${stats.generation_tokens_per_second.toFixed(1)} tokens/s`}>
        <TimeChart
          capacity={HISTORY}
          unit="tok/s"
          format={v => (v >= 100 ? Math.round(v) : Number(v.toFixed(1)))}
          ariaLabel="Generated tokens per second over the last minute"
          series={[{ key: "tps", label: "Throughput", color: "var(--series-1)", values: history.tps, area: true }]}
        />
      </Section>

      <Section title="Requests" aside={`${running} running · ${waiting} waiting`}>
        <div className="slots" aria-label={`${running} of ${stats.max_num_seqs} batch slots in use`}>
          {Array.from({ length: stats.max_num_seqs }, (_, i) => (
            <span key={i} className={`slot ${i < running ? "on" : ""}`} />
          ))}
          {waiting > 0 && <span className="slots-queue">+{waiting} queued</span>}
        </div>
        <TimeChart
          capacity={HISTORY}
          ariaLabel="Running and waiting requests over the last minute"
          series={[
            { key: "running", label: "Running", color: "var(--series-1)", values: history.running, step: true },
            { key: "waiting", label: "Waiting", color: "var(--series-2)", values: history.waiting, step: true },
          ]}
        />
      </Section>

      <Section title="KV cache" aside={`${fmtInt(stats.kv_cache_blocks)} blocks × ${stats.kv_cache_block_size} tokens`}>
        <Meter
          label="Blocks in use"
          pct={stats.kv_cache_usage_pct}
          detail={`${fmtInt(slotTokens)} token slots · ${fmtBytes(stats.kv_cache_bytes)}`}
        />
        <Meter
          label="Prefix cache hit rate"
          pct={stats.prefix_cache_enabled ? stats.prefix_cache_hit_rate_pct : 0}
          detail={stats.prefix_cache_enabled
            ? `${fmtInt(stats.prefix_cache_blocks)} blocks reusable by new prompts`
            : "Prefix caching is disabled"}
        />
      </Section>

      <div className="tiles">
        <Tile label="Tokens generated" value={fmtCompact(stats.generation_tokens_total)} hint="Since the server started" />
        <Tile label="Requests completed" value={fmtCompact(completed)} hint={`${finished.abort ?? 0} aborted`} />
        <Tile label="Mean time to first token" value={Math.round(stats.mean_time_to_first_token_s * 1000)} unit="ms" hint="Includes time spent waiting for a batch slot" />
        <Tile label="Preemptions" value={fmtInt(stats.num_preemptions)} hint="Requests evicted because the KV cache was full" />
      </div>

      <Section title="Load generator">
        <LoadGenerator stats={stats} />
      </Section>

      <footer className="engine-foot">
        Context {fmtInt(stats.max_model_len)} tokens · {stats.dtype} · up {fmtUptime(stats.uptime_seconds)}
        {" · "}<a href="/docs" target="_blank" rel="noreferrer">API docs</a>
        {" · "}<a href="/metrics" target="_blank" rel="noreferrer">metrics</a>
      </footer>
    </aside>
  );
}

export { HISTORY };
