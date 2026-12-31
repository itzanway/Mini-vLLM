import { useEffect, useState } from "react";
import { fetchStats } from "./api.js";
import EnginePanel, { HISTORY } from "./components/EnginePanel.jsx";
import Playground from "./components/Playground.jsx";

const EMPTY_HISTORY = { tps: [], running: [], waiting: [] };
const push = (list, value) => [...list.slice(-(HISTORY - 1)), value];

function useEngineStats() {
  const [stats, setStats] = useState(null);
  const [history, setHistory] = useState(EMPTY_HISTORY);

  useEffect(() => {
    let cancelled = false;
    const poll = async () => {
      try {
        const s = await fetchStats();
        if (cancelled) return;
        setStats(s);
        setHistory(h => ({
          tps: push(h.tps, s.generation_tokens_per_second),
          running: push(h.running, s.num_requests_running),
          waiting: push(h.waiting, s.num_requests_waiting),
        }));
      } catch {
        if (!cancelled) setStats(null);
      }
    };
    poll();
    const id = setInterval(poll, 1000);
    return () => { cancelled = true; clearInterval(id); };
  }, []);

  return { stats, history };
}

function useTheme() {
  const [theme, setTheme] = useState(() => {
    const forced = new URLSearchParams(window.location.search).get("theme");
    if (forced === "light" || forced === "dark") return forced;
    return localStorage.getItem("theme")
      ?? (window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  const toggle = () =>
    setTheme(t => {
      const next = t === "dark" ? "light" : "dark";
      localStorage.setItem("theme", next);
      return next;
    });
  return [theme, toggle];
}

export default function App() {
  const { stats, history } = useEngineStats();
  const [theme, toggleTheme] = useTheme();

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true">
            <rect x="3" y="3" width="7" height="7" rx="1.5" fill="var(--series-1)" />
            <rect x="14" y="3" width="7" height="7" rx="1.5" fill="var(--series-1)" opacity="0.55" />
            <rect x="3" y="14" width="7" height="7" rx="1.5" fill="var(--series-1)" opacity="0.55" />
            <rect x="14" y="14" width="7" height="7" rx="1.5" fill="var(--series-1)" opacity="0.25" />
          </svg>
          <span>mini-vLLM</span>
        </div>
        <div className="topbar-right">
          {stats && <span className="model-tag" title="Served model">{stats.model}<i>{stats.device}</i></span>}
          <span className={`status ${stats ? "ok" : "down"}`}>
            <span className="status-dot" aria-hidden="true" />
            {stats ? "Online" : "Offline"}
          </span>
          <button className="btn btn-quiet" onClick={toggleTheme} aria-label="Switch colour theme">
            {theme === "dark" ? "Light" : "Dark"}<span className="wide"> theme</span>
          </button>
        </div>
      </header>
      <main className="layout">
        <Playground stats={stats} />
        <EnginePanel stats={stats} history={history} />
      </main>
    </div>
  );
}
