import { useRef, useState } from "react";

const W = 600; // viewBox units; the SVG stretches to its container
const H = 120;

function niceMax(value) {
  if (value <= 0) return 1;
  const pow = 10 ** Math.floor(Math.log10(value));
  const step = [1, 2, 5, 10].find(m => m * pow >= value) * pow;
  return step;
}

/**
 * A small time-series chart: one or two lines over the last `capacity`
 * samples, a shared y-axis starting at zero, and a crosshair tooltip.
 *
 * series: [{ key, label, color, values: number[], area?: boolean, step?: boolean }]
 */
export default function TimeChart({ series, capacity, unit = "", format = v => v, ariaLabel }) {
  const wrapRef = useRef(null);
  const [hover, setHover] = useState(null); // index into the visible window

  const length = Math.max(...series.map(s => s.values.length), 0);
  const yMax = niceMax(Math.max(...series.flatMap(s => s.values), 0));
  // Samples are right-aligned: the newest one sits on the right edge.
  const x = i => ((capacity - length + i) / (capacity - 1)) * W;
  const y = v => H - (v / yMax) * (H - 6) - 1;

  const path = s => {
    if (s.values.length < 2) return "";
    let d = "";
    s.values.forEach((v, i) => {
      if (i === 0) d += `M${x(i)},${y(v)}`;
      else if (s.step) d += `H${x(i)}V${y(v)}`;
      else d += `L${x(i)},${y(v)}`;
    });
    return d;
  };

  const onMove = e => {
    if (!length) return;
    const rect = wrapRef.current.getBoundingClientRect();
    const frac = (e.clientX - rect.left) / rect.width;
    const i = Math.round(frac * (capacity - 1)) - (capacity - length);
    setHover(Math.min(Math.max(i, 0), length - 1));
  };

  const hoverLeft = hover === null ? 0 : (x(hover) / W) * 100;
  const secondsAgo = hover === null ? 0 : length - 1 - hover;

  return (
    <div className="chart">
      <div
        className="chart-plot"
        ref={wrapRef}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
        role="img"
        aria-label={ariaLabel}
      >
        <span className="chart-ymax">{format(yMax)}{unit && ` ${unit}`}</span>
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
          <line className="chart-grid" x1="0" x2={W} y1={y(yMax)} y2={y(yMax)} />
          <line className="chart-grid" x1="0" x2={W} y1={y(yMax / 2)} y2={y(yMax / 2)} />
          <line className="chart-axis" x1="0" x2={W} y1={H - 1} y2={H - 1} />
          {series.map(s => s.area && s.values.length > 1 && (
            <path
              key={`${s.key}-area`}
              d={`${path(s)}V${H - 1}H${x(0)}Z`}
              fill={s.color}
              opacity="0.12"
            />
          ))}
          {series.map(s => (
            <path
              key={s.key}
              d={path(s)}
              fill="none"
              stroke={s.color}
              strokeWidth="2"
              strokeLinejoin="round"
              strokeLinecap="round"
              vectorEffect="non-scaling-stroke"
            />
          ))}
          {hover !== null && (
            <line className="chart-crosshair" x1={x(hover)} x2={x(hover)} y1="0" y2={H} vectorEffect="non-scaling-stroke" />
          )}
        </svg>
        {hover !== null && series.map(s => s.values[hover] !== undefined && (
          <span
            key={s.key}
            className="chart-dot"
            style={{ left: `${hoverLeft}%`, top: `${(y(s.values[hover]) / H) * 100}%`, background: s.color }}
          />
        ))}
        {hover !== null && (
          <div className={`chart-tip ${hoverLeft > 60 ? "left" : ""}`} style={{ left: `${hoverLeft}%` }}>
            <div className="chart-tip-time">{secondsAgo === 0 ? "now" : `${secondsAgo}s ago`}</div>
            {series.map(s => (
              <div key={s.key} className="chart-tip-row">
                <span className="swatch" style={{ background: s.color }} />
                <span>{s.label}</span>
                <b>{format(s.values[hover] ?? 0)}{unit && ` ${unit}`}</b>
              </div>
            ))}
          </div>
        )}
      </div>
      <div className="chart-xaxis">
        <span>{capacity}s ago</span>
        {series.length > 1 && (
          <span className="chart-legend">
            {series.map(s => (
              <span key={s.key}><span className="swatch" style={{ background: s.color }} />{s.label}</span>
            ))}
          </span>
        )}
        <span>now</span>
      </div>
    </div>
  );
}
