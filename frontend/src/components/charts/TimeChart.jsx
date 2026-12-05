import { memo, useEffect, useId, useMemo, useRef } from "react";
import { formatTime, niceTimeStep } from "../../lib/format.js";
import { lineRuns, runPath } from "../../lib/lineSeries.js";
import { useStore } from "../../lib/store.js";
import { DEFAULT_GUTTERS, indexAtTime, itemAt, itemsInRange, panView, plotWidth, timeToX, xToTime } from "../../lib/timeScale.js";
import { chartColors } from "../../theme/tokens.js";
import { useDashboard } from "../../state/DashboardContext.jsx";
import { useSize } from "./useSize.js";

// One time chart. Every chart shares the dashboard's view window, gutters, playhead, hover time and seek entry point,
// so equally wide charts put a timestamp at the same x and all of them move together.
//
//   pointer down / drag   seek to the pointer and keep scrubbing while the button is held (pointer capture, so the
//                         drag continues outside the chart); this is both click-to-seek and dragging the cursor
//   hover                 shared dashed hover line in every chart + this chart's tooltip for the note under it
//   Ctrl/⌘ + wheel, pinch zoom at the pointer;  Shift + wheel or a sideways swipe: pan  (all charts follow)
//   keyboard              ← → previous / next note, + − zoom, 0 whole recording, Space play / pause

const G = DEFAULT_GUTTERS;
const PAD_TOP = 8;
const AXIS_H = 22;
const HIT_TOLERANCE_PX = 3;

function makeScales(view, width, height, domain) {
  const top = PAD_TOP;
  const bottom = height - AXIS_H;
  const [lo, hi] = domain;
  return {
    x: (t) => timeToX(t, view, width, G),
    y: (v) => top + (1 - (v - lo) / (hi - lo)) * (bottom - top),
    top,
    bottom,
    left: G.left,
    right: width - G.right,
  };
}

const TimeAxis = memo(function TimeAxis({ view, width, bottom }) {
  const span = view.end - view.start;
  const step = niceTimeStep(span, Math.max(2, Math.floor(plotWidth(width, G) / 72)));
  const ticks = [];
  for (let t = Math.ceil(view.start / step - 1e-9) * step; t <= view.end + 1e-9; t += step) ticks.push(t);
  return (
    <g pointerEvents="none">
      {ticks.map((t) => {
        const x = timeToX(t, view, width, G);
        return (
          <g key={t.toFixed(3)}>
            <line x1={x} x2={x} y1={bottom} y2={bottom + 4} stroke="rgba(255,255,255,0.22)" />
            <text x={x} y={bottom + 15} fontSize="10.5" fill={chartColors.axisText} textAnchor="middle" style={{ fontVariantNumeric: "tabular-nums" }}>
              {formatTime(t, step < 1 ? 1 : 0)}
            </text>
          </g>
        );
      })}
    </g>
  );
});

const Grid = memo(function Grid({ s, ticks }) {
  return (
    <g pointerEvents="none">
      {ticks.map((tk) => (
        <g key={tk.v}>
          <line x1={s.left} x2={s.right} y1={s.y(tk.v)} y2={s.y(tk.v)}
            stroke={tk.emphasis === "dashed" ? "rgba(196,181,253,0.38)" : tk.emphasis === "solid" ? "rgba(255,255,255,0.24)" : chartColors.grid}
            strokeDasharray={tk.emphasis === "dashed" ? "4 4" : undefined} />
          {tk.label !== undefined ? (
            <text x={s.left - 8} y={s.y(tk.v) + 3.5} textAnchor="end" fontSize="10.5" fill={tk.emphasis ? "#C4B5FD" : chartColors.axisText}
              style={{ fontVariantNumeric: "tabular-nums" }}>{tk.label}</text>
          ) : null}
        </g>
      ))}
    </g>
  );
});

/** The line itself and hatched "not scored" blocks. Recomputed only when the view moves. */
const Series = memo(function Series({ notes, view, width, height, domain, valueOf, color, split, hatchId, gradId, clipId }) {
  const s = makeScales(view, width, height, domain);
  const visible = itemsInRange(notes, view.start - 1, view.end + 1); // margin so connectors enter from off-screen
  const runs = lineRuns(visible, valueOf);
  const unscored = visible.filter((n) => !Number.isFinite(valueOf(n)));
  return (
    <g clipPath={`url(#${clipId})`} pointerEvents="none">
      {unscored.map((n) => {
        const x0 = s.x(n.start);
        return <rect key={n.id} x={x0} y={s.top} width={Math.max(1.2, s.x(n.end) - x0)} height={s.bottom - s.top} fill={`url(#${hatchId})`} />;
      })}
      {runs.map((run) => (
        <path key={run[0].note.id} d={runPath(run, s.x, s.y)} fill="none" stroke={split ? `url(#${gradId}-line)` : color}
          strokeWidth="1.75" strokeLinejoin="round" strokeLinecap="round" />
      ))}
    </g>
  );
});

function PlayCursor({ view, width, s }) {
  const { playback } = useDashboard();
  const t = useStore(playback.timeStore);
  if (t < view.start || t > view.end) return null;
  const x = timeToX(t, view, width, G);
  return (
    <g pointerEvents="none">
      <line x1={x} x2={x} y1={s.top} y2={s.bottom} stroke="rgba(167,139,250,0.35)" strokeWidth="5" />
      <line x1={x} x2={x} y1={s.top} y2={s.bottom} stroke={chartColors.cursor} strokeWidth="1.5" />
      <rect x={x - 4} y={s.top - 6} width="8" height="11" rx="2.5" fill={chartColors.cursor} />
    </g>
  );
}

/** A dot riding the line at the playhead, on the value of the note being sung (nothing during a rest). */
function ActiveMarker({ notes, view, width, s, valueOf, color }) {
  const { playback } = useDashboard();
  const t = useStore(playback.timeStore);
  const i = indexAtTime(notes, t);
  if (i < 0 || t < view.start || t > view.end) return null;
  const v = valueOf(notes[i]);
  if (!Number.isFinite(v)) return null;
  return <circle cx={timeToX(t, view, width, G)} cy={s.y(v)} r="4" fill={color} stroke={chartColors.cursor} strokeWidth="1.5" pointerEvents="none" />;
}

function HoverLine({ view, width, s }) {
  const { hoverStore } = useDashboard();
  const h = useStore(hoverStore);
  if (!h || h.t < view.start || h.t > view.end) return null;
  const x = timeToX(h.t, view, width, G);
  return <line x1={x} x2={x} y1={s.top} y2={s.bottom} stroke="rgba(255,255,255,0.28)" strokeWidth="1" strokeDasharray="2 3" pointerEvents="none" />;
}

function Tooltip({ chartId, width, render }) {
  const { hoverStore } = useDashboard();
  const h = useStore(hoverStore);
  if (!h || h.chart !== chartId || !h.note) return null;
  const content = render(h.note);
  if (!content) return null;
  const W = 232;
  const left = h.x + 14 + W > width ? Math.max(4, h.x - 14 - W) : h.x + 14;
  return (
    <div role="status" className="pointer-events-none absolute top-1 z-30 rounded-xl border border-line-strong bg-ink-800/95 px-3 py-2.5 text-[12.5px] leading-snug text-fg-muted shadow-2xl backdrop-blur"
      style={{ left, width: W }}>
      {content}
    </div>
  );
}

/**
 * domain: [min, max] of the y axis. ticks: [{ v, label?, emphasis?: "dashed" | "solid" }].
 * valueOf(note) -> plotted value or null (null = not scored: hatched, never drawn as 0).
 * split: colour the line and area above / below 0 differently ({ above, below }).
 */
export function TimeChart({ chartId, domain, ticks, valueOf, color, split, renderTooltip, ariaLabel, emptyMessage }) {
  const { model, view, hoverStore, seekTo, zoom, navigateView, fitView, stepNote } = useDashboard();
  const box = useRef(null);
  const svg = useRef(null);
  const { width, height } = useSize(box);
  const uid = useId().replace(/:/g, "");
  const ids = { clip: `clip-${chartId}-${uid}`, hatch: `hatch-${chartId}-${uid}`, grad: `grad-${chartId}-${uid}` };
  const scrub = useRef({ active: false, pending: null, raf: 0 });
  const viewRef = useRef(view);
  viewRef.current = view;
  const s = useMemo(() => (width > 0 && height > 0 ? makeScales(view, width, height, domain) : null), [view, width, height, domain]);

  const pointer = (e) => {
    const r = svg.current.getBoundingClientRect();
    const x = e.clientX - r.left;
    return { x, y: e.clientY - r.top, t: xToTime(Math.max(G.left, Math.min(x, width - G.right)), viewRef.current, width, G) };
  };

  // Seeks while scrubbing are coalesced to one per animation frame.
  const scrubTo = (t) => {
    const st = scrub.current;
    st.pending = t;
    if (st.raf) return;
    st.raf = requestAnimationFrame(() => {
      st.raf = 0;
      if (st.pending !== null) seekTo(st.pending, { revealTime: false });
      st.pending = null;
    });
  };

  useEffect(() => {
    const el = svg.current;
    if (!el || !width) return undefined;
    const onWheel = (e) => {
      const v = viewRef.current;
      const t = xToTime(e.clientX - el.getBoundingClientRect().left, v, width, G);
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        zoom(Math.exp(e.deltaY * 0.01), t);
      } else if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        e.preventDefault();
        const d = e.shiftKey && !e.deltaX ? e.deltaY : e.deltaX;
        navigateView(panView(v, (d * (v.end - v.start)) / plotWidth(width, G), model.duration));
      }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [width, zoom, navigateView, model.duration]);

  useEffect(() => () => cancelAnimationFrame(scrub.current.raf), []);

  const tolerance = s ? (HIT_TOLERANCE_PX * (view.end - view.start)) / plotWidth(width, G) : 0;

  const onPointerDown = (e) => {
    if (e.button !== 0) return;
    svg.current.setPointerCapture?.(e.pointerId);
    scrub.current.active = true;
    svg.current.style.cursor = "grabbing";
    hoverStore.set(null);
    scrubTo(pointer(e).t);
  };
  const onPointerMove = (e) => {
    const p = pointer(e);
    if (scrub.current.active) {
      scrubTo(p.t);
      return;
    }
    hoverStore.set({ t: p.t, chart: chartId, note: itemAt(model.notes, p.t, tolerance), x: p.x, y: p.y });
  };
  const endScrub = () => {
    if (!scrub.current.active) return;
    scrub.current.active = false;
    if (svg.current) svg.current.style.cursor = "";
  };
  const onKeyDown = (e) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      stepNote(e.key === "ArrowRight" ? 1 : -1);
    } else if (e.key === "+" || e.key === "=") zoom(0.6);
    else if (e.key === "-" || e.key === "_") zoom(1 / 0.6);
    else if (e.key === "0") fitView();
  };

  const zeroOffset = s ? Math.max(0, Math.min(1, (s.y(0) - s.top) / (s.bottom - s.top))) : 0.5;

  return (
    <div ref={box} className="relative min-h-0 flex-1">
      {s ? (
        <svg ref={svg} width={width} height={height} role="group" aria-label={ariaLabel} tabIndex={0}
          className="block cursor-crosshair touch-pan-y select-none rounded-lg outline-none focus-visible:ring-2 focus-visible:ring-violet-400/70"
          onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={endScrub} onPointerCancel={endScrub}
          onLostPointerCapture={endScrub} onPointerLeave={() => !scrub.current.active && hoverStore.set(null)} onKeyDown={onKeyDown}>
          <defs>
            <clipPath id={ids.clip}><rect x={s.left} y={0} width={s.right - s.left} height={s.bottom + 1} /></clipPath>
            <pattern id={ids.hatch} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <rect width="6" height="6" fill="rgba(255,255,255,0.012)" />
              <line x1="0" y1="0" x2="0" y2="6" stroke="rgba(255,255,255,0.11)" strokeWidth="1.4" />
            </pattern>
            {split ? (
              <linearGradient id={`${ids.grad}-line`} gradientUnits="userSpaceOnUse" x1="0" y1={s.top} x2="0" y2={s.bottom}>
                <stop offset={zeroOffset} stopColor={split.above} />
                <stop offset={zeroOffset} stopColor={split.below} />
              </linearGradient>
            ) : null}
          </defs>
          <rect x={s.left} y={s.top} width={s.right - s.left} height={s.bottom - s.top} rx="6" fill="rgba(255,255,255,0.015)" />
          <Grid s={s} ticks={ticks} />
          <Series notes={model.notes} view={view} width={width} height={height} domain={domain} valueOf={valueOf} color={color} split={split}
            hatchId={ids.hatch} gradId={ids.grad} clipId={ids.clip} />
          <TimeAxis view={view} width={width} bottom={s.bottom} />
          <g clipPath={`url(#${ids.clip})`}>
            <HoverLine view={view} width={width} s={s} />
            <PlayCursor view={view} width={width} s={s} />
            <ActiveMarker notes={model.notes} view={view} width={width} s={s} valueOf={valueOf} color={split ? split.above : color} />
          </g>
        </svg>
      ) : null}
      {emptyMessage && s ? (
        <div className="pointer-events-none absolute flex items-center justify-center px-3" style={{ left: G.left, right: G.right, top: s.top, height: s.bottom - s.top }}>
          <div className="max-w-sm rounded-xl border border-line bg-ink-900/90 px-3.5 py-2.5 text-center text-[12.5px] text-fg-muted">{emptyMessage}</div>
        </div>
      ) : null}
      {renderTooltip ? <Tooltip chartId={chartId} width={width} render={renderTooltip} /> : null}
    </div>
  );
}
