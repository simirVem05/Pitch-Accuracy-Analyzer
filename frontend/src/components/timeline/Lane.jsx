import { useEffect, useMemo, useRef } from "react";
import { useStore } from "../../lib/store.js";
import { GUTTER_LEFT, itemAt, panView, plotWidth, timeToX, xToTime, zoomView } from "../../lib/timeScale.js";
import { useDashboard } from "../../state/DashboardContext.jsx";
import { dragStore } from "./dragStore.js";

const CLICK_SLOP_PX = 4;

function clientToTime(e, el, view, width) {
  const r = el.getBoundingClientRect();
  const x = Math.max(GUTTER_LEFT, Math.min(e.clientX - r.left, width - 14));
  return { t: xToTime(x, view, width), x: e.clientX - r.left, y: e.clientY - r.top };
}

export function SelectionBand({ height, width }) {
  const { selection, view } = useDashboard();
  const live = useStore(dragStore);
  const s = live || selection;
  if (!s) return null;
  const x0 = Math.max(GUTTER_LEFT, timeToX(s.start, view, width));
  const x1 = Math.min(width - 14, timeToX(s.end, view, width));
  if (x1 <= x0) return null;
  return (
    <g pointerEvents="none">
      <rect x={x0} y={0} width={x1 - x0} height={height} fill="rgba(139,92,246,0.13)" />
      <line x1={x0} x2={x0} y1={0} y2={height} stroke="rgba(196,181,253,0.55)" strokeWidth="1" />
      <line x1={x1} x2={x1} y1={0} y2={height} stroke="rgba(196,181,253,0.55)" strokeWidth="1" />
    </g>
  );
}

export function HoverLine({ height, width }) {
  const { hoverStore, view } = useDashboard();
  const h = useStore(hoverStore);
  if (!h || h.t < view.start || h.t > view.end) return null;
  const x = timeToX(h.t, view, width);
  return <line x1={x} x2={x} y1={0} y2={height} stroke="rgba(255,255,255,0.22)" strokeWidth="1" strokeDasharray="2 3" pointerEvents="none" />;
}

export function PlayCursor({ height, width }) {
  const { playback, view } = useDashboard();
  const t = useStore(playback.timeStore);
  if (t < view.start || t > view.end) return null;
  const x = timeToX(t, view, width);
  return (
    <g pointerEvents="none">
      <line x1={x} x2={x} y1={0} y2={height} stroke="#F3F1F9" strokeWidth="1.5" />
      <line x1={x} x2={x} y1={0} y2={height} stroke="rgba(167,139,250,0.55)" strokeWidth="5" opacity="0.35" />
    </g>
  );
}

function LaneTooltip({ laneId, width, render }) {
  const { hoverStore } = useDashboard();
  const h = useStore(hoverStore);
  if (!h || h.lane !== laneId || !h.item) return null;
  const content = render(h.item, h.t);
  if (!content) return null;
  const left = Math.min(Math.max(h.x + 14, 8), width - 268);
  return (
    <div role="status" className="pointer-events-none absolute z-30 w-[260px] rounded-xl border border-line-strong bg-ink-800/95 px-3 py-2.5 text-[12px] leading-snug text-fg-muted shadow-2xl backdrop-blur"
      style={{ left, top: h.y + 34 }}>
      {content}
    </div>
  );
}

/**
 * One timeline lane: a full-width SVG sharing the dashboard's view window and gutters with every other lane.
 *   hover     -> shared hover line + this lane's tooltip
 *   click     -> seek (and select the note under the pointer, if any)
 *   drag      -> shared selected time range
 *   Ctrl/⌘ + wheel or pinch -> zoom at the pointer; Shift + wheel or horizontal swipe -> pan
 *   keyboard  -> ←/→ previous/next note, +/− zoom, 0 fit, Esc clear selection
 */
export function Lane({ id, title, legend, height, width, items, hitTolerancePx = 3, renderTooltip, ariaLabel, emptyMessage, children }) {
  const { view, setView, setSelection, playback, hoverStore, selectNote, stepNote, model } = useDashboard();
  const ref = useRef(null);
  const drag = useRef(null);
  const viewRef = useRef(view);
  viewRef.current = view;

  const tolerance = useMemo(() => (hitTolerancePx * (view.end - view.start)) / plotWidth(width), [hitTolerancePx, view, width]);

  useEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    const onWheel = (e) => {
      const v = viewRef.current;
      const r = el.getBoundingClientRect();
      const t = xToTime(e.clientX - r.left, v, width);
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        setView(zoomView(v, Math.exp(e.deltaY * 0.01), t, model.duration));
      } else if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        e.preventDefault();
        const d = e.shiftKey && !e.deltaX ? e.deltaY : e.deltaX;
        setView(panView(v, (d * (v.end - v.start)) / plotWidth(width), model.duration));
      }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [width, setView, model.duration]);

  const hit = (t) => (items ? itemAt(items, t, tolerance) : null);

  const onPointerMove = (e) => {
    const p = clientToTime(e, ref.current, view, width);
    if (drag.current) {
      if (Math.abs(p.x - drag.current.x0) > CLICK_SLOP_PX) drag.current.moved = true;
      if (drag.current.moved) dragStore.set({ start: Math.min(drag.current.t0, p.t), end: Math.max(drag.current.t0, p.t) });
    }
    hoverStore.set({ t: p.t, lane: id, item: drag.current?.moved ? null : hit(p.t), x: p.x, y: p.y });
  };

  const onPointerDown = (e) => {
    if (e.button !== 0) return;
    ref.current.setPointerCapture?.(e.pointerId);
    const p = clientToTime(e, ref.current, view, width);
    drag.current = { x0: p.x, t0: p.t, moved: false };
  };

  const onPointerUp = (e) => {
    const d = drag.current;
    drag.current = null;
    if (!d) return;
    const p = clientToTime(e, ref.current, view, width);
    if (d.moved) {
      setSelection(dragStore.get());
      dragStore.set(null);
      return;
    }
    const item = hit(p.t);
    if (item && item.kind === "note") selectNote(item.id, { reveal: false });
    else playback.seek(p.t);
  };

  const onKeyDown = (e) => {
    const v = viewRef.current;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      stepNote(e.key === "ArrowRight" ? 1 : -1);
    } else if (e.key === "+" || e.key === "=") setView(zoomView(v, 0.6, playback.timeStore.get(), model.duration));
    else if (e.key === "-" || e.key === "_") setView(zoomView(v, 1 / 0.6, playback.timeStore.get(), model.duration));
    else if (e.key === "0") setView({ start: 0, end: model.duration });
    else if (e.key === "Escape") setSelection(null);
  };

  return (
    <div className="relative">
      <div className="mb-1 flex flex-wrap items-center justify-between gap-x-4 gap-y-1 pl-[56px] pr-[14px]">
        <h3 className="text-[12px] font-semibold uppercase tracking-[0.08em] text-fg-muted">{title}</h3>
        {legend ? <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-fg-faint">{legend}</div> : null}
      </div>
      <svg ref={ref} width={width} height={height} role="group" aria-label={ariaLabel} tabIndex={0}
        className="block cursor-crosshair touch-pan-y select-none rounded-lg outline-none focus-visible:ring-2 focus-visible:ring-violet-400/70"
        onPointerMove={onPointerMove} onPointerDown={onPointerDown} onPointerUp={onPointerUp}
        onPointerCancel={() => { drag.current = null; dragStore.set(null); }}
        onPointerLeave={() => !drag.current && hoverStore.set(null)} onKeyDown={onKeyDown}>
        <defs>
          <clipPath id={`clip-${id}`}>
            <rect x={GUTTER_LEFT} y={0} width={plotWidth(width)} height={height} />
          </clipPath>
          <pattern id={`hatch-${id}`} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill="rgba(255,255,255,0.015)" />
            <line x1="0" y1="0" x2="0" y2="6" stroke="rgba(255,255,255,0.13)" strokeWidth="1.4" />
          </pattern>
        </defs>
        <rect x={GUTTER_LEFT} y={0} width={plotWidth(width)} height={height} rx="8" fill="rgba(255,255,255,0.018)" />
        {children({ clipId: `clip-${id}`, hatchId: `hatch-${id}` })}
        <g clipPath={`url(#clip-${id})`}>
          <SelectionBand height={height} width={width} />
          <HoverLine height={height} width={width} />
          <PlayCursor height={height} width={width} />
        </g>
      </svg>
      {emptyMessage ? (
        <div className="pointer-events-none absolute inset-x-0 bottom-0 flex items-center justify-center pl-[56px] pr-[14px]" style={{ height }}>
          <div className="max-w-md rounded-xl border border-line bg-ink-900/90 px-4 py-2.5 text-center text-[12.5px] text-fg-muted">{emptyMessage}</div>
        </div>
      ) : null}
      {renderTooltip ? <LaneTooltip laneId={id} width={width} render={renderTooltip} /> : null}
    </div>
  );
}
