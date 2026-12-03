import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { formatDuration, formatTime, niceTimeStep } from "../../lib/format.js";
import { followView, GUTTER_LEFT, isFullView, timeToX, zoomView } from "../../lib/timeScale.js";
import { useDashboard } from "../../state/DashboardContext.jsx";
import { CloseIcon, FitIcon, FocusIcon, PlayIcon, ZoomInIcon, ZoomOutIcon } from "../ui/Icons.jsx";
import { Button, IconButton, InfoTip, Panel, PanelHeader } from "../ui/primitives.jsx";
import { ChordLane, DeviationLane, NoteChoiceLane, PrecisionLane } from "./lanes.jsx";
import { Overview } from "./Overview.jsx";

function useWidth(ref) {
  const [w, setW] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    const ro = new ResizeObserver(([e]) => setW(Math.floor(e.contentRect.width)));
    ro.observe(el);
    setW(Math.floor(el.getBoundingClientRect().width));
    return () => ro.disconnect();
  }, [ref]);
  return w;
}

function TimeAxis({ width }) {
  const { view } = useDashboard();
  const span = view.end - view.start;
  const step = niceTimeStep(span, Math.max(3, Math.floor(width / 95)));
  const ticks = [];
  for (let t = Math.ceil(view.start / step) * step; t <= view.end + 1e-9; t += step) ticks.push(t);
  return (
    <svg width={width} height={20} className="block" aria-hidden="true">
      {ticks.map((t) => {
        const x = timeToX(t, view, width);
        if (x < GUTTER_LEFT - 1) return null;
        return (
          <g key={t.toFixed(3)}>
            <line x1={x} x2={x} y1={0} y2={4} stroke="rgba(255,255,255,0.2)" />
            <text x={x} y={15} fontSize="10.5" fill="#726D86" textAnchor="middle" style={{ fontVariantNumeric: "tabular-nums" }}>
              {formatTime(t, step < 1 ? 1 : 0)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function SelectionBar() {
  const { selection, setSelection, model, playback, zoomToRange } = useDashboard();
  if (!selection) return null;
  const n = model.notes.filter((x) => x.end >= selection.start && x.start <= selection.end).length;
  return (
    <div className="flex flex-wrap items-center gap-2 rounded-xl border border-violet-500/30 bg-violet-500/[0.07] px-3 py-2 text-[12.5px] animate-fade-up">
      <span className="font-medium text-violet-100">
        Selected {formatTime(selection.start, 1)} – {formatTime(selection.end, 1)}
      </span>
      <span className="text-fg-muted">· {formatDuration(selection.end - selection.start)} · {n} note{n === 1 ? "" : "s"}</span>
      <span className="flex-1" />
      <Button size="sm" variant="secondary" onClick={() => playback.playRange(selection.start, selection.end)}><PlayIcon size={13} />Play selection</Button>
      <Button size="sm" variant="secondary" onClick={() => zoomToRange(selection.start, selection.end)}><FocusIcon size={14} />Zoom to selection</Button>
      <IconButton label="Clear selection" onClick={() => setSelection(null)}><CloseIcon size={15} /></IconButton>
    </div>
  );
}

export function TimelinePanel() {
  const { model, view, setView, playback, follow, setFollow, showDeviation, setShowDeviation } = useDashboard();
  const ref = useRef(null);
  const width = useWidth(ref);
  const full = isFullView(view, model.duration);

  // Follow the playhead: when it leaves the zoomed window during playback, page the window forward.
  useEffect(() => {
    if (!follow || !playback.playing) return undefined;
    return playback.timeStore.subscribe((t) => setView((v) => followView(v, t, model.duration)));
  }, [follow, playback.playing, playback.timeStore, setView, model.duration]);

  const zoom = (f) => setView((v) => zoomView(v, f, playback.timeStore.get(), model.duration));

  return (
    <Panel className="p-4 md:p-5">
      <PanelHeader
        title="Performance timeline"
        subtitle={`Showing ${formatTime(view.start, 1)} – ${formatTime(view.end, 1)} of ${formatTime(model.duration)}`}
        info={
          <InfoTip label="How to use the timeline">
            <span className="block">Click anywhere to jump there; click a note to inspect it. Drag across any lane to select a passage. Zoom with the buttons, or with Ctrl/⌘ + scroll (pinch on a trackpad); move with Shift + scroll or a sideways swipe, or drag the window in the waveform.</span>
            <span className="mt-1.5 block">Keyboard: focus a lane, then ← → for previous / next note, + − to zoom, 0 to show everything, Esc to clear the selection. Space plays or pauses.</span>
          </InfoTip>
        }
        actions={
          <>
            <Button size="sm" variant={showDeviation ? "secondary" : "ghost"} aria-pressed={showDeviation} onClick={() => setShowDeviation((s) => !s)}>Sharp / flat</Button>
            <Button size="sm" variant={follow ? "secondary" : "ghost"} aria-pressed={follow} onClick={() => setFollow((f) => !f)} title="Keep the playhead in view while playing">Follow playhead</Button>
            <span className="mx-1 h-5 w-px bg-line" aria-hidden="true" />
            <IconButton label="Zoom out" onClick={() => zoom(1 / 0.6)} disabled={full}><ZoomOutIcon size={16} /></IconButton>
            <IconButton label="Zoom in" onClick={() => zoom(0.6)}><ZoomInIcon size={16} /></IconButton>
            <IconButton label="Show the whole recording" onClick={() => setView({ start: 0, end: model.duration })} disabled={full}><FitIcon size={16} /></IconButton>
          </>
        }
      />
      <div className="mt-3"><SelectionBar /></div>
      <div ref={ref} className="mt-3 space-y-3">
        {width > 0 ? (
          <>
            <Overview width={width} />
            <ChordLane width={width} />
            <NoteChoiceLane width={width} />
            <PrecisionLane width={width} />
            {showDeviation ? <DeviationLane width={width} /> : null}
            <TimeAxis width={width} />
          </>
        ) : null}
      </div>
    </Panel>
  );
}
