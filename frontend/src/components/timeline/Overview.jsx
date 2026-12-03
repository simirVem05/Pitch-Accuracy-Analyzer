import { memo, useRef } from "react";
import { useStore } from "../../lib/store.js";
import { formatTime, niceTimeStep } from "../../lib/format.js";
import { GUTTER_LEFT, isFullView, plotWidth, timeToX, xToTime } from "../../lib/timeScale.js";
import { useWaveform } from "../../lib/waveform.js";
import { colors } from "../../theme/tokens.js";
import { useDashboard } from "../../state/DashboardContext.jsx";

const H = 58;

const WaveShape = memo(function WaveShape({ peaks, width, notes, duration }) {
  const full = { start: 0, end: duration };
  const pw = plotWidth(width);
  const mid = H / 2 - 4;
  let d = "";
  if (peaks) {
    const step = Math.max(1, Math.floor(peaks.length / pw));
    for (let px = 0; px < pw; px += 2) {
      const i = Math.floor((px / pw) * peaks.length);
      let m = 0;
      for (let k = i; k < Math.min(peaks.length, i + step); k++) m = Math.max(m, peaks[k]);
      const h = Math.max(0.6, m * (mid - 4));
      d += `M${GUTTER_LEFT + px} ${mid - h}V${mid + h}`;
    }
  }
  return (
    <g pointerEvents="none">
      {peaks ? <path d={d} stroke="rgba(167,139,250,0.55)" strokeWidth="1.2" /> : <line x1={GUTTER_LEFT} x2={GUTTER_LEFT + pw} y1={mid} y2={mid} stroke="rgba(255,255,255,0.12)" />}
      {/* where vocal notes were detected */}
      {notes.map((n) => {
        const x0 = timeToX(n.start, full, width);
        return <rect key={n.id} x={x0} y={H - 7} width={Math.max(0.8, timeToX(n.end, full, width) - x0)} height={3} fill={colors.violet[300]} opacity="0.7" />;
      })}
    </g>
  );
});

function OverviewCursor({ width, duration }) {
  const { playback } = useDashboard();
  const t = useStore(playback.timeStore);
  const x = timeToX(t, { start: 0, end: duration }, width);
  return <line x1={x} x2={x} y1={0} y2={H} stroke="#F3F1F9" strokeWidth="1.5" pointerEvents="none" />;
}

/** Whole-song navigator: waveform of the user's file, vocal activity, the zoom window (drag to pan), click to seek. */
export function Overview({ width }) {
  const { model, file, view, setView, selection, playback } = useDashboard();
  const wave = useWaveform(file);
  const ref = useRef(null);
  const drag = useRef(null);
  const full = { start: 0, end: model.duration };
  const zoomed = !isFullView(view, model.duration);
  const vx0 = timeToX(view.start, full, width);
  const vx1 = timeToX(view.end, full, width);

  const tAt = (e) => {
    const r = ref.current.getBoundingClientRect();
    return Math.max(0, Math.min(model.duration, xToTime(e.clientX - r.left, full, width)));
  };
  const onDown = (e) => {
    if (e.button !== 0) return;
    ref.current.setPointerCapture?.(e.pointerId);
    const t = tAt(e);
    const inside = zoomed && t >= view.start && t <= view.end;
    drag.current = { t0: t, start0: view.start, end0: view.end, inside, moved: false };
  };
  const onMove = (e) => {
    const d = drag.current;
    if (!d) return;
    const dt = tAt(e) - d.t0;
    if (Math.abs(dt) > (model.duration / plotWidth(width)) * 3) d.moved = true;
    if (d.moved && d.inside) setView({ start: d.start0 + dt, end: d.end0 + dt });
  };
  const onUp = (e) => {
    const d = drag.current;
    drag.current = null;
    if (!d || d.moved) return;
    const t = tAt(e);
    playback.seek(t);
    if (zoomed && (t < view.start || t > view.end)) {
      const span = view.end - view.start;
      setView({ start: t - span / 2, end: t + span / 2 });
    }
  };
  const ticks = [];
  const step = niceTimeStep(model.duration, Math.max(3, Math.floor(width / 110)));
  for (let t = 0; t <= model.duration + 1e-6; t += step) ticks.push(t);

  return (
    <div>
      <div className="mb-1 flex items-center justify-between pl-[56px] pr-[14px]">
        <h3 className="text-[12px] font-semibold uppercase tracking-[0.08em] text-fg-muted">Whole recording</h3>
        <span className="text-[11px] text-fg-faint">
          {wave.status === "loading" ? "Drawing waveform…" : wave.status === "unavailable" ? "Waveform unavailable in this browser" : zoomed ? "Drag the window to move through the song" : "Click to jump · zoom in to see detail"}
        </span>
      </div>
      <svg ref={ref} width={width} height={H + 14} className="block cursor-pointer touch-pan-y select-none" role="img"
        aria-label="Waveform of the whole recording with vocal activity and the current zoom window"
        onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={() => (drag.current = null)}>
        <rect x={GUTTER_LEFT} y={0} width={plotWidth(width)} height={H} rx="8" fill="rgba(255,255,255,0.02)" />
        <WaveShape peaks={wave.peaks} width={width} notes={model.notes} duration={model.duration} />
        {selection ? (
          <rect x={timeToX(selection.start, full, width)} y={0} width={Math.max(1, timeToX(selection.end, full, width) - timeToX(selection.start, full, width))}
            height={H} fill="rgba(139,92,246,0.18)" pointerEvents="none" />
        ) : null}
        {zoomed ? (
          <g pointerEvents="none">
            <rect x={GUTTER_LEFT} y={0} width={Math.max(0, vx0 - GUTTER_LEFT)} height={H} fill="rgba(6,5,10,0.55)" />
            <rect x={vx1} y={0} width={Math.max(0, GUTTER_LEFT + plotWidth(width) - vx1)} height={H} fill="rgba(6,5,10,0.55)" />
            <rect x={vx0} y={0.5} width={Math.max(2, vx1 - vx0)} height={H - 1} rx="6" fill="none" stroke="#A78BFA" strokeWidth="1.5" />
          </g>
        ) : null}
        <OverviewCursor width={width} duration={model.duration} />
        {ticks.map((t) => (
          <text key={t} x={timeToX(t, full, width)} y={H + 12} fontSize="10" fill="#726D86" textAnchor="middle" style={{ fontVariantNumeric: "tabular-nums" }}>{formatTime(t)}</text>
        ))}
      </svg>
    </div>
  );
}
