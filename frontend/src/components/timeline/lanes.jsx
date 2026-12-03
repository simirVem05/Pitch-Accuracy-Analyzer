import { memo, useMemo } from "react";
import { CONTEXT_RULE_TEXT } from "../../lib/analysisModel.js";
import { formatScore01, formatSignedCents, formatTime, prettyChord, prettyPitch, qualityName } from "../../lib/format.js";
import { noteChoiceLabel } from "../../lib/metrics.js";
import { GUTTER_LEFT, itemsInRange, plotWidth, timeToX } from "../../lib/timeScale.js";
import { deviationColors, noteChoiceRamp, pitchPrecisionRamp, rampColor } from "../../theme/tokens.js";
import { useDashboard } from "../../state/DashboardContext.jsx";
import { Lane } from "./Lane.jsx";

const PAD_T = 10;
const PAD_B = 10;
const MIN_W = 1.2; // px: very short notes stay visible when zoomed out

function useVisible(items, view) {
  return useMemo(() => itemsInRange(items, view.start, view.end), [items, view.start, view.end]);
}

function noteX(n, view, width) {
  const x0 = timeToX(n.start, view, width);
  const x1 = timeToX(n.end, view, width);
  return [x0, Math.max(MIN_W, x1 - x0)];
}

function GridLines({ width, values, y, emphasize, labels }) {
  return (
    <g pointerEvents="none">
      {values.map((v) => (
        <line key={v} x1={GUTTER_LEFT} x2={GUTTER_LEFT + plotWidth(width)} y1={y(v)} y2={y(v)}
          stroke={emphasize === v ? "rgba(196,181,253,0.32)" : "rgba(255,255,255,0.05)"} strokeDasharray={emphasize === v ? "4 4" : undefined} />
      ))}
      {labels.map(([v, text]) => (
        <text key={v} x={GUTTER_LEFT - 10} y={y(v) + 3.5} textAnchor="end" fontSize="10.5" fill="#726D86" style={{ fontVariantNumeric: "tabular-nums" }}>{text}</text>
      ))}
    </g>
  );
}

function TipHead({ n }) {
  return (
    <div className="mb-1.5 flex items-baseline justify-between gap-2">
      <span className="text-[13px] font-semibold text-fg">{prettyPitch(n.pitchName)}</span>
      <span className="tabular-nums text-fg-faint">{formatTime(n.start, 1)}–{formatTime(n.end, 1)}</span>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Note Choice: one block per note at its integer score, spanning the note's real duration.
// ---------------------------------------------------------------------------------------------------------------

const NoteChoiceShapes = memo(function NoteChoiceShapes({ notes, view, width, height, selectedId, clipId, hatchId }) {
  const y = (s) => PAD_T + (1 - s / 10) * (height - PAD_T - PAD_B);
  const y0 = y(0);
  return (
    <>
      <GridLines width={width} y={y} values={[0, 2, 4, 6, 8, 10]} emphasize={5} labels={[[0, "0"], [5, "5"], [8, "8"], [10, "10"]]} />
      <g clipPath={`url(#${clipId})`}>
        {notes.map((n) => {
          const [x, w] = noteX(n, view, width);
          const sel = n.id === selectedId;
          if (n.ncScore === null) {
            return <rect key={n.id} x={x} y={PAD_T - 4} width={w} height={height - PAD_T - PAD_B + 8} rx={2} fill={`url(#${hatchId})`} stroke={sel ? "#F3F1F9" : "none"} />;
          }
          const yy = y(n.ncScore);
          const c = rampColor(noteChoiceRamp, n.ncScore);
          return (
            <g key={n.id}>
              <rect x={x} y={yy} width={w} height={Math.max(0, y0 - yy)} fill={c} opacity={sel ? 0.28 : 0.13} />
              <rect x={x} y={yy - 3} width={w} height={6} rx={Math.min(3, w / 2)} fill={c} stroke={sel ? "#F3F1F9" : "none"} strokeWidth="1.5" />
              {n.contextLifted ? <circle cx={x + w / 2} cy={yy - 9} r={2.4} fill="none" stroke="#DDD6FE" strokeWidth="1.2" /> : null}
            </g>
          );
        })}
      </g>
    </>
  );
});

function noteChoiceTip(n) {
  return (
    <>
      <TipHead n={n} />
      {n.ncScore === null ? (
        <div>{n.ncStatusText}</div>
      ) : (
        <>
          <div className="text-fg">
            Note Choice <span className="font-semibold tabular-nums">{n.ncScore}</span>/10 · {noteChoiceLabel(n.ncScore)}
          </div>
          {n.dominantChord ? <div className="mt-1">Estimated chord: <span className="text-fg">{prettyChord(n.dominantChord.chord)}</span></div> : null}
          {n.contextLifted ? <div className="mt-1 text-violet-200">{CONTEXT_RULE_TEXT[n.contextRule] || "Recognised melodic embellishment."}</div> : null}
        </>
      )}
    </>
  );
}

export function NoteChoiceLane({ width }) {
  const { model, view, selectedNoteId } = useDashboard();
  const visible = useVisible(model.notes, view);
  const empty = !model.noteChoice.available ? `Note Choice was not measured: ${model.noteChoice.unavailableReason}` : !model.notes.length ? "No vocal notes were detected." : null;
  return (
    <Lane id="nc" title="Note Choice" width={width} height={150} items={model.notes} renderTooltip={noteChoiceTip} emptyMessage={empty}
      ariaLabel="Note Choice over time, 0 to 10 per note. Use left and right arrows to move between notes."
      legend={<>
        <span>10 chord tone</span><span>8 stable extension</span><span>5 tension</span><span>0 clash</span>
        <span className="inline-flex items-center gap-1"><svg width="10" height="10" aria-hidden="true"><circle cx="5" cy="5" r="3" fill="none" stroke="#DDD6FE" /></svg>passing / neighbour</span>
        <span className="inline-flex items-center gap-1"><span className="inline-block h-2.5 w-3 rounded-sm" style={{ background: "repeating-linear-gradient(45deg, rgba(255,255,255,0.18) 0 1.5px, transparent 1.5px 4px)" }} />not scored</span>
      </>}>
      {(ids) => <NoteChoiceShapes notes={visible} view={view} width={width} height={150} selectedId={selectedNoteId} {...ids} />}
    </Lane>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Pitch Precision: one block per note at its 0-1 score (note-level, not frame-level, predictions).
// ---------------------------------------------------------------------------------------------------------------

const PrecisionShapes = memo(function PrecisionShapes({ notes, view, width, height, selectedId, clipId, hatchId }) {
  const y = (s) => PAD_T + (1 - s) * (height - PAD_T - PAD_B);
  const y0 = y(0);
  return (
    <>
      <GridLines width={width} y={y} values={[0, 0.25, 0.5, 0.75, 1]} emphasize={0.5} labels={[[0, "0"], [0.5, "0.5"], [1, "1"]]} />
      <g clipPath={`url(#${clipId})`}>
        {notes.map((n) => {
          const [x, w] = noteX(n, view, width);
          const sel = n.id === selectedId;
          if (n.ppScore === null) {
            return <rect key={n.id} x={x} y={PAD_T - 4} width={w} height={height - PAD_T - PAD_B + 8} rx={2} fill={`url(#${hatchId})`} stroke={sel ? "#F3F1F9" : "none"} />;
          }
          const yy = y(n.ppScore);
          const c = rampColor(pitchPrecisionRamp, n.ppScore);
          return (
            <g key={n.id}>
              <rect x={x} y={yy} width={w} height={Math.max(0, y0 - yy)} fill={c} opacity={sel ? 0.28 : 0.13} />
              <rect x={x} y={yy - 3} width={w} height={6} rx={Math.min(3, w / 2)} fill={c} stroke={sel ? "#F3F1F9" : "none"} strokeWidth="1.5" />
            </g>
          );
        })}
      </g>
    </>
  );
});

function leanWord(c) {
  if (c === null || Math.abs(c) < 1) return "";
  return c > 0 ? " (estimated sharp)" : " (estimated flat)";
}

function precisionTip(n) {
  return (
    <>
      <TipHead n={n} />
      {n.ppScore === null ? (
        <div>No pitch estimate for this note (too few stable pitch frames).</div>
      ) : (
        <>
          <div className="text-fg">Pitch Precision <span className="font-semibold tabular-nums">{formatScore01(n.ppScore)}</span></div>
          <div className="mt-1">Estimated deviation <span className="tabular-nums text-fg">{formatSignedCents(n.predictedDeviationCents)}</span>{leanWord(n.predictedDeviationCents)}</div>
          {n.applicabilityFlags.length ? <div className="mt-1 text-amber-200">Outside the model's training range: less certain.</div> : null}
        </>
      )}
    </>
  );
}

export function PrecisionLane({ width }) {
  const { model, view, selectedNoteId } = useDashboard();
  const visible = useVisible(model.notes, view);
  return (
    <Lane id="pp" title="Pitch Precision" width={width} height={130} items={model.notes} renderTooltip={precisionTip}
      emptyMessage={!model.notes.length ? "No vocal notes were detected." : null}
      ariaLabel="Pitch Precision over time, 0 to 1 per note."
      legend={<><span>1 precise</span><span>0.5 ≈ 25 ¢ estimated deviation</span><span>0 ≥ 50 ¢</span></>}>
      {(ids) => <PrecisionShapes notes={visible} view={view} width={width} height={130} selectedId={selectedNoteId} {...ids} />}
    </Lane>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Signed deviation: bars from 0 c, up = estimated sharp, down = estimated flat, clipped at ±50 c.
// ---------------------------------------------------------------------------------------------------------------

const LIM = 50;

const DeviationShapes = memo(function DeviationShapes({ notes, view, width, height, selectedId, clipId, hatchId }) {
  const y = (c) => PAD_T + ((LIM - Math.max(-LIM, Math.min(LIM, c))) / (2 * LIM)) * (height - PAD_T - PAD_B);
  const yz = y(0);
  return (
    <>
      <GridLines width={width} y={y} values={[-50, -25, 0, 25, 50]} emphasize={0} labels={[[50, "+50"], [0, "0 ¢"], [-50, "−50"]]} />
      <text x={GUTTER_LEFT - 10} y={y(25) + 3.5} textAnchor="end" fontSize="10" fill={deviationColors.sharp}>sharp</text>
      <text x={GUTTER_LEFT - 10} y={y(-25) + 3.5} textAnchor="end" fontSize="10" fill={deviationColors.flat}>flat</text>
      <g clipPath={`url(#${clipId})`}>
        {notes.map((n) => {
          const [x, w] = noteX(n, view, width);
          const sel = n.id === selectedId;
          if (n.predictedDeviationCents === null) {
            return <rect key={n.id} x={x} y={PAD_T} width={w} height={height - PAD_T - PAD_B} fill={`url(#${hatchId})`} />;
          }
          const c = n.predictedDeviationCents;
          const yy = y(c);
          const top = Math.min(yy, yz);
          const sharp = c >= 0;
          return (
            <g key={n.id}>
              <rect x={x} y={top} width={w} height={Math.max(1, Math.abs(yy - yz))} rx={Math.min(2, w / 2)}
                fill={sharp ? deviationColors.sharp : deviationColors.flat} opacity={sel ? 1 : 0.78} stroke={sel ? "#F3F1F9" : "none"} strokeWidth="1.2" />
              {Math.abs(c) > LIM ? <path d={sharp ? `M${x + w / 2 - 3} ${yy + 6} l3 -5 l3 5z` : `M${x + w / 2 - 3} ${yy - 6} l3 5 l3 -5z`} fill="#F3F1F9" /> : null}
            </g>
          );
        })}
      </g>
    </>
  );
});

export function DeviationLane({ width }) {
  const { model, view, selectedNoteId } = useDashboard();
  const visible = useVisible(model.notes, view);
  return (
    <Lane id="dev" title="Estimated sharp / flat" width={width} height={112} items={model.notes} renderTooltip={precisionTip}
      ariaLabel="Estimated signed pitch deviation per note, in cents. Bars above zero are estimated sharp, below are estimated flat."
      legend={<>
        <span className="inline-flex items-center gap-1"><span className="inline-block h-2 w-2 rounded-sm" style={{ background: deviationColors.sharp }} />above 0: estimated sharp</span>
        <span className="inline-flex items-center gap-1"><span className="inline-block h-2 w-2 rounded-sm" style={{ background: deviationColors.flat }} />below 0: estimated flat</span>
        <span>model estimates, not exact measurements</span>
      </>}>
      {(ids) => <DeviationShapes notes={visible} view={view} width={width} height={112} selectedId={selectedNoteId} {...ids} />}
    </Lane>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Harmony: estimated chord readings per beat, merged where consecutive beats agree.
// ---------------------------------------------------------------------------------------------------------------

const ChordShapes = memo(function ChordShapes({ blocks, view, width, height, clipId, hatchId }) {
  return (
    <g clipPath={`url(#${clipId})`}>
      {blocks.map((b, i) => {
        const x0 = timeToX(b.start, view, width) + 1;
        const w = Math.max(1, timeToX(b.end, view, width) - x0 - 1);
        if (!b.scored) return <rect key={i} x={x0} y={6} width={w} height={height - 12} rx={6} fill={`url(#${hatchId})`} />;
        const strength = b.weightMean ?? 0.5;
        const label = `${b.ambiguous ? "~" : ""}${prettyChord(b.chord)}`;
        return (
          <g key={i}>
            <rect x={x0} y={6} width={w} height={height - 12} rx={6} fill={`rgba(139,92,246,${0.1 + 0.32 * strength})`}
              stroke={b.ambiguous ? "rgba(196,181,253,0.55)" : "rgba(196,181,253,0.22)"} strokeDasharray={b.ambiguous ? "3 3" : undefined} />
            {w > label.length * 7 + 10 ? (
              <text x={x0 + 8} y={height / 2 + 4} fontSize="12" fontWeight="600" fill={b.ambiguous ? "#C4B5FD" : "#EDE9FE"} pointerEvents="none">{label}</text>
            ) : null}
          </g>
        );
      })}
    </g>
  );
});

function chordTip(b, t) {
  if (!b.scored) return <div>No harmonic reference here: the instrumental was silent or carried too little harmonic information.</div>;
  const beat = b.beats.find((x) => t >= x.start_s && t < x.end_s) || b.beats[0];
  const alts = Array.isArray(beat.top_interpretations) ? beat.top_interpretations.slice(0, 4) : null;
  return (
    <>
      <div className="mb-1 flex items-baseline justify-between gap-2">
        <span className="text-[13px] font-semibold text-fg">{prettyChord(b.chord)}</span>
        <span className="tabular-nums text-fg-faint">{formatTime(b.start, 1)}–{formatTime(b.end, 1)}</span>
      </div>
      <div>{qualityName(b.quality)} · estimated from the instrumental and bass, not a transcription</div>
      <div className="mt-1">Relative weight of this reading <span className="tabular-nums text-fg">{formatScore01(beat.top?.weight)}</span> <span className="text-fg-faint">(a plausibility, not a probability)</span></div>
      {b.ambiguous ? <div className="mt-1 text-violet-200">Several chord readings are plausible here.</div> : null}
      {beat.bass?.pitch_class ? <div className="mt-1">Bass: <span className="text-fg">{prettyPitch(beat.bass.pitch_class)}</span> <span className="text-fg-faint">(reliability {formatScore01(beat.bass.reliability)})</span></div> : <div className="mt-1 text-fg-faint">No clear bass note on this beat.</div>}
      {alts ? (
        <div className="mt-2 space-y-0.5 border-t border-line-soft pt-1.5">
          {alts.map((a) => (
            <div key={a.chord} className="flex justify-between tabular-nums"><span>{prettyChord(a.chord)}</span><span className="text-fg-faint">{formatScore01(a.weight)}</span></div>
          ))}
        </div>
      ) : null}
    </>
  );
}

export function ChordLane({ width }) {
  const { model, view } = useDashboard();
  const visible = useVisible(model.chords, view);
  const empty = !model.chords.length ? "No harmonic reference: chords could not be estimated for this recording." : null;
  return (
    <Lane id="chords" title="Harmony (estimated chords)" width={width} height={44} items={model.chords} hitTolerancePx={0} renderTooltip={chordTip} emptyMessage={empty}
      ariaLabel="Estimated chord readings over time."
      legend={<><span>~ several readings plausible</span><span>brighter = higher relative weight</span></>}>
      {(ids) => <ChordShapes blocks={visible} view={view} width={width} height={44} {...ids} />}
    </Lane>
  );
}

