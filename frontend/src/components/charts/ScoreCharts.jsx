import { useMemo } from "react";
import { CONTEXT_RULE_TEXT } from "../../lib/analysisModel.js";
import { formatScore01, formatSignedCents, formatTime, prettyChord, prettyPitch } from "../../lib/format.js";
import { leanDirection, noteChoiceLabel } from "../../lib/metrics.js";
import { deviationAxisLimit } from "../../lib/lineSeries.js";
import { isFullView } from "../../lib/timeScale.js";
import { chartColors, deviationColors } from "../../theme/tokens.js";
import { useDashboard } from "../../state/DashboardContext.jsx";
import { FitIcon, ZoomInIcon, ZoomOutIcon } from "../ui/Icons.jsx";
import { IconButton, InfoTip, Panel } from "../ui/primitives.jsx";
import { TimeChart } from "./TimeChart.jsx";

// The three note-level time charts. Each plots the per-note values exactly as the view model holds them
// (lib/metrics.js transforms, nothing re-derived): flat at each note's value over its real start-end, joined by
// straight connectors inside vocal passages (see lib/lineSeries.js). Unscored notes are hatched, rests are empty.

const HOW_TO = (
  <>
    <span className="block">Click anywhere on a chart to jump there, or drag to scrub; the recording, the other charts and the notes list follow.</span>
    <span className="mt-1.5 block">Zoom with the buttons, Ctrl/⌘ + scroll or a trackpad pinch; pan with Shift + scroll or a sideways swipe. All charts zoom together.</span>
    <span className="mt-1.5 block">With a chart focused: ← → previous / next note, + − zoom, 0 whole recording. Space plays or pauses.</span>
  </>
);

function ViewControls() {
  const { model, view, zoom, fitView } = useDashboard();
  const full = isFullView(view, model.duration);
  return (
    <div className="flex shrink-0 items-center gap-1">
      <IconButton label="Zoom out" className="!h-7 !w-7" onClick={() => zoom(1 / 0.6)} disabled={full}><ZoomOutIcon size={15} /></IconButton>
      <IconButton label="Zoom in" className="!h-7 !w-7" onClick={() => zoom(0.6)}><ZoomInIcon size={15} /></IconButton>
      <IconButton label="Show the whole recording" className="!h-7 !w-7" onClick={fitView} disabled={full}><FitIcon size={15} /></IconButton>
    </div>
  );
}

function ChartPanel({ title, legend, className = "", children }) {
  const { model, view } = useDashboard();
  const zoomed = !isFullView(view, model.duration);
  return (
    <Panel className={`flex min-w-0 flex-col p-4 ${className}`}>
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-1.5">
            <h2 className="text-[14.5px] font-semibold tracking-tight">{title}</h2>
            <InfoTip label={`How to use the ${title} chart`}>{HOW_TO}</InfoTip>
          </div>
          {/* one line from md up, where charts sit side by side, so equally wide charts keep identical plot geometry */}
          <div className="mt-0.5 flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[12px] text-fg-muted md:flex-nowrap md:overflow-hidden md:whitespace-nowrap">
            {legend}
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {zoomed ? <span className="text-[12px] tabular-nums text-violet-200" data-view-range>{formatTime(view.start)}–{formatTime(view.end)}</span> : null}
          <ViewControls />
        </div>
      </div>
      <div className="mt-2 flex min-h-0 flex-1 flex-col">{children}</div>
    </Panel>
  );
}

const Hatch = () => (
  <span className="inline-flex items-center gap-1">
    <span className="inline-block h-2.5 w-3 rounded-sm" style={{ background: "repeating-linear-gradient(45deg, rgba(255,255,255,0.22) 0 1.5px, transparent 1.5px 4px)" }} />
    not scored
  </span>
);

function TipHead({ n }) {
  return (
    <div className="mb-1 flex items-baseline justify-between gap-2">
      <span className="text-[13px] font-semibold text-fg">{prettyPitch(n.pitchName)}</span>
      <span className="tabular-nums text-fg-faint">{formatTime(n.start, 1)}–{formatTime(n.end, 1)}</span>
    </div>
  );
}

const LEAN_WORD = { sharp: "estimated sharp", flat: "estimated flat" };

function deviationLine(n) {
  const dir = LEAN_WORD[leanDirection(n.predictedDeviationCents)];
  return (
    <div className="mt-0.5">
      Estimated deviation <span className="tabular-nums text-fg">{formatSignedCents(n.predictedDeviationCents)}</span>{dir ? ` (${dir})` : ""}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Note Choice over time: the displayed 0-10 integer per note (context-adjusted H through the established map).
// ---------------------------------------------------------------------------------------------------------------

const NC_DOMAIN = [-0.5, 10.5]; // half a step of margin so notes at 0 and 10 are not drawn on the frame
const NC_TICKS = [{ v: 0, label: "0" }, { v: 2 }, { v: 4 }, { v: 5, label: "5", emphasis: "dashed" }, { v: 6 }, { v: 8 }, { v: 10, label: "10" }];
const ncValue = (n) => n.ncScore;

function noteChoiceTip(n) {
  return (
    <>
      <TipHead n={n} />
      {n.ncScore === null ? (
        <div>{n.ncStatusText}</div>
      ) : (
        <>
          <div className="text-fg">Note Choice <span className="font-semibold tabular-nums">{n.ncScore}</span>/10 · {noteChoiceLabel(n.ncScore)}</div>
          {n.dominantChord ? <div className="mt-0.5">Estimated chord <span className="text-fg">{prettyChord(n.dominantChord.chord)}</span></div> : null}
          {n.contextLifted ? <div className="mt-0.5 text-violet-200">{CONTEXT_RULE_TEXT[n.contextRule] || "Recognised melodic embellishment."}</div> : null}
        </>
      )}
    </>
  );
}

export function NoteChoiceChart({ className }) {
  const { model } = useDashboard();
  const nc = model.noteChoice;
  const empty = !model.notes.length ? "No vocal notes were detected." : !nc.available ? `Note Choice was not measured. ${nc.unavailableReason}` : null;
  return (
    <ChartPanel className={className} title="Note Choice Over Time" legend={<><span>0 clash · <span className="text-violet-200">5 tension</span> · 10 chord tone</span><Hatch /></>}>
      <TimeChart chartId="nc" domain={NC_DOMAIN} ticks={NC_TICKS} valueOf={ncValue} color={chartColors.noteChoice}
        renderTooltip={noteChoiceTip} emptyMessage={empty}
        ariaLabel="Note Choice over time, 0 to 10 per note. Click or drag to move the playback position; left and right arrows move between notes." />
    </ChartPanel>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Pitch Precision over time: the per-note sigmoid score of the model's predicted |deviation|.
// ---------------------------------------------------------------------------------------------------------------

const PP_DOMAIN = [-0.05, 1.05];
const PP_TICKS = [{ v: 0, label: "0" }, { v: 0.25 }, { v: 0.5, label: "0.5" }, { v: 0.75 }, { v: 1, label: "1" }];
const ppValue = (n) => n.ppScore;

function precisionTip(n) {
  return (
    <>
      <TipHead n={n} />
      {n.ppScore === null ? (
        <div>No pitch estimate for this note (too few stable pitch frames).</div>
      ) : (
        <>
          <div className="text-fg">Pitch Precision <span className="font-semibold tabular-nums">{formatScore01(n.ppScore)}</span></div>
          {deviationLine(n)}
          {n.applicabilityFlags.length ? <div className="mt-0.5 text-amber-200">Outside the model's training range: less certain.</div> : null}
        </>
      )}
    </>
  );
}

export function PitchPrecisionChart({ className }) {
  const { model } = useDashboard();
  return (
    <ChartPanel className={className} title="Pitch Precision Over Time" legend={<><span>1 precise · 0.5 ≈ 25 ¢ · 0 ≥ 50 ¢</span><Hatch /></>}>
      <TimeChart chartId="pp" domain={PP_DOMAIN} ticks={PP_TICKS} valueOf={ppValue} color={chartColors.pitchPrecision}
        renderTooltip={precisionTip} emptyMessage={!model.notes.length ? "No vocal notes were detected." : null}
        ariaLabel="Pitch Precision over time, 0 to 1 per note. Click or drag to move the playback position; left and right arrows move between notes." />
    </ChartPanel>
  );
}

// ---------------------------------------------------------------------------------------------------------------
// Estimated sharp / flat over time: the frozen model's signed prediction per note, in cents, NOT clamped (the 50 c
// bound belongs to the Pitch Precision transform, not to the prediction). The axis grows to fit the largest value.
// ---------------------------------------------------------------------------------------------------------------

const devValue = (n) => n.predictedDeviationCents;
const DEV_SPLIT = { above: deviationColors.sharp, below: deviationColors.flat };

function deviationTip(n) {
  return (
    <>
      <TipHead n={n} />
      {n.predictedDeviationCents === null ? (
        <div>No pitch estimate for this note (too few stable pitch frames).</div>
      ) : (
        <>
          {deviationLine(n)}
          <div className="mt-0.5">Pitch Precision <span className="tabular-nums text-fg">{formatScore01(n.ppScore)}</span></div>
        </>
      )}
    </>
  );
}

const signedLabel = (v) => (v === 0 ? "0" : `${v > 0 ? "+" : "−"}${Math.abs(v)}`);

export function DeviationChart({ className }) {
  const { model } = useDashboard();
  const lim = useMemo(() => deviationAxisLimit(model.notes), [model.notes]);
  const { domain, ticks } = useMemo(() => {
    const step = lim > 100 ? 50 : 25;
    const tk = [];
    for (let v = -lim; v <= lim + 1e-9; v += step) {
      tk.push({ v, label: Math.abs(v) % 50 === 0 || v === lim || v === -lim ? signedLabel(v) : undefined, emphasis: v === 0 ? "solid" : undefined });
    }
    return { domain: [-lim * 1.06, lim * 1.06], ticks: tk };
  }, [lim]);
  return (
    <ChartPanel className={className} title="Estimated Sharp / Flat Over Time"
      legend={<>
        <span className="inline-flex items-center gap-1.5"><span className="inline-block h-0.5 w-3 rounded" style={{ background: deviationColors.sharp }} />above 0 ¢: estimated sharp</span>
        <span className="inline-flex items-center gap-1.5"><span className="inline-block h-0.5 w-3 rounded" style={{ background: deviationColors.flat }} />below 0 ¢: estimated flat</span>
        <span className="hidden sm:inline">cents, model estimates per note</span>
        <Hatch />
      </>}>
      <TimeChart chartId="dev" domain={domain} ticks={ticks} valueOf={devValue} split={DEV_SPLIT}
        renderTooltip={deviationTip} emptyMessage={!model.notes.length ? "No vocal notes were detected." : null}
        ariaLabel="Estimated signed pitch deviation per note in cents over time; above zero is estimated sharp, below is estimated flat. Click or drag to move the playback position." />
    </ChartPanel>
  );
}
