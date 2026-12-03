import { formatCents, formatDuration, formatScore01, formatTime } from "../../lib/format.js";
import { QUADRANTS, REVIEW_THRESHOLDS } from "../../lib/metrics.js";
import { SECTION_RULES } from "../../lib/reviewSections.js";
import { useDashboard } from "../../state/DashboardContext.jsx";
import { FocusIcon, PlayIcon, SparkIcon } from "../ui/Icons.jsx";
import { Button, InfoTip, Panel, PanelHeader, Pill } from "../ui/primitives.jsx";

const QUADRANT_TONE = {
  choice_high_precision_low: "Pitch",
  choice_low_precision_high: "Tension",
  both_low: "Tension + pitch",
  precision_low_only: "Pitch",
};

function SongReading({ model }) {
  const q = model.songQuadrant ? QUADRANTS[model.songQuadrant] : null;
  return (
    <div className="relative overflow-hidden rounded-2xl border border-violet-400/30 bg-gradient-to-br from-violet-600/90 via-violet-700/80 to-[#3b1a8a] p-5 text-white shadow-glow">
      <div className="pointer-events-none absolute -right-10 -top-12 h-40 w-40 rounded-full bg-violet-300/25 blur-3xl" aria-hidden="true" />
      <div className="relative">
        <div className="inline-flex items-center gap-1.5 rounded-full bg-white/15 px-2.5 py-1 text-[11.5px] font-medium">
          <SparkIcon size={13} />Overall reading
        </div>
        {q ? (
          <>
            <h3 className="mt-3 text-[19px] font-semibold leading-snug tracking-tight">{q.title}</h3>
            <p className="mt-1.5 text-[13.5px] leading-relaxed text-white/85">{q.text}</p>
          </>
        ) : (
          <p className="mt-3 text-[13.5px] text-white/85">There weren't enough scored notes to describe the performance as a whole.</p>
        )}
        <p className="mt-3 text-[12px] leading-relaxed text-white/70">
          These are estimates. Source separation, musical expression, genre and how busy the accompaniment is all influence them, and neither number judges artistic quality.
        </p>
      </div>
    </div>
  );
}

export function InsightsPanel() {
  const { model, playback, setSelection, zoomToRange } = useDashboard();
  const { suggestions, counts, judged } = model.review;
  const steady = counts.both_high || 0;
  const show = (s) => {
    setSelection({ start: s.start, end: s.end });
    zoomToRange(s.start, s.end);
  };
  return (
    <Panel className="flex h-full flex-col p-5">
      <PanelHeader title="Performance insights" subtitle="Where note choice and pitch execution tell different stories."
        info={
          <InfoTip label="How sections are picked">
            The vocal is split into phrases at rests of {SECTION_RULES.phraseGapS} s or more (long phrases are split at their
            largest rest). A phrase is judged on an axis only if it has at least {SECTION_RULES.minScoredNotes} scored notes and{" "}
            {SECTION_RULES.minScoredS} s of scored singing. It is suggested when its Note Choice is {REVIEW_THRESHOLDS.noteChoiceLowMax} or
            lower, or its Pitch Precision is below {REVIEW_THRESHOLDS.pitchPrecisionLowBelow.toFixed(2)}; up to {SECTION_RULES.maxSuggestions} of the
            most pronounced are listed. These thresholds are provisional choices for pointing you at passages, not musical rules.
          </InfoTip>
        } />
      <div className="mt-4"><SongReading model={model} /></div>
      <div className="mt-5 flex items-center justify-between">
        <h3 className="text-[12px] font-semibold uppercase tracking-[0.08em] text-fg-muted">Worth a listen</h3>
        {judged ? <span className="text-[12px] text-fg-faint">{steady} of {judged} phrases fit and were sung precisely</span> : null}
      </div>
      {suggestions.length ? (
        <ul className="mt-2 space-y-2">
          {suggestions.map((s) => {
            const q = QUADRANTS[s.quadrant];
            return (
              <li key={s.index} className="group rounded-2xl border border-line-soft bg-ink-900/60 p-3 transition-colors hover:border-violet-500/35">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <button type="button" onClick={() => show(s)} className="min-w-0 text-left">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-[13px] font-semibold tabular-nums text-fg">{formatTime(s.start)} – {formatTime(s.end)}</span>
                      <Pill tone="violet">{QUADRANT_TONE[s.quadrant]}</Pill>
                      <span className="text-[11.5px] text-fg-faint">{formatDuration(s.end - s.start)} · {s.noteCount} notes</span>
                    </div>
                    <div className="mt-1 text-[12.5px] text-fg-muted">{q.text}</div>
                    <div className="mt-1.5 flex flex-wrap gap-x-3 text-[12px] tabular-nums text-fg-faint">
                      <span>Note Choice <span className="text-fg-muted">{s.noteChoice.score ?? "—"}</span></span>
                      <span>Pitch Precision <span className="text-fg-muted">{formatScore01(s.pitchPrecision)}</span></span>
                      <span>avg. est. deviation <span className="text-fg-muted">{formatCents(s.meanAbsDeviation)}</span></span>
                    </div>
                  </button>
                  <div className="flex shrink-0 gap-1.5">
                    <Button size="sm" variant="secondary" onClick={() => playback.playRange(s.start, s.end)}><PlayIcon size={12} />Listen</Button>
                    <Button size="sm" variant="ghost" onClick={() => show(s)} aria-label={`Show ${formatTime(s.start)} to ${formatTime(s.end)} on the timeline`}><FocusIcon size={14} />Show</Button>
                  </div>
                </div>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="mt-2 rounded-2xl border border-dashed border-line px-4 py-6 text-center text-[12.5px] text-fg-muted">
          {judged ? "No phrase stood out against the review thresholds. You can still browse the timeline and notes." : "There were not enough scored phrases to suggest sections."}
        </p>
      )}
    </Panel>
  );
}
