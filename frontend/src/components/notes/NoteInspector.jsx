import { CONTEXT_RULE_TEXT, NC_STATUS } from "../../lib/analysisModel.js";
import { formatDuration, formatScore01, formatShare, formatSignedCents, formatTime, prettyChord, prettyPitch, qualityName } from "../../lib/format.js";
import { noteChoiceLabel } from "../../lib/metrics.js";
import { noteChoiceRamp, pitchPrecisionRamp, rampColor } from "../../theme/tokens.js";
import { useDashboard } from "../../state/DashboardContext.jsx";
import { ChevronDownIcon, ChevronLeftIcon, ChevronRightIcon, MusicIcon, PlayIcon } from "../ui/Icons.jsx";
import { Button, CentsTip, IconButton, InfoTip, Panel, PanelHeader, Pill } from "../ui/primitives.jsx";

const LEAD_IN_S = 0.4; // a short lead-in so the note is heard in context

function Bar({ value, max, color }) {
  return (
    <div className="h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
      <div className="h-full rounded-full" style={{ width: `${Math.max(0, Math.min(1, value / max)) * 100}%`, background: color }} />
    </div>
  );
}

function KV({ k, v, hint }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-line-soft py-1.5 last:border-0">
      <dt className="text-fg-faint">{k}{hint ? <span className="ml-1 text-[11px] text-fg-faint/80">{hint}</span> : null}</dt>
      <dd className="text-right tabular-nums text-fg-muted">{v}</dd>
    </div>
  );
}

function ChordContext({ n }) {
  const dc = n.dominantChord;
  if (n.ncStatus !== NC_STATUS.scored) return <p className="text-[12.5px] text-fg-muted">{n.ncStatusText}</p>;
  return (
    <div className="space-y-2 text-[12.5px]">
      {dc ? (
        <div className="flex flex-wrap items-baseline gap-x-2">
          <span className="text-fg-faint">Estimated chord</span>
          <span className="text-[15px] font-semibold text-fg">{prettyChord(dc.chord)}</span>
          <span className="text-fg-faint">{qualityName(dc.quality)}</span>
        </div>
      ) : null}
      {dc ? (
        <div className="grid grid-cols-2 gap-3">
          <div>
            <div className="mb-1 flex justify-between text-[11.5px] text-fg-faint"><span>Reading weight</span><span className="tabular-nums">{formatScore01(dc.weight)}</span></div>
            <Bar value={dc.weight ?? 0} max={1} color="#A78BFA" />
          </div>
          <div>
            <div className="mb-1 flex justify-between text-[11.5px] text-fg-faint"><span>Root weight</span><span className="tabular-nums">{formatScore01(dc.root_weight)}</span></div>
            <Bar value={dc.root_weight ?? 0} max={1} color="#C4B5FD" />
          </div>
        </div>
      ) : null}
      <p className="text-[12px] text-fg-faint">
        Weights are relative plausibilities among chord readings, not probabilities; the chord is an estimate from the instrumental, not a transcription.
        {dc?.bass_pitch_class ? <> Bass heard: <span className="text-fg-muted">{prettyPitch(dc.bass_pitch_class)}</span>.</> : " No clear bass note here."}
      </p>
      {n.identitySpread !== null && n.identitySpread >= 1 / 3 - 1e-9 ? (
        <p className="rounded-lg border border-violet-500/25 bg-violet-500/[0.06] px-2.5 py-1.5 text-[12px] text-violet-100">
          Plausible chord readings disagree about how this note fits, so its score is an average over them.
        </p>
      ) : null}
      {n.contextLifted ? (
        <p className="rounded-lg border border-line-soft bg-ink-900/60 px-2.5 py-1.5 text-[12px] text-fg-muted">
          <span className="font-medium text-fg">Melodic context:</span> {CONTEXT_RULE_TEXT[n.contextRule] || "recognised embellishment"} Treated as a stable note.
        </p>
      ) : null}
    </div>
  );
}

function Advanced({ n }) {
  return (
    <details className="group mt-4 rounded-xl border border-line-soft bg-ink-900/50 px-3.5 py-2.5">
      <summary className="flex cursor-pointer list-none items-center justify-between text-[12.5px] font-medium text-fg-muted hover:text-fg">
        Advanced details
        <ChevronDownIcon size={15} className="transition-transform group-open:rotate-180" />
      </summary>
      <div className="mt-2 grid gap-x-6 text-[12px] md:grid-cols-2">
        <dl>
          <div className="pb-1 pt-1 text-[11px] font-semibold uppercase tracking-[0.08em] text-fg-faint">Harmonic analysis</div>
          <KV k="Harmonic compatibility" hint="(0–1)" v={formatScore01(n.hRaw)} />
          <KV k="Context-adjusted" hint="(0–1)" v={formatScore01(n.hAdjusted)} />
          <KV k="Rule-uncertainty band" v={n.ruleBand ? `${formatScore01(n.ruleBand[0])}–${formatScore01(n.ruleBand[1])}` : "—"} />
          <KV k="Chord-identity spread" v={formatScore01(n.identitySpread)} />
          <KV k="Context rule" v={n.contextRule ? n.contextRule.toLowerCase() : "none"} />
          <KV k="Reference status" v={n.reasonCode ?? "—"} />
          <KV k="Beat grid estimated" v={formatShare(n.beatExtrapolatedShare)} />
          <KV k="Bass reliability" v={formatScore01(n.dominantChord?.bass_reliability)} />
          {n.hypotheses ? (
            <>
              <div className="pb-1 pt-2 text-[11px] font-semibold uppercase tracking-[0.08em] text-fg-faint">Top chord readings (relative weight)</div>
              {n.hypotheses.map((h) => (
                <KV key={h.chord} k={prettyChord(h.chord)} v={`${formatScore01(h.weight)} · cos ${formatScore01(h.cosine)} · bass ${h.bass_loglik >= 0 ? "+" : ""}${formatScore01(h.bass_loglik)}`} />
              ))}
            </>
          ) : (
            <p className="pt-2 text-fg-faint">Run with detailed diagnostics to see alternative chord readings.</p>
          )}
        </dl>
        <dl>
          <div className="pb-1 pt-1 text-[11px] font-semibold uppercase tracking-[0.08em] text-fg-faint">Pitch analysis</div>
          <KV k="Model estimate (signed)" v={formatSignedCents(n.predictedDeviationCents)} />
          <KV k="Raw deviation from note grid" hint="(not the estimate)" v={formatSignedCents(n.rawCoreDeviationCents)} />
          <KV k="Previous linear index" v={formatScore01(n.linearIndex)} />
          <KV k="CREPE confidence (mean)" v={formatScore01(n.crepeConfidence)} />
          <KV k="Voiced frames" v={n.voicedFrames ?? "—"} />
          {n.experts ? (
            <>
              <KV k="Contour expert" v={formatSignedCents(n.experts.rf)} />
              <KV k="Natural-offset expert" v={formatSignedCents(n.experts.natural)} />
              <KV k="Gate weight on contour expert" v={formatScore01(n.experts.gateWeightRf)} />
            </>
          ) : null}
          <KV k="Applicability" v={n.applicabilityFlags.length ? n.applicabilityFlags.map((f) => f.replaceAll("_", " ").toLowerCase()).join(", ") : "within training range"} />
        </dl>
      </div>
    </details>
  );
}

export function NoteInspector() {
  const { model, selectedNoteId, stepNote, playback } = useDashboard();
  const n = selectedNoteId !== null ? model.noteById.get(selectedNoteId) : null;
  return (
    <Panel className="h-full p-5">
      <PanelHeader title="Note inspector" subtitle="Everything measured for one sung note."
        actions={
          <>
            <IconButton label="Previous note" onClick={() => stepNote(-1)} disabled={!model.notes.length}><ChevronLeftIcon size={16} /></IconButton>
            <IconButton label="Next note" onClick={() => stepNote(1)} disabled={!model.notes.length}><ChevronRightIcon size={16} /></IconButton>
          </>
        } />
      {!n ? (
        <div className="mt-6 flex flex-col items-center justify-center rounded-2xl border border-dashed border-line px-6 py-12 text-center">
          <MusicIcon size={22} className="text-violet-300" />
          <p className="mt-3 text-[13px] text-fg-muted">Select a note on the timeline or in the note list to inspect and hear it.</p>
        </div>
      ) : (
        <div className="mt-4 animate-fade-up" key={n.id}>
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <div className="flex items-baseline gap-2">
                <span className="text-[30px] font-semibold leading-none tracking-tight">{prettyPitch(n.pitchName)}</span>
                <span className="text-[12.5px] text-fg-faint">note #{n.id + 1}</span>
              </div>
              <div className="mt-1.5 text-[12.5px] tabular-nums text-fg-muted">
                {formatTime(n.start, 2)} – {formatTime(n.end, 2)} · {formatDuration(n.duration)}
              </div>
            </div>
            <Button variant="primary" onClick={() => playback.playRange(Math.max(0, n.start - LEAD_IN_S), n.end + 0.15)} title="Plays the note with a short lead-in">
              <PlayIcon size={14} />Play note
            </Button>
          </div>

          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            <div className="rounded-2xl border border-line-soft bg-ink-900/60 p-3.5">
              <div className="text-[11.5px] font-medium uppercase tracking-[0.06em] text-fg-faint">Note Choice</div>
              {n.ncScore !== null ? (
                <>
                  <div className="mt-1 flex items-baseline gap-1">
                    <span className="text-[26px] font-semibold tabular-nums" style={{ color: rampColor(noteChoiceRamp, n.ncScore) }}>{n.ncScore}</span>
                    <span className="text-fg-faint">/10</span>
                  </div>
                  <div className="text-[12.5px] text-fg-muted">{noteChoiceLabel(n.ncScore)}</div>
                </>
              ) : (
                <>
                  <div className="mt-1 text-[26px] font-semibold text-fg-faint">—</div>
                  <Pill tone="muted">Not scored</Pill>
                </>
              )}
            </div>
            <div className="rounded-2xl border border-line-soft bg-ink-900/60 p-3.5">
              <div className="flex items-center gap-1 text-[11.5px] font-medium uppercase tracking-[0.06em] text-fg-faint">Pitch Precision <CentsTip /></div>
              {n.ppScore !== null ? (
                <>
                  <div className="mt-1 text-[26px] font-semibold tabular-nums" style={{ color: rampColor(pitchPrecisionRamp, n.ppScore) }}>{formatScore01(n.ppScore)}</div>
                  <div className="text-[12.5px] text-fg-muted">
                    estimated {formatSignedCents(n.predictedDeviationCents)}
                    {Math.abs(n.predictedDeviationCents) >= 1 ? (n.predictedDeviationCents > 0 ? " · sharp" : " · flat") : ""}
                  </div>
                </>
              ) : (
                <>
                  <div className="mt-1 text-[26px] font-semibold text-fg-faint">—</div>
                  <Pill tone="muted">No estimate</Pill>
                </>
              )}
            </div>
          </div>

          <div className="mt-4">
            <div className="mb-2 flex items-center gap-1 text-[12px] font-semibold uppercase tracking-[0.08em] text-fg-muted">
              Harmony context
              <InfoTip label="About harmony context">
                Why this note scored as it did: the chord reading that dominated while it was sung, how strongly that reading
                stood out from the alternatives, and whether a melodic pattern (passing or neighbour note, suspension,
                anticipation) explains a tension. The vocal itself never influences which chord is estimated.
              </InfoTip>
            </div>
            <ChordContext n={n} />
          </div>
          {n.applicabilityFlags.length ? (
            <p className="mt-3 text-[12px] text-amber-200">This note's length or pitch is outside the range the intonation model was trained on, so its estimate is less certain.</p>
          ) : null}
          <Advanced n={n} />
        </div>
      )}
    </Panel>
  );
}
