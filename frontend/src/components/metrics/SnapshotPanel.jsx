import { formatCents, formatShare, formatSignedCents } from "../../lib/format.js";
import { AlertIcon, InfoIcon } from "../ui/Icons.jsx";
import { CentsTip, InfoTip, Panel, PanelHeader, Stat } from "../ui/primitives.jsx";

function tuningText(c) {
  if (c.tuningSource && c.tuningSource !== "accompaniment") return { value: "A440", hint: "standard tuning (fallback)" };
  if (c.tuningOffsetCents === null) return { value: "—", hint: null };
  return { value: formatSignedCents(c.tuningOffsetCents, 0), hint: "vs A440, from the instrumental" };
}

export function SnapshotPanel({ model }) {
  const c = model.coverage;
  const nc = model.noteChoice;
  const pp = model.pitchPrecision;
  const tuning = tuningText(c);
  return (
    <Panel className="flex h-full flex-col p-5">
      <PanelHeader title="What was analysed" subtitle="How much of the recording the scores rest on." />
      <div className="mt-4 grid grid-cols-2 gap-2">
        <Stat label="Vocal notes" value={c.notesDetected} hint={`${formatShare(pp.noteTimeShare)} with a pitch estimate`} />
        <Stat label="Vocal coverage" value={formatShare(c.voicedCoverage)} hint="of the song had a trackable voice"
          info={<InfoTip label="About vocal coverage">The share of the recording where a single clear voice could be tracked. Instrumental sections, very quiet singing and passages where backing vocals made the lead ambiguous are skipped rather than guessed.</InfoTip>} />
        <Stat label="Harmonic reference" value={nc.available ? formatShare(nc.songTimeShare) : "None"} hint={nc.available ? "of the song had usable chords" : "Note Choice not measured"} />
        <Stat label="Avg. est. deviation" value={formatCents(pp.meanAbsDeviation)} hint={pp.medianAbsDeviation !== null ? `median ${formatCents(pp.medianAbsDeviation)}` : null} info={<CentsTip />} />
        <Stat label="Tempo" value={c.tempoBpm ? `${c.tempoQuestionable ? "~" : ""}${Math.round(c.tempoBpm)} BPM` : "—"}
          hint={c.tempoBpm ? (c.tempoQuestionable ? "may be half or double time" : "from the drums") : "no beat detected"} />
        <Stat label="Tuning reference" value={tuning.value} hint={tuning.hint} />
      </div>
      {model.notices.length ? (
        <ul className="mt-3 space-y-2" aria-label="Analysis notes">
          {model.notices.map((n) => (
            <li key={n.id} className={`flex gap-2.5 rounded-xl border px-3 py-2.5 text-[12.5px] leading-snug ${n.tone === "warn" ? "border-amber-300/25 bg-amber-300/[0.06]" : "border-line-soft bg-ink-900/60"}`}>
              <span className={`mt-px shrink-0 ${n.tone === "warn" ? "text-amber-200" : "text-violet-300"}`}>{n.tone === "warn" ? <AlertIcon size={15} /> : <InfoIcon size={15} />}</span>
              <span>
                <span className="font-medium text-fg">{n.title}.</span> <span className="text-fg-muted">{n.text}</span>
              </span>
            </li>
          ))}
        </ul>
      ) : null}
    </Panel>
  );
}
