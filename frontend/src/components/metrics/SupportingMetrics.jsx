import { useState } from "react";
import { formatCents, formatShare, formatSignedCents } from "../../lib/format.js";
import { leanDirection } from "../../lib/metrics.js";
import { AlertIcon } from "../ui/Icons.jsx";
import { InfoTip, Modal, Panel } from "../ui/primitives.jsx";

// The supporting metrics: compact tiles in a two-column grid. Each tile opens its full description by double-click,
// by Enter / Space when focused, or by its info icon (hover or focus previews the short description), so the
// details are reachable with a mouse, a keyboard and a touch screen alike. Notices from the view model are shown in
// the details of the tile they qualify; a tile carrying a warning has a marker.

const LEAN_TEXT = { sharp: "Estimated sharp", flat: "Estimated flat", none: "No clear lean" };

function tuning(c) {
  if (c.tuningSource && c.tuningSource !== "accompaniment") return { value: "A440", hint: "standard tuning (fallback)" };
  if (c.tuningOffsetCents === null) return { value: "—", hint: "not estimated" };
  return { value: formatSignedCents(c.tuningOffsetCents, 0), hint: "vs A440, from the instrumental" };
}

/** The tiles' content. Pure apart from formatting, so every value stays traceable to the view model. */
function buildMetrics(model) {
  const c = model.coverage;
  const nc = model.noteChoice;
  const pp = model.pitchPrecision;
  const t = tuning(c);
  const lean = leanDirection(pp.meanSignedDeviation);
  const total = c.notesDetected;
  return [
    {
      key: "notes", label: "Vocal notes", value: total ?? "—", hint: `${pp.notesScored} scored for pitch`,
      summary: "The number of separate sung notes found in the lead vocal.",
      body: [
        "A note is a stretch of the tracked lead vocal that stays on one semitone. Each note is scored on its own, and a note is only scored where the measurement is reliable, so the scored counts can be lower than the total.",
      ],
      facts: [
        ["Scored for Note Choice", nc.available ? `${nc.notesScored} of ${nc.notesTotal}` : "none (no harmonic reference)"],
        ["Scored for Pitch Precision", `${pp.notesScored} of ${pp.notesTotal}`],
        ...(nc.available && nc.notesContextLifted !== null ? [["Recognised passing or neighbour notes", `${nc.notesContextLifted}`]] : []),
      ],
    },
    {
      key: "coverage", label: "Vocal coverage", value: formatShare(c.voicedCoverage), hint: "of the song had a tracked voice",
      summary: "The share of the recording where a single clear voice could be tracked.",
      body: [
        "Instrumental sections, very quiet singing, and passages where backing vocals made the lead ambiguous are skipped rather than guessed, so the scores describe only the tracked part of the vocal.",
      ],
    },
    {
      key: "harmonicReference", label: "Harmonic reference", value: nc.available ? formatShare(nc.songTimeShare) : "None",
      hint: nc.available ? "of the song had usable harmony" : "Note Choice not measured",
      summary: "The share of the recording where usable instrumental harmony could be established to compare your notes with.",
      body: [
        "Note Choice compares each sung note with the chords estimated from the instrumental. This is the share of the song where the instrumental gave enough harmonic information to do that.",
        "It measures whether a reference was available. It is not a measure of your singing, and not a measure of how accurate the estimated chords are. Notes outside it are left unscored, not scored low.",
      ],
    },
    {
      key: "deviation", label: "Average estimated deviation", value: formatCents(pp.meanAbsDeviation),
      hint: pp.medianAbsDeviation !== null ? `median ${formatCents(pp.medianAbsDeviation)}` : null,
      summary: "The average distance, in cents, between each note's pitch centre and where the model expects it.",
      body: [
        "A cent is one hundredth of a semitone: neighbouring piano keys are 100 cents apart, so 10 cents is a tenth of the way to the next key.",
        "This is the duration-weighted average of the intonation model's estimate per note, regardless of direction. It is an estimate, not an exact measurement of the pitch you intended. Even reference-quality vocals average about 10 cents.",
      ],
    },
    {
      key: "lean", label: "Average lean", value: formatSignedCents(pp.meanSignedDeviation), hint: lean ? LEAN_TEXT[lean] : null,
      summary: "Whether the notes are estimated to sit sharp (+) or flat (−) on average.",
      body: [
        "The duration-weighted average of the signed estimated deviations: positive values mean the notes are estimated to sit sharp on average, negative values flat. Sharp and flat notes cancel out in it, so a small lean can hide large deviations in both directions.",
        "It is an estimated overall tendency, not a definitive measurement of the pitch you intended.",
      ],
    },
    {
      key: "tempo", label: "Tempo", value: c.tempoBpm ? `${c.tempoQuestionable ? "~" : ""}${Math.round(c.tempoBpm)} BPM` : "—",
      hint: c.tempoBpm ? (c.tempoQuestionable ? "may be half or double time" : "from the drums") : "no beat detected",
      summary: "The tempo estimated from the separated drums.",
      body: [
        "The beat grid from the drums places the chord estimates in time, so it affects Note Choice but not Pitch Precision. A tempo marked “~” lies outside the usual range and may be half or double the felt tempo.",
      ],
    },
    {
      key: "tuning", label: "Tuning reference", value: t.value, hint: t.hint,
      summary: "The tuning your notes are measured against, as an offset from standard A440 tuning.",
      body: [
        "Many recordings are not tuned exactly to A440. The reference is estimated from the instrumental, because fixed-pitch instruments define the pitches a singer aims at, so a singer in tune with a slightly sharp band is not marked sharp.",
      ],
    },
    {
      key: "noReference", label: "Notes without harmonic reference", value: nc.notesWithoutReference,
      hint: nc.available ? "unscored, not scored low" : "no harmonic reference at all",
      summary: "Notes that were not given a Note Choice score because no usable instrumental harmony could be established around them.",
      body: [
        "These notes were sung where the instrumental was silent, too quiet or otherwise unusable as a harmonic reference. They are unscored: they do not count as low scores and do not lower your Average Note Choice.",
        ...(nc.available && nc.notesUninformative > 0
          ? [`A further ${nc.notesUninformative} note${nc.notesUninformative === 1 ? " was" : "s were"} unscored because the instrumental carried too little harmonic information to identify a chord.`]
          : []),
      ],
    },
  ].map((m) => ({ ...m, notices: model.notices.filter((n) => n.card === m.key) }));
}

function Tile({ m, onOpen }) {
  const warn = m.notices.some((n) => n.tone === "warn");
  return (
    <div role="button" tabIndex={0} aria-haspopup="dialog" aria-label={`${m.label}: ${m.value}. Open details`}
      title="Double-click for details" onDoubleClick={onOpen}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onOpen();
        }
      }}
      className="group min-w-0 cursor-default select-none rounded-2xl border border-line-soft bg-ink-900/70 px-3.5 py-2.5 transition-colors hover:border-line-strong hover:bg-ink-900">
      <div className="flex items-start gap-1">
        <span className="min-w-0 text-[11px] font-medium uppercase leading-tight tracking-[0.05em] text-fg-faint">{m.label}</span>
        {warn ? <AlertIcon size={13} className="shrink-0 text-amber-200" title="Has a warning" /> : null}
        <InfoTip label={`About ${m.label.toLowerCase()}`} onActivate={onOpen}>{m.summary}</InfoTip>
      </div>
      <div className="mt-0.5 text-[18px] font-semibold tabular-nums leading-snug text-fg">{m.value}</div>
      {m.hint ? <div className="text-[12px] leading-snug text-fg-muted">{m.hint}</div> : null}
    </div>
  );
}

function Details({ m, onClose }) {
  return (
    <Modal open={Boolean(m)} onClose={onClose} title={m?.label ?? ""} size="sm">
      {m ? (
        <>
          <div className="flex items-baseline gap-2">
            <span className="text-[28px] font-semibold tabular-nums text-fg">{m.value}</span>
            {m.hint ? <span className="text-[13px] text-fg-muted">{m.hint}</span> : null}
          </div>
          <p className="mt-3 text-fg">{m.summary}</p>
          {m.body.map((p) => <p key={p} className="mt-2">{p}</p>)}
          {m.facts?.length ? (
            <dl className="mt-3 space-y-1 rounded-xl border border-line-soft bg-ink-850 px-3.5 py-2.5">
              {m.facts.map(([k, v]) => (
                <div key={k} className="flex justify-between gap-4">
                  <dt>{k}</dt>
                  <dd className="tabular-nums text-fg">{v}</dd>
                </div>
              ))}
            </dl>
          ) : null}
          {m.notices.map((n) => (
            <p key={n.id} className={`mt-3 rounded-xl border px-3.5 py-2.5 ${n.tone === "warn" ? "border-amber-300/25 bg-amber-300/[0.06]" : "border-line-soft bg-ink-850"}`}>
              <span className={`font-medium ${n.tone === "warn" ? "text-amber-200" : "text-fg"}`}>{n.title}.</span> {n.text}
            </p>
          ))}
        </>
      ) : null}
    </Modal>
  );
}

export function SupportingMetrics({ model }) {
  const metrics = buildMetrics(model);
  const [openKey, setOpenKey] = useState(null);
  const open = metrics.find((m) => m.key === openKey) ?? null;
  return (
    <Panel className="h-full p-4" aria-label="Supporting metrics">
      <div className="grid h-full grid-cols-2 content-start gap-2">
        {metrics.map((m) => <Tile key={m.key} m={m} onOpen={() => setOpenKey(m.key)} />)}
      </div>
      <Details m={open} onClose={() => setOpenKey(null)} />
    </Panel>
  );
}
