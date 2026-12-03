import { formatCents, formatScore01, formatShare, formatSignedCents } from "../../lib/format.js";
import { CentsTip, InfoTip, Panel, Pill } from "../ui/primitives.jsx";
import { ArcGauge, SegmentedGauge } from "./Gauges.jsx";

function CardShell({ title, question, info, children, footer }) {
  return (
    <Panel className="flex h-full flex-col p-5">
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-1.5">
            <h2 className="text-[15px] font-semibold tracking-tight">{title}</h2>
            {info}
          </div>
          <p className="mt-0.5 text-[13px] text-fg-muted">{question}</p>
        </div>
      </div>
      <div className="mt-2 flex-1">{children}</div>
      {footer ? <div className="mt-3 border-t border-line-soft pt-3">{footer}</div> : null}
    </Panel>
  );
}

function Row({ label, value, info }) {
  return (
    <div className="flex items-center justify-between gap-3 py-1 text-[12.5px]">
      <span className="flex items-center gap-1 text-fg-faint">{label}{info}</span>
      <span className="tabular-nums text-fg-muted">{value}</span>
    </div>
  );
}

export function NoteChoiceCard({ nc }) {
  return (
    <CardShell
      title="Note Choice"
      question="How well do the notes in your vocals fit the instrumental?"
      info={
        <InfoTip label="About Note Choice">
          Each sung note is compared with the chords estimated from the instrumental and bass at that moment: chord tones
          score 10, stable extensions 8, tensions 5 and clashes 0, with values in between when several chord readings are
          plausible. Passing and neighbour notes are recognised and treated as stable. The song score comes from the
          duration-weighted average. A low score is not a mistake in itself: tension is often deliberate. This 0–10 scale is
          a provisional presentation of a music-theory measure, not a validated listener rating.
        </InfoTip>
      }
      footer={
        nc.available ? (
          <>
            <BandShares bands={nc.bandShares} />
            <Row label="Harmonic reference" value={`${formatShare(nc.songTimeShare)} of the song`}
              info={<InfoTip label="About harmonic reference">The share of the song where the instrumental gave enough harmonic information to estimate chords. Notes outside it are left unscored, not scored low.</InfoTip>} />
            <Row label="Notes scored" value={`${nc.notesScored} of ${nc.notesTotal}`} />
            {nc.notesContextLifted ? <Row label="Recognised passing / neighbour notes" value={nc.notesContextLifted} /> : null}
          </>
        ) : (
          <Row label="Notes scored" value={`0 of ${nc.notesTotal}`} />
        )
      }
    >
      <SegmentedGauge score={nc.available ? nc.score : null} label={nc.available ? `Note Choice ${nc.score} out of 10` : "Note Choice not measured"}>
        {nc.available ? (
          <>
            <div className="flex items-baseline gap-1">
              <span className="text-[54px] font-semibold leading-none tabular-nums tracking-tight">{nc.score}</span>
              <span className="text-[15px] text-fg-faint">/10</span>
            </div>
            <div className="mt-2 text-[12px] text-fg-faint">provisional 0–10 scale</div>
          </>
        ) : (
          <>
            <span className="text-[40px] font-semibold leading-none text-fg-faint">—</span>
            <div className="mt-2"><Pill tone="muted">Not measured</Pill></div>
          </>
        )}
      </SegmentedGauge>
      {nc.available ? <p className="mt-1 text-center text-[14px] font-medium text-violet-200">{nc.label}</p> : null}
      {!nc.available ? (
        <p className="mx-auto mt-1 max-w-sm text-center text-[12.5px] leading-relaxed text-fg-muted">
          {nc.unavailableReason} <span className="text-fg-faint">This is not a low score; it could not be measured.</span>
        </p>
      ) : null}
    </CardShell>
  );
}

const BAND_COLORS = ["#F0679A", "#E68CC4", "#C7A6F2", "#B394F7", "#9F7AFA", "#7C4DFF"];

function ShareBar({ title, parts }) {
  return (
    <div className="mb-2">
      <div className="mb-1.5 text-[12px] text-fg-faint">{title}</div>
      <div className="flex h-2 overflow-hidden rounded-full bg-white/5" role="img" aria-label={`${title}: ${parts.map((p) => `${p.label} ${formatShare(p.share)}`).join(", ")}`}>
        {parts.map((p) => <div key={p.label} style={{ width: `${(p.share || 0) * 100}%`, background: p.color }} />)}
      </div>
      <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-0.5 text-[11px] text-fg-faint">
        {parts.map((p) => (
          <span key={p.label} className="inline-flex items-center gap-1 tabular-nums">
            <span className="inline-block h-1.5 w-1.5 rounded-full" style={{ background: p.color }} />
            {p.label} <span className="text-fg-muted">{formatShare(p.share)}</span>
          </span>
        ))}
      </div>
    </div>
  );
}

function BandShares({ bands }) {
  if (!bands) return null;
  return <ShareBar title="Sung time by note score" parts={bands.map((b, i) => ({ label: b.min === b.max ? `${b.min}` : `${b.min}–${b.max}`, share: b.share, color: BAND_COLORS[i] }))} />;
}

function DeviationShares({ shares }) {
  if (!shares) return null;
  const parts = [
    { k: "le_10_cents", label: "≤ 10 ¢", color: "#7C4DFF" },
    { k: "10_to_25_cents", label: "10–25 ¢", color: "#A78BFA" },
    { k: "25_to_50_cents", label: "25–50 ¢", color: "#E68CC4" },
    { k: "gt_50_cents", label: "> 50 ¢", color: "#F0679A" },
  ];
  return <ShareBar title="Sung time by estimated deviation" parts={parts.map((p) => ({ label: p.label, share: shares[p.k], color: p.color }))} />;
}

export function PitchPrecisionCard({ pp }) {
  return (
    <CardShell
      title="Pitch Precision"
      question="How precisely do you sing the notes you choose?"
      info={
        <InfoTip label="About Pitch Precision" align="right">
          A trained model estimates how far each note's pitch centre sits from where a reference-quality rendition would
          put it, allowing for natural scoops, vibrato and expressive tuning. Each note's estimated deviation is mapped onto
          a 0–1 curve that forgives small deviations and penalises large ones more steeply (25 ¢ maps to 0.5; 50 ¢ or more
          to 0), and the song score is the duration-weighted average of the notes. It is a provisional scale: not a
          probability and not a percentage of correct notes. Even reference recordings average around 10 ¢ of estimated
          deviation.
        </InfoTip>
      }
      footer={
        pp.available ? (
          <div>
            <DeviationShares shares={pp.shares} />
            <Row label="Notes scored" value={`${pp.notesScored} of ${pp.notesTotal}`} />
          </div>
        ) : null
      }
    >
      <ArcGauge value={pp.available ? pp.score : null} label={pp.available ? `Pitch Precision ${formatScore01(pp.score)} on a 0 to 1 scale` : "Pitch Precision not measured"}>
        {pp.available ? (
          <>
            <span className="text-[54px] font-semibold leading-none tabular-nums tracking-tight">{formatScore01(pp.score)}</span>
            <div className="mt-2 text-[12px] text-fg-faint">provisional 0–1 scale</div>
          </>
        ) : (
          <>
            <span className="text-[40px] font-semibold leading-none text-fg-faint">—</span>
            <div className="mt-2"><Pill tone="muted">Not measured</Pill></div>
          </>
        )}
      </ArcGauge>
      {pp.available ? (
        <div className="mt-1 text-center">
          <div className="flex items-center justify-center gap-1 text-[13px] text-fg-muted">
            Average estimated deviation <span className="font-semibold tabular-nums text-violet-200">{formatCents(pp.meanAbsDeviation)}</span>
            <CentsTip />
          </div>
          {pp.meanSignedDeviation !== null ? (
            <div className="mt-0.5 text-[12px] text-fg-faint">
              Average lean {formatSignedCents(pp.meanSignedDeviation)}
              {Math.abs(pp.meanSignedDeviation) >= 1 ? (pp.meanSignedDeviation > 0 ? " (estimated sharp)" : " (estimated flat)") : ""}
            </div>
          ) : null}
        </div>
      ) : null}
    </CardShell>
  );
}
