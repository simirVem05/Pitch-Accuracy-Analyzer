import { formatScore01 } from "../../lib/format.js";
import { deviationBandColors, noteChoiceBandColors } from "../../theme/tokens.js";
import { InfoTip, Panel, Pill } from "../ui/primitives.jsx";
import { DistributionDonut } from "./DistributionDonut.jsx";
import { ArcGauge, SegmentedGauge } from "./Gauges.jsx";

const GAUGE_SIZE = 188;

function CardShell({ title, question, info, children }) {
  return (
    <Panel className="flex h-full flex-col p-5">
      <div className="flex items-center gap-1.5">
        <h2 className="text-[15px] font-semibold tracking-tight">{title}</h2>
        {info}
      </div>
      <p className="mt-0.5 text-[13px] text-fg-muted">{question}</p>
      <div className="mt-1 flex flex-1 flex-col">{children}</div>
    </Panel>
  );
}

function NotMeasured({ reason }) {
  return (
    <p className="mx-auto mt-auto max-w-sm rounded-xl border border-line-soft bg-ink-900/60 px-3 py-2.5 text-center text-[12.5px] leading-relaxed text-fg-muted">
      {reason} <span className="text-fg-faint">This is not a low score; it could not be measured.</span>
    </p>
  );
}

function Distribution({ children }) {
  return <div className="mt-3 border-t border-line-soft pt-3">{children}</div>;
}

export function AverageNoteChoiceCard({ nc }) {
  const parts = nc.bandShares?.map((b, i) => ({
    key: `${b.min}-${b.max}`,
    label: b.min === b.max ? `${b.min}` : `${b.min}–${b.max}`,
    share: b.share,
    color: noteChoiceBandColors[i],
    detail: b.label,
  }));
  return (
    <CardShell
      title="Average Note Choice"
      question="How well do the notes in your vocals fit the instrumental?"
      info={
        <InfoTip label="About Note Choice">
          Each sung note is compared with the chords estimated from the instrumental and bass at that moment: chord tones
          score 10, stable extensions 8, tensions 5 and clashes 0, with values in between when several chord readings are
          plausible. Passing and neighbour notes are recognised and treated as stable. The song score comes from the
          duration-weighted average. A low score is not a mistake in itself: tension is often deliberate.
        </InfoTip>
      }
    >
      <SegmentedGauge size={GAUGE_SIZE} score={nc.available ? nc.score : null} label={nc.available ? `Average Note Choice ${nc.score} out of 10` : "Note Choice not measured"}>
        {nc.available ? (
          <div className="flex items-baseline gap-1">
            <span className="text-[48px] font-semibold leading-none tabular-nums tracking-tight">{nc.score}</span>
            <span className="text-[15px] text-fg-faint">/10</span>
          </div>
        ) : (
          <>
            <span className="text-[38px] font-semibold leading-none text-fg-faint">—</span>
            <div className="mt-2"><Pill tone="muted">Not measured</Pill></div>
          </>
        )}
      </SegmentedGauge>
      {nc.available ? (
        <>
          <p className="-mt-1 text-center text-[14px] font-medium text-violet-200">{nc.label}</p>
          {parts ? (
            <Distribution>
              <DistributionDonut parts={parts} caption="Scored vocal time by note score" centerTop="scored" centerBottom="vocal time"
                ariaLabel={`Scored vocal time by note score: ${parts.map((p) => `${p.label} ${Math.round(p.share * 100)}%`).join(", ")}`} />
            </Distribution>
          ) : null}
        </>
      ) : (
        <NotMeasured reason={nc.unavailableReason} />
      )}
    </CardShell>
  );
}

export function AveragePitchPrecisionCard({ pp }) {
  const parts = pp.bandShares?.map((b, i) => ({
    key: b.key,
    label: b.label,
    share: b.share,
    color: deviationBandColors[i],
    detail: `Estimated deviation: ${b.description.charAt(0).toLowerCase()}${b.description.slice(1)}`,
  }));
  return (
    <CardShell
      title="Average Pitch Precision"
      question="How precisely do you sing the notes you choose?"
      info={
        <InfoTip label="About Pitch Precision">
          A trained model estimates how far each note's pitch centre sits from where a reference-quality rendition would
          put it, allowing for natural scoops, vibrato and expressive tuning. Each note's estimated deviation is mapped onto
          a 0–1 curve that forgives small deviations and penalises large ones more steeply (25 ¢ maps to 0.5; 50 ¢ or more
          to 0), and the song score is the duration-weighted average of the notes. It is not a probability and not a
          percentage of correct notes. Even reference recordings average around 10 ¢ of estimated deviation.
        </InfoTip>
      }
    >
      <ArcGauge size={GAUGE_SIZE} value={pp.available ? pp.score : null} label={pp.available ? `Average Pitch Precision ${formatScore01(pp.score)} on a 0 to 1 scale` : "Pitch Precision not measured"}>
        {pp.available ? (
          <span className="text-[48px] font-semibold leading-none tabular-nums tracking-tight">{formatScore01(pp.score)}</span>
        ) : (
          <>
            <span className="text-[38px] font-semibold leading-none text-fg-faint">—</span>
            <div className="mt-2"><Pill tone="muted">Not measured</Pill></div>
          </>
        )}
      </ArcGauge>
      {pp.available ? (
        <>
          <p className="-mt-1 text-center text-[14px] text-fg-muted">on a 0–1 scale</p>
          {parts ? (
            <Distribution>
              <DistributionDonut parts={parts} caption="Scored vocal time by estimated deviation" centerTop="scored" centerBottom="vocal time"
                ariaLabel={`Scored vocal time by estimated deviation: ${parts.map((p) => `${p.label} ${Math.round((p.share ?? 0) * 100)}%`).join(", ")}`} />
            </Distribution>
          ) : null}
        </>
      ) : (
        <NotMeasured reason="No note had a stable enough pitch track for the intonation model." />
      )}
    </CardShell>
  );
}
