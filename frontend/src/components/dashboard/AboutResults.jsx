import { NOTE_CHOICE_ANCHORS, PITCH_PRECISION_PARAMS } from "../../lib/metrics.js";
import { Modal } from "../ui/primitives.jsx";

function H({ children }) {
  return <h3 className="mb-1.5 mt-5 text-[13px] font-semibold uppercase tracking-[0.08em] text-fg first:mt-0">{children}</h3>;
}

export function AboutResults({ open, onClose }) {
  const p = PITCH_PRECISION_PARAMS;
  return (
    <Modal open={open} onClose={onClose} title="About these results">
      <p>
        The analysis separates your recording into vocals and instrumental, estimates the chords from the instrumental and
        bass, tracks the pitch of the lead vocal, and splits it into notes. Each note is then measured twice, on two
        separate questions. <strong className="text-fg">The two scores are never combined</strong>: a deliberate tension sung dead-centre is
        low on one and excellent on the other, and a single number would describe neither.
      </p>

      <H>Note Choice (0–10)</H>
      <p>How well the notes fit the instrumental. Each note's pitch class is compared with the chords plausible at that moment and placed on a music-theory scale:</p>
      <ul className="mt-2 grid grid-cols-2 gap-x-6 gap-y-1 sm:grid-cols-4">
        {[...NOTE_CHOICE_ANCHORS].reverse().map((a) => (
          <li key={a.score}><span className="font-semibold tabular-nums text-fg">{a.score}</span> {a.tier.toLowerCase()}</li>
        ))}
      </ul>
      <p className="mt-2">
        Values in between occur when several chord readings are plausible. Passing notes, neighbour notes, suspensions and
        anticipations are recognised and treated as stable. The song score converts the duration-weighted average of the
        underlying compatibility, rather than averaging rounded note scores. Notes without a usable harmonic reference are
        shown as <em>not scored</em>, never as 0. A low score can be intentional expression; it is not by itself a wrong note.
      </p>

      <H>Pitch Precision (0–1)</H>
      <p>
        How precisely the notes are pitched. A model trained on released vocals estimates how far each note's pitch centre
        sits from where a reference rendition would put it, already allowing for scoops, vibrato and expressive tuning. The
        estimate in cents is mapped with a decreasing S-curve: {p.lowerCents} ¢ → 1, {p.midpointCents} ¢ → 0.5, {p.upperCents} ¢ or more → 0 (steepness {p.scaleCents} ¢),
        so small deviations cost little and large ones cost more. The song score is the duration-weighted average of the
        per-note scores. No extra correction is subtracted from the model's estimates. Even reference-quality vocals average about 10 ¢ of estimated
        deviation, and very large deviations tend to be under-estimated.
      </p>
      <p className="mt-2">A <strong className="text-fg">cent</strong> is one hundredth of a semitone; neighbouring piano keys are 100 ¢ apart.</p>

      <H>Coverage</H>
      <p>
        Only notes the pitch tracker could follow confidently are scored, so harmonies, doubles and backing vocals do not get
        mistaken for the lead. Vocal coverage and harmonic-reference coverage tell you how much of the recording the scores
        rest on. An a cappella recording gets Pitch Precision (against standard A440 tuning) but no Note Choice.
      </p>

      <H>Charts</H>
      <p>
        Both scores are given per note, not continuously. The charts draw each note at its own value over the time it was
        sung and join consecutive notes with straight lines inside a vocal passage, only as a visual aid; the line breaks
        at rests and at notes that could not be scored, which are shown hatched rather than as 0. The sharp / flat chart
        shows the model's signed estimate per note without any limit.
      </p>

      <H>Provisional scales</H>
      <p>
        The 0–10 Note Choice and 0–1 Pitch Precision presentations are provisional design choices for this version. They
        are not validated perceptual scales, probabilities or percentages, and they will be revisited after listening
        studies.
      </p>

      <H>Known limitations</H>
      <ul className="list-disc space-y-1 pl-5">
        <li>Chords are estimated from the separated instrumental; complex harmony, inversions and pedal bass notes can mislead them. Chord weights are relative plausibilities, not probabilities.</li>
        <li>Source separation is imperfect: backing vocals, effects and instruments that share the vocal range can leak into either stem.</li>
        <li>The intonation model has only been validated on artificially shifted released vocals, not on real off-pitch singing.</li>
        <li>The accompaniment check and beat tracker are heuristics: an accompaniment that only doubles the melody, drumless passages, or very fast tempi can affect results.</li>
        <li>Vibrato, portamento and other expression are reported, not judged.</li>
      </ul>
    </Modal>
  );
}
