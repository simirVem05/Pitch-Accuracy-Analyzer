import React from "react";
import { clamp01, toPct } from "../lib/scoring";

// Both indices are 0-1 ordinal values, not percentages, and are never combined.
function fmtIndex(x) {
  return x === null || x === undefined ? "—" : Number(x).toFixed(2);
}

function Card({ label, value, sub, emphasis }) {
  return (
    <div
      className={
        emphasis
          ? "rounded-2xl border border-white/20 bg-black/40 p-4"
          : "rounded-2xl border border-white/10 bg-black/30 p-4"
      }
    >
      <div className="text-xs uppercase tracking-widest text-white/50">{label}</div>
      <div className="mt-2 text-2xl font-semibold text-white">{value}</div>
      {sub ? <div className="mt-1 text-xs text-white/45">{sub}</div> : null}
    </div>
  );
}

export default function MetricsPanel({ result }) {
  const a1 = result?.axis1 || {};
  const a2 = result?.axis2 || {};
  const diag = result?.audio_diagnostics || {};
  const hasFit = a1.harmonic_fit_index !== null && a1.harmonic_fit_index !== undefined;
  const meanDev = a2.mean_absolute_predicted_deviation_cents;
  const hasDev = meanDev !== null && meanDev !== undefined;
  const coverage = clamp01(diag.voiced_coverage ?? 0);

  const total = Number(diag.notes_detected ?? 0) || 0;
  const scoredForFit = Number(a1.notes_scored ?? 0) || 0;
  const refShare = a1.harmonic_reference_coverage?.song_time_share_scored_segments;
  const bassShare = a1.bass_evidence?.scored_segment_time_share_reliable;
  const tuning = Number(diag.tuning_offset_cents ?? 0);
  const tuningFromSong = diag.tuning_source === "accompaniment";
  const tempo = Number(diag.tempo_bpm ?? 0);

  const lowCoverage = coverage < 0.7;

  return (
    <div className="rounded-3xl border border-white/10 bg-white/5 backdrop-blur p-5 shadow-[0_0_0_1px_rgba(255,255,255,0.02)]">
      <div className="flex items-center justify-between mb-4">
        <div className="text-sm font-medium text-white/90">Results</div>
        <div className="text-xs text-white/50">{total} notes</div>
      </div>

      <div className="grid grid-cols-1 gap-3">
        <Card
          emphasis
          label="Harmonic fit"
          value={hasFit ? fmtIndex(a1.harmonic_fit_index) : "—"}
          sub={
            hasFit
              ? `Do the chosen notes fit the chords · 0–1 index, not a % · ${scoredForFit} notes scored` +
                (refShare !== null && refShare !== undefined
                  ? ` · harmonic reference for ${toPct(refShare, 0)} of the song`
                  : "")
              : "Not measured — no trustworthy instrumental reference was found"
          }
        />
        <Card
          emphasis
          label="Intonation"
          value={hasDev ? `${Number(meanDev).toFixed(1)}¢` : "—"}
          sub={
            hasDev
              ? `Estimated pitch-center deviation (lower is closer) · median ${Number(
                  a2.median_absolute_predicted_deviation_cents
                ).toFixed(1)}¢ · provisional index ${fmtIndex(a2.intonation_index)}`
              : "Not measured"
          }
        />

        <div className="rounded-2xl border border-white/10 bg-black/20 p-4">
          <div className="text-xs uppercase tracking-widest text-white/50 mb-2">
            Analysis detail
          </div>
          <dl className="space-y-1.5 text-xs">
            <div className="flex justify-between">
              <dt className="text-white/50">Vocal analyzed</dt>
              <dd className={lowCoverage ? "text-amber-300/90" : "text-white/75"}>
                {toPct(coverage, 0)}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-white/50">Tuning offset</dt>
              <dd className="text-white/75">
                {tuningFromSong ? `${tuning >= 0 ? "+" : ""}${tuning.toFixed(1)}c` : "A440 (no instrumental reference)"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-white/50">Bass detected</dt>
              <dd className="text-white/75">
                {bassShare !== null && bassShare !== undefined ? `${toPct(bassShare, 0)} of scored beats` : "—"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-white/50">Tempo</dt>
              <dd className="text-white/75">{tempo > 0 ? `${tempo.toFixed(0)} BPM` : "—"}</dd>
            </div>
          </dl>
        </div>
      </div>

      <div className="mt-3 text-xs leading-relaxed text-white/40">
        The two measurements are independent and deliberately not combined — an
        expressive note choice can score low on harmonic fit while being sung perfectly.
        {lowCoverage
          ? " Coverage is low, so parts of this vocal could not be confidently analyzed."
          : ""}
      </div>
    </div>
  );
}
