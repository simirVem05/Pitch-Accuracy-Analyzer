// SYNTHETIC fixtures for automated tests and the dev-only preview (`?fixture=<name>` under `npm run dev`).
// They imitate the shape of a schema-3.0 POST /analyze response with made-up numbers. They are not real
// analyses, never reach the production upload flow, and are excluded from production builds.

const PCS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const PROGRESSION = [["F", "min7", 5, [5, 8, 0, 3]], ["A#", "dom7", 10, [10, 2, 5, 8]], ["C#", "maj7", 1, [1, 5, 8, 0]], ["C", "dom7", 0, [0, 4, 7, 10]]];

function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function chordName(root, quality) {
  return root + ({ maj: "", min: "m", dom7: "7", maj7: "maj7", min7: "m7" }[quality] ?? quality);
}

/**
 * kind: "accompanied" | "acappella" | "short" | "long".
 * Options: diagnostics (adds per-note hypotheses, chord alternatives, expert outputs), stems (adds a playback stub).
 */
export function makeFixture(kind = "accompanied", { diagnostics = false, stems = false } = {}) {
  const rand = rng({ accompanied: 7, acappella: 11, short: 3, long: 19 }[kind] ?? 1);
  const duration = { accompanied: 96, acappella: 60, short: 3.2, long: 20 * 60 - 5 }[kind] ?? 60;
  const accompanied = kind !== "acappella";
  const beat = 0.6;

  // chord timeline (per beat) — two of them unscored to exercise abstention
  const chordTimeline = [];
  if (accompanied) {
    for (let t = 0, j = 0; t < duration; t += beat, j++) {
      const [root, quality] = PROGRESSION[Math.floor(j / 8) % PROGRESSION.length];
      const scored = !(j % 97 === 50 || j % 97 === 51);
      const weight = 0.35 + 0.6 * rand();
      const alt = [{ chord: chordName(root, quality), root, quality, weight, cosine: 0.8, bass_loglik: 0.4 },
        { chord: chordName(root, "maj"), root, quality: "maj", weight: (1 - weight) * 0.6, cosine: 0.7, bass_loglik: 0.1 },
        { chord: chordName(PCS[(PCS.indexOf(root) + 7) % 12], "maj"), root: PCS[(PCS.indexOf(root) + 7) % 12], quality: "maj", weight: (1 - weight) * 0.3, cosine: 0.6, bass_loglik: -0.2 }];
      chordTimeline.push({
        start_s: t, end_s: Math.min(duration, t + beat), beat_grid: t < 1.2 ? "extrapolated" : "tracked", scored,
        top: scored ? { chord: chordName(root, quality), root, quality, weight, root_weight: Math.min(1, weight + 0.2) } : null,
        bass: { pitch_class: rand() > 0.4 ? root : null, reliability: rand() },
        ...(diagnostics && scored ? { top_interpretations: alt, top_roots: [{ root, weight: Math.min(1, weight + 0.2) }] } : {}),
      });
    }
  }

  // notes: phrases of 6-10 notes separated by rests of 1.2-3 s; a 6 s instrumental gap in the middle
  const notes = [];
  let t = Math.min(1.0, duration * 0.1);
  const H_VALUES = [1, 1, 0.98, 2 / 3, 0.67, 0.5, 1 / 3, 0.1, 0, 0.9];
  while (t < duration - 0.6) {
    const len = 6 + Math.floor(rand() * 5);
    for (let k = 0; k < len && t < duration - 0.4; k++) {
      const d = Math.min(0.15 + rand() * 0.7, duration - t - 0.1);
      const id = notes.length;
      const midi = 60 + Math.floor(rand() * 12);
      const pc = midi % 12;
      const phraseFlat = kind === "accompanied" && t > 40 && t < 52; // a deliberately imprecise phrase
      const dev = (phraseFlat ? -32 : 0) + (rand() - 0.5) * 24;
      const noRef = accompanied && id % 41 === 7;
      const h = accompanied && !noRef ? H_VALUES[id % H_VALUES.length] : null;
      const lifted = h !== null && h < 0.5 && id % 3 === 0;
      const a2scored = id % 53 !== 13;
      const [root, quality] = PROGRESSION[Math.floor(t / beat / 8) % PROGRESSION.length];
      notes.push({
        id, start_s: t, end_s: t + d, duration_s: d, voiced_duration_s: d, n_voiced_frames: Math.round(d / 0.02),
        target_midi: midi, pitch_name: `${PCS[pc]}${Math.floor(midi / 12) - 1}`, pitch_class: pc,
        sung_pitch_midi: midi + dev / 100, crepe_confidence_mean: 0.7 + 0.3 * rand(),
        raw_core_deviation_cents: dev * 1.2, raw_median_deviation_cents: dev * 1.2,
        axis1: {
          scored: h !== null, harmonic_fit: h,
          reference_status: h !== null ? "SCORED" : "NO_HARMONIC_REFERENCE",
          reason_code: h !== null ? "T1_CHORD_TONE" : accompanied ? "ABSTAIN_NO_LOCAL_HARMONIC_REFERENCE" : "UNSCORED_NO_HARMONIC_REFERENCE",
          rule_band: h !== null ? [Math.max(0, h - 0.1), Math.min(1, h + 0.05)] : null,
          chord_identity_spread: h !== null ? (id % 4 === 0 ? 0.34 : 0) : null,
          context_rule: lifted ? (id % 2 ? "PASSING" : "NEIGHBOR") : null,
          context_adjusted: h === null ? null : lifted ? Math.max(h, 2 / 3) : h,
          dominant_chord: h !== null ? { chord: chordName(root, quality), root, quality, weight: 0.8, root_weight: 0.9, bass_pitch_class: root, bass_reliability: 0.6 } : null,
          beat_extrapolated_share: 0, local_harmonic_reference: accompanied && !noRef, local_accompaniment_level: accompanied ? 0.4 : 0,
        },
        axis2: {
          scored: a2scored,
          predicted_deviation_cents: a2scored ? dev : null,
          predicted_abs_deviation_cents: a2scored ? Math.abs(dev) : null,
          intonation_index: a2scored ? 1 - Math.min(Math.abs(dev), 50) / 50 : null,
          applicability_flags: d < 0.16 ? ["DURATION_OUTSIDE_TRAINING_RANGE"] : [],
        },
      });
      t += d + 0.03 + rand() * 0.12;
    }
    t += 1.2 + rand() * 1.8;
    if (kind === "accompanied" && t > 60 && t < 66) t = 67;
  }

  const span = (f) => notes.filter(f).reduce((s, n) => s + n.duration_s, 0);
  const wmean = (f, v) => {
    const xs = notes.filter(f);
    const w = xs.reduce((s, n) => s + n.duration_s, 0);
    return w ? xs.reduce((s, n) => s + v(n) * n.duration_s, 0) / w : null;
  };
  const sc = (n) => n.axis1.scored;
  const a2 = (n) => n.axis2.scored;

  const result = {
    schema_version: "3.0",
    axis1: accompanied
      ? {
          method: "chord_v2", status: "SCORED", unscored_reason: null,
          harmonic_fit_index: wmean(sc, (n) => n.axis1.harmonic_fit),
          context_adjusted_index: wmean(sc, (n) => n.axis1.context_adjusted),
          rule_uncertainty_band: [0.6, 0.8],
          chord_identity_uncertainty: { mean_spread: 0.1, note_time_share_spread_ge_1_3: 0.2 },
          harmonic_reference_coverage: { song_time_share_scored_segments: 0.97, note_time_share_scored: span(sc) / span(() => true) },
          mean_dominant_root_weight: 0.88,
          bass_evidence: { scored_segment_time_share_reliable: 0.4 },
          notes_total: notes.length, notes_scored: notes.filter(sc).length,
          notes_without_local_reference: notes.filter((n) => !n.axis1.local_harmonic_reference).length,
          notes_uninformative_chroma: 0, scored_note_coverage: span(sc) / span(() => true),
          notes_context_lifted: notes.filter((n) => n.axis1.context_rule).length,
        }
      : {
          method: "chord_v2", status: "NO_HARMONIC_REFERENCE", unscored_reason: "no accompaniment (a cappella guard)",
          harmonic_fit_index: null, context_adjusted_index: null, harmonic_reference_coverage: null,
          notes_total: notes.length, notes_scored: 0, scored_note_coverage: 0,
        },
    axis2: {
      status: "SCORED", notes_total: notes.length, notes_scored: notes.filter(a2).length,
      scored_note_coverage: span(a2) / span(() => true),
      mean_absolute_predicted_deviation_cents: wmean(a2, (n) => Math.abs(n.axis2.predicted_deviation_cents)),
      median_absolute_predicted_deviation_cents: 9,
      mean_signed_predicted_deviation_cents: wmean(a2, (n) => n.axis2.predicted_deviation_cents),
      // as backend/axis2_model.py: shares of scored note span by |prediction| <= 10, (10, 25], (25, 50], > 50 cents
      deviation_distribution: span(a2) > 0 ? {
        note_time_share_abs: {
          le_10_cents: span((n) => a2(n) && Math.abs(n.axis2.predicted_deviation_cents) <= 10) / span(a2),
          "10_to_25_cents": span((n) => a2(n) && Math.abs(n.axis2.predicted_deviation_cents) > 10 && Math.abs(n.axis2.predicted_deviation_cents) <= 25) / span(a2),
          "25_to_50_cents": span((n) => a2(n) && Math.abs(n.axis2.predicted_deviation_cents) > 25 && Math.abs(n.axis2.predicted_deviation_cents) <= 50) / span(a2),
          gt_50_cents: span((n) => a2(n) && Math.abs(n.axis2.predicted_deviation_cents) > 50) / span(a2),
        },
      } : null,
      intonation_index: wmean(a2, (n) => n.axis2.intonation_index),
      intonation_index_status: "PROVISIONAL_UNCALIBRATED",
      model_reference: { validation_clean_note_mae_cents: 10.44 },
      applicability_warnings: accompanied ? [] : ["TUNING_FALLBACK_A440: ..."],
      notes_with_applicability_flags: notes.filter((n) => n.axis2.applicability_flags.length).length,
    },
    audio_diagnostics: {
      voiced_coverage: 0.45, tempo_bpm: accompanied ? 100 : null,
      tuning_offset_cents: accompanied ? 8 : 0, tuning_source: accompanied ? "accompaniment" : "fallback_a440_no_trusted_accompaniment",
      accompaniment: { status: accompanied ? "PRESENT" : "ABSENT", trusted: accompanied },
      beats: accompanied ? { extrapolated_note_time_share: 0.02, tempo_outside_typical_range: false } : null,
      bass: { extracted: accompanied },
      notes_detected: notes.length,
      input: { duration_s: duration, decoded_duration_s: duration },
      processing_seconds: { total_s: 42 },
    },
    notes,
    visualizations: { chord_timeline: chordTimeline },
    report: null,
    diagnostics: diagnostics
      ? {
          axis1_note_hypotheses: notes.map((n) => (n.axis1.scored ? {
            top_interpretations: [{ chord: n.axis1.dominant_chord.chord, root: n.axis1.dominant_chord.root, quality: n.axis1.dominant_chord.quality, weight: 0.8, cosine: 0.82, bass_loglik: 0.5 },
              { chord: "Fm", root: "F", quality: "min", weight: 0.12, cosine: 0.75, bass_loglik: 0.4 },
              { chord: "G#", root: "G#", quality: "maj", weight: 0.05, cosine: 0.6, bass_loglik: -0.3 }],
            identity_diffuse: false } : null)),
          axis2: { per_note: notes.map((n) => (n.axis2.scored ? { rf_prediction: n.axis2.predicted_deviation_cents * 0.9, natural_prediction: n.axis2.predicted_deviation_cents * 1.1, gate_weight_rf: 0.55 } : null)) },
        }
      : null,
    playback: stems ? { stems_id: "FIXTURE_NOT_A_REAL_ID_000000", stems: ["vocals", "instrumental"], sample_rate: 44100, format: "audio/wav", expires_in_s: 3600 } : null,
  };
  return result;
}

/** A synthetic WAV (sine tones at each note's pitch) so the dev preview can exercise playback sync. */
export function fixtureAudioBlob(result, sampleRate = 8000) {
  const dur = result.audio_diagnostics.input.duration_s;
  const n = Math.ceil(dur * sampleRate);
  const pcm = new Int16Array(n);
  for (const note of result.notes) {
    const f = 440 * 2 ** ((note.sung_pitch_midi - 69) / 12);
    const a = Math.floor(note.start_s * sampleRate);
    const b = Math.min(n, Math.floor(note.end_s * sampleRate));
    for (let i = a; i < b; i++) {
      const env = Math.min(1, (i - a) / 200, (b - i) / 200);
      pcm[i] = Math.round(9000 * env * Math.sin((2 * Math.PI * f * (i - a)) / sampleRate));
    }
  }
  const buf = new ArrayBuffer(44 + n * 2);
  const v = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, n * 2, true);
  new Int16Array(buf, 44).set(pcm);
  return new Blob([buf], { type: "audio/wav" });
}
