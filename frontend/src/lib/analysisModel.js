// Builds the dashboard's view model from the canonical POST /analyze response (schema 3.0, backend/main.py).
//
// Scientific values are copied through unchanged (hRaw, hAdjusted, predictedDeviationCents, chord weights, ...);
// the user-facing values (ncScore, ppScore) are derived ONLY through lib/metrics.js. Missing stays null.

import { SUPPORTED_SCHEMA } from "./api.js";
import {
  aggregatePitchPrecision,
  linearIntonationIndex,
  noteChoiceBandShares,
  noteChoiceLabel,
  noteChoiceScore,
  pitchPrecisionScore,
  quadrantFor,
} from "./metrics.js";
import { buildPhrases, reviewSections } from "./reviewSections.js";

const isNum = (x) => typeof x === "number" && Number.isFinite(x);
const num = (x) => (isNum(x) ? x : null);

// Display-only: a beat whose top chord reading carries less than this relative weight is drawn as "several
// readings plausible". A presentation threshold, not a confidence level (weights are not probabilities).
export const AMBIGUOUS_TOP_WEIGHT = 0.5;

export const NC_STATUS = { scored: "scored", insufficient: "insufficient", noReference: "no_reference" };

function ncStatus(a1) {
  if (a1?.reference_status === "SCORED") return NC_STATUS.scored;
  if (a1?.reference_status === "INSUFFICIENT") return NC_STATUS.insufficient;
  return NC_STATUS.noReference;
}

const NC_STATUS_TEXT = {
  [NC_STATUS.insufficient]: "Not scored: the instrumental carried too little harmonic information here.",
  [NC_STATUS.noReference]: "Not scored: no usable accompaniment around this note.",
};

export const CONTEXT_RULE_TEXT = {
  PASSING: "Passing note: a stepwise note between two chord tones.",
  NEIGHBOR: "Neighbour note: steps away from a note and straight back to it.",
  SUSPENSION: "Suspension: a note held over from the previous chord that then resolves.",
  ANTICIPATION: "Anticipation: arrives early on a note of the next chord.",
};

function buildNote(n, i, diag) {
  const a1 = n.axis1 || {};
  const a2 = n.axis2 || {};
  const hRaw = num(a1.harmonic_fit);
  const hAdjusted = num(a1.context_adjusted);
  const status = ncStatus(a1);
  // Note Choice reads the context-adjusted value; the raw value is the fallback only if context is unavailable.
  const h = status === NC_STATUS.scored ? (hAdjusted ?? hRaw) : null;
  const pred = a2.scored ? num(a2.predicted_deviation_cents) : null;
  const id = Number.isInteger(n.id) ? n.id : i;
  const start = num(n.start_s) ?? 0;
  const end = Math.max(num(n.end_s) ?? start, start);
  return {
    kind: "note",
    id,
    start,
    end,
    duration: num(n.duration_s) ?? end - start, // note span: the canonical aggregation weight
    voicedDuration: num(n.voiced_duration_s),
    voicedFrames: n.n_voiced_frames ?? null,
    pitchName: n.pitch_name ?? null,
    pitchClass: n.pitch_class ?? null,
    targetMidi: n.target_midi ?? null,
    sungMidi: num(n.sung_pitch_midi),
    crepeConfidence: num(n.crepe_confidence_mean),
    rawCoreDeviationCents: num(n.raw_core_deviation_cents),
    // Note Choice (Axis 1)
    ncStatus: status,
    ncStatusText: NC_STATUS_TEXT[status] ?? null,
    h,
    hRaw,
    hAdjusted,
    ncScore: noteChoiceScore(h),
    contextRule: a1.context_rule ?? null,
    contextLifted: isNum(hAdjusted) && isNum(hRaw) && hAdjusted > hRaw + 1e-12,
    ruleBand: Array.isArray(a1.rule_band) ? a1.rule_band.map(num) : null,
    identitySpread: num(a1.chord_identity_spread),
    reasonCode: a1.reason_code ?? null,
    dominantChord: a1.dominant_chord ?? null,
    beatExtrapolatedShare: num(a1.beat_extrapolated_share),
    localReference: a1.local_harmonic_reference ?? null,
    localAccompanimentLevel: num(a1.local_accompaniment_level),
    // Pitch Precision (Axis 2)
    ppScored: pred !== null,
    predictedDeviationCents: pred,
    predictedAbsDeviationCents: pred === null ? null : Math.abs(pred),
    ppScore: pitchPrecisionScore(pred),
    linearIndex: linearIntonationIndex(pred), // the backend's provisional index, for the advanced view only
    applicabilityFlags: Array.isArray(a2.applicability_flags) ? a2.applicability_flags : [],
    // Optional diagnostics (null when the analysis was run without them)
    hypotheses: diag?.axis1_note_hypotheses?.[id]?.top_interpretations ?? null,
    identityDiffuse: diag?.axis1_note_hypotheses?.[id]?.identity_diffuse ?? null,
    experts: diag?.axis2?.per_note?.[id]
      ? {
          rf: num(diag.axis2.per_note[id].rf_prediction),
          natural: num(diag.axis2.per_note[id].natural_prediction),
          gateWeightRf: num(diag.axis2.per_note[id].gate_weight_rf),
        }
      : null,
  };
}

/** Merge consecutive beat segments that share the same top reading (and scored state) into display blocks. */
export function mergeChordSegments(timeline) {
  const out = [];
  for (const b of timeline || []) {
    const start = num(b.start_s);
    const end = num(b.end_s);
    if (start === null || end === null) continue;
    const scored = Boolean(b.scored && b.top);
    const chord = scored ? b.top.chord : null;
    const last = out[out.length - 1];
    if (last && last.scored === scored && last.chord === chord && Math.abs(last.end - start) < 1e-6) {
      last.end = end;
      last.beats.push(b);
    } else {
      out.push({ kind: "chord", start, end, scored, chord, root: scored ? b.top.root : null, quality: scored ? b.top.quality : null, beats: [b] });
    }
  }
  for (const s of out) {
    const w = s.beats.map((b) => num(b.top?.weight)).filter(isNum);
    const rw = s.beats.map((b) => num(b.top?.root_weight)).filter(isNum);
    s.weightMean = w.length ? w.reduce((a, b) => a + b, 0) / w.length : null;
    s.rootWeightMean = rw.length ? rw.reduce((a, b) => a + b, 0) / rw.length : null;
    s.ambiguous = s.scored && s.weightMean !== null && s.weightMean < AMBIGUOUS_TOP_WEIGHT;
    s.extrapolated = s.beats.some((b) => b.beat_grid === "extrapolated");
  }
  return out;
}

function noteChoiceSummary(a1, acc) {
  const idx = num(a1.context_adjusted_index) ?? num(a1.harmonic_fit_index);
  const score = noteChoiceScore(idx);
  let unavailableReason = null;
  if (score === null) {
    if (acc?.status === "ABSENT") {
      unavailableReason = "No accompaniment was detected, so there was nothing to compare the notes with (this looks like an a cappella recording).";
    } else if (acc?.status === "RESIDUE_ONLY") {
      unavailableReason = "Only faint separation residue was found where the instrumental should be, so no reliable harmonic reference could be established.";
    } else if (a1.status === "INSUFFICIENT") {
      unavailableReason = "The instrumental carried too little harmonic information to identify chords while you were singing.";
    } else {
      unavailableReason = "No usable harmonic reference could be established for this recording.";
    }
  }
  return {
    available: score !== null,
    score,
    label: noteChoiceLabel(score),
    index: idx, // the backend's duration-weighted context-adjusted index (scientific value)
    rawIndex: num(a1.harmonic_fit_index),
    ruleBand: Array.isArray(a1.rule_uncertainty_band) ? a1.rule_uncertainty_band.map(num) : null,
    status: a1.status ?? null,
    unavailableReason,
    notesScored: a1.notes_scored ?? 0,
    notesTotal: a1.notes_total ?? 0,
    noteTimeShare: num(a1.harmonic_reference_coverage?.note_time_share_scored ?? a1.scored_note_coverage),
    songTimeShare: num(a1.harmonic_reference_coverage?.song_time_share_scored_segments),
    meanRootWeight: num(a1.mean_dominant_root_weight),
    ambiguousShare: num(a1.chord_identity_uncertainty?.note_time_share_spread_ge_1_3),
    notesContextLifted: a1.notes_context_lifted ?? null,
    notesWithoutReference: a1.notes_without_local_reference ?? 0,
    notesUninformative: a1.notes_uninformative_chroma ?? 0,
    bassReliableShare: num(a1.bass_evidence?.scored_segment_time_share_reliable),
    tierShares: a1.tier_distribution?.note_time_share_by_nearest_tier ?? null,
  };
}

function pitchPrecisionSummary(a2, notes, tuningSource) {
  const scored = notes.filter((n) => n.ppScored);
  const score = aggregatePitchPrecision(scored.map((n) => ({ predictedDeviationCents: n.predictedDeviationCents, duration: n.duration })));
  return {
    available: score !== null,
    score,
    meanAbsDeviation: num(a2.mean_absolute_predicted_deviation_cents),
    medianAbsDeviation: num(a2.median_absolute_predicted_deviation_cents),
    meanSignedDeviation: num(a2.mean_signed_predicted_deviation_cents),
    notesScored: a2.notes_scored ?? scored.length,
    notesTotal: a2.notes_total ?? notes.length,
    noteTimeShare: num(a2.scored_note_coverage),
    shares: a2.deviation_distribution?.note_time_share_abs ?? null,
    backendLinearIndex: num(a2.intonation_index),
    modelFloorCents: num(a2.model_reference?.validation_clean_note_mae_cents),
    rawMeanAbsCents: num(a2.raw_target_deviation?.mean_abs_cents_duration_weighted),
    tuningFallback: tuningSource ? tuningSource !== "accompaniment" : false,
    notesFlagged: a2.notes_with_applicability_flags ?? 0,
  };
}

function buildNotices(result, nc, pp, model) {
  const ad = result.audio_diagnostics || {};
  const out = [];
  if (result.schema_version !== SUPPORTED_SCHEMA) {
    out.push({ id: "schema", tone: "warn", title: "Unexpected response version",
      text: `The server sent schema ${result.schema_version ?? "unknown"}; this dashboard was built for ${SUPPORTED_SCHEMA}. Some values may be missing.` });
  }
  if (!nc.available) {
    out.push({ id: "nc-unavailable", tone: "info", title: "Note Choice not measured", text: nc.unavailableReason });
  } else {
    const skipped = nc.notesTotal - nc.notesScored;
    if (skipped > 0) {
      out.push({ id: "nc-partial", tone: "info", title: `${skipped} note${skipped === 1 ? "" : "s"} without a harmonic reference`,
        text: "These notes sit where the instrumental was silent or uninformative. They are shown as unscored, not as low." });
    }
  }
  if (pp.tuningFallback) {
    out.push({ id: "a440", tone: "warn", title: "Measured against standard tuning (A440)",
      text: "Without a trustworthy instrumental the tuning reference could not be estimated, so pitch is compared with A440. A performance in a different tuning will read as consistently sharp or flat." });
  }
  if (pp.notesFlagged > 0) {
    out.push({ id: "applicability", tone: "info", title: `${pp.notesFlagged} note${pp.notesFlagged === 1 ? "" : "s"} outside the model's experience`,
      text: "Their length or pitch lies outside the range of the notes the intonation model was trained on, so their estimates are less certain." });
  }
  const extra = num(ad.beats?.extrapolated_note_time_share);
  if (nc.available && extra !== null && extra > 0.25) {
    out.push({ id: "beats", tone: "info", title: "Beat grid partly estimated",
      text: "Drums were missing for part of the song, so chord changes there are placed on an estimated beat grid." });
  }
  if (model.notes.length && model.notes.length < 8) {
    out.push({ id: "few-notes", tone: "info", title: "Very few notes",
      text: "Only a handful of sung notes were detected, so the overall scores rest on little material." });
  }
  return out;
}

export function buildAnalysisModel(result) {
  const diag = result.diagnostics || null;
  const ad = result.audio_diagnostics || {};
  const notes = (result.notes || []).map((n, i) => buildNote(n, i, diag)).sort((a, b) => a.start - b.start || a.id - b.id);
  const lastEnd = notes.length ? notes[notes.length - 1].end : 0;
  const chordTimeline = result.visualizations?.chord_timeline || [];
  const lastChord = chordTimeline.length ? num(chordTimeline[chordTimeline.length - 1].end_s) ?? 0 : 0;
  const duration = Math.max(num(ad.input?.decoded_duration_s) ?? num(ad.input?.duration_s) ?? 0, lastEnd, lastChord) || 1;

  const noteChoice = noteChoiceSummary(result.axis1 || {}, ad.accompaniment);
  noteChoice.bandShares = noteChoice.available ? noteChoiceBandShares(notes) : null;
  const pitchPrecision = pitchPrecisionSummary(result.axis2 || {}, notes, ad.tuning_source);
  const phrases = buildPhrases(notes);
  const review = reviewSections(phrases);

  const model = {
    schemaVersion: result.schema_version ?? null,
    duration,
    notes,
    noteById: new Map(notes.map((n) => [n.id, n])),
    noteChoice,
    pitchPrecision,
    songQuadrant: quadrantFor(noteChoice.score, pitchPrecision.score),
    chords: mergeChordSegments(chordTimeline),
    hasChordAlternatives: chordTimeline.some((b) => Array.isArray(b.top_interpretations)),
    hasDiagnostics: Boolean(diag),
    phrases,
    review,
    coverage: {
      voicedCoverage: num(ad.voiced_coverage),
      notesDetected: ad.notes_detected ?? notes.length,
      tempoBpm: num(ad.tempo_bpm),
      tempoQuestionable: Boolean(ad.beats?.tempo_outside_typical_range),
      tuningOffsetCents: num(ad.tuning_offset_cents),
      tuningSource: ad.tuning_source ?? null,
      accompanimentStatus: ad.accompaniment?.status ?? null,
      accompanimentTrusted: ad.accompaniment?.trusted ?? null,
      bassExtracted: ad.bass?.extracted ?? null,
      processingSeconds: num(ad.processing_seconds?.total_s),
    },
    playback: result.playback && result.playback.stems_id ? result.playback : null,
  };
  model.notices = buildNotices(result, noteChoice, pitchPrecision, model);
  return model;
}
