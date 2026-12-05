// Builds the dashboard's view model from the canonical POST /analyze response (schema 3.0, backend/main.py).
//
// Scientific values are copied through unchanged (hRaw, hAdjusted, predictedDeviationCents, ...); the user-facing
// values (ncScore, ppScore) are derived ONLY through lib/metrics.js. Missing stays null.

import { SUPPORTED_SCHEMA } from "./api.js";
import {
  aggregatePitchPrecision,
  deviationBandShares,
  linearIntonationIndex,
  noteChoiceBandShares,
  noteChoiceLabel,
  noteChoiceScore,
  pitchPrecisionScore,
} from "./metrics.js";

const isNum = (x) => typeof x === "number" && Number.isFinite(x);
const num = (x) => (isNum(x) ? x : null);

export const NC_STATUS = { scored: "scored", insufficient: "insufficient", noReference: "no_reference" };

function ncStatus(a1) {
  if (a1?.reference_status === "SCORED") return NC_STATUS.scored;
  if (a1?.reference_status === "INSUFFICIENT") return NC_STATUS.insufficient;
  return NC_STATUS.noReference;
}

const NC_STATUS_TEXT = {
  [NC_STATUS.insufficient]: "Not scored: the instrumental carried too little harmonic information here.",
  [NC_STATUS.noReference]: "Not scored: no usable instrumental harmony around this note.",
};

export const CONTEXT_RULE_TEXT = {
  PASSING: "Passing note: a stepwise note between two chord tones.",
  NEIGHBOR: "Neighbour note: steps away from a note and straight back to it.",
  SUSPENSION: "Suspension: a note held over from the previous chord that then resolves.",
  ANTICIPATION: "Anticipation: arrives early on a note of the next chord.",
};

function buildNote(n, i) {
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
    id,
    start,
    end,
    duration: num(n.duration_s) ?? end - start, // note span: the canonical aggregation weight
    pitchName: n.pitch_name ?? null,
    // Note Choice (Axis 1)
    ncStatus: status,
    ncStatusText: NC_STATUS_TEXT[status] ?? null,
    h,
    hRaw,
    hAdjusted,
    ncScore: noteChoiceScore(h),
    contextRule: a1.context_rule ?? null,
    contextLifted: isNum(hAdjusted) && isNum(hRaw) && hAdjusted > hRaw + 1e-12,
    dominantChord: a1.dominant_chord ?? null,
    // Pitch Precision (Axis 2)
    ppScored: pred !== null,
    predictedDeviationCents: pred,
    ppScore: pitchPrecisionScore(pred),
    linearIndex: linearIntonationIndex(pred), // the backend's provisional index, kept for cross-checks
    applicabilityFlags: Array.isArray(a2.applicability_flags) ? a2.applicability_flags : [],
  };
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
  const notesTotal = a1.notes_total ?? 0;
  return {
    available: score !== null,
    score,
    label: noteChoiceLabel(score),
    index: idx, // the backend's duration-weighted context-adjusted index (scientific value)
    rawIndex: num(a1.harmonic_fit_index),
    status: a1.status ?? null,
    unavailableReason,
    notesScored: a1.notes_scored ?? 0,
    notesTotal,
    songTimeShare: num(a1.harmonic_reference_coverage?.song_time_share_scored_segments),
    notesContextLifted: a1.notes_context_lifted ?? null,
    // The backend reports this count only when Axis 1 ran; without any harmonic reference every note is unscored.
    notesWithoutReference: score === null ? notesTotal : (a1.notes_without_local_reference ?? 0),
    notesUninformative: a1.notes_uninformative_chroma ?? 0,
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
    bandShares: deviationBandShares(a2.deviation_distribution?.note_time_share_abs),
    backendLinearIndex: num(a2.intonation_index),
    tuningFallback: tuningSource ? tuningSource !== "accompaniment" : false,
    notesFlagged: a2.notes_with_applicability_flags ?? 0,
  };
}

// Each notice is attached to the supporting metric it qualifies (`card`), and shown in that card's details; a
// card with a warning carries a marker. `card: null` notices are shown as a banner above the dashboard.
function buildNotices(result, nc, pp, model) {
  const ad = result.audio_diagnostics || {};
  const out = [];
  if (result.schema_version !== SUPPORTED_SCHEMA) {
    out.push({ id: "schema", card: null, tone: "warn", title: "Unexpected response version",
      text: `The server sent schema ${result.schema_version ?? "unknown"}; this dashboard was built for ${SUPPORTED_SCHEMA}. Some values may be missing.` });
  }
  if (!nc.available) {
    out.push({ id: "nc-unavailable", card: "harmonicReference", tone: "info", title: "Note Choice not measured", text: nc.unavailableReason });
  }
  if (pp.tuningFallback) {
    out.push({ id: "a440", card: "tuning", tone: "warn", title: "Measured against standard tuning (A440)",
      text: "Without a trustworthy instrumental the tuning reference could not be estimated, so pitch is compared with A440. A performance in a different tuning will read as consistently sharp or flat." });
  }
  if (pp.notesFlagged > 0) {
    out.push({ id: "applicability", card: "deviation", tone: "info", title: `${pp.notesFlagged} note${pp.notesFlagged === 1 ? "" : "s"} outside the model's experience`,
      text: "Their length or pitch lies outside the range of the notes the intonation model was trained on, so their estimates are less certain." });
  }
  const extra = num(ad.beats?.extrapolated_note_time_share);
  if (nc.available && extra !== null && extra > 0.25) {
    out.push({ id: "beats", card: "tempo", tone: "info", title: "Beat grid partly estimated",
      text: "Drums were missing for part of the song, so chord changes there are placed on an estimated beat grid." });
  }
  if (model.notes.length && model.notes.length < 8) {
    out.push({ id: "few-notes", card: "notes", tone: "info", title: "Very few notes",
      text: "Only a handful of sung notes were detected, so the overall scores rest on little material." });
  }
  return out;
}

export function buildAnalysisModel(result) {
  const ad = result.audio_diagnostics || {};
  const notes = (result.notes || []).map((n, i) => buildNote(n, i)).sort((a, b) => a.start - b.start || a.id - b.id);
  const lastEnd = notes.length ? notes[notes.length - 1].end : 0;
  const chordTimeline = result.visualizations?.chord_timeline || [];
  const lastChord = chordTimeline.length ? num(chordTimeline[chordTimeline.length - 1].end_s) ?? 0 : 0;
  const duration = Math.max(num(ad.input?.decoded_duration_s) ?? num(ad.input?.duration_s) ?? 0, lastEnd, lastChord) || 1;

  const noteChoice = noteChoiceSummary(result.axis1 || {}, ad.accompaniment);
  noteChoice.bandShares = noteChoice.available ? noteChoiceBandShares(notes) : null;
  const pitchPrecision = pitchPrecisionSummary(result.axis2 || {}, notes, ad.tuning_source);

  const model = {
    schemaVersion: result.schema_version ?? null,
    duration,
    notes,
    noteById: new Map(notes.map((n) => [n.id, n])),
    noteChoice,
    pitchPrecision,
    hasDiagnostics: Boolean(result.diagnostics),
    coverage: {
      voicedCoverage: num(ad.voiced_coverage),
      notesDetected: ad.notes_detected ?? notes.length,
      tempoBpm: num(ad.tempo_bpm),
      tempoQuestionable: Boolean(ad.beats?.tempo_outside_typical_range),
      tuningOffsetCents: num(ad.tuning_offset_cents),
      tuningSource: ad.tuning_source ?? null,
    },
    playback: result.playback && result.playback.stems_id ? result.playback : null,
  };
  model.notices = buildNotices(result, noteChoice, pitchPrecision, model);
  return model;
}
