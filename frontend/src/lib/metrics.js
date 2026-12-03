// Metric interpretation layer (V2).
//
// The backend's scientific outputs are never changed here. This module only maps them to the two user-facing
// metrics, and it is the ONLY place those mappings exist: components call these functions, never re-derive them.
//
//   Note Choice      <- Axis 1 expected-tier harmonic compatibility H in [0, 1] (context-adjusted where available)
//   Pitch Precision  <- Axis 2 predicted deviation in cents (frozen V3 model)
//
// Both mappings are provisional V2 product-design choices. They are NOT validated perceptual scales, not
// percentages, and not probabilities. They were not fitted to any evaluation set. Revising them for V3 means
// editing this file only; the Axis 1 algorithm and the Axis 2 model are untouched.
//
// The two metrics are never combined into one number.

export const METRICS_VERSION = "v2-provisional";

// ---------------------------------------------------------------------------------------------------------------
// Note Choice: piecewise-linear map of H onto a 0-10 integer scale, anchored on the four compatibility tiers.
//   H = 0 -> 0 (clash), 1/3 -> 5 (tension), 2/3 -> 8 (stable extension), 1 -> 10 (chord tone)
// ---------------------------------------------------------------------------------------------------------------

export const NOTE_CHOICE_ANCHORS = [
  { h: 0, score: 0, tier: "Clash" },
  { h: 1 / 3, score: 5, tier: "Tension" },
  { h: 2 / 3, score: 8, tier: "Stable extension" },
  { h: 1, score: 10, tier: "Chord tone" },
];

const isNum = (x) => typeof x === "number" && Number.isFinite(x);

/** Continuous (unrounded) Note Choice value in [0, 10]; null when H is missing. */
export function noteChoiceContinuous(h) {
  if (!isNum(h)) return null;
  const H = Math.min(1, Math.max(0, h));
  let s;
  if (H <= 1 / 3) s = 15 * H;
  else if (H <= 2 / 3) s = 5 + 9 * (H - 1 / 3);
  else s = 8 + 6 * (H - 2 / 3);
  return Math.min(10, Math.max(0, s));
}

/**
 * Displayed Note Choice score: integer 0-10, or null when H is missing (never 0 for missing).
 * Rounds half up. The 1e-9 guard keeps exact halves (e.g. 15 * 0.1 = 1.5) from rounding down through binary
 * floating-point error; it cannot move any value that is not within 1e-9 of a half.
 */
export function noteChoiceScore(h) {
  const s = noteChoiceContinuous(h);
  return s === null ? null : Math.round(s + 1e-9);
}

export const NOTE_CHOICE_BANDS = [
  { min: 0, max: 2, label: "Strong harmonic conflict" },
  { min: 3, max: 4, label: "Considerable harmonic tension" },
  { min: 5, max: 5, label: "Harmonic tension" },
  { min: 6, max: 7, label: "Increasing harmonic compatibility" },
  { min: 8, max: 9, label: "Strong harmonic compatibility" },
  { min: 10, max: 10, label: "Very strong harmonic compatibility" },
];

/** Short interpretation of a displayed 0-10 score; null for a missing score. */
export function noteChoiceLabel(score) {
  if (!isNum(score)) return null;
  const s = Math.round(score);
  return NOTE_CHOICE_BANDS.find((b) => s >= b.min && s <= b.max)?.label ?? null;
}

// ---------------------------------------------------------------------------------------------------------------
// Pitch Precision: normalized decreasing logistic of the predicted absolute deviation.
//   L(d) = 1 / (1 + exp((d - 25) / 6)),  S(d) = clamp((L(d) - L(50)) / (L(0) - L(50)), 0, 1)
// S(0) = 1, S(25) = 0.5, S(>= 50) = 0. Above the linear map 1 - d/50 for 0 < d < 25, below it for 25 < d < 50.
// ---------------------------------------------------------------------------------------------------------------

export const PITCH_PRECISION_PARAMS = Object.freeze({ lowerCents: 0, upperCents: 50, midpointCents: 25, scaleCents: 6 });

const logistic = (d) => 1 / (1 + Math.exp((d - PITCH_PRECISION_PARAMS.midpointCents) / PITCH_PRECISION_PARAMS.scaleCents));
const L0 = logistic(PITCH_PRECISION_PARAMS.lowerCents);
const L50 = logistic(PITCH_PRECISION_PARAMS.upperCents);

/** Per-note Pitch Precision in [0, 1] from a predicted signed (or absolute) deviation in cents; null if missing. */
export function pitchPrecisionScore(predictedDeviationCents) {
  if (!isNum(predictedDeviationCents)) return null;
  const d = Math.abs(predictedDeviationCents);
  if (d >= PITCH_PRECISION_PARAMS.upperCents) return 0;
  const s = (logistic(d) - L50) / (L0 - L50);
  return Math.min(1, Math.max(0, s));
}

/** The backend's provisional linear index, 1 - min(|d|, 50)/50. Kept only for comparison and detail views. */
export function linearIntonationIndex(predictedDeviationCents) {
  if (!isNum(predictedDeviationCents)) return null;
  return 1 - Math.min(Math.abs(predictedDeviationCents), 50) / 50;
}

// ---------------------------------------------------------------------------------------------------------------
// Aggregation. Canonical weighting = note span (`duration_s`, first to last voiced frame), the convention both
// backend axes use for their song-level numbers.
// ---------------------------------------------------------------------------------------------------------------

/** Weighted mean over items whose value and weight are finite and weight > 0; null if none qualify. */
export function weightedMean(items, value, weight) {
  let num = 0;
  let den = 0;
  for (const it of items) {
    const v = value(it);
    const w = weight(it);
    if (isNum(v) && isNum(w) && w > 0) {
      num += v * w;
      den += w;
    }
  }
  return den > 0 ? num / den : null;
}

/**
 * Song- or section-level Pitch Precision: transform each note first, then take the duration-weighted mean.
 * (Transforming the mean deviation instead would give a different number, because the map is nonlinear.)
 * `notes` items need { predictedDeviationCents, duration }.
 */
export function aggregatePitchPrecision(notes) {
  return weightedMean(notes, (n) => pitchPrecisionScore(n.predictedDeviationCents), (n) => n.duration);
}

/**
 * Section-level Note Choice from per-note H: duration-weighted mean of H first, then the display transform
 * (mirrors how the song-level score is derived from the backend's duration-weighted index; never an average of
 * already-rounded note scores). `notes` items need { h, duration }.
 */
export function aggregateNoteChoice(notes) {
  const h = weightedMean(notes, (n) => n.h, (n) => n.duration);
  return { h, score: noteChoiceScore(h) };
}

// ---------------------------------------------------------------------------------------------------------------
// Review heuristics (provisional product thresholds, used only to suggest sections worth listening to again;
// they are not musical facts and were not fitted to any data).
// ---------------------------------------------------------------------------------------------------------------

export const REVIEW_THRESHOLDS = Object.freeze({
  // A section's Note Choice at or below "tension" (5) is flagged for a listen; it may well be intentional.
  noteChoiceLowMax: 5,
  // A section's Pitch Precision below 0.70 (on this curve, typical estimated deviations above ~20 cents).
  pitchPrecisionLowBelow: 0.7,
});

export function isNoteChoiceLow(score) {
  return isNum(score) ? score <= REVIEW_THRESHOLDS.noteChoiceLowMax : null;
}

export function isPitchPrecisionLow(score) {
  return isNum(score) ? score < REVIEW_THRESHOLDS.pitchPrecisionLowBelow : null;
}

/** The four Note Choice x Pitch Precision relationships, worded as observations rather than verdicts. */
export const QUADRANTS = {
  both_high: {
    key: "both_high",
    title: "Fits the harmony, sung precisely",
    text: "The chosen notes appear harmonically compatible and are estimated to be sung precisely.",
  },
  choice_high_precision_low: {
    key: "choice_high_precision_low",
    title: "Fits the harmony, pitch worth a listen",
    text: "The chosen notes appear to fit the instrumental, but this may benefit from reviewing pitch control.",
  },
  choice_low_precision_high: {
    key: "choice_low_precision_high",
    title: "Precise, with harmonic tension",
    text: "The notes appear to be sung precisely but create harmonic tension with the accompaniment. This may be intentional.",
  },
  both_low: {
    key: "both_low",
    title: "Tension and pitch both worth a listen",
    text: "This may benefit from reviewing both the melodic choices and the pitch execution.",
  },
  precision_low_only: {
    key: "precision_low_only",
    title: "Pitch worth a listen",
    text: "Note Choice was not measured here; the estimated pitch deviation is larger than in the rest of the analysis.",
  },
  precision_high_only: {
    key: "precision_high_only",
    title: "Estimated to be sung precisely",
    text: "Note Choice was not measured here; the notes are estimated to be sung precisely.",
  },
};

/** Quadrant key for a pair of displayed scores; Note Choice may be null (unmeasured). */
export function quadrantFor(noteChoice, pitchPrecision) {
  const pLow = isPitchPrecisionLow(pitchPrecision);
  if (pLow === null) return null;
  const cLow = isNoteChoiceLow(noteChoice);
  if (cLow === null) return pLow ? "precision_low_only" : "precision_high_only";
  if (!cLow && !pLow) return "both_high";
  if (!cLow && pLow) return "choice_high_precision_low";
  if (cLow && !pLow) return "choice_low_precision_high";
  return "both_low";
}

/**
 * Share of scored note time in each Note Choice interpretation band (from the displayed per-note scores,
 * duration-weighted). Descriptive only; the song score is NOT derived from these shares.
 * `notes` items need { ncScore, duration }. Returns null when no note is scored.
 */
export function noteChoiceBandShares(notes) {
  const scored = notes.filter((n) => isNum(n.ncScore) && isNum(n.duration) && n.duration > 0);
  const total = scored.reduce((s, n) => s + n.duration, 0);
  if (!(total > 0)) return null;
  return NOTE_CHOICE_BANDS.map((b) => ({
    ...b,
    share: scored.filter((n) => n.ncScore >= b.min && n.ncScore <= b.max).reduce((s, n) => s + n.duration, 0) / total,
  }));
}
