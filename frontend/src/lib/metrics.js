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

// ---------------------------------------------------------------------------------------------------------------
// Estimated-deviation categories for the Pitch Precision distribution. The shares come from the backend
// (axis2.deviation_distribution.note_time_share_abs: |prediction| <= 10, (10, 25], (25, 50], > 50 cents, weighted by
// note span over scored notes), so the bins do not overlap and are not recomputed here.
// ---------------------------------------------------------------------------------------------------------------

export const DEVIATION_BANDS = [
  { key: "le_10_cents", label: "≤ 10 ¢", description: "Up to 10 cents" },
  { key: "10_to_25_cents", label: "> 10–25 ¢", description: "More than 10, up to 25 cents" },
  { key: "25_to_50_cents", label: "> 25–50 ¢", description: "More than 25, up to 50 cents" },
  { key: "gt_50_cents", label: "> 50 ¢", description: "More than 50 cents" },
];

/** The backend's deviation shares in DEVIATION_BANDS order; null when the backend reported none. */
export function deviationBandShares(shares) {
  if (!shares || typeof shares !== "object") return null;
  const out = DEVIATION_BANDS.map((b) => ({ ...b, share: isNum(shares[b.key]) ? shares[b.key] : null }));
  return out.some((b) => b.share !== null) ? out : null;
}

/** Direction of a signed lean in cents, with the 1-cent dead zone the dashboard has always used for the words. */
export function leanDirection(signedCents) {
  if (!isNum(signedCents)) return null;
  if (Math.abs(signedCents) < 1) return "none";
  return signedCents > 0 ? "sharp" : "flat";
}
