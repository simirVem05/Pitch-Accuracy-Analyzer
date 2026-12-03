// Phrase grouping and "worth a listen" sections. Pure.
//
// Every constant here is a provisional presentation choice for grouping and highlighting, chosen a priori; none
// was fitted to any recording. They decide only which passages the dashboard suggests listening to again.

import {
  aggregateNoteChoice,
  aggregatePitchPrecision,
  isNoteChoiceLow,
  isPitchPrecisionLow,
  quadrantFor,
  REVIEW_THRESHOLDS,
  weightedMean,
} from "./metrics.js";

export const SECTION_RULES = Object.freeze({
  phraseGapS: 1.0, // a rest at least this long starts a new phrase
  maxPhraseS: 15, // longer phrases are split at their largest internal rest
  minScoredS: 1.0, // a phrase needs this much scored note time on an axis to be judged on it
  minScoredNotes: 3, // ... and at least this many scored notes, so one short note cannot flag a phrase
  maxSuggestions: 6,
});

function splitLongest(notes) {
  const span = notes[notes.length - 1].end - notes[0].start;
  if (notes.length < 2 || span <= SECTION_RULES.maxPhraseS) return [notes];
  let cut = 1;
  let best = -Infinity;
  for (let i = 1; i < notes.length; i++) {
    const gap = notes[i].start - notes[i - 1].end;
    if (gap > best) {
      best = gap;
      cut = i;
    }
  }
  return [...splitLongest(notes.slice(0, cut)), ...splitLongest(notes.slice(cut))];
}

/** Group time-ordered notes into phrases separated by rests. */
export function buildPhrases(notes) {
  const sorted = [...notes].sort((a, b) => a.start - b.start);
  const groups = [];
  let cur = [];
  for (const n of sorted) {
    if (cur.length && n.start - cur[cur.length - 1].end >= SECTION_RULES.phraseGapS) {
      groups.push(cur);
      cur = [];
    }
    cur.push(n);
  }
  if (cur.length) groups.push(cur);
  return groups.flatMap(splitLongest).map((ns, index) => summarizePhrase(ns, index));
}

function summarizePhrase(notes, index) {
  const nc = notes.filter((n) => n.ncScore !== null);
  const pp = notes.filter((n) => n.ppScore !== null);
  const ncTime = nc.reduce((s, n) => s + n.duration, 0);
  const ppTime = pp.reduce((s, n) => s + n.duration, 0);
  const ncEligible = nc.length >= SECTION_RULES.minScoredNotes && ncTime >= SECTION_RULES.minScoredS;
  const ppEligible = pp.length >= SECTION_RULES.minScoredNotes && ppTime >= SECTION_RULES.minScoredS;
  const noteChoice = ncEligible ? aggregateNoteChoice(nc) : { h: null, score: null };
  const pitchPrecision = ppEligible ? aggregatePitchPrecision(pp) : null;
  const meanAbsDeviation = ppEligible ? weightedMean(pp, (n) => n.predictedAbsDeviationCents, (n) => n.duration) : null;
  return {
    index,
    start: notes[0].start,
    end: notes[notes.length - 1].end,
    noteIds: notes.map((n) => n.id),
    noteCount: notes.length,
    noteChoice,
    pitchPrecision,
    meanAbsDeviation,
    quadrant: quadrantFor(noteChoice.score, pitchPrecision),
  };
}

const REVIEW_KEYS = new Set(["choice_high_precision_low", "choice_low_precision_high", "both_low", "precision_low_only"]);

function severity(p) {
  const dur = p.end - p.start;
  const nc = isNoteChoiceLow(p.noteChoice.score)
    ? (REVIEW_THRESHOLDS.noteChoiceLowMax + 1 - p.noteChoice.score) / (REVIEW_THRESHOLDS.noteChoiceLowMax + 1)
    : 0;
  const pp = isPitchPrecisionLow(p.pitchPrecision)
    ? (REVIEW_THRESHOLDS.pitchPrecisionLowBelow - p.pitchPrecision) / REVIEW_THRESHOLDS.pitchPrecisionLowBelow
    : 0;
  return dur * (nc + pp);
}

/**
 * Up to maxSuggestions phrases worth a listen, the most pronounced first chosen and then shown in time order.
 * Returns { suggestions, counts } where counts gives the number of judged phrases per quadrant.
 */
export function reviewSections(phrases) {
  const counts = {};
  for (const p of phrases) if (p.quadrant) counts[p.quadrant] = (counts[p.quadrant] || 0) + 1;
  const suggestions = phrases
    .filter((p) => REVIEW_KEYS.has(p.quadrant))
    .map((p) => ({ ...p, severity: severity(p) }))
    .sort((a, b) => b.severity - a.severity)
    .slice(0, SECTION_RULES.maxSuggestions)
    .sort((a, b) => a.start - b.start);
  return { suggestions, counts, judged: phrases.filter((p) => p.quadrant).length };
}
