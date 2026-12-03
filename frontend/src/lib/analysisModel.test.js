import { test } from "node:test";
import assert from "node:assert/strict";
import { makeFixture } from "../dev/fixtures.js";
import { buildAnalysisModel, mergeChordSegments, NC_STATUS } from "./analysisModel.js";
import { errorFromResponse } from "./api.js";
import { formatSignedCents, formatTime, prettyChord } from "./format.js";
import { noteChoiceScore, pitchPrecisionScore, weightedMean } from "./metrics.js";
import { buildPhrases, reviewSections, SECTION_RULES } from "./reviewSections.js";
import { clampView, itemAt, itemsInRange, panView, timeToX, xToTime, zoomView } from "./timeScale.js";
import { validateUpload } from "./uploadRules.js";

test("accompanied: song Note Choice transforms the backend's context-adjusted index", () => {
  const r = makeFixture("accompanied");
  const m = buildAnalysisModel(r);
  assert.equal(m.noteChoice.available, true);
  assert.equal(m.noteChoice.index, r.axis1.context_adjusted_index);
  assert.equal(m.noteChoice.score, noteChoiceScore(r.axis1.context_adjusted_index));
  // not the mean of rounded per-note scores
  const scored = m.notes.filter((n) => n.ncScore !== null);
  const meanRounded = weightedMean(scored, (n) => n.ncScore, (n) => n.duration);
  assert.notEqual(Math.round(meanRounded * 1000), Math.round(m.noteChoice.score * 1000));
});

test("accompanied: per-note Note Choice reads context_adjusted, keeps raw and adjusted", () => {
  const m = buildAnalysisModel(makeFixture("accompanied"));
  const lifted = m.notes.filter((n) => n.contextLifted);
  assert.ok(lifted.length > 0);
  for (const n of lifted) {
    assert.ok(n.hAdjusted > n.hRaw);
    assert.equal(n.ncScore, noteChoiceScore(n.hAdjusted));
    assert.ok(n.contextRule);
  }
});

test("missing harmonic reference is null, never zero", () => {
  const m = buildAnalysisModel(makeFixture("accompanied"));
  const unscored = m.notes.filter((n) => n.ncStatus !== NC_STATUS.scored);
  assert.ok(unscored.length > 0);
  for (const n of unscored) {
    assert.equal(n.ncScore, null);
    assert.equal(n.h, null);
    assert.ok(n.ncStatusText);
  }
  const clash = m.notes.filter((n) => n.ncScore === 0);
  assert.ok(clash.length > 0, "fixture has genuine clashes (0) to distinguish from missing");
});

test("a cappella: Pitch Precision present, Note Choice unavailable with a reason, A440 notice", () => {
  const m = buildAnalysisModel(makeFixture("acappella"));
  assert.equal(m.noteChoice.available, false);
  assert.equal(m.noteChoice.score, null);
  assert.match(m.noteChoice.unavailableReason, /a cappella/);
  assert.equal(m.pitchPrecision.available, true);
  assert.ok(m.pitchPrecision.score > 0 && m.pitchPrecision.score <= 1);
  assert.equal(m.chords.length, 0);
  assert.ok(m.notes.every((n) => n.ncScore === null));
  assert.ok(m.notices.some((n) => n.id === "a440"));
  assert.ok(m.notices.some((n) => n.id === "nc-unavailable"));
  assert.ok(["precision_low_only", "precision_high_only"].includes(m.songQuadrant));
});

test("song Pitch Precision = duration-weighted mean of per-note sigmoid scores over scored notes", () => {
  const r = makeFixture("accompanied");
  const m = buildAnalysisModel(r);
  const scored = r.notes.filter((n) => n.axis2.scored);
  const w = scored.reduce((s, n) => s + n.duration_s, 0);
  const expected = scored.reduce((s, n) => s + pitchPrecisionScore(n.axis2.predicted_deviation_cents) * n.duration_s, 0) / w;
  assert.ok(Math.abs(m.pitchPrecision.score - expected) < 1e-12);
  // and the same convention reproduces the backend's linear index
  const lin = weightedMean(m.notes.filter((n) => n.ppScored), (n) => n.linearIndex, (n) => n.duration);
  assert.ok(Math.abs(lin - r.axis2.intonation_index) < 1e-12);
  // unscored notes stay null
  for (const n of m.notes.filter((x) => !x.ppScored)) assert.equal(n.ppScore, null);
});

test("vocal rests are preserved: notes never bridge gaps, and no value is invented for rests", () => {
  const m = buildAnalysisModel(makeFixture("accompanied"));
  for (let i = 1; i < m.notes.length; i++) assert.ok(m.notes[i].start >= m.notes[i - 1].end - 1e-9);
  const gapAt = 63; // fixture leaves an instrumental gap around 60-67 s
  assert.equal(itemAt(m.notes, gapAt, 0), null);
});

test("missing optional diagnostics: no hypotheses or experts, nothing throws", () => {
  const plain = buildAnalysisModel(makeFixture("accompanied"));
  assert.equal(plain.hasDiagnostics, false);
  assert.ok(plain.notes.every((n) => n.hypotheses === null && n.experts === null));
  assert.equal(plain.hasChordAlternatives, false);
  const rich = buildAnalysisModel(makeFixture("accompanied", { diagnostics: true }));
  assert.equal(rich.hasDiagnostics, true);
  assert.ok(rich.notes.some((n) => Array.isArray(n.hypotheses)));
  assert.ok(rich.notes.some((n) => n.experts && n.experts.gateWeightRf !== null));
  assert.equal(rich.hasChordAlternatives, true);
});

test("short and long recordings build, with sane durations and phrases", () => {
  const short = buildAnalysisModel(makeFixture("short"));
  assert.ok(short.duration > 3 && short.duration < 4);
  assert.ok(short.notes.length > 0);
  assert.ok(short.notices.some((n) => n.id === "few-notes"));
  const t0 = performance.now();
  const long = buildAnalysisModel(makeFixture("long"));
  assert.ok(performance.now() - t0 < 1500, "long-recording model builds quickly");
  assert.ok(long.notes.length > 1000);
  assert.ok(long.phrases.every((p) => p.end - p.start <= SECTION_RULES.maxPhraseS || p.noteCount === 1));
});

test("a schema mismatch is surfaced, not hidden", () => {
  const r = makeFixture("accompanied");
  r.schema_version = "4.0";
  assert.ok(buildAnalysisModel(r).notices.some((n) => n.id === "schema"));
});

test("chord segments merge consecutive identical readings; unscored stays separate", () => {
  const tl = [
    { start_s: 0, end_s: 1, scored: true, top: { chord: "C", root: "C", quality: "maj", weight: 0.9, root_weight: 0.95 } },
    { start_s: 1, end_s: 2, scored: true, top: { chord: "C", root: "C", quality: "maj", weight: 0.7, root_weight: 0.9 } },
    { start_s: 2, end_s: 3, scored: false, top: null },
    { start_s: 3, end_s: 4, scored: true, top: { chord: "Am", root: "A", quality: "min", weight: 0.3, root_weight: 0.5 } },
  ];
  const s = mergeChordSegments(tl);
  assert.equal(s.length, 3);
  assert.deepEqual([s[0].start, s[0].end, s[0].beats.length], [0, 2, 2]);
  assert.ok(Math.abs(s[0].weightMean - 0.8) < 1e-12);
  assert.equal(s[1].scored, false);
  assert.equal(s[2].ambiguous, true);
});

test("phrases split at rests and review sections flag the imprecise phrase", () => {
  const m = buildAnalysisModel(makeFixture("accompanied"));
  for (const p of m.phrases) {
    const ns = p.noteIds.map((id) => m.noteById.get(id));
    for (let i = 1; i < ns.length; i++) assert.ok(ns[i].start - ns[i - 1].end < SECTION_RULES.phraseGapS);
  }
  const flagged = m.review.suggestions.filter((s) => s.start < 52 && s.end > 40);
  assert.ok(flagged.length > 0, "the fixture's -32 c phrase is suggested");
  assert.ok(flagged.every((s) => s.pitchPrecision < 0.7));
  assert.ok(m.review.suggestions.length <= SECTION_RULES.maxSuggestions);
  const sorted = [...m.review.suggestions].sort((a, b) => a.start - b.start);
  assert.deepEqual(m.review.suggestions, sorted);
});

test("review sections ignore phrases with too little scored material", () => {
  const n = (id, start, dev) => ({ id, start, end: start + 0.2, duration: 0.2, ncScore: null, h: null, ppScore: pitchPrecisionScore(dev), predictedDeviationCents: dev, predictedAbsDeviationCents: Math.abs(dev) });
  const phrases = buildPhrases([n(0, 0, 45), n(1, 0.3, 45)]); // 2 short notes: not enough to judge
  assert.equal(phrases[0].quadrant, null);
  assert.equal(reviewSections(phrases).suggestions.length, 0);
});

test("view window math", () => {
  const v = { start: 10, end: 20 };
  for (const t of [10, 12.5, 20]) assert.ok(Math.abs(xToTime(timeToX(t, v, 800), v, 800) - t) < 1e-9);
  const z = zoomView(v, 0.5, 12, 100);
  assert.ok(Math.abs(z.end - z.start - 5) < 1e-9);
  assert.ok(Math.abs((12 - z.start) / (z.end - z.start) - 0.2) < 1e-9); // anchor stays put
  assert.deepEqual(clampView({ start: -5, end: 5 }, 100), { start: 0, end: 10 });
  assert.deepEqual(panView({ start: 95, end: 100 }, 10, 100), { start: 95, end: 100 });
  const tight = zoomView({ start: 0, end: 2 }, 0.01, 1, 100);
  assert.ok(tight.end - tight.start >= 1.5 - 1e-9);
  const items = [{ start: 0, end: 1 }, { start: 2, end: 3 }, { start: 5, end: 6 }];
  assert.deepEqual(itemsInRange(items, 0.5, 2.5), items.slice(0, 2));
  assert.equal(itemAt(items, 4, 0), null);
  assert.equal(itemAt(items, 3.1, 0.2), items[1]);
});

test("formatting and error mapping", () => {
  assert.equal(formatTime(83.4), "1:23");
  assert.equal(formatTime(83.46, 1), "1:23.5");
  assert.equal(formatTime(3723), "1:02:03");
  assert.equal(formatSignedCents(12.34), "+12.3 ¢");
  assert.equal(formatSignedCents(-4), "−4.0 ¢");
  assert.equal(prettyChord("A#7"), "A♯7");
  assert.equal(errorFromResponse(413).kind, "too_large");
  assert.equal(errorFromResponse(415, "Unsupported file type '.txt'").message, "Unsupported file type '.txt'");
  assert.equal(errorFromResponse(422, "No sung notes were detected.").message, "No sung notes were detected.");
  assert.equal(errorFromResponse(503).kind, "unavailable");
  assert.equal(errorFromResponse(500, "secret stack trace").message.includes("secret"), false);
});

test("upload validation mirrors the backend limits", () => {
  assert.equal(validateUpload({ name: "a.MP3", size: 10 }), null);
  assert.match(validateUpload({ name: "a.txt", size: 10 }), /aren't supported/);
  assert.match(validateUpload({ name: "a.wav", size: 0 }), /empty/);
  assert.match(validateUpload({ name: "a.wav", size: 61 * 1024 * 1024 }), /60 MB/);
  assert.match(validateUpload(null), /Choose/);
});
