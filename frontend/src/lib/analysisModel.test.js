import { test } from "node:test";
import assert from "node:assert/strict";
import { makeFixture } from "../dev/fixtures.js";
import { buildAnalysisModel, NC_STATUS } from "./analysisModel.js";
import { errorFromResponse } from "./api.js";
import { formatSignedCents, formatTime, prettyChord } from "./format.js";
import { deviationAxisLimit, LINE_BREAK_REST_S, lineRuns, runPath } from "./lineSeries.js";
import { noteChoiceScore, pitchPrecisionScore, weightedMean } from "./metrics.js";
import { clampView, followView, indexAtTime, itemAt, itemsInRange, panView, timeToX, xToTime, zoomView } from "./timeScale.js";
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
  assert.equal(m.noteChoice.bandShares, null);
  assert.ok(m.notes.every((n) => n.ncScore === null));
  assert.equal(m.notices.find((n) => n.id === "a440")?.card, "tuning");
  assert.equal(m.notices.find((n) => n.id === "nc-unavailable")?.card, "harmonicReference");
  // without any harmonic reference every note is unscored (the backend reports no per-note count then)
  assert.equal(m.noteChoice.notesWithoutReference, m.notes.length);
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

test("diagnostics only add data: every score is identical with and without them", () => {
  const plain = buildAnalysisModel(makeFixture("accompanied"));
  const rich = buildAnalysisModel(makeFixture("accompanied", { diagnostics: true }));
  assert.equal(plain.hasDiagnostics, false);
  assert.equal(rich.hasDiagnostics, true);
  assert.equal(rich.noteChoice.score, plain.noteChoice.score);
  assert.equal(rich.pitchPrecision.score, plain.pitchPrecision.score);
  assert.deepEqual(rich.notes.map((n) => [n.ncScore, n.ppScore]), plain.notes.map((n) => [n.ncScore, n.ppScore]));
});

test("short and long recordings build, with sane durations", () => {
  const short = buildAnalysisModel(makeFixture("short"));
  assert.ok(short.duration > 3 && short.duration < 4);
  assert.ok(short.notes.length > 0);
  assert.ok(short.notices.some((n) => n.id === "few-notes"));
  const t0 = performance.now();
  const long = buildAnalysisModel(makeFixture("long"));
  assert.ok(performance.now() - t0 < 1500, "long-recording model builds quickly");
  assert.ok(long.notes.length > 1000);
});

test("a schema mismatch is surfaced, not hidden", () => {
  const r = makeFixture("accompanied");
  r.schema_version = "4.0";
  assert.ok(buildAnalysisModel(r).notices.some((n) => n.id === "schema"));
});

test("supporting metrics: notes without a harmonic reference come from the backend's count", () => {
  const r = makeFixture("accompanied");
  const m = buildAnalysisModel(r);
  assert.equal(m.noteChoice.notesWithoutReference, r.axis1.notes_without_local_reference);
  assert.ok(m.noteChoice.notesWithoutReference > 0);
  // the old "N notes without a harmonic reference" notice box is now a metric card
  assert.ok(!m.notices.some((n) => n.id === "nc-partial"));
  // Pitch Precision distribution comes straight from the backend shares, in category order
  assert.deepEqual(m.pitchPrecision.bandShares.map((b) => b.key), ["le_10_cents", "10_to_25_cents", "25_to_50_cents", "gt_50_cents"]);
});

test("every notice is attached to a metric card or the banner", () => {
  const cards = new Set(["notes", "coverage", "harmonicReference", "deviation", "lean", "tempo", "tuning", "noReference", null]);
  for (const kind of ["accompanied", "acappella", "short"]) {
    const r = makeFixture(kind);
    if (kind === "short") r.schema_version = "9.9";
    for (const n of buildAnalysisModel(r).notices) assert.ok(cards.has(n.card), `${n.id} -> ${n.card}`);
  }
});

test("line runs: one vertex per note, breaks at rests and unscored notes, zero is not missing", () => {
  const notes = [
    { id: 0, start: 0, end: 0.4, v: 0 },
    { id: 1, start: 0.45, end: 0.9, v: 10 },
    { id: 2, start: 1.0, end: 1.3, v: null }, // unscored: breaks the line
    { id: 3, start: 1.35, end: 1.6, v: 5 },
    { id: 4, start: 1.6 + LINE_BREAK_REST_S + 0.01, end: 2.5, v: 8 }, // after a rest longer than the break: new run
    { id: 5, start: 2.5 + LINE_BREAK_REST_S, end: 3.4, v: 8 }, // exactly the break length: still connected
  ];
  const runs = lineRuns(notes, (n) => n.v);
  assert.deepEqual(runs.map((r) => r.map((p) => p.note.id)), [[0, 1], [3], [4, 5]]);
  assert.equal(runs[0][0].value, 0); // a real 0 is plotted, not dropped
  // values are copied, never smoothed: every vertex is a note's own value, at its own start and end
  const d = runPath(runs[0], (t) => t * 100, (v) => 100 - v * 10);
  assert.equal(d, "M0.00 100.00H40.00L45.00 0.00H90.00");
});

test("deviation axis grows to fit large predictions instead of clamping them", () => {
  assert.equal(deviationAxisLimit([{ predictedDeviationCents: 12 }, { predictedDeviationCents: null }]), 50);
  assert.equal(deviationAxisLimit([{ predictedDeviationCents: -63.2 }]), 75);
  assert.equal(deviationAxisLimit([]), 50);
});

test("active note: start <= t < end, nothing during a rest", () => {
  const notes = [{ start: 1, end: 2 }, { start: 2, end: 2.5 }, { start: 4, end: 5 }];
  assert.equal(indexAtTime(notes, 0.5), -1);
  assert.equal(indexAtTime(notes, 1), 0);
  assert.equal(indexAtTime(notes, 1.999), 0);
  assert.equal(indexAtTime(notes, 2), 1); // a boundary belongs to the note that starts there
  assert.equal(indexAtTime(notes, 3), -1); // rest
  assert.equal(indexAtTime(notes, 4.5), 2);
  assert.equal(indexAtTime(notes, 5), -1);
  assert.equal(indexAtTime(notes, NaN), -1);
  assert.equal(indexAtTime([], 1), -1);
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
  // following: unchanged while visible (same object, so no re-render), paged when the playhead leaves the window
  const w = { start: 10, end: 20 };
  assert.equal(followView(w, 15, 100), w);
  assert.deepEqual(followView(w, 25, 100), { start: 24, end: 34 });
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
