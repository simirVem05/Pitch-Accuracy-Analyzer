import { test } from "node:test";
import assert from "node:assert/strict";
import {
  aggregatePitchPrecision,
  DEVIATION_BANDS,
  deviationBandShares,
  leanDirection,
  linearIntonationIndex,
  noteChoiceBandShares,
  noteChoiceContinuous,
  noteChoiceLabel,
  noteChoiceScore,
  pitchPrecisionScore,
} from "./metrics.js";

const close = (a, b, eps = 1e-12) => assert.ok(Math.abs(a - b) <= eps, `${a} != ${b}`);

test("Note Choice: the four anchors", () => {
  assert.equal(noteChoiceScore(0), 0);
  assert.equal(noteChoiceScore(1 / 3), 5);
  assert.equal(noteChoiceScore(2 / 3), 8);
  assert.equal(noteChoiceScore(1), 10);
  close(noteChoiceContinuous(1 / 3), 5);
  close(noteChoiceContinuous(2 / 3), 8);
});

test("Note Choice: every example in the specification", () => {
  const table = [[0, 0], [0.1, 2], [0.333, 5], [0.5, 7], [0.66, 8], [0.667, 8], [0.7, 8], [0.9, 9], [1, 10]];
  for (const [h, s] of table) assert.equal(noteChoiceScore(h), s, `H=${h}`);
});

test("Note Choice: piecewise slopes and intermediate values", () => {
  close(noteChoiceContinuous(0.2), 3);
  close(noteChoiceContinuous(0.5), 6.5);
  close(noteChoiceContinuous(0.8), 8.8);
  assert.equal(noteChoiceScore(0.2), 3);
  assert.equal(noteChoiceScore(0.8), 9);
  // continuity at the segment joins
  close(noteChoiceContinuous(1 / 3 - 1e-12), 5, 1e-9);
  close(noteChoiceContinuous(1 / 3 + 1e-12), 5, 1e-9);
  close(noteChoiceContinuous(2 / 3 - 1e-12), 8, 1e-9);
  close(noteChoiceContinuous(2 / 3 + 1e-12), 8, 1e-9);
});

test("Note Choice: rounding is half-up and robust to float error", () => {
  assert.equal(noteChoiceScore(0.1), 2); // 1.5 -> 2
  assert.equal(noteChoiceScore(0.3), 5); // 4.5 -> 5
  assert.equal(noteChoiceScore(0.5), 7); // 6.5 -> 7
  assert.equal(noteChoiceScore(0.09), 1); // 1.35 -> 1
  assert.equal(noteChoiceScore(0.29), 4); // 4.35 -> 4
  assert.equal(noteChoiceScore(0.9166666), 9); // 9.4999996 -> 9
});

test("Note Choice: boundaries and clamping", () => {
  assert.equal(noteChoiceScore(-0.2), 0);
  assert.equal(noteChoiceScore(1.4), 10);
  for (let h = 0; h <= 1.0000001; h += 0.001) {
    const s = noteChoiceScore(h);
    assert.ok(Number.isInteger(s) && s >= 0 && s <= 10);
  }
});

test("Note Choice: monotone non-decreasing", () => {
  let prev = -1;
  for (let i = 0; i <= 1000; i++) {
    const s = noteChoiceContinuous(i / 1000);
    assert.ok(s >= prev - 1e-12);
    prev = s;
  }
});

test("Note Choice: missing stays missing (never 0)", () => {
  for (const v of [null, undefined, NaN, Infinity, "0.5", {}]) {
    assert.equal(noteChoiceScore(v), null);
    assert.equal(noteChoiceContinuous(v), null);
  }
  assert.equal(noteChoiceLabel(null), null);
});

test("Note Choice: interpretation bands", () => {
  const expect = {
    0: "Strong harmonic conflict", 2: "Strong harmonic conflict", 3: "Considerable harmonic tension",
    4: "Considerable harmonic tension", 5: "Harmonic tension", 6: "Increasing harmonic compatibility",
    7: "Increasing harmonic compatibility", 8: "Strong harmonic compatibility", 9: "Strong harmonic compatibility",
    10: "Very strong harmonic compatibility",
  };
  for (const [s, label] of Object.entries(expect)) assert.equal(noteChoiceLabel(Number(s)), label);
});

test("Pitch Precision: endpoints", () => {
  assert.equal(pitchPrecisionScore(0), 1);
  assert.equal(pitchPrecisionScore(50), 0);
  assert.equal(pitchPrecisionScore(-50), 0);
  assert.equal(pitchPrecisionScore(51), 0);
  assert.equal(pitchPrecisionScore(400), 0);
  close(pitchPrecisionScore(25), 0.5);
});

test("Pitch Precision: symmetric in the sign of the deviation", () => {
  for (const d of [0.5, 3, 7.25, 12, 25, 33.3, 49.9]) assert.equal(pitchPrecisionScore(d), pitchPrecisionScore(-d));
});

test("Pitch Precision: strictly decreasing on [0, 50]", () => {
  let prev = Infinity;
  for (let i = 0; i <= 500; i++) {
    const s = pitchPrecisionScore(i / 10);
    assert.ok(s < prev || (i === 0 && s === 1), `not decreasing at ${i / 10}`);
    assert.ok(s >= 0 && s <= 1);
    prev = s;
  }
});

test("Pitch Precision: gentler than linear below 25 c, harsher above", () => {
  for (let d = 0.5; d < 25; d += 0.5) assert.ok(pitchPrecisionScore(d) > linearIntonationIndex(d), `d=${d}`);
  for (let d = 25.5; d < 50; d += 0.5) assert.ok(pitchPrecisionScore(d) < linearIntonationIndex(d), `d=${d}`);
  // reference points of the fixed parameters (midpoint 25 c, scale 6 c)
  close(pitchPrecisionScore(10), 0.937501, 1e-6); // independently computed in Python
  close(pitchPrecisionScore(40), 0.062499, 1e-6);
});

test("Pitch Precision: missing stays missing", () => {
  for (const v of [null, undefined, NaN, "10"]) assert.equal(pitchPrecisionScore(v), null);
});

test("Pitch Precision: song level = weighted mean of transformed notes, not transform of the mean", () => {
  const notes = [
    { predictedDeviationCents: 2, duration: 1 },
    { predictedDeviationCents: -40, duration: 1 },
    { predictedDeviationCents: 10, duration: 2 },
    { predictedDeviationCents: null, duration: 5 }, // unscored: excluded, not zero
  ];
  const expected = (pitchPrecisionScore(2) + pitchPrecisionScore(40) + 2 * pitchPrecisionScore(10)) / 4;
  close(aggregatePitchPrecision(notes), expected);
  const meanAbs = (2 + 40 + 2 * 10) / 4;
  assert.ok(Math.abs(aggregatePitchPrecision(notes) - pitchPrecisionScore(meanAbs)) > 0.01);
  assert.equal(aggregatePitchPrecision([{ predictedDeviationCents: null, duration: 1 }]), null);
  assert.equal(aggregatePitchPrecision([]), null);
});

test("Note Choice band shares are duration-weighted over scored notes and sum to 1", () => {
  const shares = noteChoiceBandShares([{ ncScore: 10, duration: 3 }, { ncScore: 5, duration: 1 }, { ncScore: null, duration: 9 }]);
  assert.equal(shares.length, 6);
  close(shares.reduce((s, b) => s + b.share, 0), 1);
  close(shares.find((b) => b.min === 10).share, 0.75);
  close(shares.find((b) => b.min === 5).share, 0.25);
  assert.equal(noteChoiceBandShares([{ ncScore: null, duration: 1 }]), null);
});

test("Note Choice band shares: unscored notes are excluded, never counted as 0", () => {
  const shares = noteChoiceBandShares([{ ncScore: 0, duration: 1 }, { ncScore: null, duration: 100 }, { ncScore: 9, duration: 1 }]);
  close(shares.find((b) => b.min === 0).share, 0.5);
  close(shares.find((b) => b.min === 8).share, 0.5);
});

test("deviation bands keep the backend's non-overlapping shares in order", () => {
  assert.deepEqual(DEVIATION_BANDS.map((b) => b.key), ["le_10_cents", "10_to_25_cents", "25_to_50_cents", "gt_50_cents"]);
  const b = deviationBandShares({ le_10_cents: 0.5, "10_to_25_cents": 0.3, "25_to_50_cents": 0.15, gt_50_cents: 0.05 });
  assert.deepEqual(b.map((x) => x.share), [0.5, 0.3, 0.15, 0.05]);
  assert.equal(deviationBandShares(null), null);
  assert.equal(deviationBandShares({}), null);
});

test("lean direction keeps the 1-cent dead zone", () => {
  assert.equal(leanDirection(5.3), "sharp");
  assert.equal(leanDirection(-2), "flat");
  assert.equal(leanDirection(0.4), "none");
  assert.equal(leanDirection(null), null);
});
