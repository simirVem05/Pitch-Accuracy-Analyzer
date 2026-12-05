// Note-level line series for the time charts. Pure.
//
// The model scores notes, not frames, so a chart point is a note: a flat segment at the note's own value from its
// start to its end. Consecutive notes inside a vocal passage are joined by a straight connector across the short gap
// between them. The connector is a visual aid only: no value is invented, smoothed or interpolated, and because every
// vertex is a real note value the line can never leave the valid range.
//
// A run (one unbroken line) ends at
//   * a note without a value (unscored: no harmonic reference, or no pitch estimate), which is drawn separately as
//     "not scored" and is never treated as 0;
//   * a rest longer than LINE_BREAK_REST_S. 0.5 s is the canonical segmentation's hard gap (HARD_GAP_S in
//     backend/note_segmentation.py): an unvoiced gap that long always ends a note, so it is a genuine rest.

export const LINE_BREAK_REST_S = 0.5;

const isNum = (x) => typeof x === "number" && Number.isFinite(x);

/**
 * Split start-sorted notes into runs of consecutive valued notes. `valueOf(note)` returns the plotted value or null.
 * Returns [[{ start, end, value, note }, ...], ...].
 */
export function lineRuns(notes, valueOf, maxRestS = LINE_BREAK_REST_S) {
  const runs = [];
  let cur = null;
  for (const n of notes) {
    const v = valueOf(n);
    if (!isNum(v)) {
      cur = null;
      continue;
    }
    const last = cur ? cur[cur.length - 1] : null;
    if (!last || n.start - last.end > maxRestS) {
      cur = [];
      runs.push(cur);
    }
    cur.push({ start: n.start, end: n.end, value: v, note: n });
  }
  return runs;
}

/** SVG path for one run: a horizontal segment per note, straight connectors between them. */
export function runPath(run, x, y) {
  let d = "";
  run.forEach((p, i) => {
    const x0 = x(p.start);
    const x1 = Math.max(x(p.end), x0 + 0.5);
    const yy = y(p.value);
    d += `${i === 0 ? "M" : "L"}${x0.toFixed(2)} ${yy.toFixed(2)}H${x1.toFixed(2)}`;
  });
  return d;
}

/**
 * Symmetric y-axis limit for the signed-deviation chart: at least 50 cents, rounded up to a 25-cent step so that every
 * prediction fits. Predictions are never clamped for display (the 50-cent bound belongs to the Pitch Precision
 * transform, not to the model's output).
 */
export function deviationAxisLimit(notes) {
  const maxAbs = notes.reduce((m, n) => (isNum(n.predictedDeviationCents) ? Math.max(m, Math.abs(n.predictedDeviationCents)) : m), 0);
  return Math.max(50, Math.ceil(maxAbs / 25) * 25);
}
