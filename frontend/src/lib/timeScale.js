// View-window math shared by every timeline lane. Pure.
//
// A view is { start, end } in seconds within [0, duration]. Every lane maps time to x with the same gutters, so a
// given timestamp sits at the same horizontal position in every chart.

export const GUTTER_LEFT = 56;
export const GUTTER_RIGHT = 14;
export const MIN_SPAN_S = 1.5;

export function plotWidth(width) {
  return Math.max(1, width - GUTTER_LEFT - GUTTER_RIGHT);
}

export function timeToX(t, view, width) {
  return GUTTER_LEFT + ((t - view.start) / (view.end - view.start)) * plotWidth(width);
}

export function xToTime(x, view, width) {
  return view.start + ((x - GUTTER_LEFT) / plotWidth(width)) * (view.end - view.start);
}

/** Clamp a view into [0, duration], keeping at least MIN_SPAN_S (or the whole song if it is shorter). */
export function clampView(view, duration) {
  const minSpan = Math.min(MIN_SPAN_S, duration);
  let span = Math.min(Math.max(view.end - view.start, minSpan), duration);
  let start = Math.max(0, Math.min(view.start, duration - span));
  if (!Number.isFinite(start)) start = 0;
  if (!Number.isFinite(span) || span <= 0) span = duration;
  return { start, end: start + span };
}

/** Zoom by `factor` (< 1 zooms in) keeping time `anchor` at the same screen position. */
export function zoomView(view, factor, anchor, duration) {
  const span = view.end - view.start;
  const a = Number.isFinite(anchor) ? anchor : (view.start + view.end) / 2;
  const f = (a - view.start) / span;
  const next = span * factor;
  return clampView({ start: a - f * next, end: a - f * next + next }, duration);
}

export function panView(view, deltaSeconds, duration) {
  return clampView({ start: view.start + deltaSeconds, end: view.end + deltaSeconds }, duration);
}

/** Page the view so that time t is visible (used when the playhead leaves the window during playback). */
export function followView(view, t, duration) {
  if (t >= view.start && t <= view.end) return view;
  const span = view.end - view.start;
  return clampView({ start: t - span * 0.1, end: t - span * 0.1 + span }, duration);
}

export function isFullView(view, duration) {
  return view.start <= 1e-6 && view.end >= duration - 1e-6;
}

/** Index of the first item with end >= t in an array sorted by start (items need start/end; ends are monotone). */
export function lowerBoundByEnd(items, t) {
  let lo = 0;
  let hi = items.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (items[mid].end < t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Items overlapping [start, end] in a start-sorted, non-overlapping list. */
export function itemsInRange(items, start, end) {
  const out = [];
  for (let i = lowerBoundByEnd(items, start); i < items.length && items[i].start <= end; i++) out.push(items[i]);
  return out;
}

/** The item under time t, allowing `tolerance` seconds either side (for thin notes when zoomed out). */
export function itemAt(items, t, tolerance = 0) {
  let best = null;
  let bestDist = Infinity;
  for (let i = Math.max(0, lowerBoundByEnd(items, t - tolerance) - 1); i < items.length && items[i].start <= t + tolerance; i++) {
    const it = items[i];
    const d = t < it.start ? it.start - t : t > it.end ? t - it.end : 0;
    if (d <= tolerance && d < bestDist) {
      best = it;
      bestDist = d;
    }
  }
  return best;
}
