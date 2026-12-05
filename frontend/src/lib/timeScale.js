// View-window math shared by every time chart. Pure.
//
// A view is { start, end } in seconds within [0, duration]. Every chart maps time to x through the same functions and
// gutters, so equally wide charts put a given timestamp at the same horizontal position.

export const GUTTER_LEFT = 44;
export const GUTTER_RIGHT = 12;
export const DEFAULT_GUTTERS = Object.freeze({ left: GUTTER_LEFT, right: GUTTER_RIGHT });
export const MIN_SPAN_S = 1.5;

export function plotWidth(width, g = DEFAULT_GUTTERS) {
  return Math.max(1, width - g.left - g.right);
}

export function timeToX(t, view, width, g = DEFAULT_GUTTERS) {
  return g.left + ((t - view.start) / (view.end - view.start)) * plotWidth(width, g);
}

export function xToTime(x, view, width, g = DEFAULT_GUTTERS) {
  return view.start + ((x - g.left) / plotWidth(width, g)) * (view.end - view.start);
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

/** The same view if t is visible; otherwise the view paged so that t sits 10% in from the left edge. */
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

/**
 * Index of the note being sung at time t: start <= t < end, with no tolerance, so a rest between notes returns -1
 * (nothing is falsely highlighted as sounding). `items` must be start-sorted and non-overlapping.
 */
export function indexAtTime(items, t) {
  if (!Number.isFinite(t)) return -1;
  let lo = 0;
  let hi = items.length - 1;
  let idx = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (items[mid].start <= t) {
      idx = mid;
      lo = mid + 1;
    } else hi = mid - 1;
  }
  return idx >= 0 && t < items[idx].end ? idx : -1;
}
