import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { createStore } from "../lib/store.js";
import { clampView, followView, indexAtTime, zoomView } from "../lib/timeScale.js";
import { usePlayback } from "./usePlayback.js";

// Shared dashboard state. There is exactly one playback position: the audio element's, mirrored in
// playback.timeStore. Every control that moves it (audio slider, chart click or cursor drag, note row, keyboard)
// calls seekTo, and every view of it (chart cursors, active-note highlight, list auto-scroll, slider) reads the
// stores below. Nothing reads a position from another view, so there are no update loops between components.
//
//   timeStore        playhead in seconds (from usePlayback; per animation frame while playing)
//   activeStore      id of the note sounding at the playhead (start <= t < end), or null in a rest
//   hoverStore       { t, chart, note, x, y } while the pointer is over a chart, else null
//   listFollowStore  whether the notes list keeps the active note in view (off after a manual scroll)
//   view             the time window shared by every chart (zoom / pan are synchronized)

const DashboardContext = createContext(null);

const REVEAL_LEAD = 0.3; // a revealed time is placed 30% in from the left edge of the window
// About 40 notes of typical singing: each note a few pixels wide even in a one-third-width chart.
const DEFAULT_WINDOW_S = 30;

export function DashboardProvider({ model, file, children }) {
  const playback = usePlayback(file, model.playback);
  const { timeStore } = playback;
  const hoverStore = useMemo(() => createStore(null), []);
  const activeStore = useMemo(() => createStore(null), []);
  const listFollowStore = useMemo(() => createStore(true), []);
  const [selectedNoteId, setSelectedNoteId] = useState(null);
  // The charts open on the first DEFAULT_WINDOW_S and page along with playback: a whole song in one panel-wide chart
  // packs several notes into each pixel and is unreadable. "Show the whole recording" zooms out.
  const [view, setViewState] = useState(() => ({ start: 0, end: Math.min(model.duration, DEFAULT_WINDOW_S) }));
  const viewRef = useRef(view);
  viewRef.current = view;
  // The charts page along with playback unless the user has deliberately moved the window away from the playhead.
  const viewFollow = useRef(true);

  const applyView = useCallback(
    (v) =>
      setViewState((prev) => {
        const next = clampView(typeof v === "function" ? v(prev) : v, model.duration);
        return Math.abs(next.start - prev.start) < 1e-9 && Math.abs(next.end - prev.end) < 1e-9 ? prev : next;
      }),
    [model.duration],
  );

  /** A zoom or pan made by the user. Leaving the playhead outside the window pauses view-following. */
  const navigateView = useCallback(
    (v) => {
      const next = clampView(typeof v === "function" ? v(viewRef.current) : v, model.duration);
      const t = timeStore.get();
      viewFollow.current = t >= next.start && t <= next.end;
      applyView(next);
    },
    [applyView, model.duration, timeStore],
  );

  const zoom = useCallback(
    (factor, anchor) => navigateView((v) => zoomView(v, factor, anchor ?? timeStore.get(), model.duration)),
    [navigateView, model.duration, timeStore],
  );
  const fitView = useCallback(() => navigateView({ start: 0, end: model.duration }), [navigateView, model.duration]);

  /** Move the window so that t is visible (no-op if it already is). */
  const reveal = useCallback(
    (t) => {
      const v = viewRef.current;
      if (t >= v.start && t <= v.end) return;
      const span = v.end - v.start;
      applyView({ start: t - span * REVEAL_LEAD, end: t - span * REVEAL_LEAD + span });
    },
    [applyView],
  );

  /** The single entry point for a user-initiated seek. */
  const seekTo = useCallback(
    (t, { revealTime = true } = {}) => {
      playback.seek(t);
      viewFollow.current = true;
      listFollowStore.set(true);
      if (revealTime) reveal(timeStore.get());
    },
    [playback, listFollowStore, reveal, timeStore],
  );

  /** Row click: highlight the note, seek to its start and play on from there (not limited to the note). */
  const selectNote = useCallback(
    (id, { play = true } = {}) => {
      const n = model.noteById.get(id);
      if (!n) return setSelectedNoteId(null);
      setSelectedNoteId(id);
      seekTo(n.start);
      if (play && !playback.playing) playback.play();
    },
    [model.noteById, seekTo, playback],
  );

  /** Previous / next note from the playhead (keyboard). Keeps the current play / pause state. */
  const stepNote = useCallback(
    (dir) => {
      const notes = model.notes;
      if (!notes.length) return;
      const t = timeStore.get();
      const eps = 1e-3;
      const next = dir > 0 ? notes.find((n) => n.start > t + eps) : [...notes].reverse().find((n) => n.start < t - eps);
      if (next) selectNote(next.id, { play: false });
    },
    [model.notes, timeStore, selectNote],
  );

  // Derived stores: the active note and view-following, both driven by the playhead alone.
  useEffect(() => {
    const notes = model.notes;
    const update = (t) => {
      const i = indexAtTime(notes, t);
      activeStore.set(i >= 0 ? notes[i].id : null);
      if (viewFollow.current) {
        const v = viewRef.current;
        const next = followView(v, t, model.duration);
        if (next !== v) applyView(next);
      }
    };
    update(timeStore.get());
    return timeStore.subscribe(update);
  }, [model.notes, model.duration, timeStore, activeStore, applyView]);

  // Starting playback means "show me where we are": resume following in the charts and the list.
  useEffect(() => {
    if (!playback.playing) return;
    viewFollow.current = true;
    listFollowStore.set(true);
    reveal(timeStore.get());
  }, [playback.playing, listFollowStore, reveal, timeStore]);

  // Space toggles playback anywhere except in form controls and buttons (where it has its own meaning).
  useEffect(() => {
    const onKey = (e) => {
      if (e.code !== "Space" || e.repeat) return;
      const el = e.target;
      if (el.closest?.("input, textarea, select, button, summary, dialog, [contenteditable='true'], [role='slider'], [role='button']")) return;
      e.preventDefault();
      playback.toggle();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [playback]);

  const value = useMemo(
    () => ({
      model, file, playback, hoverStore, activeStore, listFollowStore, view, navigateView, zoom, fitView, seekTo,
      selectedNoteId, selectNote, stepNote,
    }),
    [model, file, playback, hoverStore, activeStore, listFollowStore, view, navigateView, zoom, fitView, seekTo, selectedNoteId, selectNote, stepNote],
  );
  return <DashboardContext.Provider value={value}>{children}</DashboardContext.Provider>;
}

// eslint-disable-next-line react-refresh/only-export-components
export function useDashboard() {
  const ctx = useContext(DashboardContext);
  if (!ctx) throw new Error("useDashboard must be used inside DashboardProvider");
  return ctx;
}
