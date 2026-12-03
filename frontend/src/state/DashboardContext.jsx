import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { createStore } from "../lib/store.js";
import { clampView } from "../lib/timeScale.js";
import { usePlayback } from "./usePlayback.js";

// Shared dashboard state: the view model, the playback controller, and the interaction state every timeline lane,
// the note inspector and the note list share (view window, selected time range, selected note, hover).

const DashboardContext = createContext(null);

export function DashboardProvider({ model, file, children }) {
  const playback = usePlayback(file, model.playback);
  const hoverStore = useMemo(() => createStore(null), []); // { t, lane, item, x, y } | null
  // Phones start on the first 30 s (a whole song is unreadable at that width); the overview shows the rest.
  const [view, setViewState] = useState(() => ({
    start: 0,
    end: typeof window !== "undefined" && window.innerWidth < 640 ? Math.min(model.duration, 30) : model.duration,
  }));
  const [selection, setSelectionState] = useState(null); // { start, end } | null
  const [selectedNoteId, setSelectedNoteId] = useState(null);
  const [showDeviation, setShowDeviation] = useState(true);
  const [follow, setFollow] = useState(true);

  // Keeps the previous object when the window does not move, so per-frame callers (follow playhead) are free.
  const setView = useCallback(
    (v) =>
      setViewState((prev) => {
        const next = clampView(typeof v === "function" ? v(prev) : v, model.duration);
        return Math.abs(next.start - prev.start) < 1e-9 && Math.abs(next.end - prev.end) < 1e-9 ? prev : next;
      }),
    [model.duration],
  );

  const setSelection = useCallback(
    (sel) => {
      if (!sel || !(sel.end - sel.start > 0.02)) return setSelectionState(null);
      setSelectionState({ start: Math.max(0, sel.start), end: Math.min(model.duration, sel.end) });
    },
    [model.duration],
  );

  const selectNote = useCallback(
    (id, { seek = true, reveal = true } = {}) => {
      const n = model.noteById.get(id);
      if (!n) return setSelectedNoteId(null);
      setSelectedNoteId(id);
      if (seek) playback.seek(n.start);
      if (reveal) setView((v) => (n.start >= v.start && n.end <= v.end ? v : { start: n.start - (v.end - v.start) * 0.3, end: n.start + (v.end - v.start) * 0.7 }));
    },
    [model.noteById, playback, setView],
  );

  const stepNote = useCallback(
    (dir) => {
      const notes = model.notes;
      if (!notes.length) return;
      const i = notes.findIndex((n) => n.id === selectedNoteId);
      const t = playback.timeStore.get();
      const next = i >= 0 ? notes[Math.max(0, Math.min(notes.length - 1, i + dir))] : dir > 0 ? notes.find((n) => n.start >= t) ?? notes[notes.length - 1] : [...notes].reverse().find((n) => n.end <= t) ?? notes[0];
      selectNote(next.id);
    },
    [model.notes, selectedNoteId, playback.timeStore, selectNote],
  );

  const zoomToRange = useCallback(
    (start, end) => {
      const pad = Math.max(0.4, (end - start) * 0.08);
      setView({ start: start - pad, end: end + pad });
    },
    [setView],
  );

  // Space toggles playback anywhere except in form controls and buttons (where it has its own meaning).
  useEffect(() => {
    const onKey = (e) => {
      if (e.code !== "Space" || e.repeat) return;
      const el = e.target;
      if (el.closest?.("input, textarea, select, button, summary, [contenteditable='true'], [role='slider']")) return;
      e.preventDefault();
      playback.toggle();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [playback]);

  const value = useMemo(
    () => ({
      model, file, playback, hoverStore, view, setView, selection, setSelection, selectedNoteId, selectNote, stepNote,
      zoomToRange, showDeviation, setShowDeviation, follow, setFollow,
    }),
    [model, file, playback, hoverStore, view, setView, selection, setSelection, selectedNoteId, selectNote, stepNote, zoomToRange, showDeviation, follow],
  );
  return <DashboardContext.Provider value={value}>{children}</DashboardContext.Provider>;
}

// eslint-disable-next-line react-refresh/only-export-components
export function useDashboard() {
  const ctx = useContext(DashboardContext);
  if (!ctx) throw new Error("useDashboard must be used inside DashboardProvider");
  return ctx;
}
