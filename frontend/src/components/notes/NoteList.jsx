import { memo, useEffect, useMemo, useRef, useState } from "react";
import { formatScore01, formatSignedCents, formatTime, prettyPitch } from "../../lib/format.js";
import { useStore, useStoreSelector } from "../../lib/store.js";
import { noteChoiceRamp, pitchPrecisionRamp, rampColor } from "../../theme/tokens.js";
import { useDashboard } from "../../state/DashboardContext.jsx";
import { Panel } from "../ui/primitives.jsx";

// Compact notes list. Chronological by default; the Choice and Precision headers sort ascending (lowest first).
//   click a row          seek the recording to the note's start and play on from there (all charts follow)
//   active note          the note sounding at the playhead (start <= t < end): filled purple row with a left bar
//   selected note        the last row clicked: outlined, so it is never confused with the active one
//   auto-scroll          when the active note changes and its row is out of view, the list (only the list) scrolls
//                        it into view; a manual scroll pauses that until "Follow playback" or any seek resumes it
//   keyboard             with the list focused: ↑ ↓ move between notes (keeps play / pause), Enter plays

const SORTS = {
  time: (a, b) => a.start - b.start,
  nc: (a, b) => (a.ncScore ?? 99) - (b.ncScore ?? 99) || a.start - b.start,
  pp: (a, b) => (a.ppScore ?? 99) - (b.ppScore ?? 99) || a.start - b.start,
};

const MANUAL_SCROLL_KEYS = new Set(["PageUp", "PageDown", "Home", "End"]);

function Score({ value, max, ramp }) {
  if (value === null) return <span className="text-fg-faint" title="Not scored">—</span>;
  return (
    <span className="flex items-center gap-1.5">
      <span className="w-7 text-right tabular-nums text-fg">{max === 10 ? value : formatScore01(value)}</span>
      <span className="hidden h-1 w-9 overflow-hidden rounded-full bg-white/[0.07] sm:block" aria-hidden="true">
        <span className="block h-full rounded-full" style={{ width: `${(value / max) * 100}%`, background: rampColor(ramp, value) }} />
      </span>
    </span>
  );
}

const Row = memo(function Row({ n, selected, onSelect }) {
  const { activeStore } = useDashboard();
  const active = useStoreSelector(activeStore, (id) => id === n.id);
  const tone = active
    ? "bg-violet-500/[0.2] shadow-[inset_3px_0_0_#A78BFA]"
    : selected
      ? "bg-violet-500/[0.06] hover:bg-violet-500/[0.1]"
      : "hover:bg-white/[0.04]";
  return (
    <tr data-note={n.id} aria-selected={selected} aria-current={active ? "time" : undefined} onClick={() => onSelect(n.id)}
      className={`cursor-pointer border-t border-line-soft transition-colors ${tone} ${selected ? "outline outline-1 -outline-offset-1 outline-violet-300/50" : ""}`}>
      <td className="py-1.5 pl-3 pr-1 tabular-nums text-fg-muted">
        {formatTime(n.start, 1)}
        {active ? <span className="sr-only"> (now playing)</span> : null}
      </td>
      <td className="px-1 py-1.5 font-medium text-fg">
        {prettyPitch(n.pitchName)}
        {n.contextLifted ? <span className="ml-1 text-[11px] font-normal text-violet-300" title="Recognised passing / neighbour note">○</span> : null}
      </td>
      <td className="px-1 py-1.5"><Score value={n.ncScore} max={10} ramp={noteChoiceRamp} /></td>
      <td className="px-1 py-1.5"><Score value={n.ppScore} max={1} ramp={pitchPrecisionRamp} /></td>
      <td className="py-1.5 pl-1 pr-3 text-right tabular-nums text-fg-muted">{formatSignedCents(n.predictedDeviationCents)}</td>
    </tr>
  );
});

function SortHeader({ label, sortKey, sort, setSort, className = "", title }) {
  const on = sort === sortKey;
  return (
    <th scope="col" className={`py-2 font-medium ${className}`} aria-sort={on ? "ascending" : "none"}>
      <button type="button" title={title} onClick={() => setSort(on && sortKey !== "time" ? "time" : sortKey)}
        className={`inline-flex items-center gap-0.5 rounded uppercase tracking-[0.06em] hover:text-fg ${on ? "text-violet-200" : ""}`}>
        {label}{on && sortKey !== "time" ? <span aria-hidden="true">↑</span> : null}
      </button>
    </th>
  );
}

export function NotesPanel({ className = "" }) {
  const { model, selectedNoteId, selectNote, activeStore, listFollowStore } = useDashboard();
  const [sort, setSort] = useState("time");
  const following = useStore(listFollowStore);
  const scroller = useRef(null);
  const rows = useMemo(() => (sort === "time" ? model.notes : [...model.notes].sort(SORTS[sort])), [model.notes, sort]);

  // Keep the active row visible: only when it changes, only when it is out of view, and only inside this list.
  useEffect(() => {
    const el = scroller.current;
    if (!el) return undefined;
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const reveal = (id) => {
      if (id === null || !listFollowStore.get()) return;
      const row = el.querySelector(`[data-note="${id}"]`);
      if (!row) return;
      const head = el.querySelector("thead")?.getBoundingClientRect().height ?? 0;
      const r = row.getBoundingClientRect();
      const c = el.getBoundingClientRect();
      const top = r.top - c.top + el.scrollTop;
      if (top >= el.scrollTop + head && top + r.height <= el.scrollTop + el.clientHeight) return;
      const dest = Math.max(0, top - head - (el.clientHeight - head) * 0.25);
      // Smooth for the short moves of normal playback; a far seek jumps at once (a long smooth scroll lags behind).
      const far = Math.abs(dest - el.scrollTop) > el.clientHeight * 2;
      el.scrollTo({ top: dest, behavior: reduce || far ? "auto" : "smooth" });
    };
    reveal(activeStore.get());
    const offActive = activeStore.subscribe(reveal);
    const offFollow = listFollowStore.subscribe((f) => f && reveal(activeStore.get()));
    return () => {
      offActive();
      offFollow();
    };
  }, [activeStore, listFollowStore, rows]);

  // A scroll the user makes (wheel, touch, scrollbar, paging keys) pauses following; programmatic scrolls do not.
  const pauseFollow = () => listFollowStore.get() && listFollowStore.set(false);

  const onKeyDown = (e) => {
    if (MANUAL_SCROLL_KEYS.has(e.key)) return pauseFollow();
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp" && e.key !== "Enter") return;
    e.preventDefault();
    const i = rows.findIndex((n) => n.id === (selectedNoteId ?? activeStore.get()));
    if (e.key === "Enter") {
      if (i >= 0) selectNote(rows[i].id);
      return;
    }
    const next = rows[Math.max(0, Math.min(rows.length - 1, i < 0 ? 0 : i + (e.key === "ArrowDown" ? 1 : -1)))];
    // selectNote seeks, which resumes following, so the new row is scrolled into view by the effect above
    if (next) selectNote(next.id, { play: false });
  };

  return (
    <Panel className={`flex min-w-0 flex-col p-4 ${className}`}>
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h2 className="text-[14.5px] font-semibold tracking-tight">Notes</h2>
          <p className="mt-0.5 text-[12px] text-fg-muted">{model.notes.length} sung notes · click one to play from it</p>
        </div>
        {!following ? (
          <button type="button" onClick={() => listFollowStore.set(true)}
            className="shrink-0 rounded-lg border border-violet-500/40 bg-violet-500/10 px-2.5 py-1 text-[12px] font-medium text-violet-200 hover:bg-violet-500/20">
            Follow playback
          </button>
        ) : null}
      </div>
      <div ref={scroller} tabIndex={0} aria-label="Sung notes" onKeyDown={onKeyDown}
        onWheel={pauseFollow} onTouchMove={pauseFollow} onPointerDown={(e) => e.target === scroller.current && pauseFollow()}
        className="relative mt-2 min-h-0 flex-1 overflow-auto overscroll-contain rounded-xl border border-line-soft outline-none focus-visible:ring-2 focus-visible:ring-violet-400/70">
        <table className="w-full border-collapse text-[12.5px]">
          <caption className="sr-only">Sung notes with their Note Choice, Pitch Precision and estimated deviation</caption>
          <thead className="sticky top-0 z-10 bg-ink-900 text-left text-[11px] text-fg-faint">
            <tr>
              <SortHeader label="Time" sortKey="time" sort={sort} setSort={setSort} className="pl-3 pr-1" title="Chronological order" />
              <th scope="col" className="px-1 py-2 font-medium uppercase tracking-[0.06em]">Note</th>
              <SortHeader label="Choice" sortKey="nc" sort={sort} setSort={setSort} className="px-1" title="Sort by Note Choice, lowest first" />
              <SortHeader label="Precision" sortKey="pp" sort={sort} setSort={setSort} className="px-1" title="Sort by Pitch Precision, lowest first" />
              <th scope="col" className="py-2 pl-1 pr-3 text-right font-medium uppercase tracking-[0.06em]">Dev.</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((n) => <Row key={n.id} n={n} selected={n.id === selectedNoteId} onSelect={selectNote} />)}
            {!rows.length ? <tr><td colSpan={5} className="px-3 py-8 text-center text-fg-faint">No vocal notes were detected.</td></tr> : null}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}
