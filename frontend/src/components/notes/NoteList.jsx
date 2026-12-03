import { useEffect, useMemo, useRef, useState } from "react";
import { formatScore01, formatSignedCents, formatTime, prettyPitch } from "../../lib/format.js";
import { noteChoiceRamp, pitchPrecisionRamp, rampColor } from "../../theme/tokens.js";
import { useDashboard } from "../../state/DashboardContext.jsx";
import { PlayIcon } from "../ui/Icons.jsx";
import { Panel, PanelHeader, Segmented } from "../ui/primitives.jsx";

const SORTS = {
  time: (a, b) => a.start - b.start,
  nc: (a, b) => (a.ncScore ?? 99) - (b.ncScore ?? 99) || a.start - b.start,
  pp: (a, b) => (a.ppScore ?? 99) - (b.ppScore ?? 99) || a.start - b.start,
};

function MiniBar({ value, max, ramp }) {
  if (value === null) return <span className="text-fg-faint">—</span>;
  return (
    <span className="flex items-center gap-2">
      <span className="w-8 text-right tabular-nums text-fg">{max === 10 ? value : formatScore01(value)}</span>
      <span className="hidden h-1.5 w-16 overflow-hidden rounded-full bg-white/[0.06] sm:block" aria-hidden="true">
        <span className="block h-full rounded-full" style={{ width: `${(value / max) * 100}%`, background: rampColor(ramp, value) }} />
      </span>
    </span>
  );
}

export function NoteList() {
  const { model, selection, view, selectedNoteId, selectNote, playback } = useDashboard();
  const [scope, setScope] = useState("all");
  const [sort, setSort] = useState("time");
  const listRef = useRef(null);
  const effectiveScope = scope === "selection" && !selection ? "all" : scope;

  const rows = useMemo(() => {
    let xs = model.notes;
    if (effectiveScope === "selection") xs = xs.filter((n) => n.end >= selection.start && n.start <= selection.end);
    else if (effectiveScope === "view") xs = xs.filter((n) => n.end >= view.start && n.start <= view.end);
    return [...xs].sort(SORTS[sort]);
  }, [model.notes, effectiveScope, selection, view, sort]);

  useEffect(() => {
    if (selectedNoteId === null) return;
    listRef.current?.querySelector(`[data-note="${selectedNoteId}"]`)?.scrollIntoView({ block: "nearest" });
  }, [selectedNoteId]);

  return (
    <Panel className="p-5">
      <PanelHeader title="Notes" subtitle={`${rows.length} of ${model.notes.length} sung notes`}
        actions={
          <>
            <Segmented label="Which notes" size="sm" value={effectiveScope} onChange={setScope} options={[
              { value: "all", label: "All" },
              { value: "selection", label: "In selection", disabled: !selection, title: selection ? undefined : "Drag across the timeline to select a passage" },
              { value: "view", label: "In view" },
            ]} />
            <Segmented label="Sort notes" size="sm" value={sort} onChange={setSort} options={[
              { value: "time", label: "Time" },
              { value: "nc", label: "Lowest Note Choice" },
              { value: "pp", label: "Lowest Precision" },
            ]} />
          </>
        } />
      <div ref={listRef} className="mt-4 max-h-[440px] overflow-auto rounded-xl border border-line-soft">
        <table className="w-full min-w-[560px] border-collapse text-[12.5px]">
          <caption className="sr-only">Sung notes with their Note Choice and Pitch Precision</caption>
          <thead className="sticky top-0 z-10 bg-ink-900/95 text-left text-[11px] uppercase tracking-[0.06em] text-fg-faint backdrop-blur">
            <tr>
              <th scope="col" className="w-10 px-3 py-2 font-medium"><span className="sr-only">Play</span></th>
              <th scope="col" className="px-2 py-2 font-medium">Time</th>
              <th scope="col" className="px-2 py-2 font-medium">Note</th>
              <th scope="col" className="px-2 py-2 font-medium">Note Choice</th>
              <th scope="col" className="px-2 py-2 font-medium">Pitch Precision</th>
              <th scope="col" className="px-3 py-2 text-right font-medium">Est. deviation</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((n) => {
              const sel = n.id === selectedNoteId;
              return (
                <tr key={n.id} data-note={n.id} aria-selected={sel} onClick={() => selectNote(n.id)}
                  className={`cursor-pointer border-t border-line-soft transition-colors ${sel ? "bg-violet-500/[0.12]" : "hover:bg-white/[0.03]"}`}>
                  <td className="px-3 py-1.5">
                    <button type="button" aria-label={`Play note ${n.id + 1}`} onClick={(e) => { e.stopPropagation(); selectNote(n.id, { seek: false }); playback.playRange(Math.max(0, n.start - 0.4), n.end + 0.15); }}
                      className="inline-flex h-6 w-6 items-center justify-center rounded-md text-fg-faint hover:bg-violet-500/20 hover:text-violet-200">
                      <PlayIcon size={11} />
                    </button>
                  </td>
                  <td className="px-2 py-1.5 tabular-nums text-fg-muted">
                    <button type="button" className="rounded hover:text-fg" onClick={(e) => { e.stopPropagation(); selectNote(n.id); }}>{formatTime(n.start, 1)}</button>
                  </td>
                  <td className="px-2 py-1.5 font-medium text-fg">{prettyPitch(n.pitchName)}{n.contextLifted ? <span className="ml-1.5 text-[11px] font-normal text-violet-300" title="Recognised passing / neighbour note">○</span> : null}</td>
                  <td className="px-2 py-1.5"><MiniBar value={n.ncScore} max={10} ramp={noteChoiceRamp} /></td>
                  <td className="px-2 py-1.5"><MiniBar value={n.ppScore} max={1} ramp={pitchPrecisionRamp} /></td>
                  <td className="px-3 py-1.5 text-right tabular-nums text-fg-muted">{formatSignedCents(n.predictedDeviationCents)}</td>
                </tr>
              );
            })}
            {!rows.length ? (
              <tr><td colSpan={6} className="px-3 py-8 text-center text-fg-faint">No notes in this range.</td></tr>
            ) : null}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}
