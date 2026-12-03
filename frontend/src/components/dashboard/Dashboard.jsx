import { useMemo, useState } from "react";
import { buildAnalysisModel } from "../../lib/analysisModel.js";
import { formatBytes, formatTime } from "../../lib/format.js";
import { DashboardProvider } from "../../state/DashboardContext.jsx";
import { InsightsPanel } from "../insights/InsightsPanel.jsx";
import { NoteChoiceCard, PitchPrecisionCard } from "../metrics/MetricCards.jsx";
import { SnapshotPanel } from "../metrics/SnapshotPanel.jsx";
import { NoteInspector } from "../notes/NoteInspector.jsx";
import { NoteList } from "../notes/NoteList.jsx";
import { AudioPlayer } from "../player/AudioPlayer.jsx";
import { TimelinePanel } from "../timeline/TimelinePanel.jsx";
import { ArrowLeftIcon, BrandMark, DownloadIcon, InfoIcon, MusicIcon } from "../ui/Icons.jsx";
import { Button } from "../ui/primitives.jsx";
import { AboutResults } from "./AboutResults.jsx";

function exportJson(result, fileName) {
  const base = (fileName || "recording").replace(/\.[^.]+$/, "");
  const blob = new Blob([JSON.stringify(result, null, 1)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${base}-analysis.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function Header({ file, duration, result, onReset, onAbout }) {
  return (
    <header className="sticky top-0 z-40 border-b border-line-soft bg-ink-950/75 backdrop-blur-xl">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3 md:px-6">
        <div className="flex items-center gap-2.5">
          <BrandMark size={28} />
          <span className="text-[15px] font-semibold tracking-tight">Pitch Accuracy Analyzer</span>
        </div>
        <div className="flex min-w-0 flex-1 items-center gap-2 rounded-xl border border-line-soft bg-ink-900/70 px-3 py-1.5 text-[12.5px] md:ml-4 md:max-w-md">
          <MusicIcon size={15} className="shrink-0 text-violet-300" />
          <span className="truncate font-medium text-fg" title={file?.name}>{file?.name ?? "Recording"}</span>
          <span className="shrink-0 tabular-nums text-fg-faint">{formatTime(duration)}{file?.size ? ` · ${formatBytes(file.size)}` : ""}</span>
        </div>
        <nav aria-label="Dashboard actions" className="ml-auto flex items-center gap-1.5">
          <Button variant="ghost" size="sm" onClick={onAbout}><InfoIcon size={15} />About results</Button>
          <Button variant="ghost" size="sm" onClick={() => exportJson(result, file?.name)} title="Download the full analysis as JSON"><DownloadIcon size={15} />Export</Button>
          <Button variant="primary" size="sm" onClick={onReset}><ArrowLeftIcon size={15} />Analyze another</Button>
        </nav>
      </div>
    </header>
  );
}

export function Dashboard({ result, file, onReset }) {
  const model = useMemo(() => buildAnalysisModel(result), [result]);
  const [about, setAbout] = useState(false);
  return (
    <DashboardProvider model={model} file={file}>
      <Header file={file} duration={model.duration} result={result} onReset={onReset} onAbout={() => setAbout(true)} />
      <main className="mx-auto max-w-[1440px] space-y-4 px-4 py-5 md:px-6 md:py-6">
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-12">
          <div className="animate-fade-up xl:col-span-4"><NoteChoiceCard nc={model.noteChoice} /></div>
          <div className="animate-fade-up [animation-delay:60ms] xl:col-span-4"><PitchPrecisionCard pp={model.pitchPrecision} /></div>
          <div className="animate-fade-up [animation-delay:120ms] md:col-span-2 xl:col-span-4"><SnapshotPanel model={model} /></div>
        </div>
        <div className="sticky top-[57px] z-30"><AudioPlayer /></div>
        <TimelinePanel />
        <div className="grid gap-4 xl:grid-cols-12">
          <div className="xl:col-span-5"><InsightsPanel /></div>
          <div className="xl:col-span-7"><NoteInspector /></div>
        </div>
        <NoteList />
        <footer className="px-1 pb-6 pt-2 text-[12px] leading-relaxed text-fg-faint">
          Note Choice and Pitch Precision are provisional presentations of the analysis (V2), not validated perceptual scales.
          They describe different things and are never combined. <button type="button" className="text-violet-300 underline-offset-2 hover:underline" onClick={() => setAbout(true)}>How the results are calculated and their limitations</button>
        </footer>
      </main>
      <AboutResults open={about} onClose={() => setAbout(false)} />
    </DashboardProvider>
  );
}
