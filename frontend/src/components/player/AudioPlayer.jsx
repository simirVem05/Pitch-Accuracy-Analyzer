import { useStore } from "../../lib/store.js";
import { formatTime } from "../../lib/format.js";
import { SOURCES } from "../../state/usePlayback.js";
import { useDashboard } from "../../state/DashboardContext.jsx";
import { HeadphonesIcon, MuteIcon, PauseIcon, PlayIcon, VolumeIcon } from "../ui/Icons.jsx";
import { Panel, Segmented } from "../ui/primitives.jsx";

function Scrubber({ duration }) {
  const { playback } = useDashboard();
  const t = useStore(playback.timeStore);
  const pct = duration ? Math.min(100, (t / duration) * 100) : 0;
  return (
    <div className="flex min-w-0 flex-1 items-center gap-3">
      <span className="w-[52px] text-right text-[12.5px] tabular-nums text-fg">{formatTime(t)}</span>
      <input type="range" min={0} max={duration || 0} step={0.05} value={Math.min(t, duration || 0)} aria-label="Playback position"
        aria-valuetext={`${formatTime(t)} of ${formatTime(duration)}`}
        onChange={(e) => playback.seek(Number(e.target.value))}
        className="pa-range h-1.5 min-w-0 flex-1" style={{ "--pct": `${pct}%` }} />
      <span className="w-[52px] text-[12.5px] tabular-nums text-fg-faint">{formatTime(duration)}</span>
    </div>
  );
}

function sourceTitle(key, st, hasStems) {
  if (key === "original") return "Your uploaded recording";
  if (!hasStems) return "Isolated stems were not prepared for this analysis";
  if (st?.status === "expired") return st.message;
  if (st?.status === "error") return st.message || "Couldn't load this stem";
  return key === "vocals" ? "The separated lead and backing vocals" : "Everything except the vocals (other + bass + drums)";
}

export function AudioPlayer() {
  const { playback, model } = useDashboard();
  const duration = playback.duration ?? model.duration;
  const hasStems = Boolean(model.playback);
  const options = SOURCES.map((s) => {
    const st = playback.sourceState[s.key];
    const bad = st?.status === "unavailable" || st?.status === "expired" || st?.status === "error";
    return {
      value: s.key,
      label: st?.status === "loading" ? `${s.label}…` : s.label,
      disabled: bad,
      title: sourceTitle(s.key, st, hasStems),
    };
  });
  const sourceMsg = Object.entries(playback.sourceState).find(([, v]) => v.status === "expired" || v.status === "error")?.[1]?.message;
  return (
    <Panel className="!bg-ink-850 px-4 py-3 shadow-[0_12px_30px_-12px_rgba(0,0,0,0.9)] md:px-5">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
        <button type="button" onClick={playback.toggle} aria-label={playback.playing ? "Pause" : "Play"}
          className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-full bg-violet-600 text-white shadow-glow transition hover:bg-violet-500 focus-visible:ring-2 focus-visible:ring-violet-300">
          {playback.playing ? <PauseIcon size={18} /> : <PlayIcon size={18} className="translate-x-[1px]" />}
        </button>
        <Scrubber duration={duration} />
        <div className="flex items-center gap-2">
          <HeadphonesIcon size={16} className="text-fg-faint" />
          <Segmented label="Audio source" size="sm" options={options} value={playback.source} onChange={playback.setSource} />
        </div>
        <div className="flex items-center gap-2">
          <button type="button" onClick={playback.toggleMute} aria-label={playback.muted ? "Unmute" : "Mute"} className="rounded-lg p-1.5 text-fg-muted hover:bg-white/5 hover:text-fg">
            {playback.muted || playback.volume === 0 ? <MuteIcon size={17} /> : <VolumeIcon size={17} />}
          </button>
          <input type="range" min={0} max={1} step={0.01} value={playback.muted ? 0 : playback.volume} aria-label="Volume"
            onChange={(e) => playback.setVolume(Number(e.target.value))} className="pa-range h-1.5 w-24" style={{ "--pct": `${(playback.muted ? 0 : playback.volume) * 100}%` }} />
        </div>
      </div>
      {playback.error || sourceMsg || !hasStems ? (
        <p className="mt-2 text-[12px] text-fg-faint">
          {playback.error || sourceMsg || "Isolated vocal and instrumental playback wasn't prepared for this analysis; the original recording is available."}
        </p>
      ) : null}
    </Panel>
  );
}
