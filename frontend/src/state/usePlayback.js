import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchStem } from "../lib/api.js";
import { createStore } from "../lib/store.js";

// Playback controller: ONE HTMLAudioElement for the whole dashboard, three possible sources.
//   original      object URL of the user's own file (always available, nothing uploaded twice)
//   vocals        temporary stem from the backend, fetched on first use into a Blob object URL
//   instrumental  idem (other + bass + drums)
// The media element's currentTime is the clock. It is copied into an external store (timeStore) on every animation
// frame while playing and on every seek, so only the small cursor components re-render at 60 fps.

export const SOURCES = [
  { key: "original", label: "Original" },
  { key: "vocals", label: "Vocals" },
  { key: "instrumental", label: "Instrumental" },
];

export function usePlayback(file, playbackMeta) {
  const [audio] = useState(() => (typeof Audio !== "undefined" ? new Audio() : null));
  const timeStore = useMemo(() => createStore(0), []);
  const [playing, setPlaying] = useState(false);
  const [duration, setDuration] = useState(null);
  const [volume, setVolumeState] = useState(0.9);
  const [muted, setMuted] = useState(false);
  const [source, setSourceKey] = useState("original");
  const [sourceState, setSourceState] = useState(() => ({
    original: { status: "ready" },
    vocals: { status: playbackMeta ? "idle" : "unavailable" },
    instrumental: { status: playbackMeta ? "idle" : "unavailable" },
  }));
  const [error, setError] = useState(null);
  const urls = useRef({});
  const raf = useRef(0);
  // While a new source loads, the element briefly reports time 0. Those readings are ignored so the cursors, the
  // active note and the chart views do not jump to the start and back.
  const switching = useRef(false);

  // original recording -> object URL (revoked on unmount / file change)
  useEffect(() => {
    if (!audio || !file) return undefined;
    const url = URL.createObjectURL(file);
    urls.current.original = url;
    audio.preload = "auto";
    audio.src = url;
    return () => {
      audio.pause();
      URL.revokeObjectURL(url);
      Object.entries(urls.current).forEach(([k, u]) => k !== "original" && URL.revokeObjectURL(u));
      urls.current = {};
    };
  }, [audio, file]);

  const tick = useCallback(() => {
    if (!audio) return;
    if (!switching.current) timeStore.set(audio.currentTime);
    if (!audio.paused) raf.current = requestAnimationFrame(tick);
  }, [audio, timeStore]);

  useEffect(() => {
    if (!audio) return undefined;
    const sync = () => !switching.current && timeStore.set(audio.currentTime);
    const onPlay = () => {
      setPlaying(true);
      cancelAnimationFrame(raf.current);
      raf.current = requestAnimationFrame(tick);
    };
    const onPause = () => {
      setPlaying(false);
      cancelAnimationFrame(raf.current);
      sync();
    };
    const onTime = () => audio.paused && sync();
    const onMeta = () => setDuration(Number.isFinite(audio.duration) ? audio.duration : null);
    const onVol = () => {
      setVolumeState(audio.volume);
      setMuted(audio.muted);
    };
    const onErr = () => {
      switching.current = false;
      setError("This browser couldn't play the audio source.");
    };
    const handlers = {
      play: onPlay, pause: onPause, ended: onPause, seeked: onTime, timeupdate: onTime,
      loadedmetadata: onMeta, volumechange: onVol, error: onErr,
    };
    Object.entries(handlers).forEach(([ev, fn]) => audio.addEventListener(ev, fn));
    audio.volume = 0.9;
    return () => {
      cancelAnimationFrame(raf.current);
      Object.entries(handlers).forEach(([ev, fn]) => audio.removeEventListener(ev, fn));
    };
  }, [audio, tick, timeStore]);

  const play = useCallback(() => {
    if (!audio) return;
    setError(null);
    audio.play().catch((e) => e?.name !== "AbortError" && setError("Playback could not start."));
  }, [audio]);

  const pause = useCallback(() => audio?.pause(), [audio]);

  /** Move the playhead. The store is updated at once, so every cursor follows without waiting for the element. */
  const seek = useCallback(
    (t) => {
      if (!audio || !Number.isFinite(t)) return;
      const max = Number.isFinite(audio.duration) ? audio.duration : t;
      const target = Math.max(0, Math.min(t, max));
      if (switching.current) {
        timeStore.set(target); // applied when the new source has loaded (see switchTo)
        return;
      }
      audio.currentTime = target;
      timeStore.set(target);
    },
    [audio, timeStore],
  );

  const toggle = useCallback(() => (audio && audio.paused ? play() : pause()), [audio, play, pause]);

  const setVolume = useCallback(
    (v) => {
      if (!audio) return;
      audio.volume = Math.max(0, Math.min(1, v));
      if (audio.volume > 0) audio.muted = false;
    },
    [audio],
  );

  const toggleMute = useCallback(() => {
    if (audio) audio.muted = !audio.muted;
  }, [audio]);

  /** Swap the element's source keeping the position and the play/pause state (all sources share one timeline). */
  const switchTo = useCallback(
    (key, url) => {
      if (!audio) return;
      const wasPlaying = !audio.paused;
      timeStore.set(audio.currentTime);
      switching.current = true;
      audio.pause();
      audio.src = url;
      const restore = () => {
        audio.currentTime = timeStore.get(); // a seek made while loading wins over the old position
        switching.current = false;
        timeStore.set(audio.currentTime);
        if (wasPlaying) play();
      };
      audio.addEventListener("loadedmetadata", restore, { once: true });
      setSourceKey(key);
    },
    [audio, play, timeStore],
  );

  const setSource = useCallback(
    async (key) => {
      if (!audio || key === source) return;
      if (key === "original") return switchTo(key, urls.current.original);
      if (!playbackMeta?.stems?.includes(key)) return;
      if (urls.current[key]) return switchTo(key, urls.current[key]);
      setSourceState((s) => ({ ...s, [key]: { status: "loading" } }));
      try {
        const blob = await fetchStem(playbackMeta.stems_id, key);
        urls.current[key] = URL.createObjectURL(blob);
        setSourceState((s) => ({ ...s, [key]: { status: "ready" } }));
        switchTo(key, urls.current[key]);
      } catch (e) {
        setSourceState((s) => ({ ...s, [key]: { status: e?.kind === "expired" ? "expired" : "error", message: e?.message } }));
      }
    },
    [audio, source, playbackMeta, switchTo],
  );

  return useMemo(
    () => ({ timeStore, playing, duration, volume, muted, source, sourceState, error, play, pause, toggle, seek, setVolume, toggleMute, setSource }),
    [timeStore, playing, duration, volume, muted, source, sourceState, error, play, pause, toggle, seek, setVolume, toggleMute, setSource],
  );
}
