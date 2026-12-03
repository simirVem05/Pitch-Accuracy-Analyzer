import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchStem } from "../lib/api.js";
import { createStore } from "../lib/store.js";

// Playback controller: one HTMLAudioElement, three possible sources.
//   original      object URL of the user's own file (always available, nothing uploaded twice)
//   vocals        temporary stem from the backend, fetched on first use into a Blob object URL
//   instrumental  idem (other + bass + drums)
// The playhead lives in an external store (timeStore) updated every animation frame while playing, so only the
// cursor components re-render at 60 fps.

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
  const stopAt = useRef(null);
  const raf = useRef(0);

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
    const t = audio.currentTime;
    if (stopAt.current !== null && t >= stopAt.current) {
      stopAt.current = null;
      audio.pause();
    }
    timeStore.set(t);
    if (!audio.paused) raf.current = requestAnimationFrame(tick);
  }, [audio, timeStore]);

  useEffect(() => {
    if (!audio) return undefined;
    const onPlay = () => {
      setPlaying(true);
      cancelAnimationFrame(raf.current);
      raf.current = requestAnimationFrame(tick);
    };
    const onPause = () => {
      setPlaying(false);
      cancelAnimationFrame(raf.current);
      timeStore.set(audio.currentTime);
    };
    const onTime = () => audio.paused && timeStore.set(audio.currentTime);
    const onMeta = () => setDuration(Number.isFinite(audio.duration) ? audio.duration : null);
    const onVol = () => {
      setVolumeState(audio.volume);
      setMuted(audio.muted);
    };
    const onErr = () => setError("This browser couldn't play the audio source.");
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

  const seek = useCallback(
    (t) => {
      if (!audio || !Number.isFinite(t)) return;
      stopAt.current = null;
      const max = Number.isFinite(audio.duration) ? audio.duration : t;
      audio.currentTime = Math.max(0, Math.min(t, max));
      timeStore.set(audio.currentTime);
    },
    [audio, timeStore],
  );

  const toggle = useCallback(() => (audio && audio.paused ? play() : pause()), [audio, play, pause]);

  /** Play [start, end] and stop at the end (note and section previews). */
  const playRange = useCallback(
    (start, end) => {
      if (!audio) return;
      seek(start);
      stopAt.current = end;
      play();
    },
    [audio, seek, play],
  );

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

  const switchTo = useCallback(
    (key, url) => {
      if (!audio) return;
      const t = audio.currentTime;
      const wasPlaying = !audio.paused;
      const end = stopAt.current;
      audio.pause();
      audio.src = url;
      const restore = () => {
        audio.currentTime = t;
        stopAt.current = end;
        if (wasPlaying) play();
      };
      audio.addEventListener("loadedmetadata", restore, { once: true });
      setSourceKey(key);
    },
    [audio, play],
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
    () => ({ timeStore, playing, duration, volume, muted, source, sourceState, error, play, pause, toggle, seek, playRange, setVolume, toggleMute, setSource }),
    [timeStore, playing, duration, volume, muted, source, sourceState, error, play, pause, toggle, seek, playRange, setVolume, toggleMute, setSource],
  );
}
