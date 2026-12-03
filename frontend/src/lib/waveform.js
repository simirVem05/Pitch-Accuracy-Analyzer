import { useEffect, useState } from "react";

// Waveform peaks of the user's own file, decoded in the browser (nothing is fetched or uploaded for this).
// Decoding into a low-rate OfflineAudioContext keeps memory bounded: 20 minutes at 8 kHz mono is ~38 MB of
// float32, versus ~420 MB at 44.1 kHz stereo. The waveform is drawn at screen resolution, so 8 kHz is plenty.

const DECODE_RATES = [8000, 22050, 44100]; // some engines reject low rates; fall back upward

async function decode(arrayBuffer) {
  let lastError;
  for (const rate of DECODE_RATES) {
    try {
      const ctx = new OfflineAudioContext(1, 1, rate);
      return await ctx.decodeAudioData(arrayBuffer.slice(0));
    } catch (e) {
      lastError = e;
    }
  }
  throw lastError;
}

/** Max-abs peaks in `buckets` equal slices, normalized to the loudest bucket. */
export function computePeaks(channels, buckets) {
  const n = channels[0].length;
  const out = new Float32Array(buckets);
  const per = n / buckets;
  let max = 0;
  for (let b = 0; b < buckets; b++) {
    const a = Math.floor(b * per);
    const z = Math.min(n, Math.floor((b + 1) * per));
    let m = 0;
    for (const ch of channels) for (let i = a; i < z; i++) m = Math.max(m, Math.abs(ch[i]));
    out[b] = m;
    if (m > max) max = m;
  }
  if (max > 0) for (let b = 0; b < buckets; b++) out[b] /= max;
  return out;
}

export function useWaveform(file, buckets = 2400) {
  const [state, setState] = useState({ status: "loading", peaks: null, duration: null });
  useEffect(() => {
    let cancelled = false;
    if (!file || typeof OfflineAudioContext === "undefined") {
      setState({ status: "unavailable", peaks: null, duration: null });
      return undefined;
    }
    setState({ status: "loading", peaks: null, duration: null });
    file
      .arrayBuffer()
      .then(decode)
      .then((buf) => {
        if (cancelled) return;
        const channels = Array.from({ length: buf.numberOfChannels }, (_, i) => buf.getChannelData(i));
        setState({ status: "ready", peaks: computePeaks(channels, buckets), duration: buf.duration });
      })
      .catch(() => !cancelled && setState({ status: "unavailable", peaks: null, duration: null }));
    return () => {
      cancelled = true;
    };
  }, [file, buckets]);
  return state;
}
