import { useCallback, useEffect, useRef, useState } from "react";
import { analyzeRecording, releaseStems } from "./lib/api.js";
import { Dashboard } from "./components/dashboard/Dashboard.jsx";
import { ErrorView, LoadingView } from "./components/upload/StatusViews.jsx";
import { UploadView } from "./components/upload/UploadView.jsx";

// Four states: idle (upload) -> loading -> done (dashboard) | error. One request per analysis; no client-side
// scoring beyond the presentation mappings in lib/metrics.js.

export default function App() {
  const [state, setState] = useState({ phase: "idle", file: null, result: null, error: null });
  const abort = useRef(null);
  const stemsId = state.result?.playback?.stems_id;

  // Every analysis requests the isolated playback stems and the detailed diagnostics (api.js defaults): playback is a
  // core feature and the diagnostics are kept in the exported JSON, so there is nothing for the user to configure.
  const analyze = useCallback(async (file) => {
    abort.current?.abort();
    const ctrl = new AbortController();
    abort.current = ctrl;
    setState({ phase: "loading", file, result: null, error: null });
    try {
      const result = await analyzeRecording(file, { signal: ctrl.signal });
      setState({ phase: "done", file, result, error: null });
    } catch (e) {
      if (e?.kind === "cancelled") setState({ phase: "idle", file, result: null, error: null });
      else setState({ phase: "error", file, result: null, error: e });
    }
  }, []);

  const reset = useCallback(() => {
    releaseStems(stemsId);
    setState({ phase: "idle", file: null, result: null, error: null });
  }, [stemsId]);

  // Ask the server to drop temporary stems when the page goes away (its 1 h TTL is the backstop).
  useEffect(() => {
    if (!stemsId) return undefined;
    const onHide = () => releaseStems(stemsId);
    window.addEventListener("pagehide", onHide);
    return () => window.removeEventListener("pagehide", onHide);
  }, [stemsId]);

  useEffect(() => {
    document.title = state.phase === "done" && state.file ? `${state.file.name} · Pitch Accuracy Analyzer` : "Pitch Accuracy Analyzer";
  }, [state.phase, state.file]);

  // Development only: `?fixture=accompanied|acappella|short|long[&diagnostics]` renders a SYNTHETIC response
  // (src/dev/fixtures.js) without a backend. Tree-shaken out of production builds.
  useEffect(() => {
    if (!import.meta.env.DEV) return;
    const q = new URLSearchParams(window.location.search);
    const kind = q.get("fixture");
    if (!kind) return;
    import("./dev/fixtures.js").then(({ makeFixture, fixtureAudioBlob }) => {
      const result = makeFixture(kind, { diagnostics: q.has("diagnostics") });
      const file = new File([fixtureAudioBlob(result)], `synthetic-${kind}-fixture.wav`, { type: "audio/wav" });
      setState({ phase: "done", file, result, error: null });
    });
  }, []);

  if (state.phase === "loading") return <LoadingView file={state.file} onCancel={() => abort.current?.abort()} />;
  if (state.phase === "error") {
    return <ErrorView error={state.error} file={state.file} onRetry={() => analyze(state.file)}
      onBack={() => setState({ phase: "idle", file: null, result: null, error: null })} />;
  }
  if (state.phase === "done") return <Dashboard key={stemsId || state.file?.name} result={state.result} file={state.file} onReset={reset} />;
  return <UploadView initialFile={state.file} onAnalyze={analyze} />;
}
