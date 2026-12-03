// API communication. The only module that knows backend URLs and HTTP status semantics (backend/api.py).

export const API_BASE = (import.meta.env?.VITE_API_BASE || "http://127.0.0.1:8000").replace(/\/+$/, "");

export const SUPPORTED_SCHEMA = "3.0";

export class AnalysisError extends Error {
  constructor(kind, message, status = null) {
    super(message);
    this.kind = kind;
    this.status = status;
  }
}

/** Map an HTTP status (+ server detail) to a user-facing error. Pure, so it is unit-tested. */
export function errorFromResponse(status, detail) {
  const d = typeof detail === "string" && detail.trim() ? detail.trim() : null;
  switch (status) {
    case 400:
      return new AnalysisError("invalid_upload", d || "The upload was empty or incomplete.", status);
    case 413:
      return new AnalysisError("too_large", d || "The file is larger than the upload limit.", status);
    case 415:
      return new AnalysisError("unsupported_type", d || "That audio format isn't supported.", status);
    case 422:
      // The backend's 422 details are written for users (undecodable, too short/long, silent, no sung notes).
      return new AnalysisError("unanalysable", d || "The recording could not be analysed.", status);
    case 503:
      return new AnalysisError("unavailable", d || "The analysis models are not available on this server.", status);
    default:
      return new AnalysisError("server", "The analysis failed on the server. Details are in the server log.", status);
  }
}

/**
 * POST /analyze. `stems` asks the backend to keep temporary vocal/instrumental playback copies; `diagnostics`
 * adds chord hypotheses and per-note details. The external-LLM report is always switched off: the dashboard
 * presents its own metric layer and must not depend on an external service.
 */
export async function analyzeRecording(file, { diagnostics = true, stems = true, signal } = {}) {
  const form = new FormData();
  form.append("file", file);
  form.append("diagnostics", diagnostics ? "true" : "false");
  form.append("stems", stems ? "true" : "false");
  form.append("report", "false");
  let res;
  try {
    res = await fetch(`${API_BASE}/analyze`, { method: "POST", body: form, signal });
  } catch (e) {
    if (e?.name === "AbortError") throw new AnalysisError("cancelled", "Analysis cancelled.");
    throw new AnalysisError("network", `Couldn't reach the analysis server at ${API_BASE}. Check that the backend is running.`);
  }
  if (!res.ok) {
    let detail = null;
    try {
      detail = (await res.json())?.detail;
    } catch {
      // non-JSON error body: fall back to the status message
    }
    throw errorFromResponse(res.status, detail);
  }
  const data = await res.json();
  if (!data || typeof data !== "object" || !Array.isArray(data.notes) || !data.axis1 || !data.axis2) {
    throw new AnalysisError("server", "The server returned an unexpected response.");
  }
  return data;
}

export function stemUrl(stemsId, name) {
  return `${API_BASE}/playback/${encodeURIComponent(stemsId)}/${encodeURIComponent(name)}`;
}

/** Download one playback stem as a Blob (object URLs are fully seekable without server range support). */
export async function fetchStem(stemsId, name, signal) {
  const res = await fetch(stemUrl(stemsId, name), { signal });
  if (res.status === 404) throw new AnalysisError("expired", "The isolated stems have expired on the server. The original recording is still available.");
  if (!res.ok) throw new AnalysisError("server", "Couldn't load the isolated stem.");
  return res.blob();
}

/** Ask the server to delete the temporary stems now (it also deletes them after an hour). Never throws. */
export function releaseStems(stemsId) {
  if (!stemsId) return;
  try {
    fetch(`${API_BASE}/playback/${encodeURIComponent(stemsId)}`, { method: "DELETE", keepalive: true }).catch(() => {});
  } catch {
    // best effort; the server-side TTL is the backstop
  }
}
