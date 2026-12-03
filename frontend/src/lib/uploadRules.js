// Upload rules. These mirror backend/api.py (ALLOWED_SUFFIXES, MAX_UPLOAD_BYTES) and backend/audio_input.py
// (MIN_DURATION_S, MAX_DURATION_S). The backend remains the authority and re-checks everything; the client
// check only gives an immediate message for the obvious cases.

export const ALLOWED_EXTENSIONS = [".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".aiff", ".aif"];
export const MAX_UPLOAD_BYTES = 60 * 1024 * 1024;
export const MIN_DURATION_S = 2;
export const MAX_DURATION_S = 20 * 60;

export function extensionOf(name) {
  const m = /\.[^./\\]+$/.exec(name || "");
  return m ? m[0].toLowerCase() : "";
}

/** Returns null when the file passes the client-side checks, or a user-facing message. */
export function validateUpload(file) {
  if (!file) return "Choose an audio file to analyse.";
  const ext = extensionOf(file.name);
  if (!ALLOWED_EXTENSIONS.includes(ext)) {
    return `${ext ? `“${ext}” files aren't supported` : "That file has no extension"}. Use one of: ${ALLOWED_EXTENSIONS.join(", ")}.`;
  }
  if (file.size === 0) return "That file is empty.";
  if (file.size > MAX_UPLOAD_BYTES) return `That file is larger than the ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB limit.`;
  return null;
}
