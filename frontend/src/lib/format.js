// Formatting helpers. Pure; no React.

const isNum = (x) => typeof x === "number" && Number.isFinite(x);

/** 83.4 -> "1:23"; with decimals=1 -> "1:23.4"; >= 1 h -> "1:02:03". */
export function formatTime(seconds, decimals = 0) {
  if (!isNum(seconds)) return "–:––";
  const sign = seconds < 0 ? "-" : "";
  const p = 10 ** decimals;
  const total = Math.round(Math.abs(seconds) * p) / p;
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total - h * 3600 - m * 60;
  const ss = s.toFixed(decimals).padStart(decimals ? 3 + decimals : 2, "0");
  return h ? `${sign}${h}:${String(m).padStart(2, "0")}:${ss}` : `${sign}${m}:${ss}`;
}

export function formatDuration(seconds) {
  if (!isNum(seconds)) return "—";
  if (seconds < 10) return `${seconds.toFixed(1)} s`;
  return formatTime(seconds);
}

/** Signed cents with an explicit sign and the cent symbol: "+12.3 ¢", "−4.0 ¢". */
export function formatSignedCents(c, decimals = 1) {
  if (!isNum(c)) return "—";
  const v = Math.abs(c).toFixed(decimals);
  if (Number(v) === 0) return `0.${"0".repeat(decimals)} ¢`;
  return `${c > 0 ? "+" : "−"}${v} ¢`;
}

export function formatCents(c, decimals = 1) {
  return isNum(c) ? `${c.toFixed(decimals)} ¢` : "—";
}

export function formatScore01(x) {
  return isNum(x) ? x.toFixed(2) : "—";
}

/** Shares are real fractions of time or notes, so a percentage is the right unit for them. */
export function formatShare(x, decimals = 0) {
  return isNum(x) ? `${(x * 100).toFixed(decimals)}%` : "—";
}

export function formatBytes(n) {
  if (!isNum(n) || n < 0) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

/** Backend chord names use sharps ("A#7"); show proper accidentals without re-spelling enharmonics. */
export function prettyChord(name) {
  if (!name) return "—";
  return String(name).replace(/#/g, "♯");
}

export function prettyPitch(name) {
  if (!name) return "—";
  return String(name).replace(/#/g, "♯");
}

const QUALITY_NAMES = {
  maj: "major", min: "minor", dom7: "dominant 7th", maj7: "major 7th", min7: "minor 7th", dim: "diminished",
  aug: "augmented", sus2: "suspended 2nd", sus4: "suspended 4th", power: "power chord (no third)", hdim7: "half-diminished 7th",
};

export function qualityName(q) {
  return QUALITY_NAMES[q] || q || "—";
}

/** Nice tick step (seconds) so that roughly `target` ticks fit a span. */
export function niceTimeStep(span, target = 8) {
  const steps = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
  const raw = span / Math.max(1, target);
  return steps.find((s) => s >= raw) ?? 1200;
}
