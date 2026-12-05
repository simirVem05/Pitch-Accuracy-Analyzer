// Design tokens: the single source for colour and type. Tailwind (tailwind.config.js) reads these, and the SVG
// charts import them directly, so a palette change happens in one place.

export const colors = {
  ink: {
    950: "#06050A", // page
    900: "#0C0B12", // deep panels
    850: "#111019", // cards
    800: "#171521", // raised / inputs
    750: "#1E1B2A", // hover
    700: "#2A2638", // strong borders, unscored hatch
  },
  line: {
    soft: "rgba(255,255,255,0.06)",
    DEFAULT: "rgba(255,255,255,0.09)",
    strong: "rgba(255,255,255,0.16)",
  },
  text: {
    DEFAULT: "#F3F1F9",
    muted: "#B1ACC4",
    // Secondary text. Raised from #726D86 (about 3.8:1 on the card colour) to about 5.3:1, so captions, hints and
    // axis labels stay legible on the dark panels.
    faint: "#8A85A0",
  },
  violet: {
    200: "#DDD6FE",
    300: "#C4B5FD",
    400: "#A78BFA",
    500: "#8B5CF6",
    600: "#7C3AED",
    700: "#6D28D9",
    900: "#2E1065",
  },
  // Used where the dashboard needs a second, clearly different hue (flat vs sharp, attention markers).
  rose: { 300: "#F9A8D4", 400: "#F472B6", 500: "#EC4899" },
  sky: { 300: "#93C5FD", 400: "#60A5FA" },
  amber: { 300: "#FCD34D" },
};

// Score ramps for the charts. Low values lean rose, the middle is lavender, high values are saturated violet.
// Colour never carries the value alone: every chart also encodes it by vertical position, and tooltips state it.
export const noteChoiceRamp = [
  [0, "#F0679A"],
  [3, "#E68CC4"],
  [5, "#C7A6F2"],
  [8, "#9F7AFA"],
  [10, "#7C4DFF"],
];

export const pitchPrecisionRamp = [
  [0, "#F0679A"],
  [0.35, "#E68CC4"],
  [0.6, "#C7A6F2"],
  [0.85, "#9F7AFA"],
  [1, "#7C4DFF"],
];

export const deviationColors = { sharp: colors.violet[300], flat: colors.sky[300] };

// Distribution colours, ordered as the categories in lib/metrics.js. Both run from pink (lower compatibility, larger
// estimated deviation) to saturated purple (higher compatibility, smaller deviation).
export const noteChoiceBandColors = ["#F0679A", "#E68CC4", "#C7A6F2", "#B394F7", "#9F7AFA", "#7C4DFF"]; // 0-2 ... 10
export const deviationBandColors = ["#7C4DFF", "#A78BFA", "#E68CC4", "#F0679A"]; // <= 10 c ... > 50 c

// Line colours of the time charts.
export const chartColors = {
  noteChoice: colors.violet[400],
  pitchPrecision: colors.violet[300],
  grid: "rgba(255,255,255,0.06)",
  axisText: colors.text.faint,
  cursor: colors.text.DEFAULT,
};

export const fonts = {
  sans: ['"Inter var"', "Inter", "ui-sans-serif", "system-ui", "-apple-system", '"SF Pro Text"', '"Segoe UI"', "Roboto", "sans-serif"],
  mono: ["ui-monospace", '"SF Mono"', "Menlo", "Consolas", "monospace"],
};

function hexToRgb(hex) {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

/** Linear interpolation along a [[stop, hex], ...] ramp. Returns an rgb() string. */
export function rampColor(ramp, value) {
  if (value === null || value === undefined || !Number.isFinite(value)) return colors.ink[700];
  if (value <= ramp[0][0]) return ramp[0][1];
  for (let i = 1; i < ramp.length; i++) {
    const [s1, c1] = ramp[i];
    if (value <= s1) {
      const [s0, c0] = ramp[i - 1];
      const f = (value - s0) / (s1 - s0);
      const a = hexToRgb(c0);
      const b = hexToRgb(c1);
      const m = a.map((x, k) => Math.round(x + (b[k] - x) * f));
      return `rgb(${m[0]}, ${m[1]}, ${m[2]})`;
    }
  }
  return ramp[ramp.length - 1][1];
}
