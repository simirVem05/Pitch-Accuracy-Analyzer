import { useId } from "react";
import { noteChoiceRamp, pitchPrecisionRamp, rampColor } from "../../theme/tokens.js";

// Both gauges share one geometry (a 240° arc) so the two primary metrics carry equal visual weight. All dimensions
// scale with `size` (the original design is size 224).
const START = 150; // degrees, clockwise from +x
const SWEEP = 240;

function geometry(size) {
  const k = size / 224;
  const C = size / 2;
  const R = 92 * k;
  const rad = (deg) => (deg * Math.PI) / 180;
  const pt = (deg, r = R) => [C + r * Math.cos(rad(deg)), C + r * Math.sin(rad(deg))];
  const arcPath = (a0, a1, r = R) => {
    const [x0, y0] = pt(a0, r);
    const [x1, y1] = pt(a1, r);
    return `M ${x0} ${y0} A ${r} ${r} 0 ${a1 - a0 > 180 ? 1 : 0} 1 ${x1} ${y1}`;
  };
  return { k, R, pt, arcPath, stroke: 15 * k };
}

function Frame({ size, label, svg, children }) {
  return (
    <div className="relative mx-auto" style={{ width: size, height: size * 0.8 }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} role="img" aria-label={label} className="absolute inset-x-0 top-0">
        {svg}
      </svg>
      <div className="absolute inset-x-0 top-0 flex flex-col items-center justify-center" style={{ height: size }}>{children}</div>
    </div>
  );
}

/** Ten discrete segments; `score` (0-10 integer) of them are lit. `score === null` draws dashed outlines. */
export function SegmentedGauge({ score, children, label, size = 224 }) {
  const { k, arcPath, stroke } = geometry(size);
  const gap = 4;
  const seg = (SWEEP - gap * 9) / 10;
  return (
    <Frame size={size} label={label} svg={Array.from({ length: 10 }, (_, i) => {
      const a0 = START + i * (seg + gap);
      const lit = score !== null && i < score;
      return (
        <path key={i} d={arcPath(a0, a0 + seg)} fill="none" strokeLinecap="round"
          stroke={score === null ? "rgba(255,255,255,0.14)" : lit ? rampColor(noteChoiceRamp, i + 1) : "rgba(255,255,255,0.07)"}
          strokeWidth={score === null ? 2 : stroke} strokeDasharray={score === null ? "3 4" : undefined}
          style={lit ? { filter: `drop-shadow(0 0 ${6 * k}px rgba(139,92,246,0.35))` } : undefined} />
      );
    })}>
      {children}
    </Frame>
  );
}

/** Continuous arc filled to `value` in [0, 1]; null draws a dashed empty track. */
export function ArcGauge({ value, children, label, size = 224 }) {
  const { k, R, pt, arcPath, stroke } = geometry(size);
  const has = value !== null && value !== undefined && Number.isFinite(value);
  const v = has ? Math.max(0, Math.min(1, value)) : 0;
  const end = START + SWEEP * v;
  const id = `arc-grad-${useId().replace(/:/g, "")}`;
  return (
    <Frame size={size} label={label} svg={
      <>
        <defs>
          <linearGradient id={id} x1="0" y1="1" x2="1" y2="0">
            <stop offset="0" stopColor={rampColor(pitchPrecisionRamp, Math.max(0, v - 0.35))} />
            <stop offset="1" stopColor={rampColor(pitchPrecisionRamp, v)} />
          </linearGradient>
        </defs>
        <path d={arcPath(START, START + SWEEP)} fill="none" stroke={has ? "rgba(255,255,255,0.07)" : "rgba(255,255,255,0.14)"}
          strokeWidth={has ? stroke : 2} strokeLinecap="round" strokeDasharray={has ? undefined : "3 4"} />
        {has && v > 0.002 ? (
          <path d={arcPath(START, end)} fill="none" stroke={`url(#${id})`} strokeWidth={stroke} strokeLinecap="round"
            style={{ filter: `drop-shadow(0 0 ${8 * k}px rgba(139,92,246,0.4))` }} />
        ) : null}
        {/* fine tick marks every 0.1 for reading the continuous scale */}
        {Array.from({ length: 11 }, (_, i) => {
          const a = START + (SWEEP * i) / 10;
          const [x0, y0] = pt(a, R - 14 * k);
          const [x1, y1] = pt(a, R - (i % 5 === 0 ? 20 : 17) * k);
          return <line key={i} x1={x0} y1={y0} x2={x1} y2={y1} stroke="rgba(255,255,255,0.18)" strokeWidth="1" />;
        })}
      </>
    }>
      {children}
    </Frame>
  );
}
