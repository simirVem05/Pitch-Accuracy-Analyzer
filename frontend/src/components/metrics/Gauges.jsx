import { noteChoiceRamp, pitchPrecisionRamp, rampColor } from "../../theme/tokens.js";

// Both gauges share one geometry (a 240° arc) so the two primary metrics carry equal visual weight.
const SIZE = 224;
const C = SIZE / 2;
const R = 92;
const START = 150; // degrees, clockwise from +x
const SWEEP = 240;

const rad = (deg) => (deg * Math.PI) / 180;
const pt = (deg, r = R) => [C + r * Math.cos(rad(deg)), C + r * Math.sin(rad(deg))];

function arcPath(a0, a1, r = R) {
  const [x0, y0] = pt(a0, r);
  const [x1, y1] = pt(a1, r);
  return `M ${x0} ${y0} A ${r} ${r} 0 ${a1 - a0 > 180 ? 1 : 0} 1 ${x1} ${y1}`;
}

/** Ten discrete segments; `score` (0-10 integer) of them are lit. `score === null` draws dashed outlines. */
export function SegmentedGauge({ score, children, label }) {
  const gap = 4;
  const seg = (SWEEP - gap * 9) / 10;
  return (
    <div className="relative mx-auto" style={{ width: SIZE, height: SIZE * 0.8 }}>
      <svg width={SIZE} height={SIZE} viewBox={`0 0 ${SIZE} ${SIZE}`} role="img" aria-label={label} className="absolute inset-x-0 top-0">
        {Array.from({ length: 10 }, (_, i) => {
          const a0 = START + i * (seg + gap);
          const lit = score !== null && i < score;
          return (
            <path key={i} d={arcPath(a0, a0 + seg)} fill="none" strokeLinecap="round"
              stroke={score === null ? "rgba(255,255,255,0.14)" : lit ? rampColor(noteChoiceRamp, i + 1) : "rgba(255,255,255,0.07)"}
              strokeWidth={score === null ? 2 : 15} strokeDasharray={score === null ? "3 4" : undefined}
              style={lit ? { filter: "drop-shadow(0 0 6px rgba(139,92,246,0.35))" } : undefined} />
          );
        })}
      </svg>
      <div className="absolute inset-x-0 top-0 flex flex-col items-center justify-center" style={{ height: SIZE }}>{children}</div>
    </div>
  );
}

/** Continuous arc filled to `value` in [0, 1]; null draws a dashed empty track. */
export function ArcGauge({ value, children, label }) {
  const has = value !== null && value !== undefined && Number.isFinite(value);
  const v = has ? Math.max(0, Math.min(1, value)) : 0;
  const end = START + SWEEP * v;
  const id = "arc-grad";
  return (
    <div className="relative mx-auto" style={{ width: SIZE, height: SIZE * 0.8 }}>
      <svg width={SIZE} height={SIZE} viewBox={`0 0 ${SIZE} ${SIZE}`} role="img" aria-label={label} className="absolute inset-x-0 top-0">
        <defs>
          <linearGradient id={id} x1="0" y1="1" x2="1" y2="0">
            <stop offset="0" stopColor={rampColor(pitchPrecisionRamp, Math.max(0, v - 0.35))} />
            <stop offset="1" stopColor={rampColor(pitchPrecisionRamp, v)} />
          </linearGradient>
        </defs>
        <path d={arcPath(START, START + SWEEP)} fill="none" stroke={has ? "rgba(255,255,255,0.07)" : "rgba(255,255,255,0.14)"}
          strokeWidth={has ? 15 : 2} strokeLinecap="round" strokeDasharray={has ? undefined : "3 4"} />
        {has && v > 0.002 ? (
          <path d={arcPath(START, end)} fill="none" stroke={`url(#${id})`} strokeWidth={15} strokeLinecap="round"
            style={{ filter: "drop-shadow(0 0 8px rgba(139,92,246,0.4))" }} />
        ) : null}
        {/* fine tick marks every 0.1 for reading the continuous scale */}
        {Array.from({ length: 11 }, (_, i) => {
          const a = START + (SWEEP * i) / 10;
          const [x0, y0] = pt(a, R - 14);
          const [x1, y1] = pt(a, R - (i % 5 === 0 ? 20 : 17));
          return <line key={i} x1={x0} y1={y0} x2={x1} y2={y1} stroke="rgba(255,255,255,0.18)" strokeWidth="1" />;
        })}
      </svg>
      <div className="absolute inset-x-0 top-0 flex flex-col items-center justify-center" style={{ height: SIZE }}>{children}</div>
    </div>
  );
}
