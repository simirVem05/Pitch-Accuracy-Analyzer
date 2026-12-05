import { useState } from "react";
import { formatShare } from "../../lib/format.js";

// A compact donut chart of a duration-weighted distribution (shares of scored vocal time) with a legend.
// Hovering or focusing a slice or a legend row highlights it and shows its range, meaning and share. Categories
// with no time keep their legend row (0%) but draw no slice. Shares are drawn exactly as given.

const SIZE = 112;
const R_OUT = 54;
const R_IN = 35;
const C = SIZE / 2;

function polar(r, a) {
  return [C + r * Math.cos(a), C + r * Math.sin(a)];
}

function slicePath(a0, a1, grow = 0) {
  const ro = R_OUT + grow;
  const large = a1 - a0 > Math.PI ? 1 : 0;
  const [x0, y0] = polar(ro, a0);
  const [x1, y1] = polar(ro, a1);
  const [x2, y2] = polar(R_IN, a1);
  const [x3, y3] = polar(R_IN, a0);
  return `M${x0} ${y0}A${ro} ${ro} 0 ${large} 1 ${x1} ${y1}L${x2} ${y2}A${R_IN} ${R_IN} 0 ${large} 0 ${x3} ${y3}Z`;
}

/**
 * parts: [{ key, label, share, color, detail }] in display order. `detail` is the tooltip's second line
 * (interpretation or range in words). `caption` names what the shares are of.
 */
export function DistributionDonut({ parts, caption, centerTop, centerBottom, ariaLabel }) {
  const [active, setActive] = useState(null);
  const total = parts.reduce((s, p) => s + (p.share > 0 ? p.share : 0), 0);
  let a = -Math.PI / 2;
  const slices = parts.map((p, i) => {
    const f = total > 0 && p.share > 0 ? p.share / total : 0;
    const a0 = a;
    a += f * 2 * Math.PI;
    return { ...p, i, f, a0, a1: a };
  });
  const cur = active === null ? null : slices[active];

  return (
    <div>
      <div className="mb-2 text-[12px] text-fg-faint">{caption}</div>
      <div className="flex items-center gap-4">
        <div className="relative shrink-0" style={{ width: SIZE, height: SIZE }}>
          <svg width={SIZE} height={SIZE} viewBox={`-4 -4 ${SIZE + 8} ${SIZE + 8}`} role="img" aria-label={ariaLabel} className="overflow-visible">
            <circle cx={C} cy={C} r={(R_OUT + R_IN) / 2} fill="none" stroke="rgba(255,255,255,0.05)" strokeWidth={R_OUT - R_IN} />
            {slices.map((s) => {
              if (!(s.f > 0)) return null;
              const on = active === s.i;
              const dim = active !== null && !on;
              const common = {
                fill: s.color,
                opacity: dim ? 0.35 : 1,
                stroke: "#111019",
                strokeWidth: 1.5,
                onMouseEnter: () => setActive(s.i),
                onMouseLeave: () => setActive(null),
                style: { transition: "opacity 120ms" },
              };
              // a single category holding all the time: a full ring (an arc cannot start and end at the same point)
              if (s.f >= 0.9999) {
                return (
                  <circle key={s.key} cx={C} cy={C} r={(R_OUT + R_IN) / 2 + (on ? 1.5 : 0)} fill="none" stroke={s.color}
                    strokeWidth={R_OUT - R_IN + (on ? 3 : 0)} opacity={common.opacity} onMouseEnter={common.onMouseEnter} onMouseLeave={common.onMouseLeave} />
                );
              }
              return <path key={s.key} {...common} d={slicePath(s.a0, s.a1, on ? 3 : 0)} />;
            })}
          </svg>
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center leading-tight">
            {cur ? (
              <>
                <span className="text-[16px] font-semibold tabular-nums text-fg">{formatShare(cur.share)}</span>
                <span className="text-[10.5px] text-fg-muted">{cur.label}</span>
              </>
            ) : (
              <>
                <span className="text-[11px] font-medium text-fg-muted">{centerTop}</span>
                <span className="text-[11px] text-fg-faint">{centerBottom}</span>
              </>
            )}
          </div>
          {cur ? (
            <div role="status" className="pointer-events-none absolute bottom-full left-0 z-30 mb-2 w-[220px] rounded-xl border border-line-strong bg-ink-800 px-3 py-2 text-[12.5px] leading-snug text-fg-muted shadow-2xl">
              <div className="flex items-baseline justify-between gap-2">
                <span className="font-semibold text-fg">{cur.label}</span>
                <span className="tabular-nums text-fg">{formatShare(cur.share, 1)}</span>
              </div>
              <div className="mt-0.5">{cur.detail}</div>
              <div className="mt-0.5 text-[11.5px] text-fg-faint">of scored vocal time</div>
            </div>
          ) : null}
        </div>
        <ul className="min-w-0 flex-1 space-y-0.5 text-[12.5px]">
          {slices.map((s) => (
            <li key={s.key}>
              <button type="button" onMouseEnter={() => setActive(s.i)} onMouseLeave={() => setActive(null)}
                onFocus={() => setActive(s.i)} onBlur={() => setActive(null)} aria-label={`${s.label}: ${formatShare(s.share)} of scored vocal time. ${s.detail}`}
                className={`flex w-full items-center gap-2 rounded-md px-1.5 py-[3px] text-left transition-colors ${active === s.i ? "bg-white/[0.06]" : ""}`}>
                <span className="inline-block h-2.5 w-2.5 shrink-0 rounded-[3px]" style={{ background: s.color }} />
                <span className="min-w-0 flex-1 truncate tabular-nums text-fg-muted">{s.label}</span>
                <span className="tabular-nums text-fg">{formatShare(s.share)}</span>
              </button>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
