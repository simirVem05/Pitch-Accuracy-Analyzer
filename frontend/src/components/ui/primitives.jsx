import { useEffect, useId, useRef, useState } from "react";
import { CloseIcon, InfoIcon } from "./Icons.jsx";

export function Panel({ as = "section", className = "", children, ...rest }) {
  const Tag = as;
  return (
    <Tag className={`rounded-panel border border-line bg-ink-850/90 shadow-panel ${className}`} {...rest}>
      {children}
    </Tag>
  );
}

export function PanelHeader({ title, subtitle, info, actions, id }) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-3">
      <div className="min-w-0">
        <div className="flex items-center gap-1.5">
          <h2 id={id} className="text-[15px] font-semibold tracking-tight text-fg">{title}</h2>
          {info}
        </div>
        {subtitle ? <p className="mt-0.5 text-[13px] text-fg-muted">{subtitle}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-1.5">{actions}</div> : null}
    </div>
  );
}

const BTN = {
  primary: "bg-violet-600 text-white hover:bg-violet-500 shadow-glow",
  secondary: "border border-line bg-ink-800 text-fg hover:bg-ink-750 hover:border-line-strong",
  ghost: "text-fg-muted hover:text-fg hover:bg-white/5",
};

export function Button({ variant = "secondary", size = "md", className = "", children, ...rest }) {
  const sz = size === "sm" ? "h-8 px-3 text-[13px] gap-1.5" : size === "lg" ? "h-12 px-6 text-[15px] gap-2" : "h-9 px-3.5 text-[13px] gap-2";
  return (
    <button type="button" className={`inline-flex shrink-0 items-center justify-center rounded-xl font-medium transition-colors disabled:pointer-events-none disabled:opacity-40 ${sz} ${BTN[variant]} ${className}`} {...rest}>
      {children}
    </button>
  );
}

export function IconButton({ label, className = "", active = false, children, ...rest }) {
  return (
    <button type="button" aria-label={label} title={label} aria-pressed={active || undefined}
      className={`inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border transition-colors disabled:pointer-events-none disabled:opacity-35 ${active ? "border-violet-500/60 bg-violet-500/15 text-violet-200" : "border-line bg-ink-800 text-fg-muted hover:border-line-strong hover:text-fg"} ${className}`}
      {...rest}>
      {children}
    </button>
  );
}

/** An info button with an accessible popover (hover, focus, or tap). */
export function InfoTip({ label, children, align = "left", width = "w-72" }) {
  const [open, setOpen] = useState(false);
  const id = useId();
  const ref = useRef(null);
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => e.key === "Escape" && setOpen(false);
    const onDown = (e) => ref.current && !ref.current.contains(e.target) && setOpen(false);
    window.addEventListener("keydown", onKey);
    window.addEventListener("pointerdown", onDown);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("pointerdown", onDown);
    };
  }, [open]);
  return (
    <span ref={ref} className="relative inline-flex" onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>
      <button type="button" aria-label={label} aria-describedby={open ? id : undefined} aria-expanded={open}
        onFocus={() => setOpen(true)} onBlur={() => setOpen(false)} onClick={() => setOpen((o) => !o)}
        className="inline-flex h-5 w-5 items-center justify-center rounded-full text-fg-faint transition-colors hover:text-violet-300">
        <InfoIcon size={15} />
      </button>
      {open ? (
        <span id={id} role="tooltip"
          className={`absolute top-6 z-50 ${align === "right" ? "right-0" : "left-0"} ${width} rounded-xl border border-line-strong bg-ink-800/95 p-3 text-left text-[12.5px] font-normal leading-relaxed text-fg-muted shadow-2xl backdrop-blur animate-fade-up`}>
          {children}
        </span>
      ) : null}
    </span>
  );
}

export function CentsTip() {
  return (
    <InfoTip label="What is a cent?">
      A <strong className="text-fg">cent</strong> is one hundredth of a semitone. Two neighbouring piano keys are 100 cents
      apart, so 10 cents is a tenth of the way to the next key. The deviation shown is the model's estimate, not an exact
      measurement of the pitch you intended.
    </InfoTip>
  );
}

export function Modal({ open, onClose, title, children }) {
  const ref = useRef(null);
  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);
  return (
    <dialog ref={ref} onClose={onClose} onCancel={onClose} aria-labelledby="modal-title"
      className="m-auto max-h-[86vh] w-[min(760px,94vw)] overflow-hidden rounded-panel border border-line-strong bg-ink-900 p-0 text-fg shadow-2xl backdrop:bg-black/70 backdrop:backdrop-blur-sm">
      <div className="flex items-center justify-between border-b border-line px-6 py-4">
        <h2 id="modal-title" className="text-base font-semibold">{title}</h2>
        <button type="button" onClick={onClose} aria-label="Close" className="rounded-lg p-1.5 text-fg-muted hover:bg-white/5 hover:text-fg">
          <CloseIcon />
        </button>
      </div>
      <div className="max-h-[calc(86vh-64px)] overflow-y-auto px-6 py-5 text-[13.5px] leading-relaxed text-fg-muted">{children}</div>
    </dialog>
  );
}

export function Segmented({ options, value, onChange, label, size = "md" }) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-xl border border-line bg-ink-900 p-0.5">
      {options.map((o) => {
        const active = o.value === value;
        return (
          <button key={o.value} type="button" role="radio" aria-checked={active} disabled={o.disabled} title={o.title}
            onClick={() => onChange(o.value)}
            className={`inline-flex items-center gap-1.5 rounded-[10px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${size === "sm" ? "h-7 px-2.5 text-[12px]" : "h-8 px-3 text-[12.5px]"} ${active ? "bg-ink-750 text-fg shadow-sm ring-1 ring-violet-500/40" : "text-fg-muted hover:text-fg"}`}>
            {o.icon}
            {o.label}
          </button>
        );
      })}
    </div>
  );
}

export function Stat({ label, value, hint, info }) {
  return (
    <div className="min-w-0 rounded-2xl border border-line-soft bg-ink-900/70 px-3.5 py-3">
      <div className="flex items-center gap-1 text-[11.5px] font-medium uppercase tracking-[0.06em] text-fg-faint">
        <span className="truncate">{label}</span>
        {info}
      </div>
      <div className="mt-1 truncate text-[17px] font-semibold tabular-nums text-fg">{value}</div>
      {hint ? <div className="mt-0.5 truncate text-[12px] text-fg-faint">{hint}</div> : null}
    </div>
  );
}

export function Pill({ tone = "neutral", children }) {
  const t = {
    neutral: "border-line bg-ink-800 text-fg-muted",
    violet: "border-violet-500/35 bg-violet-500/10 text-violet-200",
    warn: "border-amber-300/30 bg-amber-300/10 text-amber-200",
    muted: "border-line-soft bg-transparent text-fg-faint",
  }[tone];
  return <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11.5px] font-medium ${t}`}>{children}</span>;
}
