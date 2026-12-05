import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { CloseIcon, InfoIcon } from "./Icons.jsx";

export function Panel({ as = "section", className = "", children, ...rest }) {
  const Tag = as;
  return (
    <Tag className={`rounded-panel border border-line bg-ink-850/90 shadow-panel ${className}`} {...rest}>
      {children}
    </Tag>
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

const TIP_MARGIN = 8;

/**
 * An info button with an accessible tooltip (hover, focus, or tap). The tooltip is rendered into document.body with
 * fixed positioning, so it never inherits the styling of where the button sits (e.g. an uppercase label), is never
 * clipped by a scrolling or overflow-hidden container, and is kept inside the viewport (flipped above when there is
 * no room below). `onActivate`, if given, runs on click instead of toggling (used to open a metric's full details).
 */
export function InfoTip({ label, children, width = 300, onActivate }) {
  const [open, setOpen] = useState(false);
  const id = useId();
  const btn = useRef(null);
  const tip = useRef(null);

  useLayoutEffect(() => {
    if (!open || !btn.current || !tip.current) return;
    const r = btn.current.getBoundingClientRect();
    const el = tip.current;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const w = Math.min(width, vw - 2 * TIP_MARGIN);
    el.style.width = `${w}px`;
    const left = Math.max(TIP_MARGIN, Math.min(r.left + r.width / 2 - 24, vw - w - TIP_MARGIN));
    const h = el.offsetHeight;
    const below = r.bottom + 8;
    const top = below + h > vh - TIP_MARGIN && r.top - 8 - h > TIP_MARGIN ? r.top - 8 - h : below;
    el.style.left = `${left}px`;
    el.style.top = `${Math.max(TIP_MARGIN, top)}px`;
    el.style.visibility = "visible";
  }, [open, width]);

  useEffect(() => {
    if (!open) return undefined;
    const close = () => setOpen(false);
    const onKey = (e) => e.key === "Escape" && close();
    const onDown = (e) => btn.current && !btn.current.contains(e.target) && !tip.current?.contains(e.target) && close();
    window.addEventListener("keydown", onKey);
    window.addEventListener("pointerdown", onDown);
    window.addEventListener("scroll", close, true);
    window.addEventListener("resize", close);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("pointerdown", onDown);
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("resize", close);
    };
  }, [open]);

  return (
    <>
      <button ref={btn} type="button" aria-label={label} aria-describedby={open ? id : undefined} aria-expanded={onActivate ? undefined : open}
        aria-haspopup={onActivate ? "dialog" : undefined}
        onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)} onBlur={() => setOpen(false)}
        onClick={(e) => {
          e.stopPropagation();
          if (onActivate) {
            setOpen(false);
            onActivate();
          } else setOpen(true); // tap on touch screens opens (toggling would close the tap's own hover/focus open)
        }}
        onDoubleClick={(e) => e.stopPropagation()}
        className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-fg-faint transition-colors hover:text-violet-300">
        <InfoIcon size={15} />
      </button>
      {open
        ? createPortal(
            <span ref={tip} id={id} role="tooltip" style={{ position: "fixed", left: 0, top: 0, visibility: "hidden" }}
              className="pointer-events-none z-[100] block rounded-xl border border-line-strong bg-ink-800 px-3.5 py-3 text-left text-[13px] font-normal normal-case leading-relaxed tracking-normal text-fg/90 shadow-2xl">
              {children}
              {onActivate ? <span className="mt-1.5 block text-[12px] text-violet-200">Click for full details.</span> : null}
            </span>,
            document.body,
          )
        : null}
    </>
  );
}

export function Modal({ open, onClose, title, children, size = "lg" }) {
  const ref = useRef(null);
  const titleId = useId();
  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);
  // The dialog has no padding of its own, so a click whose target is the dialog element itself is on the backdrop.
  return (
    <dialog ref={ref} onClose={onClose} onCancel={onClose} aria-labelledby={titleId}
      onClick={(e) => e.target === ref.current && onClose()}
      className={`m-auto max-h-[86vh] ${size === "sm" ? "w-[min(480px,94vw)]" : "w-[min(760px,94vw)]"} overflow-hidden rounded-panel border border-line-strong bg-ink-900 p-0 text-fg shadow-2xl backdrop:bg-black/70 backdrop:backdrop-blur-sm`}>
      <div className="flex items-center justify-between border-b border-line px-6 py-4">
        <h2 id={titleId} className="text-base font-semibold">{title}</h2>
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

export function Pill({ tone = "neutral", children }) {
  const t = {
    neutral: "border-line bg-ink-800 text-fg-muted",
    violet: "border-violet-500/35 bg-violet-500/10 text-violet-200",
    warn: "border-amber-300/30 bg-amber-300/10 text-amber-200",
    muted: "border-line-soft bg-transparent text-fg-faint",
  }[tone];
  return <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11.5px] font-medium ${t}`}>{children}</span>;
}
