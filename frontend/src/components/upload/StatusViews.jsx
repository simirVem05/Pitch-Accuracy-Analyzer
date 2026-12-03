import { useEffect, useState } from "react";
import { formatBytes, formatTime } from "../../lib/format.js";
import { AlertIcon, BrandMark } from "../ui/Icons.jsx";
import { Button, Panel } from "../ui/primitives.jsx";

const STEPS = [
  ["Separating the vocal from the instrumental", "usually the longest step"],
  ["Tracking the pitch of the lead vocal and splitting it into notes", ""],
  ["Estimating chords from the instrumental and the bass line", ""],
  ["Measuring Note Choice and Pitch Precision for every note", ""],
];

function Shell({ children }) {
  return (
    <div className="mx-auto flex min-h-screen max-w-[1180px] flex-col px-5 py-8 md:px-8">
      <header className="flex items-center gap-2.5">
        <BrandMark size={30} />
        <span className="text-[15px] font-semibold tracking-tight">Pitch Accuracy Analyzer</span>
      </header>
      <div className="flex flex-1 items-center justify-center py-10">{children}</div>
    </div>
  );
}

/** Indeterminate on purpose: the API returns one response and exposes no progress, so none is invented. */
export function LoadingView({ file, onCancel }) {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    const t0 = performance.now();
    const id = setInterval(() => setElapsed((performance.now() - t0) / 1000), 1000);
    return () => clearInterval(id);
  }, []);
  return (
    <Shell>
      <Panel className="w-full max-w-xl p-7 text-center animate-fade-up" aria-live="polite" aria-busy="true">
        <div className="mx-auto flex h-16 items-end justify-center gap-1.5" aria-hidden="true">
          {[0, 1, 2, 3, 4, 5, 6].map((i) => (
            <span key={i} className="block w-1.5 origin-bottom rounded-full bg-gradient-to-t from-violet-700 to-violet-300 animate-bar"
              style={{ height: 56, animationDelay: `${i * 0.12}s` }} />
          ))}
        </div>
        <h1 className="mt-6 text-[19px] font-semibold tracking-tight">Analysing your recording</h1>
        <p className="mt-1 truncate text-[13px] text-fg-muted" title={file?.name}>{file?.name} · {formatBytes(file?.size)}</p>
        <p className="mt-3 text-[13px] tabular-nums text-fg-faint">Elapsed {formatTime(elapsed)}</p>
        <ul className="mx-auto mt-6 max-w-md space-y-2 text-left text-[13px] text-fg-muted">
          {STEPS.map(([s, hint]) => (
            <li key={s} className="flex gap-2.5">
              <span className="mt-[7px] h-1.5 w-1.5 shrink-0 rounded-full bg-violet-400" aria-hidden="true" />
              <span>{s}{hint ? <span className="text-fg-faint"> ({hint})</span> : null}</span>
            </li>
          ))}
        </ul>
        <p className="mx-auto mt-5 max-w-md text-[12px] leading-relaxed text-fg-faint">
          This usually takes a few minutes, longer without a GPU. The server works through these steps in one go and doesn't
          report progress, so this screen only shows that it is still working.
        </p>
        <Button className="mt-6" variant="ghost" onClick={onCancel}>Cancel</Button>
      </Panel>
    </Shell>
  );
}

const TITLES = {
  network: "Can't reach the analysis server",
  too_large: "File too large",
  unsupported_type: "Unsupported file type",
  invalid_upload: "Upload problem",
  unanalysable: "This recording couldn't be analysed",
  unavailable: "Analysis temporarily unavailable",
  server: "Something went wrong",
};

export function ErrorView({ error, file, onRetry, onBack }) {
  const retryable = ["network", "server", "unavailable"].includes(error?.kind) && file;
  return (
    <Shell>
      <Panel className="w-full max-w-lg p-7 animate-fade-up" role="alert">
        <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-rose-500/15 text-rose-300"><AlertIcon size={20} /></div>
        <h1 className="mt-4 text-[19px] font-semibold tracking-tight">{TITLES[error?.kind] || TITLES.server}</h1>
        <p className="mt-2 text-[13.5px] leading-relaxed text-fg-muted">{error?.message}</p>
        {error?.kind === "unanalysable" ? (
          <p className="mt-2 text-[12.5px] text-fg-faint">Recordings need a sung vocal between 2 seconds and 20 minutes long. Heavily processed or very quiet vocals may not be trackable.</p>
        ) : null}
        <div className="mt-6 flex flex-wrap gap-2">
          {retryable ? <Button variant="primary" onClick={onRetry}>Try again</Button> : null}
          <Button variant={retryable ? "secondary" : "primary"} onClick={onBack}>Choose another file</Button>
        </div>
      </Panel>
    </Shell>
  );
}
