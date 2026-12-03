import { useRef, useState } from "react";
import { formatBytes } from "../../lib/format.js";
import { ALLOWED_EXTENSIONS, MAX_DURATION_S, MAX_UPLOAD_BYTES, MIN_DURATION_S, validateUpload } from "../../lib/uploadRules.js";
import { BrandMark, CloseIcon, MusicIcon, UploadIcon } from "../ui/Icons.jsx";
import { Button, Panel } from "../ui/primitives.jsx";

function Axis({ title, question, children }) {
  return (
    <div className="rounded-2xl border border-line-soft bg-ink-900/60 p-4">
      <div className="text-[14px] font-semibold text-fg">{title}</div>
      <div className="mt-0.5 text-[13px] text-violet-200">{question}</div>
      <p className="mt-2 text-[12.5px] leading-relaxed text-fg-muted">{children}</p>
    </div>
  );
}

export function UploadView({ initialFile, initialError, onAnalyze }) {
  const [file, setFile] = useState(initialFile ?? null);
  const [error, setError] = useState(initialError ?? null);
  const [over, setOver] = useState(false);
  const [stems, setStems] = useState(true);
  const [diagnostics, setDiagnostics] = useState(true);
  const input = useRef(null);

  const choose = (f) => {
    if (!f) return;
    const msg = validateUpload(f);
    setError(msg);
    setFile(msg ? null : f);
  };

  return (
    <div className="mx-auto flex min-h-screen max-w-[1180px] flex-col px-5 py-8 md:px-8">
      <header className="flex items-center gap-2.5">
        <BrandMark size={30} />
        <span className="text-[15px] font-semibold tracking-tight">Pitch Accuracy Analyzer</span>
      </header>

      <div className="grid flex-1 items-center gap-10 py-10 lg:grid-cols-[1fr_1.05fr]">
        <section className="animate-fade-up">
          <h1 className="max-w-xl text-[30px] font-semibold leading-tight tracking-tight md:text-[36px]">
            Hear which notes fit, and how precisely you sing them.
          </h1>
          <p className="mt-4 max-w-lg text-[14.5px] leading-relaxed text-fg-muted">
            Upload a full song. The instrumental is separated from your vocal and used as the harmonic reference, so you get
            two independent readings for every note, a timeline you can listen through, and the passages worth a second listen.
          </p>
          <div className="mt-7 grid max-w-xl gap-3 sm:grid-cols-2">
            <Axis title="Note Choice" question="How well do the notes fit the instrumental?">
              A 0–10 reading against the chords estimated from the instrumental and bass. Tension can be deliberate.
            </Axis>
            <Axis title="Pitch Precision" question="How precisely do you sing the notes you choose?">
              A 0–1 reading from a model that estimates each note's pitch deviation in cents, allowing for natural expression.
            </Axis>
          </div>
          <p className="mt-5 max-w-lg text-[12.5px] text-fg-faint">The two readings are kept separate on purpose. Neither is a verdict on artistic quality.</p>
        </section>

        <Panel className="animate-fade-up p-5 [animation-delay:80ms] md:p-6">
          <div
            onDragOver={(e) => { e.preventDefault(); setOver(true); }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); choose(e.dataTransfer.files?.[0]); }}
            className={`relative flex min-h-[250px] flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-10 text-center transition-colors ${over ? "border-violet-400 bg-violet-500/10" : "border-line-strong bg-ink-900/60"}`}>
            <div className={`flex h-14 w-14 items-center justify-center rounded-2xl ${over ? "bg-violet-500/30" : "bg-violet-500/15"} text-violet-200 shadow-glow`}>
              <UploadIcon size={24} />
            </div>
            <p className="mt-4 text-[15px] font-medium text-fg">Drop an audio file here</p>
            <p className="mt-1 text-[13px] text-fg-muted">or</p>
            <Button className="mt-2" variant="secondary" onClick={() => input.current?.click()}>Choose a file</Button>
            <input ref={input} type="file" className="sr-only" accept={ALLOWED_EXTENSIONS.join(",") + ",audio/*"} aria-label="Choose an audio file"
              onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ""; }} />
            <p className="mt-5 text-[11.5px] text-fg-faint">
              {ALLOWED_EXTENSIONS.map((x) => x.slice(1).toUpperCase()).join(" · ")} · up to {MAX_UPLOAD_BYTES / (1024 * 1024)} MB · {MIN_DURATION_S} s to {MAX_DURATION_S / 60} min
            </p>
          </div>

          {error ? <p role="alert" className="mt-3 rounded-xl border border-rose-400/30 bg-rose-500/[0.08] px-3 py-2 text-[12.5px] text-rose-200">{error}</p> : null}

          {file ? (
            <div className="mt-4 flex items-center gap-3 rounded-2xl border border-line bg-ink-800/80 px-4 py-3 animate-fade-up">
              <MusicIcon size={18} className="shrink-0 text-violet-300" />
              <div className="min-w-0 flex-1">
                <div className="truncate text-[13.5px] font-medium text-fg" title={file.name}>{file.name}</div>
                <div className="text-[12px] text-fg-faint">{formatBytes(file.size)}</div>
              </div>
              <button type="button" onClick={() => setFile(null)} aria-label="Remove file" className="rounded-lg p-1.5 text-fg-faint hover:bg-white/5 hover:text-fg"><CloseIcon size={16} /></button>
            </div>
          ) : null}

          <fieldset className="mt-4 space-y-2 text-[12.5px] text-fg-muted">
            <legend className="sr-only">Analysis options</legend>
            <label className="flex cursor-pointer items-start gap-2.5">
              <input type="checkbox" checked={stems} onChange={(e) => setStems(e.target.checked)} className="mt-0.5 h-4 w-4 accent-violet-500" />
              <span>Prepare isolated vocal and instrumental playback <span className="text-fg-faint">(kept on the server for up to an hour, then deleted)</span></span>
            </label>
            <label className="flex cursor-pointer items-start gap-2.5">
              <input type="checkbox" checked={diagnostics} onChange={(e) => setDiagnostics(e.target.checked)} className="mt-0.5 h-4 w-4 accent-violet-500" />
              <span>Include detailed chord and model diagnostics <span className="text-fg-faint">(larger response; powers the advanced note details)</span></span>
            </label>
          </fieldset>

          <Button variant="primary" size="lg" className="mt-5 w-full" disabled={!file} onClick={() => onAnalyze(file, { stems, diagnostics })}>
            Analyze recording
          </Button>
          <p className="mt-3 text-center text-[12px] text-fg-faint">Analysis takes a few minutes. The upload is deleted after analysis; optional playback stems within an hour.</p>
        </Panel>
      </div>
    </div>
  );
}
