# Pitch Accuracy Analyzer

Vocal analysis that reads a song's harmony from its own instrumental instead of asking you to declare a key.

Upload a full song. The system separates it into stems, estimates the chords from the instrumental, tracks what the singer actually sang, and reports **two independent measurements**:

| Axis | Question | How |
|---|---|---|
| **1 — Harmonic fit** | Are the chosen notes compatible with the chords sounding when they are sung? | Deterministic chord inference from the instrumental chroma, the bass line and temporal context + a music-theory compatibility table |
| **2 — Intonation** | How accurately were those notes pitched, allowing for normal expressive contour? | A frozen machine-learning model trained on released vocals with known injected pitch shifts |

These are never combined into one number. A singer can nail a deliberate tension dead-center — low harmonic fit, excellent intonation, musically superb. A singer can also drift flat on a plain chord tone — high harmonic fit, poor intonation. One number describes neither, so the system reports both, plus how much of the vocal it could confidently track, and lets them disagree.

## Why not a key and genre picker

The previous version asked for a key and a genre, then built a set of "allowed" notes from a lookup table. That does not work: two R&B songs in B minor with different chord progressions have different correct-note sets, so genre is a weak prior over an enormous space, and the system became a chain of if/else branches each patching the last one's mistakes.

The instrumental answers the question directly, per song, per moment. Deriving the pitch reference from the accompaniment is validated in the literature — Hsieh et al. (Interspeech 2025) report r = 0.611 against human raters versus 0.364 and 0.232 for reference-free approaches. Notably, they used a *global* key; reading harmony per frame is a step beyond published work.

See `docs/research/v2-Research.md` for the evidence base and `CLAUDE.md` for the internals.

## How it works

```
full song (mp3, wav, flac, m4a, ...)
  │
  ▼
Demucs 4-stem separation → vocals / other / bass / drums
  │
  ├─ harmonic reference ── tuning offset estimated from `other` (shared by chroma, bass and vocal)
  │                        tuning-corrected CENS chroma of `other` (bass never mixed into it)
  │                        is there a real accompaniment, or only separation residue? (else: A440, Axis 1 abstains)
  │                        beat tracking on the drums stem
  │                        pYIN bass pitch on the bass stem, one reading per beat
  │
  └─ vocal ────────────── CREPE f0 (confidence-gated) → note segmentation on the tuning-corrected grid
                                     │
                   ┌─────────────────┴──────────────────┐
                   ▼                                    ▼
      Axis 1: per-beat weights over 132        Axis 2: per-note contour features
      chord readings from chroma + bass +      (24 + 71) → Random Forest + gradient
      HMM context (never the vocal); each      boosting → dynamic gate → predicted
      note's pitch class tiered against them   pitch-center deviation in cents
      (chord tone / extension / tension /
      clash), with uncertainty
                   └─────────────────┬──────────────────┘
                                     ▼
          two independent axes + coverage + diagnostics (+ optional Gemini report)
```

**Harmonic fit is chord-based.** For every beat, 132 root-and-quality chord readings (11 qualities × 12 roots) are scored by the cosine fit of the accompaniment chroma to their templates plus a bass term: the bass pitch class detected on the bass stem, weighted by how reliably it was detected, supports chords that have it as their root (most) or as another chord tone. A hidden Markov model with chord-change statistics learned from annotated pop songs smooths the readings across beats (forward–backward, so every beat keeps a full distribution). Silent or uninformative accompaniment abstains, and a missing bass is neutral. Each sung pitch class gets its expected tier under those chords: chord tone 1, stable extension ⅔, tension ⅓, clash 0. The chord weights are relative plausibilities, not calibrated probabilities. The singer's pitch never influences which chord is recognized, so the score cannot search for a chord that makes the note fit. The result is an **ordinal 0–1 index, not a percentage**, and it is theory-derived, not listener-validated. A low value is not by itself a mistake.

**Intonation is model-based.** The model was trained on released vocals: each note's contour was shifted by a known 5–50 cents and the model learned to recover the shift, so expressive practice (scoops, vibrato, just thirds) is learned as "zero shift" rather than error. On a new recording it estimates how far each note's pitch center sits from where a reference-quality rendition would put it. The primary output is that deviation in cents. A 0–1 index is also reported but is explicitly **provisional and uncalibrated** (`1 − min(|deviation|, 50)/50`).

**Unmeasured is never zero.** Without a trustworthy accompaniment, harmonic fit is reported as not measured, and intonation is measured against A440 with a warning.

`CLAUDE.md` has the internals; `docs/research/backend-finalization/` documents the current backend and its validation (start with `summary.md`); `docs/research/bass-aware-chord-inference/` is the research behind Axis 1; `docs/research/v2-Research.md` is the evidence base.

## The dashboard

The React frontend presents the two axes under user-facing names, with one presentation layer between the
backend's scientific outputs and everything on screen (`frontend/src/lib/metrics.js`). The backend values are never
changed; the mappings below are **provisional V2 product-design choices, not validated perceptual scales**, and were
not fitted to any recording or evaluation set. Real-world listening tests and possible recalibration are future work.

**Note Choice** — *How well do the notes in your vocals fit the instrumental?* An integer 0–10 from the Axis 1
expected-tier compatibility H (context-adjusted where available), piecewise linear through the tier anchors and
rounded half up:

| H | 0 (clash) | ⅓ (tension) | ⅔ (stable extension) | 1 (chord tone) |
|---|---|---|---|---|
| score | 0 | 5 | 8 | 10 |

`S = 15H` for H ≤ ⅓, `5 + 9(H − ⅓)` for H ≤ ⅔, `8 + 6(H − ⅔)` above. The song score transforms the backend's
duration-weighted context-adjusted index (never an average of rounded note scores). Bands: 0–2 strong harmonic
conflict, 3–4 considerable tension, 5 tension, 6–7 increasing compatibility, 8–9 strong, 10 very strong. A missing
harmonic reference is shown as *not measured*, never as 0.

**Pitch Precision** — *How precisely do you sing the notes you choose?* A 0–1 value per note from the frozen model's
predicted deviation d (cents), through a normalized decreasing logistic, midpoint 25 ¢, scale 6 ¢:
`L(d) = 1/(1 + e^((|d| − 25)/6))`, `S = clamp((L(d) − L(50)) / (L(0) − L(50)), 0, 1)`, so 0 ¢ → 1, 25 ¢ → 0.5, ≥ 50 ¢ → 0;
gentler than linear below 25 ¢ and steeper above. The song score is the note-span-weighted mean of the per-note
scores (the sigmoid is not applied to the mean deviation). No correction is subtracted from the model's
predictions; the average estimated deviation in cents is shown alongside.

The two are never combined. The dashboard has:
- the two primary cards;
- a coverage panel;
- an audio player (original recording, plus isolated vocals and instrumental when requested);
- a synchronized timeline: waveform navigator, estimated chords, Note Choice, Pitch Precision and signed
  sharp/flat per note on one time axis, with click-to-seek, drag-to-select, zoom/pan and a shared playhead;
- a note inspector with harmony context and advanced details;
- a sortable note list;
- "worth a listen" phrase suggestions. These use provisional thresholds: phrase Note Choice ≤ 5 or Pitch
  Precision < 0.70, phrases split at rests ≥ 1 s, at least 3 scored notes and 1 s of scored singing.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cd frontend && npm install && cd ..
```

Add a `backend/.env` with a Gemini key (optional — analysis works without it, only the written report is skipped):

```
GEMINI_API_KEY=your_key_here
```

The intonation model is **not in Git**. Provision the three frozen files (`selected_rf_model.joblib`, `natural_offset_model.joblib`, `selected_dynamic_gate.pt`) in `data/models/axis2_v3/`, or point `AXIS2_MODEL_DIR` at a directory holding them. They are SHA-256-verified against `backend/axis2_model_config.json` before loading, and scikit-learn must be exactly 1.7.1. Without them the API answers 503 rather than scoring without the model. The harmonic-fit chord-transition artifact (`backend/axis1_transitions.json`, 14 KB) is tracked in Git and is likewise hash-verified at startup.

## Running

```bash
# 1. API (from the repo root, with the venv active)
cd backend && uvicorn api:app --port 8000

# 2. UI, in another shell
cd frontend && npm install && npm run dev      # http://localhost:5173
```

Production build of the UI: `cd frontend && npm run build` (static files in `frontend/dist/`; serve them from any
static host and set `VITE_API_BASE` at build time to the API URL). `npm run preview` serves the build locally.

Frontend development without a backend: `npm run dev`, then open `http://localhost:5173/?fixture=accompanied`
(also `acappella`, `short`, `long`; add `&diagnostics`). These are **synthetic** responses from
`frontend/src/dev/fixtures.js` with a generated tone track; they exist only in dev builds and never in the upload flow.

CLI, for a single file:

```bash
cd backend
python main.py path/to/song.mp3 --no-report                 # skip Gemini
python main.py path/to/song.mp3 --no-report --diagnostics   # + chord hypotheses, full chord distributions, model features
```

Writes `outputs/result.json` (the same structure the API returns).

A diagnostic run on a real recording, with every intermediate written out:

```bash
python scripts/analyze_real_audio.py data/real_audio_validation/song.mp3 --save-stems
```

### API

`POST /analyze` — multipart `file` (mp3, wav, flac, m4a, aac, ogg, opus, aiff; ≤ 60 MB), optional `diagnostics=true`,
optional `stems=true` (keep temporary vocal/instrumental playback copies of the stems this analysis already separated;
the response then carries `playback.stems_id`), optional `report=false` (skip the external-LLM report; the dashboard
always sends this).
Returns `schema_version` ("3.0"), `axis1`, `axis2`, `audio_diagnostics`, `notes` (one record per note, shared ids across both axes), `visualizations` (vocal pitch, intonation, harmonic-fit and context-adjusted harmonic-fit timelines, and a per-beat chord timeline with the bass reading), `report`, and `diagnostics` (only when requested). `GET /health` reports whether both frozen artifacts loaded. `GET /playback/{stems_id}/{vocals|instrumental}` serves a
16-bit WAV stem; `DELETE /playback/{stems_id}` removes it. Stems are deleted on request, after 1 hour, or when more
than 4 sets are stored; every response carries `playback` (`null` unless `stems=true`). Errors: 400 / 413 / 415 for bad uploads, 422 for undecodable, too short (< 2 s), too long (> 20 min) or silent audio and for no sung notes, 503 if a frozen artifact is unavailable.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `AXIS2_MODEL_DIR` | `data/models/axis2_v3` | Directory holding the three frozen model files |
| `GEMINI_API_KEY` | — | Enables the written report |
| `DEMUCS_MODEL` | `htdemucs` | Set `htdemucs_ft` for slightly better stems at ~4× the runtime |
| `DEMUCS_DEVICE` | auto | Forces `cuda` / `mps` / `cpu` |
| `PLAYBACK_STEMS_DIR` | system temp dir `/pitch-accuracy-analyzer-playback` | Where temporary playback stems are written |
| `VITE_API_BASE` | `http://127.0.0.1:8000` | Frontend → backend URL (build time) |

## Tests

```bash
python -m unittest discover -s backend/tests      # 132 tests; pytest is not installed
cd frontend && npm test && npm run lint && npm run build   # 32 metric/view-model tests (node --test), ESLint, Vite build
python ml/experiments/backend_finalization/axis1_parity.py             # Axis 1 vs the frozen research implementation
python ml/experiments/backend_finalization/rerun_segmentation_parity.py  # canonical segmentation vs the 63-song store
python ml/experiments/backend_finalization/rerun_axis2_parity.py         # Axis 2 vs the frozen research code (validation split only)
python ml/experiments/backend_finalization/build_axis1_transitions.py --verify   # transition artifact vs research
```

Demucs and CREPE are replaced by synthetic stems in the unit tests; the parity scripts need the Git-ignored feature store and ML dataset.

## Runtime

Vocal CREPE, bass pYIN and separation dominate. On Apple silicon (MPS), measured on an idle machine, a 3.6-minute song takes about 105 s end to end: CREPE 60 s, pYIN bass 26 s, Demucs 18 s, everything else (tuning, chroma, beats, guard, segmentation, chord inference, Axis 2) under 2 s. Peak memory is about 4 GB, of which pYIN adds about 1 GB (`docs/research/backend-finalization/performance.md`). Demucs takes 3–8 min on CPU. `/analyze` is deliberately synchronous so FastAPI runs it on the threadpool; there is no job queue, so one request occupies one worker for its duration.

## Known limitations

- **No listener validation of either index.** Harmonic fit is a music-theory ordinal; the backend's intonation index is a provisional linear map of the model's output. The dashboard's Note Choice (0–10) and Pitch Precision (sigmoid 0–1) are provisional presentation mappings of those outputs. None of them is a percentage of correct notes.
- **Chord recognition is the weakest link of Axis 1.** The bass-aware model gets the root right on 92% of beat time on rendered POP909 pieces and 81% on Billboard real mixes (with Billboard's own bass chroma), but exact chords far less often. A reliable bass is not always the chord root: genuine inversions lose root accuracy, a sustained pedal bass pulls chords toward its pitch class, and Demucs can lose quiet, upright or sparse bass lines (then the bass is simply neutral).
- **The intonation model has a floor and shrinks.** Unmodified professional vocals read about 10 ¢ on average, and large deviations are under-predicted (slope ≈ 0.6). It was trained only on symbolic shifts of released vocals, never on real off-pitch singing.
- **The accompaniment guard is a heuristic** tuned on synthetic recordings. An accompaniment that only doubles the melody passes; a quiet sparse one may be left unscored.
- **Layered vocals reduce coverage.** CREPE is monophonic; ambiguous frames are dropped rather than guessed, and coverage is reported (median 67.5% on 63 songs; Paradise 40.6%).
- **Beat tracking** misses drumless intros and outros (extrapolated grid), tracks 180 BPM at half time, and can lock onto noise in a near-silent drums stem.
- **Octave is ignored by design** in harmonic fit: a chord is a set of pitch classes.

## Tech stack

Python · Demucs (PyTorch) · CREPE (TensorFlow) · librosa · SciPy · NumPy · scikit-learn · PyTorch · FastAPI · React 19 · Vite · Tailwind (charts are hand-built SVG) · Gemini (optional report, not used by the dashboard)
