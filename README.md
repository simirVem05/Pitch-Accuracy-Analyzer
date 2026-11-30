# Pitch Accuracy Analyzer

Vocal analysis that reads a song's harmony from its own instrumental instead of asking you to declare a key.

Upload a full song. The system separates it into stems, estimates the chords from the instrumental, tracks what the singer actually sang, and reports **two independent measurements**:

| Axis | Question | How |
|---|---|---|
| **1 — Harmonic fit** | Are the chosen notes compatible with the chords sounding when they are sung? | Deterministic chord estimation from the instrumental chroma + a music-theory compatibility table |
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
  ├─ harmonic reference ── tuning offset estimated from `other`
  │                        tuning-corrected CENS chroma of `other` (bass deliberately excluded)
  │                        is there a real accompaniment, or only separation residue? (else: A440, Axis 1 abstains)
  │                        beat tracking on the drums stem
  │
  └─ vocal ────────────── CREPE f0 (confidence-gated) → note segmentation on the tuning-corrected grid
                                     │
                   ┌─────────────────┴──────────────────┐
                   ▼                                    ▼
      Axis 1: per-beat chord hypotheses        Axis 2: per-note contour features
      from the chroma only; each note's        (24 + 71) → Random Forest + gradient
      pitch class tiered against them          boosting → dynamic gate → predicted
      (chord tone / extension / tension /      pitch-center deviation in cents
      clash), with uncertainty and evidence
                   └─────────────────┬──────────────────┘
                                     ▼
          two independent axes + coverage + diagnostics (+ optional Gemini report)
```

**Harmonic fit is chord-based.** The accompaniment's chroma is matched against a 112-set chord vocabulary per beat. A chord counts as identified only if it fits the chroma better than the same chroma with its pitch classes scrambled ("excess fit"); otherwise the beat is low-evidence and a softmax over fits is used, and uninformative chroma abstains. Each sung pitch class gets its expected tier under those chords: chord tone 1, stable extension ⅔, tension ⅓, clash 0. The singer's pitch never influences which chord is recognized, so the score cannot search for a chord that makes the note fit. The result is an **ordinal 0–1 index, not a percentage**, and it is theory-derived, not listener-validated. A low value is not by itself a mistake.

**Intonation is model-based.** The model was trained on released vocals: each note's contour was shifted by a known 5–50 cents and the model learned to recover the shift, so expressive practice (scoops, vibrato, just thirds) is learned as "zero shift" rather than error. On a new recording it estimates how far each note's pitch center sits from where a reference-quality rendition would put it. The primary output is that deviation in cents. A 0–1 index is also reported but is explicitly **provisional and uncalibrated** (`1 − min(|deviation|, 50)/50`).

**Unmeasured is never zero.** Without a trustworthy accompaniment, harmonic fit is reported as not measured, and intonation is measured against A440 with a warning.

`CLAUDE.md` has the internals; `docs/consolidation/` documents the current backend and its validation; `docs/research/v2-Research.md` is the evidence base.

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

The intonation model is **not in Git**. Provision the three frozen files (`selected_rf_model.joblib`, `natural_offset_model.joblib`, `selected_dynamic_gate.pt`) in `data/models/axis2_v3/`, or point `AXIS2_MODEL_DIR` at a directory holding them. They are SHA-256-verified against `backend/axis2_model_config.json` before loading, and scikit-learn must be exactly 1.7.1. Without them the API answers 503 rather than scoring without the model.

## Running

```bash
# API
cd backend && uvicorn api:app --port 8000

# UI, in another shell
cd frontend && npm run dev
```

CLI, for a single file:

```bash
cd backend
python main.py path/to/song.mp3 --no-report                 # skip Gemini
python main.py path/to/song.mp3 --no-report --diagnostics   # + chord hypotheses, chord timeline, model features
```

Writes `outputs/result.json` (the same structure the API returns).

A diagnostic run on a real recording, with every intermediate written out:

```bash
python scripts/analyze_real_audio.py data/real_audio_validation/song.mp3 --save-stems
```

### API

`POST /analyze` — multipart `file` (mp3, wav, flac, m4a, aac, ogg, opus, aiff; ≤ 60 MB), optional `diagnostics=true`.
Returns `schema_version`, `axis1`, `axis2`, `audio_diagnostics`, `notes` (one record per note, shared ids across both axes), `visualizations`, `report`, and `diagnostics` (only when requested). `GET /health` reports whether the model loaded. Errors: 400 / 413 / 415 for bad uploads, 422 for undecodable audio or no sung notes, 503 if the model is unavailable.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `AXIS2_MODEL_DIR` | `data/models/axis2_v3` | Directory holding the three frozen model files |
| `GEMINI_API_KEY` | — | Enables the written report |
| `DEMUCS_MODEL` | `htdemucs` | Set `htdemucs_ft` for slightly better stems at ~4× the runtime |
| `DEMUCS_DEVICE` | auto | Forces `cuda` / `mps` / `cpu` |
| `VITE_API_BASE` | `http://127.0.0.1:8000` | Frontend → backend URL |

## Tests

```bash
python -m unittest discover -s backend/tests      # 82 tests; pytest is not installed
python ml/experiments/backend_consolidation/segmentation_parity.py   # canonical segmentation vs the 63-song store
python ml/experiments/backend_consolidation/axis1_parity.py          # Axis 1 vs its pre-consolidation version
python ml/experiments/backend_consolidation/axis2_parity.py          # Axis 2 vs the frozen research code (validation split only)
```

Demucs and CREPE are replaced by synthetic stems in the unit tests; the parity scripts need the Git-ignored feature store and ML dataset.

## Runtime

Separation dominates: roughly 15–30 s on a CUDA GPU, about 1–1.5 min per song on Apple silicon via MPS (a 3.6-minute song took 82 s end to end), and 3–8 min on CPU. `/analyze` is deliberately synchronous so FastAPI runs it on the threadpool; there is no job queue, so one request occupies one worker for its duration.

## Known limitations

- **No listener validation of either index.** Harmonic fit is a music-theory ordinal; the intonation index is a provisional linear map of the model's output. Neither is a percentage of correct notes.
- **Chord recognition is the weakest link of Axis 1.** On crowd-sourced real-song labels it gets the root right 80% of the time but the exact chord only 34%; the most common error is a power chord where a triad sounds (the third is quiet in the `other` stem). On many real songs most beats are low-evidence (Paradise: 84% of note time).
- **The intonation model has a floor and shrinks.** Unmodified professional vocals read about 10 ¢ on average, and large deviations are under-predicted (slope ≈ 0.6). It was trained only on symbolic shifts of released vocals, never on real off-pitch singing.
- **The accompaniment guard is a heuristic** tuned on synthetic recordings. An accompaniment that only doubles the melody passes; a quiet sparse one may be left unscored.
- **Layered vocals reduce coverage.** CREPE is monophonic; ambiguous frames are dropped rather than guessed, and coverage is reported (median 67.5% on 63 songs; Paradise 40.6%).
- **Beat tracking** misses drumless intros and outros (extrapolated grid), tracks 180 BPM at half time, and can lock onto noise in a near-silent drums stem.
- **Octave is ignored by design** in harmonic fit: a chord is a set of pitch classes.

## Tech stack

Python · Demucs (PyTorch) · CREPE (TensorFlow) · librosa · SciPy · NumPy · scikit-learn · PyTorch · FastAPI · React · Vite · Tailwind · Recharts · Gemini
