# Synthetic regression and integration validation

**This is regression and integration validation, not new evidence.** All of this material was used during research
or consolidation, and no parameter was tuned on it.

## 1. The 27-recording synthetic suite (`scripts/run_synthetic_axis1_validation.py`)

The suite covers:
- root-position harmony, minor, extensions, deliberate clashes and tensions;
- passing and neighbour tones, chord changes, drumless sections;
- tempi 70 / 120 / 180, tuning offsets ±40 / ±45 / ±49 ¢;
- weak and near-silent accompaniment, vocal-heavy mixes, partial accompaniment, melody doubling;
- a cappella.

It was run in clean-stem mode and in the unmodified full pipeline (real Demucs), through the final `main.run_analysis`.
- Runs: `data/synthetic_axis1_validation/<case>/runs/final_clean`, `final_full`.
- Summary: `ml/experiments/backend_finalization/synthetic/results_summary.json`.
- Per-note detail: `data/experiment_archives/backend_finalization/synthetic/results.json` (Git-ignored).
- Comparison: the 2026-11-29 consolidated chord_v1 runs.

| metric (mean over cases) | clean v1 | clean **v2** | full (Demucs) v1 | full **v2** |
|---|---|---|---|---|
| note recall / precision | 0.930 / 0.960 | 0.930 / 0.960 | 0.812 / 0.869 | 0.812 / 0.869 |
| pitch-class accuracy (matched notes) | 0.963 | 0.963 | 0.953 | 0.953 |
| beat F (70 ms) | 0.765 | 0.765 | 0.926 | 0.926 |
| chord exact set (tracked beats) | 0.936 | **0.952** | 0.871 | **0.940** |
| chord Jaccard | 0.947 | 0.952 | 0.951 | 0.961 |
| chord root (tracked beats) | 0.950 | 0.952 | 0.987 | 0.968 (see note) |
| **compatibility MAE vs the Table B oracle** | 0.0062 | **0.0031** | 0.0206 | **0.0059** |
| share of notes with \|H − oracle\| > 0.1 | 0.026 | **0.008** | 0.080 | **0.017** |
| accompaniment decisions contradicting the case intent | 0 | 0 | 0 | 0 |
| Axis 2 per-case summaries | — | **identical in 27 / 27** | — | **identical in 27 / 27** |

**Pooled category means of H** (full mode, v1 → v2; Table B targets: chord tone 1, extension ⅔, tension ⅓, clash 0):

| category | v1 | v2 |
|---|---|---|
| chord tone | 0.972 | 0.991 |
| extension | 0.698 | 0.698 |
| tension | 0.382 | 0.377 |
| clash | 0.006 | 0.001 |
| spans chords | 0.707 | 0.724 |

Notes:
- **Root accuracy (full) is lower only because of `11c_near_silent_m45`.** The guard correctly marks its −45 dB
  accompaniment ABSENT, so Axis 1 is **unscored in both versions**. The diagnostic chord metric counts abstained beats
  as misses, and the silent-segment correction abstains 61% of that recording's beats (0.72 → 0.33). Every other
  case is equal or better.
- **The root metric is also stricter now.** v1 counted a merged sus or aug set as right whenever any of its roots
  matched; v2 scores the single top interpretation's root.
- **Exact-chord gains are concentrated where chord_v1 read power chords or sevenths for triads:** `10b` weak
  accompaniment C → C5; tuning ±45 / ±49 ¢; tempo cases.
- **Failure attribution.**
  - Full mode: unchanged except "stem separation, accompaniment" (8 → 1), "chord recognition" (1 → 0) and
    "beat tracking" (1 → 0). The vocal-side causes (separation 98, pitch tracking 28, segmentation 15) are
    unaffected by Axis 1.
  - Clean mode: **4 new poor outcomes, all attributed to beat tracking,** all in `08_tempo_180`: four F4 notes score
    0.66 instead of about 0.97.
  - The cause of the clean-mode regression: the 180 BPM click is tracked at half time, so a beat segment spans two
    chords. chord_v2 reads G for the whole double-length segment, so F, the b7, scores T2. chord_v1 scored the same
    notes 0.83–1.00 from LOW_EVIDENCE readings (Gsus2/Dsus4, G7, Bm7b5). With the true beats, chord_v2 scores
    0.97.
  - The half-time beat tracking is a known limitation that the bass and the HMM cannot fix.
- **`13c_tuning_plus49` (clean) reads exact 0** in both versions. The tuning estimate wraps at +49 ¢ and relabels
  chroma, bass and vocal together by a semitone. Compatibility is unaffected; chord names are off by one.

## 2. Controlled bass suite through the production path (`bass_suite_regression.py`)

The suite has 20 conditions × 2 variants, and each was run on clean and on Demucs stems. Each recording goes through
the production path from its stems: `harmony.build_harmonic_context` → `bass.extract_bass_track` → `chord_hmm.infer`.
Each beat is compared with the generated chord's own Table B row, and a second run with the bass reliability forced
to 0 isolates the bass. Results: `results/bass_suite_regression.json`.

| mean over recordings | compatibility MAE | root accuracy |
|---|---|---|
| clean, with bass | 0.0017 | 0.999 |
| clean, bass q = 0 | 0.0027 | 0.994 |
| Demucs, with bass | 0.0047 | 0.992 |
| Demucs, bass q = 0 | 0.0041 | 0.995 |

By condition (compatibility MAE, with bass vs q = 0):

| condition | clean | Demucs | reading |
|---|---|---|---|
| rapid one-beat changes (ii–V–I–vii°) | **0.006–0.008 vs 0.039–0.044** | dev 0.008 vs 0.046; eval 0.042 = 0.042 (Demucs lost the upright bass, q = 0) | bass resolves one-beat changes |
| root triads / sevenths / minor / sub / bright / loud / shared tuning / syncopated / walking | ≤ 0.0005 vs 0.0003–0.0011 | ≤ 0.0026 vs ≤ 0.003 | neutral to slightly better |
| first inversions | 0.007–0.010 vs 0.001 | 0.013–0.022 vs 0.003–0.006 | **bass hurts genuine inversions** (known limitation) |
| second / seventh inversions | 0.001–0.003 vs 0.000–0.001 | 0.003–0.016 vs 0.001–0.005 | same |
| pedal | 0.003–0.012 vs 0.001 | 0.011–0.015 vs 0.002–0.011 | **pedal bias** (known limitation) |
| anticipation | 0.004 vs 0.001 | 0.007–0.008 vs 0.002 | the anticipated bass note pulls the end of the beat |
| quiet bass, absent bass, modal (eval, upright) | equal | equal (q = 0 on Demucs: bass lost) | neutral when the bass is missing |

These match the research measurements in direction and size
(`docs/research/bass-aware-chord-inference/ablation_results.md`, `short_chord_validation.md`).

## 3. Unit and integration tests

- **Synthetic stems, full production entry point** (`test_integration.py`):
  - an accompanied recording, with and without bass;
  - a cappella;
  - an instrumental-only song (no sung notes → 422);
  - silent audio (422);
  - a bass-only accompaniment (guard rejects; Axis 2 scored);
  - missing bass (neutral);
  - short audio (422);
  - corrupted and unsupported inputs (probe + 415 / 422);
  - artifact failures (503 for each axis).
- **Gaps and short chords** (`test_axis1_chord.py`): silent intervals, a chord change across silence, one-beat
  changes and uninformative beats.

All 124 backend tests pass.
