# Axis 1 `chord_v1` — synthetic-audio end-to-end validation: summary

> **Update (2026-11-29):** defects F1 (a cappella guard) and F2 (CENS tuning units) found here are fixed in the default `v2` harmonic profile. See `ml/experiments/axis1_tuning_and_accompaniment_fix/summary.md`. The numbers below are this experiment's historical (pre-fix) results; its runs now live under `runs/*_v1_historical`.

**What was done.**
- **Recordings:** 14 original recordings (349 s, 380 sung notes) were synthesized from symbolic scores, with exact ground truth.
- **Clean stems:** each was run with separation bypassed, through production chroma, beat tracking, CREPE, segmentation, legacy Axis 1, chord_v1 and Axis 2.
- **Full pipeline:** each was then run through the **unmodified full production pipeline with real Demucs `htdemucs` and CREPE**.
- **Executed:** all 28 runs, with nothing blocked. The Demucs weights were fetched through demucs' own loader.
- **Unchanged:** the algorithm, its thresholds, legacy and Axis 2.

**This is evidence about these synthetic signals only.** It says nothing about perceptual accuracy or real-song accuracy.

| file | contents |
|---|---|
| `protocol.md` | modes, metrics, attribution rule, commands |
| `dataset_description.md` | synthesis, cases, voice v1 → v2 |
| `ground_truth_validation.md` | audio and annotation checks |
| `clean_stem_results.md`, `full_pipeline_results.md` | per-case and aggregate results |
| `failure_analysis.md` | per-stage attribution, systemic findings F1–F7 |
| `results.json`, `results_voice_v1.json`, `ground_truth_validation.json` | machine-readable results |
| `repro_tuning_units.py` (+ `_output.txt`) | minimal reproduction of the CENS tuning-units bug |

## Answers

**1. How many recordings?** 14:
- 01 major, 02 minor, 03 extensions, 04 conflicts, 05 passing/neighbour, 06 chord changes, 07 drumless
- 08 at 70 / 120 / 180 BPM
- 09 at +40 / −40 c
- 10a a cappella, 10b −30 dB accompaniment

Each has `full_mix`, `vocals`, `other`, `bass`, `drums` WAVs and `ground_truth.json`. They are generated deterministically (spec hash), and generation is skipped when current.

**2. Scenarios covered.** All 10 requested:
- major and minor harmony, including chord-quality conflicts
- seventh-chord extensions (9 / 11 / 13 / ♯11)
- held clashes and wrong thirds, with paired identical-rhythm references
- passing and neighbour tones vs chromatic leaps, plus a suspension and an anticipation
- notes before, after and across chord changes
- a drumless intro and outro
- three tempi, ±40 c tuning, a cappella and weak accompaniment

**3. Were the full mixes generated correctly?** Yes:
- every `full_mix` equals the sum of its stems exactly (max abs difference 0.0)
- peak ≤ 0.89, no clipping
- all content present where intended, drums only in their span
- annotations consistent with the score (`ground_truth_validation.md`)

The checker caught 6 unintended repeated pitches in a first draft of the scores; they were fixed before any analysis.

**4. Could CREPE identify the vocal notes?**
- **Clean stems:** 369 / 380 notes recovered (97.1%), pitch-class accuracy 99.4%.
- **Full pipeline:** 318 / 380 (83.7%), 91.9%.
- **Misses:** mostly CREPE confidence hovering around the 0.60 gate on held synthetic vowels, and fast notes at 180 BPM.

**5. Could Demucs separate them?**
- **Voice v1 (formants, ±22 c vibrato): no.** About 99% of the vocal went to `other`.
- **Voice v2 (±55 c vibrato, consonant onsets, jitter, reverb): mostly.** Median vocal SDR is 9.8 dB, and a median 9% of the vocal remains in `other`. But 30–46% remains in four cases (02, 04, 08-120, 09 −40).
- **This is a property of the test voice, not of chord_v1.** It also shows how vocal leakage contaminates the harmony: with voice v1, clash notes scored 0.53.

**6. Beat tracking accuracy.**
- **F-measure at ±70 ms, 13 drummed cases:** median 0.99 (clean and full), with precision 1.00 everywhere.
- **Tempo correct** in 12 / 13. **180 BPM was tracked at half time** (89.1 BPM).
- **Drumless 07:** beats tracked only over the drummed span (recall 38–42%). The extrapolated median-IBI grid hit 80–81% of true beats within 70 ms.
- **Reported tempo is frame-quantized** (99.4 for 100); the mean IBI is accurate (99.99).

**7. Chord recognition accuracy** (time-weighted over the music, top chord per beat segment):

| | root | exact set | Jaccard |
|---|---|---|---|
| clean | **99.7%** | 91.7% | 0.977 |
| full | **99.8%** | 88.4% | 0.966 |

The exact-set losses are explained: −40 c tuning (25% / 47%, the tuning-units bug), 180 BPM half-time (69% clean), vocal leakage into `other` (04 80%, 08-120 81%), and the weak accompaniment (10b 75%). Evidence is `CHORD` for ≥ 94% of music time except 180 BPM clean (83%) and 09 +40 full (53%).

**8. How close to the oracle-chord reference?** The per-note absolute difference from Table B applied to the generated chords:
- **MAE 0.007 (clean)** and **0.014 (full)**
- worst case 09 +40 full, 0.056
- 2.6% / 3.6% of notes differ by more than 0.1

Song indices are within 0.01 of the oracle on detected notes in most cases. Excluding the a cappella case, the worst gaps are 09 +40 full (0.892 vs 0.998) and 10b (0.953 vs 0.999).

**9. Did it distinguish chord tones, extensions and conflicts?** Yes. Pooled means (clean / full) against the Table B values:

| category | clean | full | Table B |
|---|---|---|---|
| chord tones | 0.99 | 0.95 | 1 |
| extensions | 0.67 | 0.70 | ⅔ |
| tensions | 0.41 | 0.42 | ⅓ |
| clashes | 0.05 | 0.00 | 0 |

- **Paired conflicts** scored lower than their references on every pair detected in both passes: 02 3 / 3 and 04 4 / 4 (clean); 3 / 3 and 3 / 3 (full).
- **Legacy** under-credits extensions (0.53 / 0.44), and gives notes spanning chords 0.96–0.98, where duration weighting expects 0.76.

**10. Did the melodic-context rules behave appropriately?**
- **PASSING and NEIGHBOR: yes.** They lifted 4 / 4 (clean) and 3 / 4 (full) of the intended embellishments from ⅓ to ⅔, and **0** chromatic-leap substitutes. The instantaneous score was never altered.
- **SUSPENSION and ANTICIPATION never fired.** v1 segmentation merges the re-articulated same-pitch notes they require (F5).

**11. Separation vs chord-recognition errors.**
- **Full-pipeline note-level failures** (notes with expected ≥ ⅔):

| cause | notes |
|---|---|
| vocal separation | 67 |
| note segmentation | 16 |
| pitch tracking | 8 |
| accompaniment separation | 3 |
| chord recognition | 3 (all in the −30 dB case) |
| beat tracking | 0 |
| compatibility rules | 0 |

- **Systemic accompaniment-side errors** come from the tuning-units DSP bug and beat tracking (half-time, drumless), not from the chord model. With true beats and correctly-tuned chroma, recognition was 97–100% exact.

**12. Legacy and Axis 2 unchanged?**
- In all 28 runs, every legacy field and the graph were identical between legacy and chord_v1 mode on the same stems.
- `verify_legacy_unchanged.py` still shows legacy output byte-identical to `HEAD`.
- **No backend behaviour was changed.** The only backend edit is a corrected docstring in `axis1_chord.tuning_diagnostics`.

**13. Which cases failed, and why?**
- **10a a cappella, full pipeline: confident scores with no accompaniment.** The guard (0.04) passed on Demucs residue (9.3%). Legacy 0.794, chord_v1 0.717 `SCORED`, and Axis 2 intonation 0.736 instead of 0.983, because tuning (−44 c) was estimated from residue. **A real production defect (F1), unresolved.**
- **09 ±40 c: the production CENS tuning-units bug (F2).** Chroma gets ⅓ of the correction. It has a reproduction script, and the one-line fix restores 97–100% exact chords offline. **Not applied**, because it changes legacy.
- **08-180:** a half-time beat track.
- **07:** drumless sections untracked.
- **05:** SUSPENSION and ANTICIPATION are unreachable on v1 notes.
- **10b (clean):** the guard rejected a real −30 dB accompaniment.
- **Voice v1:** not separable (a test-signal limitation, replaced).

**14. Did the regression tests still pass?** Yes:
- `python -m unittest discover -s backend/tests`: 44 / 44 OK
- `parity_check.py`: bit-for-bit (all differences 0.0) on 63 songs
- `verify_legacy_unchanged.py`: byte-identical

**15. Procedure for a real song.** Put your own recording in `data/real_audio_validation/`; the directory is Git-ignored and has a README. Then:

```bash
cd ~/Desktop/personal-projects/Pitch-Accuracy-Analyzer
source venv/bin/activate
python scripts/analyze_real_audio_chord_v1.py data/real_audio_validation/<your file> --save-stems
```

This runs the real pipeline (Demucs → CENS → beats → CREPE → v1 segmentation → legacy, chord_v1 and Axis 2), with no report unless `--with-report` is given. It writes these to `data/real_audio_validation/<stem>_chord_v1/`:
- `metrics.json`, with per-note chord hypotheses
- `chord_timeline.json`: per beat segment, the status, tracked/extrapolated flag, and top-3 chords with excess fit
- `graph_points.json`
- `summary.txt`: index, band, spread, context index, evidence shares, beat and tuning diagnostics, a condensed chord timeline
- `stems/`

It refuses to run if the file is missing (tested). It was smoke-tested on a synthetic mix only; **no real song has been run.**

**Before reading a real-song result**, keep F1 and F2 in mind:
- if the song has an unaccompanied section, check the `INSUFFICIENT` share
- if `tuning.near_quarter_tone` is set, chroma leakage is likely

## Commands used

```bash
python scripts/run_synthetic_axis1_validation.py generate
python scripts/run_synthetic_axis1_validation.py validate
python scripts/run_synthetic_axis1_validation.py clean --force
python scripts/run_synthetic_axis1_validation.py full --force
python scripts/run_synthetic_axis1_validation.py compare
python ml/experiments/axis1_synthetic_audio_validation/repro_tuning_units.py
python -m unittest discover -s backend/tests
python ml/experiments/axis1_backend_integration/parity_check.py
python ml/experiments/axis1_backend_integration/verify_legacy_unchanged.py
```

Nothing was committed or pushed.
