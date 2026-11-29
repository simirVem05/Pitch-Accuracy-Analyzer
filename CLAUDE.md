# CLAUDE.md

Technical orientation for working in this repo. `README.md` is the high-level overview; this file is the internals. `docs/RESEARCH.md` is the evidence base — when this file and it disagree, it wins, and this file should be corrected.

## What the system is

A two-axis vocal analyzer. Given a full mixed song, it separates the stems, derives the harmony from the instrumental, tracks the vocal f0, groups frames into notes, and scores each note twice:

| Axis | Question | Reference | State |
|---|---|---|---|
| 1 — harmonic fit | Do the chosen notes fit the music? | CENS chroma of the `other` stem, per frame | built, measured |
| 2 — intonation precision | Were those notes sung cleanly? | cents from a tuning-corrected 12-TET target | Phase A in production; Phase B offline only — a frozen V3 model has been evaluated once on the sealed test, nothing shipped |

**The axes are never averaged.** That is the single most important invariant in the project. Averaging recreates the exact problem the redesign existed to fix: a deliberate ♭5 sung dead-center is low Axis 1 and excellent Axis 2, and averages to "mediocre," which describes nothing. A singer who picked safe notes and sang them all 30 cents flat averages to the same value. The entire diagnostic content is in the split. The axes also differ in reliability — Axis 1's published ceiling is r ≈ 0.611 — so averaging contaminates the firmer number with the softer one.

A third number, **coverage**, is load-bearing rather than cosmetic. The `vocals` stem contains lead plus backing plus harmonies plus doubles, and CREPE is monophonic, so it can follow whichever voice is loudest and jump between lead and harmony mid-phrase. The chosen mitigation is to confidence-gate hard and drop ambiguous frames — score fewer notes rather than score them wrong — which is only honest if the user sees how much was skipped.

## Repo layout

```
backend/           pipeline modules (11 files) + tests/
  separation.py      Demucs → Stems
  harmony.py         tuning, CENS chroma, beats, Axis 1 scoring
  preprocess.py      CREPE f0, voicing mask, coverage
  note_segmentation.py  v1: frames → note segments, tuning-aware targets (production)
  note_segmentation_v2.py  v2 segmentation — offline only, builds the canonical notes
  scoring.py         Axis 2 scoring, chart point construction
  axis1_chord.py     EXPERIMENTAL opt-in chord-based Axis 1 ("chord_v1"); numpy only, no ml/ imports
  accompaniment.py   v2 accompaniment-presence guard (band level + chord evidence) and per-note local level
  tests/             unittest: chord_v1 unit tests, run_backend/API integration on synthetic stems
  main.py            orchestration, metric aggregation, Gemini, CLI
  api.py             FastAPI: POST /analyze, GET /health
  evaluate.py        label-free evaluation harness
frontend/          React 19 + Vite + Tailwind + Recharts SPA
scripts/
  build_main_dataset.py      audio → feature store (schema 1, v1 notes)
  main_data_io.py            shared audio-free note arrays, atomic writers, validation
  resegment_main_dataset.py  harmony.npz → notes (stage/compare-v1/backup/promote/validate)
  build_axis2_ml_dataset.py  canonical notes → synthetic-corruption ML dataset
  synthetic_axis1_audio.py   original synthetic recordings (score → stems + ground truth)
  run_synthetic_axis1_validation.py  generate / validate / clean / full / compare (Axis 1 end-to-end)
  analyze_real_audio_chord_v1.py     run the real pipeline with chord_v1 on one file + diagnostics
data/              (gitignored)
  song_mp3s/         source audio — currently EMPTY, see below
  main_data/         canonical feature store, 63 songs + manifest.json, schema 2
  dataset_selections.json   which songs may be used for what, plus Axis 2 splits
  ml_dataset/        axis2_v1/ (v1 notes), axis2_v2/ (v2 notes), axis2_v3/ (v2 notes, target-preserving signs)
  backups/           verified pre-migration copy of main_data (schema 1)
  migration_v2/      staging dirs and logs from the v2 migration
  models/axis2_v3/   the final frozen Axis 2 model files (not in Git; see "Large artifacts")
  experiment_archives/  bulky ML outputs moved out of Git, mirroring their ml/ paths
ml/
  audits/            segmentation tail, stable center, segmentation v2 sweep, v2 migration records
  baselines/         zero, median, core-median, Ridge; v1-vs-v2 comparison
  experiments/       v2: natural-offset HGB, TCN, hybrids; v3: RF, gates, hybrids, final test
  results/           baseline outputs for axis2_v1/v2/v3, the v3 model ladder, final_model_test_results.md
  artifact_paths.py  resolver for relocated artifacts: final model dir, verify, restore
  artifact_relocation_manifest.json  every relocated file: old path, new path, SHA-256
docs/              RESEARCH.md only (tracked)
```

`data/` is gitignored (`.gitignore:13`), so the feature store, ML datasets and trained models are **not under version control**. `docs/` is *not* ignored; `docs/RESEARCH.md` is tracked.

**The source audio is gone.** `data/song_mp3s/` is empty, and the `evaluate.py` stem cache (`/tmp/pitch_eval_cache`) is empty too. Until audio is restored, `evaluate.py` and `build_main_dataset.py` have nothing to run on, and `harmony.npz` (with the full saved vocal tracks) is the only copy of the extracted signal. Everything after the original extraction has been regenerated from it without audio.

## Architecture: one measurement core, four consumers

```
             separation.py  →  Stems
             harmony.py     →  HarmonicContext
             preprocess.py  →  PitchTrack
             note_segmentation.py → segments (list of dicts)
                        │
   ┌────────────┬───────┴────────┬──────────────────┐
   ▼            ▼                ▼                  ▼
main.py      api.py         evaluate.py    build_main_dataset.py
 (CLI)     (HTTP+CORS)     (validation)   (offline features)
```

All four entry points call the *same* primitives. This is deliberate and worth preserving: it is why the audio dataset builder cannot drift from production behavior, and why `evaluate.py` measures the configuration that actually ships. `build_main_dataset.py` imports from `backend/` by injecting it onto `sys.path` (`scripts/build_main_dataset.py:22-23`) rather than duplicating any DSP.

**One deliberate exception: note segmentation.** Production (`main.py`, `api.py`) and `evaluate.py` still segment with **v1** (`note_segmentation.py`). The canonical feature store's `notes.npz` and the `axis2_v2` ML dataset were re-segmented with **v2** (`note_segmentation_v2.py`, `CANONICAL_CONFIG`) by `scripts/resegment_main_dataset.py`, working from `harmony.npz` with no audio. So the notes the Axis 2 research trains on are not the notes production scores. v2 has not been evaluated for Axis 1, and moving production to it would change Axis 1 inputs too.

### Three cross-module contracts

Breaking any of these breaks things far from the edit site.

1. **`NaN` means unvoiced.** `preprocess.py` masks the f0 array rather than returning a separate boolean, and every downstream consumer tests `np.isnan` / `np.isfinite`. Established at `preprocess.py:153-154`, relied on in `note_segmentation.py:109` and in the voiced masks `build_main_dataset.py:118` and `:122` derive. v2 segmentation reads the same NaN-masked f0 back out of `harmony.npz`.

2. **`segments` is a list of plain dicts, mutated in place by scorers.** `score_key_compliance` and `score_intonation` add keys rather than returning new objects. This is what lets `evaluate.py` shallow-copy a segment, swap one integer, and re-score for nearly free — see `_mean_rank` at `evaluate.py:83`. Converting segments to a frozen dataclass would be tidier and would break the harness.

3. **`None` means unmeasured, never zero.** When there is no usable harmony, `key_compliance` is `None`, and that propagates coherently through four layers: `harmony.py:358-363` → `compute_metrics` skips those notes and reports `None` → `build_gemini_prompt` switches to a branch that states the axis was not measured → `MetricsPanel.jsx` renders "—". Never coerce it to 0.0; a zero would read as "every note was wrong."

## Axis 1, precisely (`harmony.py`)

For each note segment with pitch class `pc`:

```
local  = max over 3 window positions of mean(rank[pc, window])
             positions: the note's own span, that span shifted one beat
             earlier, and that span shifted one beat later
global = rank of pc in the whole-song mean chroma profile

combined     = local^0.75 * global^0.25            # GLOBAL_WEIGHT = 0.25
harmonic_fit = clamp01((combined - 0.50) / (0.75 - 0.50))   # RANK_LOW / RANK_HIGH
```

The reported metric is the **duration-weighted** mean over scorable notes, so a grace note does not count as much as a sustained one (`main.py:47`).

**Exactly two features feed the score**: local chroma and global chroma, both from the `other` stem. No bass, no chord labels, no beat-position weighting, no genre, no key, no allowlist.

Five design decisions here are measured rather than assumed, and each has a failure mode if reverted:

- **Rank, not raw salience** (`_to_rank`, `harmony.py:131`, double-`argsort`). Absolute chroma energy tracks level and arrangement density, so no raw threshold is comparable across sections of one song. Rank roughly doubled the separation between real and transposed notes.

- **`other` only, never `other + bass`.** Bass is 2.8–4.6× louder, so summing waveforms lets root notes dominate and drown out the voicings that distinguish one harmony from another. Measured: margin +0.043 → +0.014, and the true key stops ranking first on half the songs. Note that `Stems.harmony` (`separation.py:26`) still sums them — it exists **only** for `evaluate.py`'s bleed test. Production passes `stems.other` (`main.py:195`). Do not "fix" the inconsistency by wiring `.harmony` into production.

- **Slack shifts a fixed-width window; it does not widen it** (`harmony.py:382`). This was a real bug once. Widening dilutes a short note into beats of unrelated harmony and lifts every pitch class equally, forgiving wrong notes exactly as much as anticipated ones. Shifting asks the intended question — was this note supported by the chord just before or just after?

- **Geometric mean, not a weighted sum** (`harmony.py:390-393`). Local support alone cannot separate a note outside the key from an in-key note over a chord that does not contain it (a passing tone or suspension, musically fine). A genuinely wrong note is weak on *both* terms; a passing tone is strong on one. Geometric so the terms **gate** rather than compensate — a sum would let high key membership drag a locally-rejected note up linearly. `GLOBAL_WEIGHT` anywhere in 0.20–0.30 performs the same, so 0.25 is mid-plateau, not a fitted peak.

- **Octave is ignored by design**, permanently (a reversed earlier decision). Harmony is octave-invariant: a chord is a set of pitch classes, so a pitch class supported by the sounding harmony is supported in every octave. The only octave reference available is whichever one the original artist sang in, a property of their range rather than of the music, so checking it would penalize every singer whose range differs — which is most of them, and would silently turn a note-choice score into an unrequested voice-type judgment. Describe harmonic fit as a *pitch-class* measure, not as "octave-blind."

`RANK_LOW = 0.50` and `RANK_HIGH = 0.75` are a **presentation choice, not a measurement**. The same audio reports 66% or 85% depending on where they sit. Any recalibration must be re-validated with `evaluate.py`, never by eye.

Two escape hatches return `None`: zero chroma frames, and the a cappella guard. **Since 2026-11-29 the default (`harmonic_profile="v2"`) guard is `accompaniment.assess_accompaniment`; the description below is of the historical guard (`MIN_HARMONY_TO_VOCAL_RMS = 0.04`), still used by `harmonic_profile="v1_historical"`.** An a cappella upload still yields a nominal `other` stem, but it holds only separation residue of the voice itself — scoring against it compares the vocal to its own leakage and returns a confident, meaningless number (measured at 78% before the guard existed). Real mixes measure 0.29–0.60 on this ratio, so there is an order of magnitude of headroom, but the threshold was validated when chroma used `other+bass` and has **not** been re-confirmed against an actual a cappella since. **The synthetic-audio validation (2026-11-29) shows it failing on Demucs output.** A synthetic a cappella's Demucs `other` residue measured 9.3% of the vocal RMS, so the guard passed. Legacy then returned 0.794, chord_v1 0.717, and the residue-derived tuning (−44 c) dropped Axis 2 intonation from 0.983 to 0.736. On clean stems the same guard rejected a real −30 dB accompaniment.

**Fixed in v2** (`ml/experiments/axis1_tuning_and_accompaniment_fix/`, read `summary.md`).
- **The decision uses two properties:**
  - the accompaniment/vocal amplitude ratio in **60–4000 Hz**, which excludes the fricative/reverb residue: Demucs a cappella residue measures 0.0043–0.0052
  - in the quiet zone only, the share of vocal-active time that passes chord_v1's frozen chord-evidence gate
- **Thresholds and statuses:**

  | status | condition |
  |---|---|
  | ABSENT | level < 0.01 |
  | PRESENT | level ≥ 0.10 |
  | PRESENT_QUIET | 0.01 ≤ level < 0.10 and chord share ≥ 0.5 |
  | RESIDUE_ONLY | 0.01 ≤ level < 0.10 and chord share < 0.5 |

- **Untrusted** means both Axis 1 methods are unscored with an explicit reason, and tuning falls back to **A440**: Axis 2 then measures against standard pitch, reported as `harmonic_reference.tuning_source`.
- **Per note:** a note whose local band level (±0.5 s) is below 0.01 gets `key_compliance = None`, and chord_v1 marks it `ABSTAIN_NO_LOCAL_HARMONIC_REFERENCE`, so a cappella passages inside accompanied songs are not scored.
- **On 27 synthetic recordings through real Demucs, decisions contradicting the case intent went from 6 to 0.**
- **Remaining blind spots:** an accompaniment that only doubles the melody passes, and a quiet *sparse* real accompaniment may be left unscored. 29 of the 63 stored songs have a chord share below 0.5, but the chord criterion is not applied at normal level.

### Known failure mode: fourths and fifths

On the 20-song evaluation the true key ranks #1 of 12 on 14 songs. **All 6 failures lost to a perfect fourth or fifth, and to no other interval.** The mechanism: the score is a mean over pitch-class ranks with no harmonic-function awareness, and transposing by a fourth or fifth maps most scale degrees onto other degrees of the same key, so the shifted melody still lands on pitch classes the chromagram rates highly. Diatonic set overlap is maximal at ±5 and ±7 semitones (6 of 7 notes shared), which is why exactly those two shifts are confusable.

The chromagram measures pitch-class **presence**, not **role**. That is why chord estimation, not reweighting, is the plausible fix — a chord label distinguishes I from V where raw pitch-class presence cannot — and why the P4/P5 problem should not be debugged as a chroma-quality problem.

A related design position: scoring does not need discrete chord labels, and surfacing them in the UI would add interpretability plus a new failure mode. That is a statement about *display*, and it does not settle whether chord estimation should replace raw chroma as the scoring feature — which remains the open, and most promising, question.

Two things to keep straight when reading eval numbers. Uniform global transposition is not how singers err, so this result bounds *key identification* and says less about catching an individual wrong note; the perturbation test is the better proxy there and passes 20/20 with every draw positive. And **mean margin is a misleading summary** — it was identical (+0.023) across a 5-song set with 0% failures and a 20-song set with 30%. Always report the placement distribution with it.

## Axis 2, currently (`scoring.py`)

Phase A only: `|cents|` from a tuning-corrected target, measured off the core-trimmed median, mapped through a hand-tuned piecewise curve (`intonation_score_from_cents`, `scoring.py:25`) — linear to 25 ¢, steeper to 45 ¢, exponential decay beyond. The result is clipped to `SCORE_FLOOR = 0.05`, so a catastrophically flat note reads as 5% rather than 0%; keep that in mind when reading a low score or comparing against a hand computation.

Phase A **exists to be the baseline Phase B must beat.** Building the model first would leave nothing to compare against. It is a 12-TET grid and therefore wrong for the target genres by construction: a just major third sits −13.7 ¢ from equal temperament, a just minor third +15.6 ¢, skilled singers sharpen leading tones ~+10 ¢, and blue notes are deliberately microtonal. Measured median deviation on this repo's samples is ~22.5 ¢, of which a just major third alone would account for 13.7. The system cannot currently distinguish "sang an expressive third" from "sang a sloppy third."

Tuning correction is what makes the axis defensible at all. Offsets on real recordings span roughly −16 to +35 cents, and the curve's entire "pro zone" is 0–25 ¢ — so a 16-cent offset would consume 64% of that budget before the singer sings a note, and would apply uniformly, making a perfect performance over a sharp backing track read as consistently sharp. The offset is estimated from the *instrumental* (`estimate_tuning_semitones`, `harmony.py:116`) because fixed-pitch instruments define the grid the singer is aiming at, and it feeds both axes.

**Tuning-units bug, fixed in the v2 profile (2026-11-29).** `librosa.estimate_tuning` returns semitones, but `chroma_cens(tuning=...)` reads fractions of its 36-per-octave CQT bin. The historical code passed the semitone value straight through, so the chroma got **only ⅓ of the correction** while segmentation and Axis 2 got all of it. At ±40 c every chord tone leaked into its semitone neighbour (C read as Cmaj7 at −40 c).

v2 converts with `harmony.tuning_semitones_to_cqt_bins` (× bins_per_octave / 12, with `bins_per_octave=36` passed explicitly), so chroma and vocal now share one grid. Results:
- **Controlled sweep:** exact chords at −40…−49 c go 0.03–0.31 → 1.00.
- **End to end:** −40 / −45 / −49 c go 0.47 / 0.05 / 0.08 → 0.97 / 0.89 / 0.91.
- **Near ±50 c** the estimate can wrap. Vocal and chroma then relabel together by a semitone, so compatibility is unaffected, but absolute chord names are off by one.
- **`key_compliance` changes on detuned mixes,** mostly upward. `RANK_LOW` / `RANK_HIGH` were not re-validated with `evaluate.py`, which needs audio.

**The 63-song store holds historical-profile CENS and is not reinterpreted.** Corrected chroma needs the source audio. Its residual is under 10 c on 59 songs and 28 c on Billie Jean.

**Phase B (offline; a frozen model exists, not shipped)** trains on synthetic corruption. As built, the corruption is *symbolic*: a constant shift is added to the saved cents contour, and audio is never pitch-shifted (see `ml/` below). The design intent was: take a released vocal, apply a known pitch shift, and the shift amount *is* the label. This is why ML fits Axis 2 and not Axis 1 — for note choice no label exists and part of the target is genuinely undetermined, while here labels are free. Because the target becomes *the released vocal* rather than a grid, expressive practice is baked in: a just third appears at 0-shift throughout training, so the model learns it as the target rather than a 14-cent error.

Two traps recorded before anyone starts:

- **Artifact leakage.** Pitch-shifting leaves resampling and phase-vocoder fingerprints. A model can score perfectly by detecting "this frame was shifted" while understanding nothing about pitch, then collapse on real vocals. Defense: include zero-shift controls that still pass through the full shifting pipeline, so artifacts carry a label of 0 cents and are uninformative. Do this from the first run — retrofitting invalidates every prior result.
- **It makes vibrato not-penalized, not assessable.** The model only ever sees good vibrato at 0-shift and pitch-shifted good vibrato at X-shift, so it learns vibrato is irrelevant to its prediction. Judging vibrato quality needs human labels that do not exist here. Keep vibrato and portamento in the reported-not-judged category.

### Known inconsistency: the metrics panel and the chart disagree

`compute_metrics` averages the **unsmoothed** `intonation_score` (`main.py:73`), while `build_graph_points` plots a **median-smoothed** version over a ±0.5 s window (`SMOOTHING_HALF_WINDOW_S`, `scoring.py:64-71`). The headline number and the line in the chart are therefore computed from different values, and a user can see a dip in the graph that the reported score does not reflect — or vice versa.

This is live, not stale. It is the last surviving item from the original known-bugs list; the others have all been fixed (the bare `except` in the scoring path is gone, CREPE's `activation` is explicitly discarded as `_activation`, `/analyze` no longer blocks the event loop, and metrics are now duration-weighted rather than note-count weighted).

Whichever way it gets resolved, both consumers should read from one source. Smoothing exists to make the chart legible across short notes, which is a presentation concern, so averaging the raw per-note scores and smoothing only for display is the more defensible direction — but it is a genuine choice and changing the metric changes a user-visible number.

## Signal-processing constants that matter

| Where | Constant | Value | Why |
|---|---|---|---|
| `preprocess.py:25` | `conf_threshold` | 0.60 | load-bearing, not cosmetic — gates layered-vocal ambiguity |
| `preprocess.py:19` | highpass | 85 Hz, order 5 | removes rumble below sung range |
| `preprocess.py:28-29` | f0 range | 65–1200 Hz | separation bleed often lands outside it |
| `preprocess.py:31-32` | min run / gap fill | 5 frames / 1 frame | morphological voicing cleanup |
| `note_segmentation.py:9` | `DRIFT_CENTS` | 40.0 | hysteresis threshold for a new note |
| `note_segmentation.py:10` | `TRIGGER_FRAMES` | 3 | needs 4 agreeing frames (~80 ms) to commit |
| `note_segmentation.py:12` | core trim | 0.20 | keeps middle 60%, excluding scoops and releases |
| `scoring.py:11` | `SCORE_FLOOR` | 0.05 | worst possible intonation score is 5%, not 0% |
| `scoring.py:9` | `SMOOTHING_HALF_WINDOW_S` | 0.5 | chart-only median smoothing — see the inconsistency above |
| `scoring.py:8` | `SILENCE_BREAK_S` | 0.1 | gap that inserts a `None` so the chart lifts the pen |
| `harmony.py:22-23` | `RANK_LOW` / `RANK_HIGH` | 0.50 / 0.75 | presentation choice, re-validate if touched |
| `harmony.py:44` | `GLOBAL_WEIGHT` | 0.25 | mid-plateau of 0.20–0.30 |
| `harmony.py:51` | `MIN_HARMONY_TO_VOCAL_RMS` | 0.04 | historical (`v1_historical`) a cappella guard only |
| `accompaniment.py` | `LEVEL_ABSENT` / `LEVEL_CLEAR` / `CHORD_MIN_QUIET` | 0.01 / 0.10 / 0.5 | v2 guard: band-level floor ≈ 2× measured Demucs residue; chord criterion only in the quiet zone |

Two segmentation subtleties that were bugs and are now fixed — do not regress them:

- **The target note comes from the core-trimmed median, not the first voiced frame** (`_finalize_segment`, `note_segmentation.py:55`). Onsets are exactly where scoops live, so anchoring there can pick the wrong semitone and bias every deviation measured against it, including the core-trimmed median specifically designed to ignore onsets.
- **Segment boundaries are tracked in voiced-frame positions, not raw frame indices** (`note_segmentation.py:155`). The loop skips `NaN` frames, so tracking raw indices put boundaries in the wrong place whenever unvoiced frames interleaved a transition.

### v1's measured failure modes, and v2 (`note_segmentation_v2.py`)

`ml/audits/axis2_segmentation_tail/` found that **12.1% of v1 notes on the 50 Axis 2 songs are clearly invalid** as single-note units, plus 8.4% probably invalid. The main cause: v1 walks voiced frames by position and **never looks at elapsed time**, so it bridges unvoiced gaps of any length (up to 10.4 s). The material after a gap is usually short or gliding, so the 4-agreeing-frames rule rarely fires and the next fragment gets absorbed into the previous note. CREPE errors were rare in that tail.

v2 keeps v1's inputs, voiced-only frames, the 3-frame minimum and the output dict schema, and changes the boundary rules. `CANONICAL_CONFIG` (`mode="gap_v1"`, `hard_gap_s=0.5`, `separation_cents=100`, `gap_before="local"`, `gap_context_frames=10`, `target_estimator="core_median"`) splits unconditionally at any gap over 0.5 s, applies a short-gap rule comparing the local pitch either side of a gap, and otherwise falls back to v1's exact-semitone commit. The `SegmentationV2Config` dataclass defaults are the sweep's *base* configuration, **not** the canonical one; they are left unchanged so every recorded sweep result still reproduces. Use `CANONICAL_CONFIG`.

On the 50 songs (`ml/audits/axis2_segmentation_v2/segmentation_v2_summary.md`): clear-invalid 12.06% → 0.92%, notes bridging a gap over 0.5 s 1,024 → 0, 94.4% of v1-valid notes unchanged, note count +14.9%. A pre-registered check on the other 13 songs passed all 11 criteria. Known residuals: vibrato over-splitting (inherited from v1) and small same-pitch tails (~1.6% of notes). v2 imports v1's helpers (`_core_slice`, `cents_diff`, `MIN_SEGMENT_VOICED_FRAMES`, …), so editing those changes both.

## The dataset

### Why it exists

Separation plus CREPE is 15 s–8 min per song, overwhelmingly dominated by Demucs. Axis 2 Phase B needs to iterate over thousands of notes many times. Re-running separation per experiment is untenable, so `scripts/build_main_dataset.py` extracts features **once** and writes them to disk in a form cheap to reload.

The key property: it is **score-free**. It saves contours, chroma, and timing — never a harmonic-fit or intonation score. Scores depend on constants under active revision (`RANK_LOW`, the intonation curve), so baking them in would stale the whole store the moment one changed. Anything derivable from the saved arrays is deliberately left underived.

### Layout

```
data/main_data/
  manifest.json                    index of every processed song (+ segmentation version/config)
  <song_id>/
    notes.npz          per-note arrays + flattened per-frame contours (v2 notes, schema 2)
    notes_v1.npz       the original v1 notes, preserved verbatim
    harmony.npz        chroma, beats, tuning, full vocal + bass f0 tracks (never rewritten)
    metadata.json      provenance and every parameter used (schema 2)
    metadata_v1.json   the original schema-1 metadata, preserved verbatim
```

`song_id` is an ASCII slug of the source filename (`_song_slug`, `build_main_dataset.py:50`), with an 8-char SHA-256 suffix appended only on a genuine collision.

### Schema versions

- **Schema 1:** `notes.npz` produced by v1 segmentation directly from audio by `build_main_dataset.py`.
- **Schema 2 (current, all 63 songs):** `notes.npz` re-segmented from `harmony.npz` by `resegment_main_dataset.py` with v2 `CANONICAL_CONFIG`. The array layout is identical; schema 2 adds provenance to `metadata.json` (`SCHEMA2_METADATA_KEYS`, `main_data_io.py:44`): segmentation version, algorithm, config, code hash, `harmony_npz_sha256`, content hashes of the new and v1 notes, v1 note count, and the re-segmentation commit and timestamp.

The store holds **31,803 v2 notes** across 63 songs; the v1 notes (`notes_v1.npz`) total **27,554**. The migration ran 2026-10-14 and is recorded in `ml/audits/axis2_migration_v2/migration_report.md`. A verified, hashed schema-1 backup is at `data/backups/main_data_v1_20261014/`.

`build_main_dataset.py` still writes schema 1, and **refuses to write into a store at a different schema** (`build_main_dataset.py:296`), so an audio rebuild cannot silently downgrade the v2 store. To rebuild from audio, use a new `--output-dir`.

### `notes.npz` — the flat-plus-offsets pattern

Per-note scalar arrays, all length `n_notes`: `note_index`, `target_midi_note`, `target_note_name`, `pitch_class`, `start_time_s`, `end_time_s`, `duration_s`, `median_cents_deviation`, `core_median_cents_deviation`, `voiced_frame_count`.

Per-frame contours, all length `contour_offsets[-1]`: `contour_time_s`, `contour_f0_hz`, `contour_cents_deviation`, `contour_crepe_confidence`, `contour_source_frame_index`.

Notes have **variable length**, which normally means an object array and `allow_pickle=True`. That would make the file executable-on-load and a security liability. Instead contours are concatenated into flat arrays plus `contour_offsets` (length `n_notes + 1`), so note *i* is `arr[offsets[i]:offsets[i+1]]` — the CSR-style layout. Every file therefore loads with `allow_pickle=False`, verified across all 63 songs. **Preserve this.** If you add a per-frame field, add it as another flat array sharing the same offsets.

`contour_source_frame_index` indexes back into the full-length vocal arrays in `harmony.npz`, so a note's contour can always be re-derived and cross-checked against its source.

### `harmony.npz`

`other_chroma_cens` and `other_chroma_rank` are `(12, n_frames)` at 22050 Hz / hop 512; `chroma_frame_times_s` aligns them. `global_chroma_profile` and `global_chroma_rank` are the whole-song `(12,)` vectors. `beat_times_s`, plus 0-d scalars `estimated_tempo_bpm`, `tuning_offset_semitones`, `tuning_offset_cents`.

Then the **full** CREPE tracks at 20 ms, not just the segmented parts: `vocal_frame_times_s`, `vocal_f0_hz`, `vocal_crepe_confidence`, `vocal_voiced_mask`, and the same four for `bass`. Full tracks are stored because a future experiment may want a different confidence threshold or segmentation rule, and that must not require re-running Demucs. Note the arrays are stored `f0`-with-`NaN` plus an explicit boolean mask — redundant on purpose, since the mask survives a dtype conversion that would silently lose `NaN`.

The bass track is **exploratory only**. It reuses the production vocal-tuned CREPE config, which is not a claim that it is an optimal bass tracker (see the comment at `build_main_dataset.py:203-205`), and bass currently feeds nothing in either score.

### `metadata.json`

Provenance and full parameter capture: `source_sha256`, `git_commit`, `processing_timestamp_utc`, `dataset_schema_version`, plus every parameter that shaped the output — Demucs model and device, CREPE capacity/step/threshold/viterbi, chroma rate and hop, pitch range, the tuning offset and tempo actually measured, and frame and coverage counts. The point is that any row of the dataset can be traced to the exact code and settings that produced it. Schema 2 adds the segmentation provenance listed above.

### Integrity guarantees

The feature-store tooling is stricter than typical script code, deliberately, because a corrupt feature store is expensive to detect later. The shared pieces live in `scripts/main_data_io.py`, moved verbatim out of `build_main_dataset.py` so the audio builder and the audio-free re-segmenter build `notes.npz` identically:

- **Atomic writes.** Every file goes to a `NamedTemporaryFile` in the destination directory, then `os.replace` (`_atomic_json`, `_atomic_npz` in `main_data_io.py`). No reader ever sees a partial file.
- **Content-addressed idempotency.** Sources are SHA-256 hashed; `_existing_output_is_current` re-validates and skips anything already at the current schema unless `--force`. The hash, not the filename, decides identity.
- **Validation after every write.** `validate_song_output` (`main_data_io.py:207`) re-opens the files and checks schema version, note-count agreement across all three files, strictly-increasing offsets terminating at the contour length, array alignment, finite and positive f0 and durations, and confidence within [0, 1], plus the schema-2 provenance keys. It runs on write and again under `--validate-only`.
- **Crash-safe manifest.** Saved after *every* song, not at the end, and failures are recorded as records with `processing_status: "failed"` rather than vanishing.
- **Never mutates sources.** Audio is read and hashed only; `resegment_main_dataset.py` never writes `harmony.npz`.

### Re-segmentation tooling (`scripts/resegment_main_dataset.py`)

Subcommands, in migration order: `stage` (segment every manifest song into a staging dir, `--segmentation v1|v2`), `compare-v1` (array-for-array and byte-for-byte check of a v1 staging run against the canonical v1 notes), `backup` (copy, hash, re-read and re-hash), `promote` (rename `notes.npz` → `notes_v1.npz` and `metadata.json` → `metadata_v1.json`, verified against the backup, then move staged files in, manifest last; resumable), and `validate`.

It is deterministic: two `stage` runs with the same `--timestamp` are byte-identical. Re-segmenting v1 from `harmony.npz` reproduced all 63 songs' original notes byte-for-byte, which is what licensed regenerating the store without audio.

Both default input paths (`build_main_dataset.py:43`, `evaluate.py:35`) point at a `data/test_songs` / `test_songs` directory that does not exist in this tree. `data/song_mp3s` exists but is currently empty, so pass explicit paths to restored audio.

## `data/dataset_selections.json`

Records **how each processed song may be used**, kept separate from the features themselves.

```json
{
  "schema_version": 1,
  "selection_basis": { "axis2_ml": "...", "harmonic_fit_eval": "...", "axis2_split": "..." },
  "counts": { "songs_total": 63, "axis2_ml": 50,
              "axis2_excluded": 13, "harmonic_fit_eval": 63,
              "axis2_split_train": 35, "axis2_split_validation": 7, "axis2_split_test": 8 },
  "songs": {
    "<song_id>": {
      "source_filename": "...",
      "axis2_ml": true,
      "harmonic_fit_eval": true,
      "axis2_split": "train"
    }
  }
}
```

Songs with `axis2_ml: false` carry an additional `axis2_exclusion_reason` string and `axis2_split: null`.

`axis2_split` is the song-level train/validation/test assignment for the Axis 2 ML dataset. It was locked before any synthetic corruption was generated, all variants of a note stay in their song's split, and splits are vocalist-disjoint (Bryson Tiller is the only repeated vocalist, and both songs are in train). The same assignment is in `data/ml_dataset/axis2_v1/splits.json`, which `axis2_v2` reuses verbatim.

**Why a separate file rather than fields in `metadata.json`.** Selection is a *judgment* about a song; the feature store is a *measurement* of it. Judgments change — a song might leave the Axis 2 pool as criteria tighten — and measurements do not. Writing selection into `metadata.json` would mean rewriting 63 validated files, invalidating their checksums and `git_commit` provenance, to record a decision that has nothing to do with what was measured. Keeping it separate means the canonical store changes only when a measurement changes (as it did once, in the v2 re-segmentation, which preserved the v1 files alongside), and the manifest stays the single source of truth for *what exists* while this file answers *what it is for*.

**The two flags are independent, and that is the point.** `axis2_ml` selects a 50-song clean-reference pool: songs whose vocal is a suitable intonation reference, excluding rap and speech-like delivery, multiple lead vocalists, heavy effects, and the weakest extractions. `harmonic_fit_eval` is currently `true` for all 63, because unsuitability as a clean *intonation* reference says nothing about usefulness for harmonic-fit evaluation — a rap track still has a chord progression, and Axis 1 reads only pitch class and time bounds. Conflating the two would discard perfectly good Axis 1 evaluation material for an unrelated reason.

`harmonic_fit_eval: true` means **eligible**, not audited. No harmonic-fit extraction-quality audit has been run; the flag is a statement of scope, not of verified quality.

Deliberately absent from this file: synthetic-corruption parameters (they live in each ML dataset's `summary.json`) and per-note filtering. Note filtering in particular belongs at training time, not here — song-level selection and note-level confidence gating are different operations at different granularities, and the extraction audit was explicit that a song with modest coverage can still yield hundreds of excellent individual notes.

## `ml/` — Axis 2 research

Everything under `ml/` is offline research. **Nothing here is wired into production**: `scoring.py` still uses the Phase A curve, and no code path loads a trained model.

### The extraction-quality audit that informed song selection (not in the tree)

The per-song Axis 2 candidate audit that `dataset_selections.json`'s exclusion reasons cite (`axis2_candidate_audit.csv` plus a summary) **is not in this checkout and was never committed**. Two of its headline figures can be recomputed from the store and still hold: median vocal coverage 67.5% and median voiced-frame CREPE confidence 0.90 across 63 songs. It covered the 27,554 v1 notes. It was an audit of **extraction quality, not singing quality**: large within-note cents movement usually means vibrato, portamento or scoops, which are expression, not error.

### `ml/audits/`

| Directory | What it is |
|---|---|
| `axis2_stable_center/` | Do v1 notes have stable pitch centers? The naive "middle 50% is 38% more stable" result is mostly an artifact of fewer frames; a same-length-window control leaves a real core effect of ~10%, and only for index-based (not time-based) trimming. |
| `axis2_segmentation_tail/` | The extreme tail of v1 notes is mostly segmentation failure, not expressive singing (12.1% clearly invalid). Defines the clear/likely-invalid classifier the v2 work reuses. |
| `axis2_segmentation_v2/` | The v2 parameter sweep (100 configs plus a 22-config follow-up), the recommendation of `gapv1local_g0.5_s100`, and the pre-registered 13-song shadow check (`shadow_excluded/`; criteria committed before the first run). |
| `axis2_migration_v2/` | Migration report, backup hashes, stage/promote/post validation JSON, and the fault-injection rehearsal script. |

The v1 audits now read `notes_v1.npz` when it exists, so they keep describing v1.

### ML datasets (`data/ml_dataset/`, built by `scripts/build_axis2_ml_dataset.py`)

Each clean note yields 5 examples: the clean contour verbatim (label 0.0) plus 4 copies with a constant shift added to **every cents frame**, one per band (5–15, 15–25, 25–35, 35–50 ¢), exactly 2 positive and 2 negative. The label is the injected signed shift. Confidence, timing and target MIDI are not changed (target MIDI is not recomputed after shifting). Shifts come from an RNG seeded by `sha256(f"20260824:{song_id}:{note_index}")`, so they do not depend on iteration order. No note filtering beyond structural validity. Each dataset's `README.md` has the full label semantics.

| Dataset | Notes from | Clean notes | Examples | Train / val / test songs |
|---|---|---|---|---|
| `axis2_v1` | `notes_v1.npz` | 22,241 | 111,205 | 35 / 7 / 8 |
| `axis2_v2` | `notes.npz` (v2) | 25,547 | 127,735 | 35 / 7 / 8 (same split) |
| `axis2_v3` | `notes.npz` (v2) | 25,547 | 127,735 | 35 / 7 / 8 (same split) |

`axis2_v3` (`--corruption-policy target_preserving`) differs from `axis2_v2` only in the signs of 15.8% of shifts: a sign is flipped where the drawn direction would carry the core median past ±49.999 ¢ of the unchanged target, so 2+/2− per note no longer holds. See its `README.md` and `ml/experiments/axis2_v3_dataset_audit/`.

The original `axis2_v1` builder was never committed; `build_axis2_ml_dataset.py` re-implements it, and `--reproduce-check` rebuilt `axis2_v1` byte-identically before the script was trusted to build `axis2_v2`.

This corruption is **symbolic**: it shifts the saved cents contour and never touches audio. That sidesteps the phase-vocoder artifact-leakage trap described under Axis 2, but it also means no model here has seen real pitch-shifting artifacts.

### Baselines and experiments on `axis2_v2` (validation split)

Hyperparameters are chosen by 5-fold `GroupKFold` by song inside train. Results are on `axis2_v2` validation unless noted. The `axis2_v3` ladder is in `ml/results/axis2_v3/axis2_v3_model_ladder.md`; v2 and v3 numbers are not interchangeable (Ridge is 13.32 ¢ on v2 and 16.10 ¢ on v3). The sealed test split has since been opened once, for the final V3 model only (see "Large artifacts" below):

| Method | Where | Val MAE / RMSE (¢) |
|---|---|---|
| Zero (predict no shift) | `ml/baselines/zero_baseline.py` | 20.51 / 25.51 |
| Full-contour median | `median_cents_baseline.py` | 18.60 / 25.20 (v1 notes: 19.03 / 28.44) |
| Core median (production `_core_slice`) | `core_median_baseline.py` | 17.43 / 21.90 |
| Ridge, 24 features | `ridge_baseline.py` | 13.32 / 16.51 (clean 10.33, 35–50 ¢ band 18.11) |
| Natural-offset HGB, 71 features | `ml/experiments/axis2_v2_natural_offset/` | 14.05 / 18.42 |
| Natural-offset TCN (contour + context) | `ml/experiments/axis2_v2_sequence_natural_offset/` | 14.34 / 19.61 |

Caveats that are easy to lose when quoting these:

- **The core-median baseline's errors are bounded by ±50 ¢ by construction.** A note's target MIDI is the rounded core median, so its "0 errors over 50 ¢" is structural rather than a robustness result.
- **Ridge shrinks.** Its prediction-vs-true-shift slope is 0.60, so large shifts are under-predicted. Its alpha barely matters: every alpha up to 100 scored within ~0.001 ¢ in CV, and 0.001 was chosen.
- **The natural-offset models predict a note's clean core median (N) from features with the absolute pitch center removed**, then estimate shift = observed core median − N̂. Because the corruption shifts every frame equally, the observed core median is exactly N + shift, so their slope of ~1.0 and their identical MAE on every variant are **properties of that construction, not learned behavior**. They beat Ridge only in the 25–35 and 35–50 ¢ bands, and lose on clean notes and shifts up to 25 ¢.
- **The TCN does not beat the handcrafted model** (CV 13.74 vs 13.57; validation 14.34 vs 14.05).

### V3 ladder and the final model (`axis2_v3`)

Model definitions were frozen from V2. Fixed-hybrid weights and gate settings were re-selected on V3 train OOF only, and the RF tree count was chosen on train OOF (300 → 50 trees, +0.04 ¢ OOF MAE, 6× smaller).

| Model | Val MAE / RMSE (¢) | Test MAE / RMSE (¢) |
|---|---|---|
| Zero | 20.51 / 25.51 | 20.48 / 25.47 |
| Core median | 17.43 / 21.90 | 13.91 / 18.77 |
| Ridge | 16.10 / 19.75 | — |
| Random Forest (50 trees) | 13.85 / 17.63 | 11.55 / 15.37 |
| Natural offset | 14.05 / 18.42 | 11.67 / 15.94 |
| **RF + natural, dynamic gate (final)** | **12.97 / 16.79** | **10.78 / 14.55** |

The test column comes from the single sealed-test evaluation. **The curated summary is `ml/results/axis2_v3/final_model_test_results.md`**, and the generated record is `ml/experiments/axis2_v3_final_test/`. Caveats:

- The test songs are easier: baselines also improved 3.5–4.1 ¢.
- The song-cluster 95% CI on the final MAE is [8.89, 12.77] ¢.
- The firmest finding is that the gate beats each expert alone. Both bootstraps exclude zero for that difference.
- Large shifts are still under-predicted (slope 0.69).

Each baseline and experiment script is standalone, with no shared training library (the v3 experiments share `ml/experiments/axis2_v3_shared/`). Trained models and prediction CSVs are no longer in Git; see the next section.

## Large artifacts: what lives in Git and what lives in `data/`

**Policy.** Git holds source code, configs, Markdown summaries, small result JSON/CSV, model-selection records, and integrity/provenance manifests. Trained models (`.joblib`, `.pt`, `.pth`) and bulky generated outputs (prediction CSVs, per-note audit CSVs) live under the Git-ignored `data/`. On 2026-11-26, 28 such files (156 MiB) were moved out of the tracked tree byte-for-byte. `ml/artifact_relocation_manifest.json` records each one's old path, new path, and SHA-256 before and after, plus what reads it. The `.gitignore` patterns under `data/` stop restored or regenerated copies from being tracked again. Git history was not rewritten, so old commits still contain these files and `.git` did not shrink.

**The final Axis 2 V3 model** is a 50-tree Random Forest plus the natural-offset HGB, combined per example by a 481-parameter dynamic gate. Its files are:

```
data/models/axis2_v3/selected_rf_model.joblib       # was ml/experiments/axis2_v3_rf_compression/
data/models/axis2_v3/natural_offset_model.joblib    # was ml/experiments/axis2_v3_rf_natural_hybrid/
data/models/axis2_v3/selected_dynamic_gate.pt       # was ml/experiments/axis2_v3_rf_compression/
```

Their configs stay tracked: `axis2_v3_rf_compression/selected_rf_config.json`, `selected_dynamic_hybrid_results.json`, and `axis2_v3_rf_natural_hybrid/dynamic_gate_config.json`. They load with scikit-learn 1.7.1 and torch 2.13.0, the versions recorded in the frozen manifest. Resolve them with `ml/artifact_paths.py`:

```python
from artifact_paths import final_model_paths   # with ml/ on sys.path
paths = final_model_paths()   # {"rf_model", "natural_model", "dynamic_gate"}, SHA-256-checked first
```

Set `AXIS2_MODEL_DIR=/path/to/dir` to load the same three filenames from elsewhere, e.g. a deployment volume. The hashes are still checked against the tracked manifest. **`.joblib` is pickle**: loading runs arbitrary code, so only load hash-verified files from a trusted source. Load the gate with `torch.load(..., weights_only=True)`. Production does **not** load this model yet; `scoring.py` is still Phase A.

**The sealed test is consumed.** `ml/experiments/axis2_v3_final_test/` evaluated the frozen V3 model once (`TEST_OPENED`, 2026-11-25), on 8 songs, 4,070 notes and 20,350 examples. Results: test MAE 10.7760 ¢ / RMSE 14.5513 ¢, against validation 12.9703 / 16.7909. Most of that gap is easier test songs, not better generalization: the median and core-median baselines also improved by 3.5–4.1 ¢. **Do not use those 8 songs for any further model selection, tuning, or comparison-driven iteration.** A new held-out set is needed for that. The before/after manifests in that directory are historical records and are never edited. Their paths are the pre-relocation paths, and the relocation manifest maps them to the current ones.

**Historical scripts are deliberately unedited.** The frozen test manifests record SHA-256 hashes of `final_test_evaluation.py`, `axis2_v3_shared/frozen_experts.py`, the v2 hybrid/gate/natural scripts and three baselines. Changing their hard-coded paths would break that record. They still read artifacts from the old in-tree paths, so before re-running one, copy its inputs back:

```
python ml/artifact_paths.py verify                       # hash-check all 28 at their current locations
python ml/artifact_paths.py where <old path>             # current location of one artifact
python ml/artifact_paths.py restore <old-path prefix>    # hash-verified copy back in-tree (Git-ignored)
python ml/artifact_paths.py restore --all --dry-run
```

The scripts that read archived files are: `rf_compression.py` and `rf_natural_hybrid.py` (the 300-tree RF and several prediction CSVs), `random_forest.py`, `model_ladder.py`, the v2 `hybrid_ridge_natural.py` / `dynamic_hybrid.py` / `sequence_natural_offset.py`, and the audit scripts `examples_and_plots.py`, `summarize.py`, `evaluate_segmentation_v2.py` and `resume_analysis.py`. Each one fails with a missing-file error until its inputs are restored. `final_test_evaluation.py` refuses to run at all, because `TEST_OPENED` exists, and that is intended.

**Backups and deployment.** `data/` exists only on this machine. A copy elsewhere inside `data/` does not protect against losing the computer, and as of 2026-11-26 no off-device backup is configured. With the source audio gone, `data/main_data/` (especially `harmony.npz`), `data/ml_dataset/` and `data/models/` must be backed up separately. A deployment that clones this repo gets **no** model files: provision the three files independently (e.g. object storage or a mounted volume), verify their hashes, and point `AXIS2_MODEL_DIR` at them.

## API and frontend

`POST /analyze` takes a multipart upload and validates: filename present (400), extension in a 9-item allowlist (415), non-empty (400), ≤60 MB (413). `ValueError` maps to 422 because it carries genuine user-facing conditions such as "no sung notes detected"; everything else becomes a generic 500 with detail kept server-side. The upload is deleted in a `finally` block and nothing is persisted.

The endpoint is intentionally `def`, **not** `async def` (`api.py:44`). Separation is minutes of blocking CPU work, so a sync handler runs on Starlette's threadpool instead of stalling the event loop. Do not "modernize" it to `async` without also moving the work off the loop. There is no job queue, so one request occupies one worker for its full duration.

One rough edge: the size check happens *after* the full stream to disk (`api.py:68-79`), so an oversized upload is written before rejection.

The frontend is a thin presenter — one `fetch`, a four-state machine (`idle → loading → done | error`), and no client-side scoring beyond `toPct` / `clamp01`. It never combines the axes, and its copy explains why. CORS is `allow_origins=["*"]` with `allow_credentials=False`, which is a safe pairing but wide open for deployment. The `/api` proxy in `vite.config.js` is dead config: `api.js` calls the absolute `VITE_API_BASE` and never uses that prefix.

`POST /analyze` also accepts an optional multipart field `axis1_method` (`legacy` default, `chord_v1` experimental; anything else gives 400). The API always uses the default `v2` harmonic profile, so the response carries the additive `metrics.harmonic_reference` block; every pre-existing field keeps its name and type. `chord_v1` adds `metrics.axis1_method` and `metrics.axis1_chord_v1` (about 0.5 kB per note) and changes no existing field.

`build_gemini_prompt` (`main.py:91`) interpolates **only numeric metrics** through format specs, never a filename or any user string, so the prompt-injection surface is closed by construction. Keep it that way. The report degrades gracefully — a missing key or any SDK failure returns an explanatory string rather than raising.

## Evaluation

`evaluate.py` is the only automated check of production scoring. It is label-free: released vocals are by definition in-key, so the system should rank the notes actually sung above the same notes relabelled to a wrong pitch class.

Perturbation is **symbolic** — only the integer `pitch_class` changes. This is valid because Axis 1 reads nothing but pitch class and time bounds, so relabelling fully simulates "a different note was sung here," and it avoids re-running separation and CREPE, which would change segmentation and confound the result. All 12 transpositions score in milliseconds.

Three tests: **transposition** (all 11 wrong global shifts; report margin over *best* wrong, not mean — mean flatters the system), **perturbation** (20% of notes shifted ±1–2 semitones, seeded, 5 draws — the closest proxy to real user behavior), and **bleed** (`other+bass` vs `other` vs `bass` alone, checking the signal is real harmony rather than the vocal's own leakage into `other`).

Stems cache to `/tmp/pitch_eval_cache` keyed on **filename stem with no content hash**, so a changed file with an unchanged name serves stale stems. That cache is currently empty and the source audio is gone, so `evaluate.py` cannot run until audio is restored. The 20-song figures above are historical measurements, not something this checkout can reproduce today. `evaluate.py` segments with v1.

**An audio-free Axis 1 harness now exists:** `ml/experiments/axis1_chroma_evaluation/` (2026-11-26; read `protocol.md` then `summary.md`). It scores all 63 songs' v2 notes from the saved CENS, and it reproduces production `score_key_compliance` to 1e-12. Its main findings, all label-free proxies:

- **Per-note discrimination is weak.** The sung pitch class beats 63.8% of the 11 alternatives, is top-1 for 14% of notes, and is at chance for notes under 0.1 s.
- **Production's local/global combination does not beat the global key profile alone per note.** The local term matters for key identification across the song.
- **A substitution up a fourth is a coin flip** (0.51).
- **Transposition:** 46/63 songs place the true key first; 15 of the 17 failures are to P4/P5.
- **Ties bias rank by pitch class.** `_to_rank` breaks ties by pitch-class index (C ranked low, B high, ±0.12 within ties), with negligible effect on scores.
- **Chord templates are the most promising feature.** Triad templates cut transposition failures from 17 to 6, but the gain did not replicate on its 10-song holdout.

That holdout has now been used once for selection. The 13 robustness songs have never been used for selection.

**Axis 1 experiment 2 — chord-aware compatibility:** `ml/experiments/axis1_chord_compatibility/` (2026-11-27; read `summary.md`). The objective changed from "rank the sung note first" to a **graded 12-pitch-class compatibility vector**:
- chords are estimated from the instrumental CENS (beat-synchronous Pearson matching against 112 merged chord sets plus no-chord)
- each pitch class is scored as its expected ordinal tier: chord tone 1, extension 2/3, tension 1/3, clash 0

All parameters were fitted on synthetic audio rendered through the production chroma path; nothing was tuned on real songs. Findings:
- **Better behaved than production:** graded (51% of values intermediate vs 12%), several tones high at once, 2–3× more stable, and sensible on 25–26 of 28 synthetic musical checks per layer.
- **Evidence calibration does not transfer to real stems.** 29% of notes fall to "no chord" and get a key-driven score; the key estimate is only 60% accurate even on synthetic data.
- **Only the passing and neighbor context rules are specific.** The other rules forgive alternatives as often as sung notes.

The recommended next steps are beat-level chord annotations for about 10 real songs, to calibrate where the model is used, and a human-labelled pilot before any 0–100 curve. In-corpus only; not production.

**Axis 1 experiment 3 — chroma vs chords vs hybrids:** `ml/experiments/axis1_hybrid_chroma_chords/` (2026-11-27; read `summary.md`). It compared four methods:
- chroma-only
- chord-only
- an `α·chroma + (1−α)·chords` hybrid over the top-5 chords
- a confidence-weighted hybrid, keeping only chords that pass an evidence gate

Findings:
- **Adding direct chroma hurts compatibility.** It halves the support for extensions and chord tones that are quiet in the mix, and gives full credit to loud foreign or bleed-like pitch classes.
- **Chord evidence should be "excess fit".** That is the template's correlation minus the best fit the same chroma achieves when its pitch classes are scrambled. Raw correlation and the softmax posterior are 92–96% "confident" on noise, and permutation significance rejects clean triads.
- **Weighting matters only when several chords are combined.** It halves clash leakage relative to uniform top-5; inside the gated method about one chord qualifies per beat.
- **The pre-registered gate is too strict for real stems.** At γ = 0.15 only 27% of real beats accept a chord, so the gated hybrid is chroma-only for 71% of notes.

**Provisional recommendation (chosen post hoc): confidence-gated chord-only compatibility.** Score with excess-fit-weighted chord tiers when a chord passes γ ≈ 0.10. Otherwise use the full chord distribution, flagged LOW_EVIDENCE, and abstain only when the chroma is uninformative. On real songs it scores almost exactly like chord-only; its gain is principled abstention and transparency. γ, κ and the tier spacing still need real chord annotations and a human-labelled pilot. Experiment 4 names this baseline `Dchord_Bfb` / M1 and reproduces it to 1e-15.

**Axis 1 experiment 4 — global and section context for local chord identification:** `ml/experiments/axis1_global_context/` (2026-11-28; read `protocol.md` then `summary.md`). **Exploratory and in-corpus; no real chord labels were used, so it shows nothing about real chord accuracy.**

How a prior enters:
- Each prior gives every chord a penalty in [0, 1]. It is applied as a shift of β (in correlation units) to the baseline's own local quantities: excess fit in `CHORD` beats, Pearson fit in `LOW_EVIDENCE` beats.
- So a prior can change a beat's top chord only where the local fit margin is below β (verified: 0 flips at margin ≥ β).
- Status, evidence and abstention stay local and are identical for every β.
- All global and section statistics are leave-neighbourhood-out (beats j ± 2), so CENS smoothing cannot double-count a beat as its own context.

Methods compared:
- M2: soft key/scale prior
- M3: global chord vocabulary
- **M3r: repetition-aligned vocabulary** (chords at the 8 beats whose surrounding context best matches; candidates more than 6 beats away)
- M4: section vocabulary (±16 beats)
- M5: chord-free interval kernels (Huron dyadic consonance, Tonnetz)
- M6: sparse NNLS template fitting
- placebos: wrong key, another song's vocabulary, and a song-independent corpus chord-quality prior

Findings:
- **Primary β was chosen on synthetic songs only:** 0.04 for M3, M3r and M4, 0.01 for M2. The rule required ≤ 1% harm on clean beats and ≥ 98% retention of clean non-diatonic chords.
- **Key/scale prior: not demonstrated.** On synthetic data the gain is +0.0007 (CI includes 0), and β ≥ 0.02 overrode a clean borrowed chord. On real songs its changes go 233:2 toward diatonic chords, so it mostly *biases* rather than corrects.
- **Vocabulary-type priors met every pre-registered criterion.** M3r was strongest:
  - +5.7 points on ambiguous synthetic beats [+4.7, +6.9], with clean beats and borrowed chords retained
  - on a real-song *recovery proxy* (degrade confidently-estimated beats, then recover M1's own clean estimate), +6.3 points over M1 and +4.5 over the corpus-quality placebo, and it raises non-diatonic recovery
  - but about 40% of M3's proxy gain is reproduced by the song-independent quality placebo
- **The recovery proxy's labels are M1's own estimates.** Its gains mean consistency with the song's confident harmony, not chord accuracy.
- **What the bound costs:** confidently wrong local estimates (margin > β) can never be fixed. The section prior can prefer the more frequent of two plausible chords.
- **The user-visible effect is small.** Top chords change on ≤ 6.6% of real beats, about 2% of sung notes move by more than 0.1, and compatibility aggregates are unchanged at two decimals.
- **Chord-free kernels are the most stable but not specific.** Clash tones score 0.24–0.48, and the interval model penalizes a dominant 7th's own seventh, because it forms a tritone inside the chord.
- **NNLS** is better on clean frames and much worse under ambiguity (λ landed at the grid edge).

Status: exploratory. Recommendation at the time: keep M1 as the core, with M3r as an optional bounded disambiguator, pending real annotations. Experiment 5 below evaluates that against independent labels.

**Axis 1 experiment 5 — real-song chord accuracy:** `ml/experiments/axis1_real_chord_validation/` (2026-11-28; read `summary.md`, then `annotation_sources.md` and `ANNOTATING.md`). The first comparison with chord labels that are independent of this project.

**Source search** (no audio downloaded): **no expert, recording-matched chord annotations exist for any of the 63 songs.**
- Billboard, Uspop2002, RWC, JAAH and Chordify: no matching songs
- Isophonics "Billie Jean": structure only
- Isophonics "Natural Woman": structure only, and Carole King's recording rather than ours

**Labels used:** Hooktheory TheoryTabs (Sheet Sage release, **CC BY-NC-SA 3.0, non-commercial**; the source and derived files live only in `data/experiment_archives/axis1_real_chord_validation/`).
- They are human but **crowd-sourced and unverified**.
- Tabs were aligned to our recordings **using only the saved vocal f0 against each tab's melody** (never the instrumental chroma), with pre-registered acceptance.
- **27 of 75 tabs were accepted: 15 songs, 1,300 beats, 633 s**, as excerpts. A post-hoc label-shift check peaks at 0 s.
- **Not measurable** with this source: inter-annotator agreement, no-chord, key changes.

**Results against these labels** (duration-weighted; M1/`Dchord_Bfb` reproduced exactly):

| measure | value |
|---|---|
| exact chord | **34%** |
| root | **80%** |
| Jaccard | 0.70 |
| top-3 / top-5 | 64% / 76% |
| repetition prior M3r at β = 0.04 | **+1.0 point** [+0.3, +1.8]: 26 fixes vs 11 harms, almost all in `LOW_EVIDENCE` beats |

The plain vocabulary prior gives +1.4; the key prior nothing. Borrowed and one-off chords are not helped.

**Largest error classes:**
- **power chord in place of a triad (third missing from the `other` stem), 20% of time**
- root a fourth/fifth away, 17%
- seventh added or missing, 12%

Some may be crowd-label simplifications.

**Evidence and confidence:**
- **Excess fit is a real confidence signal**: AUROC 0.79. At γ = 0.10, accepted beats are 54% exact vs 15% rejected.
- **The softmax posterior is not**: AUROC 0.61. 55% of errors carry posterior ≥ 0.9.

**Compatibility:**
- Wrong chords often still support the sung pitch class: in 36% of note time the chord is wrong but the score is within 0.1 of the annotated-chord reference.
- About 11% of note time moves by a full tier.

**Audio-dependent problems found:**
- **saved beat tracks cover only part of several songs**: the extrapolated grid is 27% exact vs 36% inside
- `billiejean` is tuned +42 ¢

**Recommendation:**
- keep M3r off by default in the first backend integration
- never surface the posterior as confidence
- get listener-verified labels (workflow and priority passages in `ANNOTATING.md`) before recalibrating γ or the tiers

**Axis 1 experiment 6 — compatibility rules and melodic context:** `ml/experiments/axis1_compatibility_logic/` (2026-11-28; read `summary.md`). It audits the note–chord compatibility logic with **known** chords, independently of recognition. No human compatibility judgements exist, so this is theory-based, not perceptual.

**Table audit.** All 132 `TIERS` cells were checked against a chord-scale-theory model: every scale that contains the chord; scale tones T2 unless a semitone above a chord tone (avoid, T3); non-scale tones T4 unless blues licence (T3).

| class | cells |
|---|---|
| chord tones | 36 |
| strongly defensible | 27 |
| context-dependent (chord function) | 36 |
| style-dependent | 27 |
| **questionable** | **6** |

**Table B** changes only those six:
- **♭5/♯11 over maj, sus2, sus4 and power: T4 → T3** (the blue fifth, already T3 over minor; lydian ♯11, already T2 over maj7)
- **11 and ♭13 over dim: T3 → T2**

On 63 songs B moves 0.6% of notes by one tier or more and leaves breadth unchanged.

**Function-dependent tones** (♭7 over V, ♭9 over iii, the dorian 6 over ii, ♯11 over IV) cannot be right in any static table:

| definitive theory scenarios passed (of 48) | |
|---|---|
| A | 38 |
| B | 42 |
| key-aware reading (D_key) | 47 |

D_key needs a reliable key, so it is not ready to integrate.

**Ambiguity handling:**
- The power-chord policy (both thirds T2) is defensible as a point value.
- Expected-tier averaging hides chord-identity conflict: under C 50% / Cm 50%, E scores 0.5 but its identity spread is 1.0. **Report the instantaneous score, a rule-uncertainty band, and the chord-identity spread as separate fields.**
- Merged-set averaging causes only minor artefacts.

**Melodic context.** Against a textbook non-chord-tone classifier, on generated phrases and on Hooktheory excerpts with chords fixed:

| verdict | rules | evidence |
|---|---|---|
| specific | **PASSING, NEIGHBOR** | 12.8× and 3.2× sung-vs-alternative lift on real excerpts; ~1% false positives |
| too forgiving | **STEP_RESOLUTION** | forgives 16% of unexplained dissonances and 24% of sustained ones |
| too forgiving | **old ANTICIPATION, old SUSPENSION** | precision 0.29 / 0.66 |
| too forgiving | **CROSSES_CHANGE** | lifts alternatives more than sung notes (0.38×); redundant with per-beat aggregation |
| precise but rare | **revised SUSPENSION** (sung preparation) | 0.93 precision |
| precise but rare | **revised ANTICIPATION** (same next pitch) | 0.98 precision |

PASSING/NEIGHBOR's absolute 0.35 s limit is tempo-blind: it explains every passing or neighbour tone they missed.

**Recommendation:** adopt B; keep context as a separate H_ctx with PASSING + NEIGHBOR (plus, optionally, the revised SUSPENSION and ANTICIPATION); drop the rest; move the duration limit to beats only after a listener check; run the listening pilot on the ranked candidates.

**Axis 1 experiment 7 — POP909-CL melody/chord patterns:** `ml/experiments/axis1_pop909_compatibility/` (2026-11-28; read `summary.md`).

**Data.** 905 pieces of POP909-CL, an external dataset at `~/Desktop/personal-projects/POP909-CL-Dataset` (MIT repo; copyrighted songs; read-only).
- 306,710 melody notes over the human `CHORDS` track (exact pitch sets plus bass)
- **not** the label CSVs, which silently drop non-template chords and pick sus roots by pitch-class order
- 634 dev / 271 holdout pieces, split before analysis
- POP909 seconds are a nominal 100 BPM grid, so real tempo is unknown

**Composer melodies are observations, not compatibility labels.**

**Findings:**
- **Chord tones** are 67% of melody notes.
- **The most common non-chord tones** are 9 and 6 over major, and ♭7, 11 and 9 over minor. T4 cells are rare.
- **About 40% of non-chord tones are textbook embellishments.**
- **Usage ordering matches the tiers, but melodic behaviour does not separate T2 from T3.** Duration, resolution and explained share are all about equal; Spearman(tier, structural index) is 0.1–0.2. So the corpus cannot fine-tune the T2/T3 line.
- **The SR-scan tier changes are not recommended.** Four cells passed the pre-registered scan, but the index is invalid for T2/T3, and the demotions would hit near-universal colours such as ♭7 over minor.
- **Experiment 6's ♭5/♯11-over-major → T3 is supported:** 1,369 / 580 notes, 65–71% structured (mostly passing), rarely held. The other five corrections are untestable or thin.
- **Function matters.** ♭7 over major sits on secondary dominants (not the diatonic V); maj7 over IV ≫ I; the 11 over V ≫ I. **D_key models function wrongly:** it calls ♯11 over IV a stable T2, and it misses secondary dominants.
- **Context rules:**
  - SUSPENSION and ANTICIPATION are highly specific
  - PASSING and NEIGHBOR are specific but forgive about 2.5% of arbitrary alternatives in this stepwise repertoire
  - **ESCAPE is rejected:** it lifts alternatives twice as often as sung notes
- **Duration:**
  - 91% of passing and neighbour tones last ≤ ½ beat
  - the 0.35 s rule's recall is tempo-dependent (0.51 / 0.70 / 0.72 at 70 / 100 / 130 BPM)
  - a ½-beat rule failed two pre-registered criteria against the matched 100 BPM baseline, but is equally specific on the 63 songs

**Recommendation:** keep experiment 6's B, C and D unchanged. Treat the ½-beat limit as a design decision after beat tracking is fixed. Model 6 chords later. Listener data is still the missing evidence.

## Experimental Axis 1 in the backend (`chord_v1`, opt-in)

`backend/axis1_chord.py` (2026-11-28; records in `ml/experiments/axis1_backend_integration/`, read `summary.md` then `configuration.md`) is a self-contained numpy port of the selected configuration. **Legacy stays the default everywhere, and `key_compliance` is untouched.**

**Enable:**
- `run_backend(path, axis1_method="chord_v1", axis1_debug=False)`
- CLI `--axis1-method chord_v1 [--axis1-debug]`
- API form field `axis1_method=chord_v1`

The result lands in `metrics["axis1_chord_v1"]` with `summary`, `notes`, `diagnostics` and `config`. It reads `HarmonicContext` (`salience`, `frame_times`, `beat_times`, `tempo`, `tuning`, `has_accompaniment`) and each segment's timing and pitch class. It never mutates segments, and never uses the vocal to choose the chord.

**Frozen algorithm:**
- experiment 4 M1 / `Dchord_Bfb` evidence: γ = 0.10, κ = 0.013909029140657012, `LOW_EVIDENCE` = softmax(r/0.02), `INSUFFICIENT` abstains
- experiment 6 Table B (six corrections only), tiers 1 / ⅔ / ⅓ / 0
- model C reported as separate fields: point, `rule_band`, `chord_identity_spread`, `evidence_status`
- context D (PASSING, return-NEIGHBOR, plus configurable prepared SUSPENSION and same-pitch ANTICIPATION, 0.35 s) as a separate `context` output and a separate `context_adjusted_index`
- **excluded:** the repetition prior, the key prior, D_key, a chroma blend, experiment 2 posterior scoring, and the dropped context rules

The index is an ordinal expected tier, **not a percentage**, and is not listener-validated. Never render it with "%", and never average it with Axis 2.

**Verified:**
- `parity_check.py` reproduces the frozen experiment code **bit for bit** on all 63 songs, from segment chroma through context and song index
- the only port change is a clamp for notes beyond the last chroma edge, where experiment 3 would crash
- `verify_legacy_unchanged.py` shows legacy-mode metrics, graph, report, prompt and API body are byte-identical to the pre-integration code
- 44 unittest tests pass

**Not verified:** no real audio was analysed. The integration tests replace Demucs and CREPE with synthetic stems, and the 63-song runs use stored features.

**V1 vs V2 through chord_v1:** song index mean 0.746 vs 0.750, mean abs difference 0.012, Spearman 0.91. Production stays on v1.

**Reliability audit** (`reliability_audit.md`); none of this changed the DSP:
- **Partial beat coverage is always at the start or end of a song.** `librosa.beat.beat_track(trim=True)` runs on the drums stem, and drumless intros and outros get trimmed (reproduced on synthetic audio). 12% of note time is on an extrapolated grid on average, up to 90%.
- **A near-silent drums stem gives spurious regular beats.**
- **180 BPM is tracked at half time.** Tempi are quantized to frame lags (120 reports 117.45).
- **Median-IBI extrapolation drifts.** 35–37% of hidden tracked beats fall within 0.1 IBI at 64 beats, vs 65% with a mean-IBI step. That candidate fix is documented, not applied.
- **The tuning grid is consistent enough on these songs.** The unshifted vocal pitch class beats a ±1-semitone shift on 63 / 63. But chroma and vocal do **not** share one grid (see the tuning-units bug below); the residual is under 10 c on 59 songs and 28 c on Billie Jean (+42 c).

## Harmonic profiles (`v2` default, `v1_historical`)

Selected by:
- `run_backend(..., harmonic_profile=...)`
- CLI `--harmonic-profile`
- `build_harmonic_context(..., profile=...)`

**`v2`:**
- corrected chroma tuning units
- the multi-property accompaniment guard
- A440 tuning fallback
- per-note local reference
- additive `metrics["harmonic_reference"]` (status, reason, band level, chord share, tuning source / estimate / used, chroma version, notes without local reference)

**`v1_historical`** reproduces the pre-fix pipeline **byte-for-byte**, with exactly the 9 legacy metric keys (`verify_legacy_unchanged.py`). The canonical store was extracted with it, so `scripts/build_main_dataset.py` defaults to `--harmonic-profile v1_historical` and records `harmonic_profile` / `chroma_version` in metadata. `chord_v1` echoes `chroma_version` in its `config`.

## Synthetic-audio end-to-end validation (2026-11-29)

`ml/experiments/axis1_synthetic_audio_validation/` (read `summary.md`). **Data:** 14 original synthesized recordings with exact symbolic ground truth, in Git-ignored `data/synthetic_axis1_validation/`. They are generated and analysed by `scripts/run_synthetic_axis1_validation.py {generate,validate,clean,full,compare,all}`, with synthesis in `scripts/synthetic_axis1_audio.py`.

**Modes:** clean stems (separation bypassed; production chroma, beats, CREPE and segmentation) and the **unmodified full pipeline** with real Demucs `htdemucs` and CREPE.

**Findings:**
- **Clean stems:** chord root accuracy 99.7%, exact chord sets 91.7%, compatibility MAE vs an oracle with the generated chords 0.007.
- **Full pipeline:** chord root 99.8%, exact 88.4%, MAE 0.014; notes recovered 84% (97% clean).
- **Category means land on the Table B values:** chord tone 0.95–0.99, extension 0.67–0.70, tension 0.41–0.42, clash 0.00–0.05.
- **Context:** PASSING and NEIGHBOR lift intended embellishments and not chromatic leaps.
- **Failures found:**
  - the a cappella guard fails under Demucs (above)
  - the tuning-units bug (above)
  - 180 BPM tracked at half time
  - drumless sections untracked
  - v1 merges re-articulated same-pitch notes, so SUSPENSION and ANTICIPATION can never fire
  - a simple formant voice (±22 c vibrato) is not separated by Demucs at all (99% lands in `other`, inflating clash scores to 0.53); the test voice uses ±55 c vibrato

Legacy fields and Axis 2 were identical between modes in all 28 runs.

**Real-song procedure:** put a file in `data/real_audio_validation/` and run `python scripts/analyze_real_audio_chord_v1.py data/real_audio_validation/<file> --save-stems`. Nothing there has been run on real audio yet.

## Working in this repo

**Tests (58) exist only for the experimental chord_v1 path, the v2 harmonic profile (tuning units, guard, fallback, local reference) and the backend/API contract.** Run them with `python -m unittest discover -s backend/tests` (pytest is not installed). They cover `axis1_chord.py` plus integration of `run_backend` and `/analyze` on synthetic stems (Demucs and CREPE replaced, report stubbed). The legacy DSP itself is still untested: every constant above is unguarded, and `evaluate.py` would surface a regression as metric drift rather than a failure. The cheapest high-value tests would be pure-function ones needing no audio: `smooth_voicing_mask`, `_to_rank`, `intonation_score_from_cents`, `build_graph_points`, and `segment_notes` on synthetic f0 arrays.

Script-level checks do exist for the offline side, and are the closest thing to tests: `build_main_dataset.py --validate-only`, `resegment_main_dataset.py validate` / `compare-v1`, `build_axis2_ml_dataset.py --reproduce-check`, `ml/audits/axis2_segmentation_v2/synthetic_checks.py` (v2 segmentation on synthetic contours), and `ml/artifact_paths.py verify` (relocated artifacts against their recorded hashes). There is no CI, no Docker, and `requirements.txt` is a single flat freeze covering production and ML.

Some conventions the existing code follows:

- Frozen dataclasses for the inter-module payloads (`Stems`, `PitchTrack`, `HarmonicContext`, `PreprocessConfig`); plain dicts for note segments, per the contract above.
- Constants at module top with a comment explaining *why* that value, and what was measured. Several carry the measurement that justified them. Extend that habit rather than dropping bare numbers in.
- `from __future__ import annotations` in every backend module.
- Comments explain non-obvious *why* — the sync endpoint, the shifting window, the geometric mean. The code is unusually well-commented for its size, and the comments carry real decision history.

**The single most useful methodological lesson**, from the work that produced the current scoring: feature choice dominated everything. Removing bass from the chromagram tripled the margin, while *every* combination-level tweak swept — log-compression, HPSS, beat-sync aggregation, CQT-vs-CENS — moved it by ≤0.002. Prefer new information over new ways of combining existing information. This is why chord estimation outranks fitting the local/global weights despite being far more expensive.

## Current state

Built and measured: separation, tuning estimation, CENS chroma, Axis 1 scoring, Axis 2 Phase A, coverage reporting, beat tracking (tempo only), the a cappella guard, the local/global split, the evaluation harness, the 63-song feature store, and the Axis 2 candidate audit (not in the tree).

Built offline for Axis 2, not shipped: the segmentation tail and stable-center audits, v2 segmentation and the schema-2 migration of the feature store, the `axis2_v1` / `axis2_v2` synthetic-corruption datasets with locked song-level splits, four baselines (zero, median, core median, Ridge), and two natural-offset models (HGB, TCN), all on validation only. Then the `axis2_v3` dataset and the V3 model ladder (Random Forest, fixed and dynamic hybrids, RF compression to 50 trees), ending in a frozen RF + natural + dynamic-gate model that was evaluated once on the sealed test split. That split is now consumed.

Validated on synthetic audio (end to end, real Demucs): see "Synthetic-audio end-to-end validation". The two production defects found there (the a cappella guard on Demucs output, the tuning units in CENS) are **fixed in the default `v2` harmonic profile**, with `v1_historical` kept for reproducibility (`ml/experiments/axis1_tuning_and_accompaniment_fix/`).

Built as an opt-in experiment, not the default: the chord-based Axis 1 `chord_v1` in `backend/axis1_chord.py`, with tests and bit-for-bit parity against experiments 4–7 (see "Experimental Axis 1 in the backend"). Before it could become the default it needs: listener validation; a real-audio end-to-end run; a beat fallback for drumless sections, a guard against noise beats, tempo-octave handling and mean-IBI extrapolation; better chord accuracy; a v1/v2 decision; and a frontend design that does not present the index as a percentage.

Next, in the recommended order: a first real-song diagnostic run (`scripts/analyze_real_audio_chord_v1.py`); re-validate the v2 guard on real a cappella and quiet-accompaniment recordings; re-validate legacy `RANK_LOW` / `RANK_HIGH` under corrected chroma once audio exists; rename `key_compliance` → `harmonic_fit` in code (docs renamed it 2026-08-11; the rename must leave `evaluate.py` output byte-identical, and that *is* the check); re-verify the a cappella guard; strong/weak beat weighting, since `beat_times` is computed but unread and beat position is what distinguishes a suspension from a mistake; chord estimation, the direct attack on P4/P5; bass root motion, noting that bass-*in-chroma* is tested and harmful while bass-as-root-motion is untested — do not conflate them; a labelled set, which is what makes "more accurate" mean anything beyond the transposition proxy. Then finish Axis 2 Phase B. A frozen model exists, but shipping it still needs three things: a decision on v1 vs v2 segmentation in production (v2 also changes Axis 1 inputs), a defined mapping from predicted shift to a user-facing score, and a new held-out set for any further model selection, since the original test split is consumed.

Deliberately not being done: octave checking (reversed by decision, not deferred), a learned note-set generator for Axis 1 (rejected on three grounds — no label exists, part of the target is genuinely undetermined, and feeding the vocal in leaks the answer since the cheapest way to minimize loss is to learn "whatever was sung is allowed"), and a high-accuracy dry-vocal mode (deferred).
