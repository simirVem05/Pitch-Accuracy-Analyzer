# CLAUDE.md

Technical orientation for working in this repo. `README.md` is the high-level overview; this file is the internals. `docs/research/v2-Research.md` is the evidence base — when this file and it disagree, it wins, and this file should be corrected.

## What the system is

A two-axis vocal analyzer. Given a full mixed song, it separates the stems, estimates the chords from the instrumental, tracks the vocal f0, groups frames into notes, and scores each note twice:

| Axis | Question | Method | State |
|---|---|---|---|
| 1 — harmonic fit | Do the chosen notes fit the chords sounding when they are sung? | chord inference over 132 root-and-quality interpretations from the `other`-stem CENS (cosine) + pYIN bass evidence + learned-transition HMM marginals, then Table B tier compatibility (`chord_hmm.py`, `axis1_chord.py`, method `chord_v2`) | production, the only Axis 1 method |
| 2 — intonation | How accurately were the notes pitched, allowing for expressive contour? | frozen V3 model: 50-tree RF + natural-offset HGB + dynamic gate (`axis2_model.py`) | production, the only Axis 2 method |

The backend was consolidated on 2026-11-29: the legacy chroma-rank Axis 1, the Phase A cents curve, V1 segmentation as a segmenter, the historical harmonic profile and every method/profile switch were removed (pre-consolidation revision `6f15b546`; record `docs/consolidation/`). It was **finalized on 2026-12-01**: chord_v1 (Pearson excess-fit weights, γ gate, τ = 0.02 low-evidence softmax) was replaced by the bass-aware chord_v2 and removed (pre-migration revision `dcdc67e8`). `docs/research/backend-finalization/` is the current architecture and validation record; read `summary.md` first.

**The axes are never averaged.** That is the single most important invariant in the project. Averaging recreates the exact problem the redesign existed to fix: a deliberate ♭5 sung dead-center is low Axis 1 and excellent Axis 2, and averages to "mediocre," which describes nothing. A singer who picked safe notes and sang them all 30 cents flat averages to the same value. The entire diagnostic content is in the split. The axes also differ in reliability, so averaging contaminates the firmer number with the softer one.

A third number, **coverage**, is load-bearing rather than cosmetic. The `vocals` stem contains lead plus backing plus harmonies plus doubles, and CREPE is monophonic, so it can follow whichever voice is loudest and jump between lead and harmony mid-phrase. The chosen mitigation is to confidence-gate hard and drop ambiguous frames — score fewer notes rather than score them wrong — which is only honest if the user sees how much was skipped.

## Repo layout

```
backend/           the canonical pipeline + tests/
  main.py            run_analysis / analyze_stems: the pipeline, response schema, json_safe, CLI
  api.py             FastAPI: POST /analyze (file, diagnostics, stems, report), GET /health, GET/DELETE /playback/...;
                     loads both frozen artifacts at startup
  playback.py        temporary vocal / instrumental playback stems (opt-in, TTL 1 h, max 4 sets); never re-runs Demucs
  audio_input.py     header probe (duration 2 s - 20 min, rate, channels) and decoded-stem / silence checks
  separation.py      Demucs -> Stems(vocals, other, bass, percussive)
  harmony.py         tuning, tuning-corrected CENS of `other`, accompaniment trust + A440 fallback, beats,
                     local_reference_mask. Measures only, scores nothing.
  accompaniment.py   accompaniment-presence guard (band level + excess-fit chord share), per-note local level
  chord_vocabulary.py  11 qualities, Table B, rule band, 132 interpretations (own rows), 112 pitch-class sets
  chord_evidence.py  beat segments, segment chroma, informativeness/KAPPA, excess-fit diagnostic + guard chord share
  bass.py            pYIN bass track on the bass stem, longest-run per-beat aggregation (b, q)
  chord_hmm.py       transition artifact, cosine + bass log-likelihood emissions, forward-backward, ChordInference
  axis1_transitions.json  frozen Billboard-dev chord-change counts (hash, provenance, reproduction)
  preprocess.py      CREPE f0, voicing mask, coverage
  note_segmentation.py  canonical segmentation + shared pitch helpers (_core_slice, cents_diff, ...)
  axis1_chord.py     Axis 1 scoring: note aggregation, context rules, uncertainty, chord timeline, beat/tuning diagnostics
  axis2_features.py  exact port of the frozen Axis 2 feature code (24 RF, 71 natural, 20 gate inputs)
  axis2_model.py     hash-verified cached model loading, frozen inference, Axis 2 aggregation, provisional index
  axis2_model_config.json  artifact hashes, versions, frozen hyperparameters, training ranges, index definition
  reporting.py       numeric-only Gemini prompt for the two-axis system
  tests/             132 unittest tests (synthetic stems; Demucs and CREPE replaced; pYIN runs)
frontend/          React 19 + Vite + Tailwind SPA (V2 dashboard, hand-built SVG charts); see "Frontend (V2 dashboard)"
  src/lib/metrics.js   the user-facing metric layer: Note Choice 0-10, Pitch Precision sigmoid, aggregation, distributions
  src/lib/             analysisModel (response -> view model), lineSeries (note-level chart lines), api, timeScale,
                       format, uploadRules, store; *.test.js run with `node --test`
  src/state/           DashboardContext (shared playback position, view window, active / selected note, hover),
                       usePlayback (the one audio element)
  src/components/      upload/, dashboard/, metrics/, charts/, player/, notes/, ui/
  src/dev/fixtures.js  SYNTHETIC responses for tests and the dev-only `?fixture=` preview (excluded from builds)
scripts/
  analyze_real_audio.py      canonical pipeline on one real recording, every intermediate written out
  run_synthetic_axis1_validation.py  generate / validate / clean / full / compare (synthetic end-to-end)
  synthetic_axis1_audio.py   original synthetic recordings (score -> stems + ground truth)
  build_main_dataset.py      audio -> feature store (schema 3, canonical backend)
  main_data_io.py            shared audio-free note arrays, atomic writers, validation (schemas 1-3)
  resegment_main_dataset.py  harmony.npz -> notes (stage/backup/promote/validate)
  build_axis2_ml_dataset.py  canonical notes -> synthetic-corruption ML dataset
data/              (gitignored)
  song_mp3s/         source audio — currently EMPTY, see below
  main_data/         canonical feature store, 63 songs + manifest.json, schema 2
  dataset_selections.json   which songs may be used for what, plus Axis 2 splits
  ml_dataset/        axis2_v1/ (v1 notes), axis2_v2/ (v2 notes), axis2_v3/ (v2 notes, target-preserving signs)
  models/axis2_v3/   the three frozen Axis 2 model files production loads (not in Git)
  real_audio_validation/  Paradise (Sade): previous and consolidated diagnostic runs, stems
  synthetic_axis1_validation/  27 synthetic recordings + runs (runs/consolidated_* are post-consolidation)
  backups/, migration_v2/, experiment_archives/
ml/
  audits/            segmentation tail, stable center, segmentation v2 sweep, v2 migration records
  baselines/         zero, median, core-median, Ridge; v1-vs-v2 comparison
  experiments/       Axis 1 experiments 1-7 + integration/fix records; Axis 2 v2/v3 experiments, final test;
                     backend_consolidation/ (parity scripts + results, Paradise analysis, synthetic rerun)
  results/           baseline outputs, the v3 model ladder, final_model_test_results.md
  artifact_paths.py  resolver for relocated artifacts: final model dir, verify, restore
  artifact_relocation_manifest.json  every relocated file: old path, new path, SHA-256
docs/              research/v2-Research.md (evidence base), research/chord-inference/ and research/bass-aware-chord-inference/ (Axis 1 chord-inference research), research/backend-finalization/ (the current architecture and its validation, 2026-12-01), consolidation/ (the 2026-11-29 consolidation record)
```

`data/` is gitignored, so the feature store, ML datasets, trained models and every real-audio output are **not under version control**. `docs/` is tracked.

**The source audio is gone.** `data/song_mp3s/` is empty. `harmony.npz` (with the full saved vocal tracks) is the only copy of the extracted signal of the 63 songs. The only real recording on disk is `data/real_audio_validation/Sade - Paradise - Official - 1988.mp3`.

## Architecture: one canonical pipeline

`main.run_analysis` (CLI and API) runs, in order: load + hash-verify the Axis 2 model and the Axis 1 transition artifact (before Demucs, so a missing artifact fails fast) → `probe_audio` → `separate` → `check_stems` → `build_harmonic_context` (tuning from `other`, corrected CENS, trust decision, A440 fallback, beats) → `detect_pitch` → `segment_notes` on the accompaniment's tuning → `local_reference_mask` → `extract_bass_track` (pYIN, same tuning; only with a trusted accompaniment) → Axis 1 `score_harmonic_fit` → Axis 2 `score_notes` → response. Demucs, CREPE and pYIN run once; both axes read the same notes. `docs/research/backend-finalization/architecture.md` has the step table, the math of both axes, the response schema and the error contract.

Every consumer calls the same primitives: `main.py` (CLI), `api.py`, `scripts/analyze_real_audio.py`, `scripts/run_synthetic_axis1_validation.py` (which only wraps functions to record their outputs), and `scripts/build_main_dataset.py` (offline features, injecting `backend/` onto `sys.path` rather than duplicating DSP). There is no alternative production mode.

### Four cross-module contracts

1. **`NaN` means unvoiced.** `preprocess.detect_pitch` masks the f0 array rather than returning a separate boolean; `note_segmentation.segment_notes` and `harmony.npz` consumers test `np.isnan` / `np.isfinite`. `harmony.npz` also stores an explicit mask, redundantly, because it survives a dtype conversion that would lose `NaN`.

2. **Notes are plain dicts, and scorers never mutate them.** `segment_notes` returns dicts with scalar fields plus numpy per-frame contours (`frame_indices`, `frame_times`, `f0_hz`, `cents`, `confidence`). Axis 1 returns new records keyed by note index; Axis 2 returns a parallel list. `note_id` is the time-order position and is the id shared by both axes and the response.

3. **`None` means unmeasured, never zero.** Untrusted accompaniment → `HarmonicContext.has_accompaniment = False` → Axis 1 status `NO_HARMONIC_REFERENCE`, every note `harmonic_fit = None`, `harmonic_fit_index = None` → response `null` (`json_safe` also maps NaN/Inf to `null`) → the dashboard shows "—" / "Not measured" (Note Choice null, hatched "not scored" timeline blocks) → the report prompt says "NOT MEASURED". A zero would read as "every note was wrong."

4. **The axes share exactly one input: the tuning reference** (plus the note boundaries/ids). It is estimated from the accompaniment and sets the chroma bins, the bass pitch classes and the note targets, so it shifts every cents value and therefore Axis 2's inputs. Nothing else crosses: Axis 1 never reads cents or Axis 2 output, Axis 2 never reads chroma, chords or bass, and the chord weights never read the vocal. `test_axes_are_independent` and `TestPipelineBassAndInputs` pin the tuning and check that a chord or bass change leaves Axis 2 bit-identical and a vocal shift leaves the chord distributions bit-identical.

## Axis 1 — harmonic fit (`chord_hmm.py`, `axis1_chord.py`, method `chord_v2`)

The note score is the **expected ordinal tier** of the sung pitch class under the chords inferred from the accompaniment: T1 chord tone 1, T2 stable extension ⅔, T3 tension ⅓, T4 clash 0. It is a theory-derived ordinal index, **not a percentage and not listener-validated**. Never render it with "%", and never combine it with Axis 2. The song index is the note-span-duration-weighted mean over scored notes (`harmonic_fit_index`); the context-adjusted index is reported separately.

**Frozen algorithm** — configuration `F_pyin` at the intermediate (MSE) operating point of the bass-aware research (`docs/research/bass-aware-chord-inference/`, frozen in `ml/experiments/axis1_bass_aware_inference/results/frozen_audio.json`):
- states: the 132 interpretations (11 qualities × 12 roots); each uses its **own** Table B row (sus2/sus4 and augmented set-mates share a template but not a row)
- acoustic: cosine of the beat-segment CENS of `other` to each binary template (no mean-centring: that made F5 win on Paradise); logits A/0.05
- bass: pYIN on the bass stem (22.05 kHz, 30–400 Hz, 4096/220, voiced prob ≥ 0.1, no high-pass, shared tuning); per beat the longest same-pitch-class run gives b (one-hot) and q (run share); b̃ = q·b + (1−q)/12; + 2.0 · log(12 Σ b̃ P(interval | quality)), P = root 0.60, each non-chord interval 0.02, the rest shared by the other chord tones; exactly 0 where q = 0
- temporal: forward–backward marginals, self-transition 0.5, switches from `axis1_transitions.json` (Billboard-dev counts of (quality_from, root interval, quality_to), +1 smoothing, zero diagonal, row-normalized); no key prior, no quality prior, no repetition prior, no bass-informed transitions, no Viterbi
- abstention: informativeness < κ = 0.013909029140657012, all-zero chroma, or `other` band amplitude < 1% of the song median → flat emission, then masked (`INSUFFICIENT`)
- per segment H = Σ w·row; rule band Σ w·band_lo/hi (contains H by construction); chord-identity spread over interpretations with w ≥ 0.1 (top 5 if none); root marginal; all reported separately
- notes: overlap-weighted over the segments they span; context D (PASSING, exact-return NEIGHBOR, prepared SUSPENSION, same-pitch ANTICIPATION, 0.35 s) as `context_adjusted`, lifting only H < 0.5 to ⅔; notes without a local harmonic reference abstain (`NO_HARMONIC_REFERENCE`)
- the weights are **relative plausibilities, not probabilities** (top-interpretation ECE 0.11–0.17; root marginal ECE 0.02–0.05)

**The vocal never decides the chord.** Chord weights come from the accompaniment chroma and the bass stem only; the sung pitch class is looked up afterwards. Searching for a chord that makes the note compatible would be circular. The bass never touches a note's tier.

**Parity** (`ml/experiments/backend_finalization/axis1_parity.py`, references from the pre-migration research code): transition matrix bitwise; fresh pYIN, b, q exact on 88 stems; every stage within 1.8e-15 on 176 recordings; Paradise index 0.754958 / context 0.770841 identical. Three integration corrections (all-zero chroma, exact q = 0 neutrality, silent-accompaniment abstention) are documented in `docs/research/backend-finalization/implementation_summary.md`.

**Weighting.** The index weights notes by span (first to last voiced frame), as validated. Canonical segmentation never bridges a gap over 0.5 s, so span ≈ voiced time (Paradise: 88.6 s vs 88.0 s). `axis1.weighting_check` reports the voiced-duration-weighted index alongside (Paradise: 0.755 span-weighted vs 0.746 voiced-weighted).

### Design decisions that still hold

- **`other` only in the chroma, never `other + bass`.** Bass is 2.8–4.6× louder, so summing waveforms lets root notes dominate and drown out the voicings that distinguish one harmony from another (margin +0.043 → +0.014). The bass enters as a **separate observation** (pYIN pitch class per beat, chord_hmm's bass log-likelihood), which helps after temporal context (bass-aware research: −0.011 to −0.015 compatibility MAE on POP909 renders and Billboard). Do not conflate the two.
- **Octave is ignored by design**, permanently. A chord is a set of pitch classes. The only octave reference available is the original artist's, a property of their range rather than of the music. Describe harmonic fit as a *pitch-class* measure.
- **Presence is not role.** The retired chroma-rank scorer failed key identification exclusively to perfect fourths and fifths (6/20 songs), because raw pitch-class presence cannot distinguish I from V. That is why the project moved to chord estimation; see the research record below.

### Harmonic reference: tuning units and the accompaniment guard (`harmony.py`, `accompaniment.py`)

**Tuning units.** `librosa.estimate_tuning` returns semitones, but `chroma_cens(tuning=...)` reads fractions of its 36-per-octave CQT bin. The historical code passed the semitone value straight through, so the chroma got only ⅓ of the correction while segmentation got all of it (C read as Cmaj7 at −40 c). `harmony.tuning_semitones_to_cqt_bins` converts (× 36/12), so chroma and vocal share one grid. Near ±50 c the estimate can wrap: vocal and chroma then relabel together by a semitone, so compatibility is unaffected but absolute chord names are off by one. Synthetic exact-ET signals estimate −2 to −4 c, the estimator's resolution.

**Accompaniment guard** (`accompaniment.assess_accompaniment`, the only guard; the full-band RMS guard `MIN_HARMONY_TO_VOCAL_RMS` is deleted). An a cappella upload still yields a nominal `other` stem of separation residue; scoring against it compares the vocal to its own leakage. Decision on the 60–4000 Hz accompaniment/vocal amplitude ratio (Demucs a cappella residue 0.0043–0.0052) and, in the quiet zone only, the share of vocal-active time that passes the excess-fit evidence gate (some set with excess fit ≥ γ = 0.10 on a 0.5 s grid; `chord_evidence.py`, the same definition chord_v1 used; it no longer weights chords):

| status | condition | trusted |
|---|---|---|
| ABSENT | level < 0.01 | no |
| PRESENT | level ≥ 0.10 | yes |
| PRESENT_QUIET | 0.01 ≤ level < 0.10 and chord share ≥ 0.5 | yes |
| RESIDUE_ONLY | 0.01 ≤ level < 0.10 and chord share < 0.5 | no |
| NOT_ASSESSED | no vocal stem | yes |

Untrusted → both Axis 1 outputs are `null` with the reason, and tuning falls back to **A440** (`tuning_source = fallback_a440_no_trusted_accompaniment`); Axis 2 then measures against standard pitch and warns. On 27 synthetic recordings through real Demucs, decisions contradicting the case intent went from 6 (old guard) to 0. **It is a heuristic from a small synthetic set.** Blind spots: an accompaniment that only doubles the melody passes; a quiet *sparse* real accompaniment may be left unscored; a separator that puts the whole voice into `other` is read as PRESENT. 29 of the 63 stored songs have a chord share below 0.5, which is why the chord criterion is not applied at normal level. The response carries these limitations in `audio_diagnostics.accompaniment.limitations`.

### Known reliability limits (measured)

- **Chord recognition**, bass-aware research evaluation (once, frozen configs): root accuracy 0.92 on POP909 renders (P2 eval, Demucs) and 0.81 on Billboard (BB-CO, NNLS bass); production chord_v1 was 0.83 / 0.67. Exact interpretations far lower (0.72 P2). Earlier crowd-label result for chord_v1: root 80%, exact 34%.
- **Bass is not always the root.** Genuine inversions lose root accuracy (P2 0.74 → 0.56); a sustained pedal pulls chords toward its pitch class (Paradise: 26% of scored beats change root with the bass, mostly B♭ readings → F-rooted readings over an F bass; `ml/experiments/backend_finalization/results/paradise_review.json` lists the timestamps). A reliable non-chord pedal can outweigh a clear chroma (characterized in `test_bass.py`).
- **Demucs loses difficult bass** (upright, sparse, pedal/modal lines, −18 dB): q → 0, the bass is neutral. pYIN's run-share q is low on articulated real bass (Paradise median 0.31).
- **Excess fit** remains a real confidence signal (AUROC 0.79) and is reported as a diagnostic; chord weights must never be surfaced as probabilities.
- **Beats** (`librosa.beat.beat_track(trim=True)` on the drums stem): drumless intros/outros are untracked and extrapolated with the median IBI (which drifts; a mean-IBI step is documented, not applied), a near-silent drums stem gives spurious regular beats, 180 BPM is tracked at half time, tempi are quantized to frame lags. All reported in `audio_diagnostics.beats`.

## Axis 2 — intonation (`axis2_model.py`, `axis2_features.py`)

Production runs the frozen V3 model: a 50-tree Random Forest on 24 contour features, a natural-offset HistGradientBoosting model on 71 features (61 contour, centered on the note's own core median, + 10 neighbour-context), and a 481-parameter dynamic gate that weights them per note. `final = w·rf + (1−w)·natural`, where `natural = observed core median − HGB(features)`. There is no handcrafted fallback; if the model cannot be loaded the analysis fails (API 503). `docs/consolidation/axis2_integration.md` is the full record.

**Loading.** `load_model()` resolves `AXIS2_MODEL_DIR` or `data/models/axis2_v3`, SHA-256-checks all three files against `backend/axis2_model_config.json` **before** deserializing (the `.joblib` files are pickle), requires scikit-learn 1.7.1 exactly, checks class, hyperparameters, feature counts and the gate's feature order and 481 parameters, loads the gate with `torch.load(weights_only=True)` in float64, and caches per process. `api.py` loads it at startup; `/health` reports `degraded` with the reason if it failed.

**Features are an exact port.** `axis2_features.py` reproduces `ridge_baseline.extract_features`, `natural_offset_feature_experiment.contour_features/context_features` and `dynamic_hybrid.gate_inputs`. Inputs are exactly the training inputs: per-frame cents from the tuning-corrected target, per-frame CREPE confidence, note-span `duration_s`, rounded core-median target MIDI, and neighbours' target MIDI and timing from the same recording's segmentation (never their cents, never a clean reference). **Parity** (`ml/experiments/backend_consolidation/axis2_parity.py`, validation split only, test split never opened): all 24 + 71 features bitwise identical on 18,700 examples; expert outputs, gate weights and final predictions identical (0.0) to the frozen formula and within the 6-decimal rounding of the archived selection CSV; validation MAE reproduces **12.970283420292777** exactly; the live path (stored CREPE track → `segment_notes` → features) is bitwise identical to the training rows on 12 non-test songs.

**What the output means.** The model was trained to recover a constant shift added to released vocals. On a new recording, `predicted_deviation_cents` estimates how far a note's pitch center sits from where a reference-quality rendition would put it, having learned which contour shapes (scoops, vibrato, expressive thirds) occur at zero shift. It is **not** the raw deviation from the 12-TET target (`raw_core_deviation_cents`, also returned; on Paradise they correlate at 0.87 with slope 0.60). Properties that bound it (validation split): unmodified released vocals read 10.44 ¢ mean / 8.37 ¢ median |prediction| — the model's floor; large shifts are under-predicted (slope 0.61); the corruption was symbolic, so the model has never seen real off-pitch singing or real pitch-shift artefacts.

**Reported.** Primary: per-note signed and absolute predicted deviation; song-level note-span-weighted mean |prediction|, median |prediction|, signed mean, percentiles, note-time shares ≤10 / 10–25 / 25–50 / >50 ¢, scored coverage, mean gate weight. Applicability: `TUNING_FALLBACK_A440` (song) and `DURATION/FRAME_COUNT/PITCH_OUTSIDE_TRAINING_RANGE` (per note, exact train-split bounds).

**Provisional index.** `intonation_index = 1 − min(|prediction|, 50)/50`, note-span weighted, status `PROVISIONAL_UNCALIBRATED`. Both anchors are structural (0 ¢; 50 ¢ = half a semitone and the top of the training shifts), linear in between because nothing justifies curvature. Not tuned on any song, not calibrated on the consumed test split, not a percentage of correct notes. Because of the floor, a reference-quality rendition reads about 0.79–0.83. The UI leads with the cents value.

**Why ML fits Axis 2 and not Axis 1.** For note choice no label exists and part of the target is genuinely undetermined; for intonation, a known injected shift *is* the label. Because the target is the released vocal rather than a grid, expressive practice is baked in: a just major third (−13.7 ¢ from ET), a sharpened leading tone (~+10 ¢), a blue note appear at 0-shift throughout training. Two traps remain recorded for any future retraining: **artifact leakage** if real pitch-shifting is ever used (include zero-shift controls through the full shifting pipeline from the first run), and **vibrato is not-penalized, not assessable** (judging vibrato quality needs human labels; keep vibrato and portamento reported-not-judged).

**Tuning correction is what makes the cents meaningful.** Offsets on real recordings span roughly −16 to +35 c (Paradise +12 c, Billie Jean +42 c). The offset is estimated from the instrumental because fixed-pitch instruments define the grid the singer aims at. Without it a perfect performance over a sharp backing track would read as uniformly sharp.

## Note segmentation (`note_segmentation.py`)

The single production segmentation is the configuration selected in the Axis 2 research (`gapv1local_g0.5_s100`, formerly `note_segmentation_v2.CANONICAL_CONFIG`; recorded in every schema-2 `metadata.json`). Rules, in order:
1. **hard gap**: any gap > 0.5 s between consecutive voiced frames ends the note;
2. **short-gap rule**: inside a region, a shorter gap (> 1.5 hops) splits only if the median pitch of up to 10 contiguous frames after it differs by > 100 c from up to 10 before it;
3. **semitone commit** (V1's hysteresis, now the private `_semitone_commit_pieces`): inside each piece a new note commits after more than 3 consecutive voiced frames sit ≥ 40 c from the current target and agree on the same different semitone.

Pieces under 3 voiced frames are dropped. The target is the rounded median of the core (middle 60%, `_core_slice`), not the first frame, because onsets are where scoops live. Boundaries are tracked in voiced-frame positions. **The V1 algorithm as a segmenter is removed**, but its commit loop is a step of the canonical configuration (`mode="gap_v1"`); removing it would change every note the model was trained on. `_core_slice`, `cents_diff`, `midi_to_hz`, `hz_to_midi_float` are shared with `axis2_features`, the feature-store tools and the frozen research code — editing them changes Axis 2's inputs.

**Parity:** `ml/experiments/backend_consolidation/segmentation_parity.py` re-derives all 63 stored `notes.npz` from `harmony.npz`: 31,803 notes, every scalar and contour array **bitwise identical**.

**Why V1 was replaced** (`ml/audits/axis2_segmentation_tail/`): V1 walks voiced frames by position and never looks at elapsed time, so it bridged unvoiced gaps of any length (up to 10.4 s); 12.1% of V1 notes on the 50 Axis 2 songs were clearly invalid. V2 on those songs: clear-invalid 12.06% → 0.92%, notes bridging a gap over 0.5 s 1,024 → 0, 94.4% of V1-valid notes unchanged, note count +14.9%. On Paradise: 238 → 278 notes, 30 → 0 notes bridging > 0.5 s, note span 144.1 s → 88.6 s against 88.0–88.5 s of voiced audio. Known residuals: vibrato/ornament over-splitting (inherited from V1; 14 A-B-A short splits on Paradise) and small same-pitch tails.

## Signal-processing constants that matter

| Where | Constant | Value | Why |
|---|---|---|---|
| `preprocess.py` | `conf_threshold` | 0.60 | load-bearing — gates layered-vocal ambiguity |
| `preprocess.py` | highpass | 85 Hz, order 5 | removes rumble below sung range |
| `preprocess.py` | f0 range | 65–1200 Hz | separation bleed often lands outside it |
| `preprocess.py` | min run / gap fill | 5 frames / 1 frame | morphological voicing cleanup |
| `note_segmentation.py` | `HARD_GAP_S` / `SEPARATION_CENTS` / `GAP_CONTEXT_FRAMES` | 0.5 s / 100 c / 10 | canonical boundary rules (selected by the v2 sweep) |
| `note_segmentation.py` | `DRIFT_CENTS` / `TRIGGER_FRAMES` | 40 c / 3 | semitone commit: needs 4 agreeing frames (~80 ms) |
| `note_segmentation.py` | `CORE_TRIM_FRACTION` / `MIN_VOICED_FOR_CORE` | 0.20 / 10 | core = middle 60%; also an Axis 2 feature definition |
| `harmony.py` | `CHROMA_BINS_PER_OCTAVE` | 36 | tuning converted to these CQT bins |
| `harmony.py` | `TUNING_FALLBACK_SEMITONES` | 0.0 | A440 when the accompaniment is untrusted |
| `accompaniment.py` | `LEVEL_ABSENT` / `LEVEL_CLEAR` / `CHORD_MIN_QUIET` | 0.01 / 0.10 / 0.5 | guard: band-level floor ≈ 2× Demucs residue; chord criterion only in the quiet zone |
| `chord_hmm.py` | `COSINE_TAU` / `BASS_BETA` / `P_STAY` | 0.05 / 2.0 / 0.5 | acoustic temperature, bass weight, HMM self-transition (dev MSE operating point) |
| `chord_hmm.py` | `BASS_ROOT_P` / `BASS_NONCHORD_P` | 0.60 / 0.02 | bass interval table (`inversion`); never pure root |
| `bass.py` | fmin / fmax / frame / hop / voiced-prob min | 30 Hz / 400 Hz / 4096 / 220 / 0.1 | pYIN at 22.05 kHz, no high-pass |
| `chord_evidence.py` | `KAPPA` / `GAMMA` | 0.0139 / 0.10 | informativeness floor (abstention); excess-fit gate (guard chord criterion + diagnostic only) |
| `axis1_chord.py` | `SILENT_SEGMENT_LEVEL` | 0.01 | `other` band amplitude vs song median below which a segment abstains (integration correction) |
| `axis1_chord.py` | `CTX_SHORT_EMBELLISH_S` | 0.35 s | PASSING/NEIGHBOR limit, tempo-blind (a ½-beat limit is a pending design decision) |
| `axis2_model.py` | `INDEX_CAP_CENTS` | 50 | provisional index reaches 0 here |
| `main.py` | `SILENCE_BREAK_S` | 0.1 s | gap that inserts a `null` so the chart lifts the pen |

## Response schema, API and frontend

`POST /analyze` takes a multipart `file` and optional `diagnostics`, `stems` (default false) and `report` (default true) flags. Validation: filename present (400), extension in a 9-item allowlist (415), non-empty (400), ≤ 60 MB enforced **while streaming** (413). `ValueError` (undecodable, < 2 s, > 20 min or silent audio, no sung notes) → 422; `Axis2ModelUnavailable` / `Axis1ModelUnavailable` → 503; anything else → generic 500 with detail kept server-side. The upload is deleted in a `finally` block. By default nothing is persisted; with `stems=true` the API writes the stems this analysis already separated (`run_analysis(on_stems=...)`, called once after `check_stems`; it cannot change the analysis) as 16-bit WAV `vocals` and `instrumental` (other + bass + drums) under `PLAYBACK_STEMS_DIR` (default: system temp `/pitch-accuracy-analyzer-playback`), in a directory named by a random 32-character id, and returns `playback = {stems_id, stems, sample_rate, format, expires_in_s}`. `GET /playback/{id}/{vocals|instrumental}` serves them, `DELETE /playback/{id}` removes them (idempotent, 204). Lifecycle (`playback.py`): staged then renamed into place; deleted on DELETE, when older than 1 h, or beyond the 4 newest sets; swept at startup, before each write and on each read; a failed analysis discards its stems. A 3.6-minute song is about 37 MB. `playback` is an API-transport field (`null` unless requested), not part of the analysis schema, so `schema_version` stays "3.0". `report=false` skips the Gemini call; the dashboard always sends it, because its own metric layer replaces the report (whose prompt describes the backend's 0–1 indices) and the core dashboard must not depend on an external service. The endpoint is intentionally `def`, **not** `async def`: separation is minutes of blocking CPU work, so a sync handler runs on Starlette's threadpool. There is no job queue. The old `axis1_method` field no longer exists and is ignored if sent.

Response (`schema_version` "3.0"): `axis1` (index, context-adjusted index, rule band, identity spread, `harmonic_reference_coverage`, `mean_dominant_root_weight`, `bass_evidence`), `axis2`, `audio_diagnostics` (incl. `bass`, `input`, `processing_seconds` per stage), `notes` (one record per note with `axis1` — `reference_status` SCORED / INSUFFICIENT / NO_HARMONIC_REFERENCE, `dominant_chord` with root weight and bass — and `axis2` sub-records sharing the note `id`; plus `sung_pitch_midi`, `crepe_confidence_mean`), `visualizations` (`vocal_pitch_timeline`, `intonation_timeline`, `harmonic_fit_timeline`, `context_adjusted_harmonic_fit_timeline`, per-beat `chord_timeline` with top interpretation and bass), `report`, and `diagnostics` (only on request: Axis 1 config, per-note top-3 interpretations with cosine and bass log-likelihood, all 132 weights per beat, the detailed chord timeline with excess-fit evidence, Axis 2 expert predictions, gate weights and all 95 features per note). Full field list: `docs/research/backend-finalization/architecture.md`. The chart and the headline now read the same per-note values (the old smoothed-chart vs unsmoothed-metric inconsistency is gone).

CORS is `allow_origins=["*"]` with `allow_credentials=False`.

## Frontend (V2 dashboard)

Three layers, kept separate:
1. **Scientific analysis** — the backend response, unchanged.
2. **Metric interpretation** — `frontend/src/lib/metrics.js`, the only place user-facing formulas live. View building
   is in `analysisModel.js`; chart lines in `lineSeries.js`.
3. **Visualization** — components.

No component re-derives a score. The scientific values (H raw / context-adjusted, predicted signed deviation, coverage)
are kept alongside the display values in the view model; the full response, diagnostics included, is in Export JSON.

**Note Choice** (Axis 1, user-facing): integer 0–10 = round-half-up of a piecewise-linear map of H.
- Anchors: 0 → 0, ⅓ → 5, ⅔ → 8, 1 → 10. That is `15H` on [0, ⅓], `5 + 9(H − ⅓)` on (⅓, ⅔], `8 + 6(H − ⅔)` on (⅔, 1].
- Clamped. A 1e-9 guard makes exact halves such as 0.1 → 1.5 round up despite float error.
- Per note: reads `context_adjusted`, falling back to `harmonic_fit` only if context is absent.
- Song: transforms `axis1.context_adjusted_index`, the backend's span-weighted mean H. It is never an average of
  rounded note scores.
- Bands: 0–2 strong conflict, 3–4 considerable tension, 5 tension, 6–7 increasing compatibility, 8–9 strong,
  10 very strong.
- Missing stays `null` ("not measured" / hatched).

**Pitch Precision** (Axis 2, user-facing):
- Per note: `S(d) = clamp((L(|d|) − L(50)) / (L(0) − L(50)), 0, 1)`, with `L(d) = 1/(1 + e^((d − 25)/6))`. So
  S(0) = 1, S(25) = 0.5, S(≥ 50) = 0, above the old linear map below 25 ¢ and below it above.
- Song: note-span-weighted (`duration_s`) mean of per-note S over scored notes. This is the same convention as the
  backend. Recomputing the backend's linear `intonation_index` this way reproduces it exactly on Paradise
  (difference 0).
- **No correction** is subtracted from the model's predictions. The 2026-12-02 bias analysis of the saved
  validation/test predictions found magnitude over-estimation only for clean and < 10 ¢ notes, which is folded
  random error, and under-estimation (shrinkage, slope 0.61–0.69) above that. A constant subtraction would worsen
  large-error under-estimation.
- Shown with two decimals, the average estimated deviation in cents beside it.

Both mappings are **provisional V2 design choices, not validated perceptual scales**, and were not fitted to any
recording or to a consumed evaluation set. The backend's `intonation_index` and Axis 1 indices are untouched (in the
exported JSON). The cards no longer say "provisional"; the About Results dialog keeps that explanation.

**Dashboard** (refined 2026-12-05; one layout, `components/dashboard/Dashboard.jsx`):
- Header: file, duration, About results, Export JSON of the raw response, Analyze another.
- Row 1 (equal panels): Average Note Choice (10-segment gauge, band, donut of scored vocal time per band, from the
  displayed per-note scores, duration-weighted, unscored notes excluded); Average Pitch Precision (arc gauge, donut of
  the backend's `deviation_distribution.note_time_share_abs`: ≤ 10, > 10–25, > 25–50, > 50 ¢); supporting metrics,
  eight tiles in two columns (vocal notes, vocal coverage, harmonic reference, average estimated deviation, average
  lean, tempo, tuning reference, notes without harmonic reference = `axis1.notes_without_local_reference`, or every
  note when Axis 1 is unscored). A tile opens its full description by double-click, Enter / Space or its info icon.
  View-model notices carry a `card` and are shown in that tile's details (warning marker on the tile); `card: null`
  notices are a banner.
- Row 2 (equal panels): Note Choice over time, Pitch Precision over time, notes list.
- Row 3: audio player (Original / Vocals / Instrumental). Row 4: estimated sharp / flat over time, full width.
- Removed on 2026-12-05: waveform navigator, chord lane, Performance Insights / "worth a listen" (and
  `reviewSections.js`, the quadrants and review thresholds), note inspector, drag selection, upload toggles.

**Charts** (`components/charts/`, `lib/lineSeries.js`): note-level values, never smoothed or interpolated. Each note is
a flat segment at its own value over its real start–end; consecutive notes are joined by straight connectors (visual
aid only); the line breaks at a rest > 0.5 s (the segmentation's hard gap) and at an unscored note, which is hatched,
never drawn as 0. Sharp / flat is not clamped: its axis grows to the largest |prediction| (≥ 50 ¢, 25 ¢ steps).
- All charts share one view window and gutters (`timeScale.js`); they open on the first 30 s and page along with
  playback, unless the user zooms or pans the playhead out of view (resumed by any seek or by Play).
- Pointer down / drag seeks and scrubs (pointer capture, seeks coalesced per animation frame); hover shows a shared
  hover line and the note's values; Ctrl/⌘-wheel or pinch zooms, Shift-wheel or a sideways swipe pans; keys ← → step
  notes, + − zoom, 0 fit, Space play / pause.
- On the 20-minute synthetic fixture (1,416 notes) a zoom step takes about 100 ms.

**Synchronized playback** (`state/DashboardContext.jsx`): the audio element's `currentTime` is the only clock, mirrored
per animation frame into `timeStore`. Every user seek (slider, chart, row, keys) goes through `seekTo`; cursors, the
active note (`activeStore`: start ≤ t < end, null in rests), list auto-scroll and the slider only read the stores, so
there are no update loops and the table does not re-render per frame (each row subscribes to "am I active?").
- Notes list: chronological, Choice / Precision headers sort lowest first. A row click seeks to the note's start and
  plays on (not limited to the note). Active row: filled purple with a left bar; selected row: outlined. The list
  (only the list) scrolls the active row into view when it changes; smooth for short moves, instant for far seeks.
  A manual scroll pauses following until "Follow playback", a seek, or Play.

**Playback** (`state/usePlayback.js`): one `HTMLAudioElement`.
- Sources:
  - Original: an object URL of the user's own file, never uploaded twice.
  - Vocals / Instrumental: fetched on first use from `/playback/...` into Blob object URLs (seekable without range
    support).
- Switching keeps the position and the play state; time readings during the switch are ignored, so cursors do not
  jump to 0 and back.
- Object URLs are revoked on unmount. The server stems are released on "Analyze another" and on `pagehide`
  (`fetch` keepalive DELETE), with the 1 h TTL as the backstop.

**API use** (`lib/api.js`, the only module with URLs):
- `POST /analyze` with `diagnostics=true`, `stems=true` and `report=false`, always (no upload options).
- Status mapping: 400 / 413 / 415 / 422 use the server detail; 503 → models unavailable; anything else → a generic
  message (server detail never shown); a network failure → "can't reach" with retry.
- Loading is an indeterminate animation with real elapsed time and a description of the steps, because the API
  exposes no progress.
- Client checks mirror the backend's 9 extensions and 60 MB. Duration limits are enforced by the backend only.

**Tooling**:
- Tests: `npm test` (`node --test`; 35 tests: transforms, aggregation order, a cappella, missing references, rests,
  diagnostics-independence, short / long, distributions, notice placement, line runs, active note, deviation axis,
  view math, error mapping, upload rules).
- Also `npm run lint` and `npm run build`.
- Dev preview without a backend: `npm run dev` → `/?fixture=accompanied|acappella|short|long[&diagnostics]`. These are
  synthetic responses plus a generated tone WAV, imported only under `import.meta.env.DEV`.
- Dependencies: React, React DOM, Tailwind. Recharts was removed. Design tokens: `src/theme/tokens.js`, read by both
  `tailwind.config.js` and the SVG charts.

`reporting.build_report_prompt` interpolates **only numeric fields and fixed status codes** through format specs, never a filename or any user string, so the prompt-injection surface is closed by construction. It describes the axes separately, states that neither index is a validated percentage, reports harmonic-reference coverage, mean root weight (as a plausibility, not a probability) and bass reliability, distinguishes weak evidence from poor performance, does not attribute mistakes to low harmonic-fit scores, keeps the model estimate and the raw deviation apart, and forbids vibrato/expression judgements. SDK failures return a generic message (details are logged, not returned). Every diagnostic script runs with the report off.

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
- **Schema 2 (current, all 63 songs):** `notes.npz` re-segmented from `harmony.npz` by `resegment_main_dataset.py` with the canonical segmentation (then `note_segmentation_v2.CANONICAL_CONFIG`, now `note_segmentation.segment_notes`). The array layout is identical; schema 2 adds provenance to `metadata.json` (`SCHEMA2_METADATA_KEYS`, `main_data_io.py:44`): segmentation version, algorithm, config, code hash, `harmony_npz_sha256`, content hashes of the new and v1 notes, v1 note count, and the re-segmentation commit and timestamp.

The store holds **31,803 v2 notes** across 63 songs; the v1 notes (`notes_v1.npz`) total **27,554**. The migration ran 2026-10-14 and is recorded in `ml/audits/axis2_migration_v2/migration_report.md`. A verified, hashed schema-1 backup is at `data/backups/main_data_v1_20261014/`.

- **Schema 3:** what `build_main_dataset.py` writes now, from audio, with the canonical backend: canonical segmentation (the schema-2 algorithm) and tuning-corrected chroma (`cens_v2_tuning_in_cqt_bins`); `harmony.npz` drops the rank arrays of the retired scorer; metadata adds `segmentation_algorithm`, `chroma_version`, `tuning_source`, `accompaniment_status` (`SCHEMA3_METADATA_KEYS`). No schema-3 store exists yet (no audio).

The schema-2 store's CENS is historical-profile chroma (the tuning-units bug); it is not reinterpreted. `build_main_dataset.py` **refuses to write into a store at a different schema** and defaults to `data/main_data_schema3`, so an audio rebuild can never mix into the schema-2 store.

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

Subcommands, in migration order: `stage` (segment every manifest song into a staging dir with the canonical segmentation), `backup` (copy, hash, re-read and re-hash), `promote` (rename `notes.npz` → `notes_v1.npz` and `metadata.json` → `metadata_v1.json`, verified against the backup, then move staged files in, manifest last; resumable), and `validate`.

It is deterministic: two `stage` runs with the same `--timestamp` are byte-identical. Re-segmenting v1 from `harmony.npz` reproduced all 63 songs' original notes byte-for-byte, which is what licensed regenerating the store without audio. That v1 check (`--segmentation v1`, `compare-v1`, and the v1 re-derivation in `validate`) was removed with the v1 algorithm and reproduces at `6f15b546`; `validate` still hash-checks the v1 sidecars and re-derives the v2 notes. After the consolidation, `stage` re-creates all 63 songs with notes content hashes identical to the stored ones.

The default input path of `build_main_dataset.py` points at `data/test_songs`, which does not exist in this tree. `data/song_mp3s` exists but is currently empty, so pass explicit paths to restored audio.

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

Everything under `ml/` is offline research, and nothing in `backend/` imports from it. **The one result that reached production is the frozen V3 model**, loaded from `data/models/axis2_v3/` by `backend/axis2_model.py` with a byte-for-byte port of its feature code (`backend/axis2_features.py`); see "Axis 2" above. The research scripts themselves are unchanged.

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

Set `AXIS2_MODEL_DIR=/path/to/dir` to load the same three filenames from elsewhere, e.g. a deployment volume. The hashes are still checked against the tracked manifest. **`.joblib` is pickle**: loading runs arbitrary code, so only load hash-verified files from a trusted source. Load the gate with `torch.load(..., weights_only=True)`. Production loads exactly these three files through `backend/axis2_model.py` (hashes in `backend/axis2_model_config.json`, copied from the relocation manifest), not through `ml/artifact_paths.py`.

**The sealed test is consumed.** `ml/experiments/axis2_v3_final_test/` evaluated the frozen V3 model once (`TEST_OPENED`, 2026-11-25), on 8 songs, 4,070 notes and 20,350 examples. Results: test MAE 10.7760 ¢ / RMSE 14.5513 ¢, against validation 12.9703 / 16.7909. Most of that gap is easier test songs, not better generalization: the median and core-median baselines also improved by 3.5–4.1 ¢. **Do not use those 8 songs for any further model selection, tuning, or comparison-driven iteration.** A new held-out set is needed for that. The before/after manifests in that directory are historical records and are never edited. Their paths are the pre-relocation paths, and the relocation manifest maps them to the current ones.

**Historical scripts are deliberately unedited.** The frozen test manifests record SHA-256 hashes of `final_test_evaluation.py`, `axis2_v3_shared/frozen_experts.py`, the v2 hybrid/gate/natural scripts and three baselines. They also record `backend/note_segmentation.py`, which the consolidation rewrote: that one recorded hash is now stale by design (the manifests are not edited). `_core_slice`, the only thing the research code imports from it, is behaviourally unchanged — the runtime features are bitwise identical to the research features. Changing their hard-coded paths would break that record. They still read artifacts from the old in-tree paths, so before re-running one, copy its inputs back:

```
python ml/artifact_paths.py verify                       # hash-check all 28 at their current locations
python ml/artifact_paths.py where <old path>             # current location of one artifact
python ml/artifact_paths.py restore <old-path prefix>    # hash-verified copy back in-tree (Git-ignored)
python ml/artifact_paths.py restore --all --dry-run
```

The scripts that read archived files are: `rf_compression.py` and `rf_natural_hybrid.py` (the 300-tree RF and several prediction CSVs), `random_forest.py`, `model_ladder.py`, the v2 `hybrid_ridge_natural.py` / `dynamic_hybrid.py` / `sequence_natural_offset.py`, and the audit scripts `examples_and_plots.py`, `summarize.py`, `evaluate_segmentation_v2.py` and `resume_analysis.py`. Each one fails with a missing-file error until its inputs are restored. `final_test_evaluation.py` refuses to run at all, because `TEST_OPENED` exists, and that is intended.

**Backups and deployment.** `data/` exists only on this machine. A copy elsewhere inside `data/` does not protect against losing the computer, and as of 2026-11-26 no off-device backup is configured. With the source audio gone, `data/main_data/` (especially `harmony.npz`), `data/ml_dataset/` and `data/models/` must be backed up separately. A deployment that clones this repo gets **no** model files: provision the three files independently (e.g. object storage or a mounted volume), verify their hashes, and point `AXIS2_MODEL_DIR` at them.

## Axis 1 research record

**The retired chroma-rank scorer (removed 2026-11-29, reproducible at `6f15b546`).** Until the consolidation, production Axis 1 was `harmony.score_key_compliance`: per note, the max over three beat-shifted windows of the mean per-frame chroma *rank* of the sung pitch class, combined geometrically with its whole-song rank (`local^0.75 · global^0.25`) and mapped through `RANK_LOW`/`RANK_HIGH` = 0.50/0.75 — a presentation choice, not a measurement. Its label-free harness `backend/evaluate.py` (transposition, perturbation, bleed tests on cached stems) placed the true key first on 14/20 songs, every failure being a perfect fourth or fifth; the audio-free harness below found per-note discrimination weak (63.8% of alternatives beaten). Lessons that carried over: rank beat raw salience; `other` beat `other + bass`; slack must shift a window, never widen it; and **feature choice dominated** — removing bass tripled the margin while every combination-level tweak moved it by ≤ 0.002, which is why chord estimation (new information) was pursued instead of reweighting.

**An audio-free Axis 1 harness now exists:** `ml/experiments/axis1_chroma_evaluation/` (2026-11-26; read `protocol.md` then `summary.md`). It scores all 63 songs' v2 notes from the saved CENS, and it reproduced the then-production `score_key_compliance` to 1e-12. Its main findings, all label-free proxies:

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

**Real-song procedure:** put a file in `data/real_audio_validation/` and run `python scripts/analyze_real_audio.py data/real_audio_validation/<file> --save-stems`. Paradise (Sade) has been run; see `docs/consolidation/paradise_results.md`.

**Consolidated rerun (2026-11-29, after the consolidation).** All 27 recordings, clean and full mode, through `main.run_analysis` (runs in `runs/consolidated_*`; the earlier `runs/clean`, `runs/full`, `runs/*_v1_historical` are left as records). Results: `ml/experiments/backend_consolidation/synthetic/results_summary.json` (per-note detail in Git-ignored `data/experiment_archives/backend_consolidation/synthetic/results.json`), compared with the last pre-consolidation results (`axis1_tuning_and_accompaniment_fix/results_summary.json`):
- **Identical** (segmentation-independent): beat F (0.765 clean / 0.926 full), chord root (0.950 / 0.987) and exact chord (0.936 / 0.871), accompaniment decisions (0 contradicting errors in both modes); Demucs stems bit-identical to the recorded ones.
- **Note recall fell** 0.968 → 0.930 (clean) and 0.863 → 0.812 (full); precision 0.972 → 0.960 / 0.880 → 0.869; pitch-class accuracy of matched notes rose 0.960 → 0.963 / 0.926 → 0.953. The matcher counts a ground-truth note as found only if one detected note covers ≥ 50% of it; 69% of the newly unmatched notes are less than half voiced in CREPE's track (median 35%), so V1 "found" them only by bridging unvoiced time. The rest are real boundary changes (short-gap splits, onsets absorbed into the previous note) and are worth a listen.
- **Compatibility vs the oracle** essentially unchanged: MAE 0.0056 → 0.0062 (clean), 0.0205 → 0.0206 (full); category means still land on the tier values (full: chord tone 0.97, extension 0.70, tension 0.38, clash 0.006).
- **Axis 2** on the on-pitch synthetic voice: mean |prediction| 2.3–6.5 ¢ in 26 of 27 cases (raw median |core| 3–10 ¢). The exception is `12d_a_cappella_plus40`: no trusted accompaniment, so targets fall back to A440 and a voice 40 ¢ off standard pitch reads 29 ¢ (index 0.43) with the `TUNING_FALLBACK_A440` warning — designed behaviour, and a real limitation for a cappella singing in a non-A440 key.

## Axis 1 chord-inference research (2026-11-29; research only, nothing integrated)

`docs/research/chord-inference/` (start with `summary.md`, then `proposed_algorithm.md`); code
`ml/experiments/axis1_chord_inference_research/`. External datasets, read-only: CASD (50 songs × 4 experts),
McGill Billboard (890 entries, Chordino NNLS bass/treble chroma, no audio), GuitarSet (real guitar audio; downloaded
from Zenodo to `Research-PAL-downloads/`), POP909-CL (accompaniment rendered with our synthesizer). Splits grouped by
song/progression; each held-out split evaluated once; placebo controls throughout.

New evidence, **measured against external labels, not yet in our own domain (Demucs `other` CENS)**:
- **The production weights, not the chroma, are the main weakness.** ECE 0.45–0.48. 57% of weight falls on chords no CASD
  expert chose. In LOW_EVIDENCE beats the τ = 0.02 softmax is ≥ 0.9 confident 37–54% of the time while right 24–37%.
- **The Paradise F5 preference is mostly a Pearson artifact.** Mean-centring lets two-note templates win whenever a
  third is present but weaker. Cosine similarity removes it (Paradise F5 26.7% → 2.2% of beats).
- **Thirds are also genuinely absent.** 19.8% of POP909 beats, 16.9% of GuitarSet instructed triads. Annotators still
  write the triad.
- **Temporal marginals are the most robust gain.** Forward–backward marginals with learned rotation-invariant
  transitions: −0.018 to −0.038 compatibility-vector MAE on all six held-out conditions. They transfer across datasets
  and are insensitive to vocal leakage.
- **The key prior is mostly chord-type frequency.** A song-independent quality-frequency placebo reproduces 85–93% of
  its gain. The corpus priors are major-biased (Paradise: spurious F major).
- **Calibration and compatibility MAE conflict without context.** Calibrated weights alone raise MAE everywhere, while
  lowering squared error and severe errors.
- **The best systems approach the expert floor.** CASD inter-expert compatibility floor 0.078; best systems
  0.085–0.092; production 0.140.
- **Small or negative effects:** bass helps roots (+5.6 pts) more than compatibility (−0.008); STFT, HPSS, learned
  templates across domains and context fill do not help.

Recommended minimal change, if approved: cosine score + HMM marginals with learned transitions, one weighting rule
for all beats; keep excess fit and κ as diagnostics/abstention. Choosing calibrated vs sharp weights is a project
decision about what H means, and needs in-domain labels. A mode-aware key/quality prior needs evaluation on
minor/modal music first. These findings supersede none of experiments 1–7: experiment 5's excess-fit AUROC and
experiment 4's placebo result are reproduced on external data.

## Axis 1 bass-aware chord-inference research (2026-11-30; integrated as chord_v2 on 2026-12-01)

`docs/research/bass-aware-chord-inference/` (start with `summary.md`, then `ablation_results.md` and
`proposed_final_algorithm.md`). Code: `ml/experiments/axis1_bass_aware_inference/`. Bulky outputs are in the
Git-ignored `data/experiment_archives/axis1_bass_aware_inference/`.

**New data:**
- the controlled bass suite (20 conditions × 2 variants, Demucs-separated, exact bass ground truth);
- P2: 48 POP909 pieces with a constructed bass line, Demucs-separated.

**Consumed sets:** BS eval and P2 eval were opened once. BB-CO (the 72 Billboard CASD-overlap entries) is a
follow-up.

Findings:
- **Bass helps after temporal context.** Cosine + learned-transition HMM over 132 interpretations, with and without a
  reliability-mixed bass log-likelihood (F − D, intermediate operating point):

  | set | F − D [95% CI] | root accuracy |
  |---|---|---|
  | P2 eval | −0.011 [−0.015, −0.007] | 0.86 → 0.92 |
  | BB-CO | −0.015 [−0.020, −0.011] | 0.73 → 0.81 |
  | BS eval | +0.001, n.s. | — |

  Production is 0.085 / 0.132 on P2 / BB-CO.
- **The root preference is what helps.** Constituent-only bass scoring gives ≈ 0. Bass hurts genuine inversions and
  pulls pedals toward chords on the pedal (Paradise B♭ → F-rooted).
- **Demucs is the bass bottleneck.** Clean-stem pYIN is 0.96–0.98 everywhere. An upright bass on pedals, modal or
  one-beat changes, and a −18 dB bass, are lost into `other`; q → 0 then makes the bass neutral.
- **Extractors.**
  - pYIN (no high-pass, 30–400 Hz) is the most accurate on the bass stem and has the most usable confidence.
  - CREPE `full` is not better than `tiny`.
  - CREPE `tiny` reports confident bass on silence.
  - Low-band chroma has good pitch content but an uninformative confidence.
  - Every extractor fails on a polyphonic guitar.
- **Weights are still not probabilities:** top-interpretation ECE is 0.11–0.17. The root marginal is close to
  calibrated (ECE 0.02–0.05).
- **Vocal independence holds:** no top-chord changes from vocal leakage for any HMM method.
- **Integrated (2026-12-01):** F_pyin at the intermediate operating point (τ 0.05, p_stay 0.5, β 2, `inversion`
  table, pYIN `longest`-run q) is production chord_v2; see `docs/research/backend-finalization/`.

## Working in this repo

**Tests (132 backend + 35 frontend)**: `python -m unittest discover -s backend/tests` (pytest is not installed); `cd frontend && npm test`. Demucs and CREPE are replaced by synthetic stems (`tests/synthetic.py`, which can add a synthetic bass stem); everything else, including pYIN and the real frozen model, runs. Files: `test_axis1_chord.py` (132 interpretations and rows, known chords, weighted sums, sus root ambiguity, bass resolving it, abstention incl. all-zero and silent accompaniment, one-beat changes, chord change across silence, timing, context, diagnostics), `test_bass.py` (pYIN on low notes and octaves, harmonics, silence, empty, noise, quiet, shared tuning, stereo, sample rate; longest-run aggregation and boundaries; bass table, root vs chord tone vs non-chord, exact q = 0 neutrality, inversion and pedal characterization), `test_chord_hmm.py` (forward–backward vs brute force and a hand case, empty/single/5000-segment inputs, extreme emissions, transition normalization and rotation invariance, artifact tampering/missing/version), `test_harmonic_reference.py` (tuning units, every guard status, A440 fallback, local reference, Axis 1 abstention), `test_note_segmentation.py`, `test_axis2.py` (index, features, loading integrity, tampering, missing files, env override, research parity sample), `test_integration.py` (schema, shared ids, independence incl. bass and vocal, bass-only and missing bass, short and silent audio, header probe, a cappella, diagnostics, report prompt, API 200/400/413/415/422/503 for both artifacts, `/health`), `test_playback.py` (stem write/read/delete, id and name validation, TTL and capacity sweep, failed write, API round trip, `report=false`, analysis unchanged by `stems`, failed analysis discards stems). Model- and data-dependent tests skip if the Git-ignored files are absent.

Parity and offline checks: `ml/experiments/backend_finalization/axis1_parity.py` (needs the research references, `research_reference.py` run from revision `dcdc67e8`), `build_axis1_transitions.py --verify`, `rerun_axis2_parity.py`, `rerun_segmentation_parity.py`, `abstention_changes.py`, `bass_suite_regression.py`, `scripts/resegment_main_dataset.py validate`, `build_main_dataset.py --validate-only`, `build_axis2_ml_dataset.py --reproduce-check`, `ml/artifact_paths.py verify`. Real audio: `scripts/analyze_real_audio.py <file> [--save-stems] [--stems-dir DIR]` (default output `<stem>_final/`). Synthetic end-to-end: `scripts/run_synthetic_axis1_validation.py clean|full|compare` (runs `final_*`). There is no CI, no Docker, and `requirements.txt` is a single flat freeze covering production and ML. **Historical Axis 1 scripts under `ml/` import retired chord_v1 internals; run them from a checkout of `dcdc67e8`** (`docs/research/backend-finalization/legacy_code_removal.md`).

Conventions the code follows:
- Frozen dataclasses for inter-module payloads (`Stems`, `PitchTrack`, `HarmonicContext`, `PreprocessConfig`, `Axis2Model`); plain dicts for notes.
- Constants at module top with a comment explaining *why* that value, and what was measured. Extend that habit rather than dropping bare numbers in.
- `from __future__ import annotations` in every backend module.
- Comments explain non-obvious *why* — the sync endpoint, the frozen formulas, the guard thresholds.
- Never edit frozen research files or manifests under `ml/`; never reopen the consumed Axis 2 test split.

## Current state

Production (finalized 2026-12-01): audio probe → Demucs → corrected CENS + guard + A440 fallback + beats → CREPE → canonical segmentation → pYIN bass → chord_v2 Axis 1 (cosine + bass + learned-transition HMM over 132 interpretations) → frozen V3 Axis 2. Parity: Axis 1 matches the frozen research implementation to ≤ 1.8e-15 (transitions bitwise, pYIN exact); Axis 2 parity output identical to the 2026-11-29 record (validation MAE 12.970283420292777); segmentation bitwise on 31,803 notes. Paradise end to end: harmonic fit 0.755, context-adjusted 0.771, Axis 2 unchanged (`docs/research/backend-finalization/real_audio_validation.md`).

**Run-to-run variation (observed 2026-12-02, not investigated).** Three end-to-end runs of Paradise on this machine
(Demucs on MPS) disagree:

| run | notes | Note Choice / context-adjusted index | Pitch Precision |
|---|---|---|---|
| this session, pipeline | 288 | 0.7672 → 9 | 0.835 |
| this session, dashboard | 299 | → 9 | 0.82 |
| record above | 278 | 0.7708 | — |

So the backend is not deterministic across runs or devices, plausibly in separation (MPS) or CREPE. Pin
`DEMUCS_DEVICE=cpu` and compare two runs before relying on run-to-run comparisons.

The frontend V2 dashboard (2026-12-02, refined 2026-12-05) is described under "Frontend (V2 dashboard)". Its mappings are
provisional presentation choices.

What still stands between these numbers and trust (details in `docs/research/backend-finalization/limitations.md`):
1. **No listener data for either axis.** The Axis 1 tiers and the Axis 2 index are theory/structure-derived.
2. **Chord recognition accuracy** (exact interpretations ~0.7 on POP909 renders; pedals and inversions mislead the bass; Demucs loses difficult bass).
3. **Axis 2 on real mistuned singing is unmeasured**; the model was validated only on symbolic shifts of released vocals and has a ~10 c floor.
4. **The guard and the beat tracker** are heuristics with known blind spots (doubling accompaniment; drumless sections; tempo octave).
5. **One real recording** has been run end to end.

Recommended next steps, in order: listening review of the Paradise timestamps in `ml/experiments/backend_finalization/results/paradise_review.json` (bass-driven root changes over the F pedal; the F♯ notes that now read as clashes); real multitrack recordings with known bass lines to check pYIN's reliability q on real bass; real a cappella and quiet-accompaniment recordings for the guard; listener-verified chord labels for ~10 songs (`ml/experiments/axis1_real_chord_validation/ANNOTATING.md`); a small human-rated intonation set to replace the provisional index; beat fallback for drumless sections and mean-IBI extrapolation; a new held-out set before any further Axis 1 or Axis 2 selection (BS eval, P2 eval and the Axis 2 test split are consumed).

Deliberately not being done: octave checking (reversed by decision), a learned note-set generator for Axis 1 (no label exists, part of the target is undetermined, and feeding the vocal in leaks the answer), a high-accuracy dry-vocal mode (deferred), pedal detection / inversion correction / extra chord priors (untested), and any fallback scorer when either frozen artifact is missing.
