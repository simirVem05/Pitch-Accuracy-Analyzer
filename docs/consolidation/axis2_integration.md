# Axis 2 integration: the frozen V3 model in production

The handcrafted Phase A curve (`scoring.intonation_score_from_cents`) is deleted. Production Axis 2
is the frozen V3 model; there is no fallback scorer. If the model cannot be loaded, the analysis
fails explicitly (API 503).

## What is loaded

| role | file | SHA-256 (verified before deserialization) |
|---|---|---|
| RF, 50 trees, 24 features | `selected_rf_model.joblib` | `eeb77c5b…c134e0` |
| natural-offset HGB, 71 features | `natural_offset_model.joblib` | `fffb5419…f34f71` |
| dynamic gate, 481 parameters | `selected_dynamic_gate.pt` | `08ab42c3…6ab6d` |

Full hashes, byte sizes, the frozen hyperparameters and feature counts are in
`backend/axis2_model_config.json`, copied from `ml/artifact_relocation_manifest.json`,
`selected_rf_config.json`, `dynamic_gate_config.json` and the natural-offset selection record. None
of the weights were changed, retrained or re-selected.

`axis2_model.load_model()`:
1. resolves the directory: `AXIS2_MODEL_DIR`, else `<repo>/data/models/axis2_v3`;
2. hashes each file and refuses to open a mismatch (the `.joblib` files are pickle);
3. requires scikit-learn **1.7.1** exactly (recorded torch 2.13.0);
4. loads RF and HGB with joblib; checks class, the frozen hyperparameters, `n_features_in_`, and the 50 estimators; sets RF `n_jobs=1` (as in the sealed-test run);
5. loads the gate with `torch.load(weights_only=True)` into a module with the identical layout (`Linear(20,16) → GELU → Linear(16,8) → GELU → Linear(8,1) → sigmoid`, float64), checks the checkpoint's feature order and 481 parameters;
6. caches the result for the process. `api.py` loads it at startup and reports failures on `/health`.

## Features (exact port, `backend/axis2_features.py`)

| block | source of the training definition | count |
|---|---|---|
| RF | `ml/baselines/ridge_baseline.py: extract_features` | 24 |
| natural contour (groups A–F, centered on the note's core median, rounded to 1e-9 ¢) | `natural_offset_feature_experiment.contour_features` | 61 |
| natural context (group G: prev/next interval in target MIDI, neighbour duration, gaps, has_*) | `natural_offset_feature_experiment.context_features` | 10 |
| gate inputs (8 prediction features + 12 metadata copied from natural columns) | `dynamic_hybrid.gate_inputs`, RF in the former "ridge" slot | 20 |

Inference: `rf = RF(X_rf)`; `natural = core − HGB(X_nat)`; `w = gate((G − μ)/σ)` with μ, σ from the
checkpoint; `shift = w·rf + (1 − w)·natural`.

### Availability audit of every input at inference time

| input | available from one upload? | notes |
|---|---|---|
| per-frame cents | yes | `cents_diff(f0, midi_to_hz(target, tuning))`, identical to the feature store's `contour_cents_deviation` |
| per-frame CREPE confidence | yes | the same CREPE call; continuous, never a filter |
| `duration_s` | yes | note span, identical definition |
| `target_midi` | yes | rounded core median |
| group G context | **yes, no leakage** | the training code reads the neighbours' *target MIDI and timing* from the same song's canonical notes, never their cents or any clean reference; at inference these come from the upload's own segmentation, over all notes (as in training) |
| observed core median | yes | from the note's own contour |

No feature needs a clean reference of the uploaded performance, and none reads the unknown target.
No integration blocker was found.

What the training data had that inference cannot guarantee (not leakage, distribution shift):
- training notes were always measured against a **trusted accompaniment tuning**; without one the
  backend uses A440 and adds the warning `TUNING_FALLBACK_A440`;
- training pitches spanned MIDI 41–85, durations 0.04–15.16 s, 3–759 frames (train split clean
  notes); notes outside get `*_OUTSIDE_TRAINING_RANGE` flags (stored as exact float bounds);
- training vocals were released studio recordings separated by Demucs; amateur recordings, other
  separators or very different production are unvalidated.

## Parity (`ml/experiments/backend_consolidation/axis2_parity.py` → `axis2_parity.json`)

Validation split only (18,700 examples, 7 songs). The consumed test split was never opened: test
rows are never featurized and the script raises if a test song file is touched (`test_songs_opened: 0`).

| check | result |
|---|---|
| feature names and order (24 / 71 / 20) | identical |
| all 24 RF features | **bitwise identical** |
| all 71 natural features (incl. the 10 context features) | **bitwise identical** |
| observed core medians, gate inputs | bitwise identical (max diff 0.0) |
| RF, natural, gate weight, final prediction vs the frozen inference formula run live | max abs diff **0.0** |
| same four vs the archived validation CSV written at model selection (6 decimals) | max abs diff ≤ 5.0e-7 (the CSV rounding) |
| validation MAE / RMSE | **12.970283420292777 / 16.790947367334056 — identical to the stored selection record** |

**Live path** (validation songs + 5 train songs): the stored full CREPE track → production
`segment_notes` → `axis2_features.extract`, compared with the frozen featurization of the same
songs' clean examples: 12/12 songs, every note, RF and natural features **bitwise identical**. This
checks the runtime construction from a pitch track, not just the formula on stored rows. What it does
not cover is Demucs and CREPE themselves (run, not mocked, on Paradise and the synthetic set).

`tests/test_axis2.py` repeats a ~190-example sample of the parity check on every test run (skipped
if the research data are absent), plus loading integrity, tampering, missing files and the env override.

## What the output is

The model predicts the constant shift that was added to a released vocal's note. On a new
recording, `predicted_deviation_cents` estimates how far the note's pitch center sits from where a
reference-quality rendition would put it, having learned which contour shapes occur at zero shift
in released vocals (scoops, vibrato, expressive intervals). It is **not** the raw deviation from the
12-TET target (`raw_core_deviation_cents`), which is also returned: on Paradise the two correlate at
0.87, and the model's slope against the raw value is 0.60.

Known properties that bound the interpretation (validation split, so not the consumed test):
- unmodified released vocals read **10.44 ¢** mean / **8.37 ¢** median |prediction|: the model's floor;
- large shifts are under-predicted (validation slope 0.61);
- the corruption was symbolic (constant shift of the saved contour), so the model has never seen real
  off-pitch singing, real pitch-shift artefacts, or timing/vibrato errors.

## Song-level outputs

Primary measurements (all reported):
- per note: `predicted_deviation_cents` (signed), `predicted_abs_deviation_cents`;
- song: note-span-duration-weighted mean |prediction|, unweighted median |prediction|,
  duration-weighted mean signed prediction, |prediction| percentiles, note-time share in
  ≤10 / 10–25 / 25–50 / >50 ¢, scored-note coverage, mean gate weight, applicability warnings.

### Provisional intonation index

`index = 1 − min(|prediction|, 50) / 50` per note; song = note-span-duration-weighted mean.
Status `PROVISIONAL_UNCALIBRATED`.

Why this mapping and not another:
- monotonic, smaller deviation → higher index, explicit;
- both anchors are structural, not fitted: 0 ¢ and 50 ¢. 50 ¢ is half a semitone, where the
  nearest-semitone target becomes ambiguous, and it is the upper edge of the model's training
  shifts (5–50 ¢). Beyond it the model has no training signal;
- linear in between because no data exist to justify any curvature (no listener labels);
- not tuned on Paradise or on any song; the test split was not used; the 10.8 ¢ test MAE is a model
  error figure and was not used as a perceptual calibration.

What it is not: a percentage of correct notes, a perceptual score, or comparable to the deleted
Phase A score (that curve mapped raw cents with hand-set knees at 25/45 ¢). Because of the model
floor, a rendition that matches the reference exactly reads about 0.79–0.83, not 1.0. The frontend
shows the mean |prediction| in cents as the primary number and the index only as "provisional index".

## Remaining Axis 2 work

- a perceptual mapping needs human ratings; until then the index stays provisional;
- the model's behaviour on genuinely mistuned singing is unmeasured (no real-error labels);
- any further model selection needs a new held-out set (the original test split is consumed).
