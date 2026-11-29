# Cleanup report

Pre-consolidation revision: **`6f15b546`** ("axis 1 backend testing w synthetic audio"). Everything
removed here is recoverable from it. Nothing is committed yet.

## Files

| change | file | why |
|---|---|---|
| deleted | `backend/scoring.py` | Phase A handcrafted intonation curve, `SCORE_FLOOR`, smoothed chart points |
| deleted | `backend/evaluate.py` | label-free harness for the retired chroma-rank scorer (transposition / perturbation / bleed), `/tmp` stem cache |
| deleted | `backend/note_segmentation_v2.py` | folded into `note_segmentation.py` (only the canonical path kept) |
| rewritten | `backend/note_segmentation.py` | canonical segmentation + shared helpers; V1 public algorithm removed |
| rewritten | `backend/harmony.py` | measurement only; no scoring, no profiles |
| rewritten | `backend/main.py` | one pipeline, new schema, CLI |
| rewritten | `backend/api.py` | new response model, `diagnostics` flag, 503 on missing model, streaming size limit |
| added | `backend/axis2_features.py`, `backend/axis2_model.py`, `backend/axis2_model_config.json` | frozen Axis 2 integration |
| added | `backend/reporting.py` | Gemini prompt for the two-axis system (replaces the prompt code in `main.py`) |
| edited | `backend/axis1_chord.py` | docstring/interpretation (no longer "opt-in"), per-note `dominant_chord`, `chord_timeline()` (moved from the diagnostic script), `score_chord_v1_from_context` wrapper removed. **Algorithm unchanged** (parity below) |
| edited | `backend/separation.py` | `Stems.harmony` (other+bass, used only by the bleed test) and `HARMONY_STEMS` removed; undecodable audio → `ValueError`; unused import |
| edited | `backend/preprocess.py` | unused import only |
| unchanged | `backend/accompaniment.py` | the v2 guard, now the only guard |
| rewritten | `backend/tests/test_integration.py`, `test_harmonic_reference.py` | legacy/byte-identity/profile tests replaced |
| updated | `backend/tests/synthetic.py` | stub hooks for the new pipeline; adjustable accompaniment level, chords, vocal cents |
| added | `backend/tests/test_note_segmentation.py`, `test_axis2.py` | |
| renamed + rewritten | `scripts/analyze_real_audio_chord_v1.py` → `scripts/analyze_real_audio.py` | canonical pipeline, `--stems-dir` replay, notes/feature diagnostics |
| edited | `scripts/build_main_dataset.py` | canonical harmony + segmentation; writes **schema 3**; `--harmonic-profile` removed; default output `data/main_data_schema3` (never the schema-2 store) |
| edited | `scripts/main_data_io.py` | accepts and validates schema 3 |
| edited | `scripts/resegment_main_dataset.py` | uses canonical segmentation; `--segmentation v1`, `compare-v1` and V1 re-derivation in `validate` removed |
| edited | `scripts/run_synthetic_axis1_validation.py` | canonical pipeline; new run dirs `runs/consolidated_*`; legacy runs, `--profile`, the tuning-units diagnostic removed |
| edited | `frontend/src/App.jsx`, `components/MetricsPanel.jsx`, `components/PerformanceChart.jsx` | bind to `axis1` / `axis2` / `audio_diagnostics` / `visualizations` |
| edited | `requirements.txt` | `google-genai` removed (never imported, required by nothing) |
| added | `ml/experiments/backend_consolidation/` | segmentation, Axis 1 and Axis 2 parity scripts + results, Paradise analysis script, synthetic results |
| added | `docs/consolidation/` | these reports |
| rewritten | `README.md`, active sections of `CLAUDE.md` | |

## Functions, constants, modes removed

- **Axis 1 legacy scorer** (`harmony.py`): `score_key_compliance`, `_rank_to_compliance`, `_to_rank`,
  global/local rank support, `RANK_LOW`, `RANK_HIGH`, `GLOBAL_WEIGHT`, `DEFAULT_SLACK_S`, beat-slack
  windows; `HarmonicContext.rank / global_profile / global_rank / slack_s / profile`.
- **Historical harmonic profile**: `PROFILE_V2`, `PROFILE_HISTORICAL`, `HARMONIC_PROFILES`, the
  per-profile `CHROMA_VERSION` map, the historical build path (tuning passed to CENS in semitones —
  the ⅓-correction bug — and the full-band RMS guard `MIN_HARMONY_TO_VOCAL_RMS = 0.04`),
  `profile=` / `harmonic_profile=` arguments, `--harmonic-profile` everywhere.
- **`apply_local_reference`** (mutated legacy fields) → `local_reference_mask` (returns mask + levels).
- **Method switch**: `AXIS1_LEGACY`, `AXIS1_METHODS`, `validate_axis1_method`, `axis1_method` (CLI, API
  form field, `run_backend` kwarg), `--axis1-debug` (replaced by `--diagnostics` / `diagnostics=true`).
- **Legacy metrics/aggregation**: `compute_metrics`, `_duration_weighted_mean`,
  `harmonic_reference_metrics`, `run_backend` (→ `run_analysis`), `_to_jsonable` (→ `json_safe`),
  response keys `metrics`, `graph_points`, `key_compliance`, `intonation_accuracy`,
  `median_cents_deviation`, `notes_scored_for_key`, `has_accompaniment`, `harmonic_reference`,
  `axis1_method`, `axis1_chord_v1`.
- **Phase A**: `intonation_score_from_cents`, `score_intonation`, `SCORE_FLOOR`, `_deviation_cents`,
  `SMOOTHING_HALF_WINDOW_S` and the chart median smoothing.
- **Old prompts**: `build_gemini_prompt`, `_chord_v1_prompt_section`, `build_report_prompt` and its
  string patching.
- **V1 segmentation** (public): `segment_notes_with_frame_indices`, `NoteSeg`, `_finalize_segment`.
- **Unused V2 sweep machinery**: `SegmentationV2Config`, `CANONICAL_CONFIG` object, the `sustained`
  and `gap_v1_sustained` modes, `center_window` gap context, `modal` target estimator,
  `_robust_center`, `_has_stable_run`, the sustained-departure path, `segment_notes_v2*`.
- **Wrappers / dead code**: `axis1_chord.score_chord_v1_from_context`, `Stems.harmony`, the
  synthetic runner's `corrected_units_chords`, `evaluate.py` entirely.
- **Tests that only preserved legacy behaviour**: legacy-vs-chord_v1 byte identity, `legacy` default,
  historical-profile chroma, historical guard, `V2_KEYS` contract tests.

## Kept although it looks old, and why

| item | why it stays |
|---|---|
| V1's semitone-commit loop, now private `note_segmentation._semitone_commit_pieces` (plus `DRIFT_CENTS`, `TRIGGER_FRAMES`) | the canonical configuration is `mode="gap_v1"`: hard gaps and the short-gap rule first, **then V1's commit inside each piece**. Removing it would change every note the Axis 2 model was trained on. The V1 *algorithm as a segmenter* is gone; its commit rule is one step of V2. |
| `_core_slice`, `hz_to_midi_float`, `midi_to_hz`, `cents_diff`, `CORE_TRIM_FRACTION`, `MIN_VOICED_FOR_CORE` in `note_segmentation.py` | shared by the canonical segmentation, `axis2_features`, the feature-store tooling and the frozen Axis 2 research code (which imports `_core_slice` from this module name) |
| `scripts/resegment_main_dataset.py` `backup` / `promote` / `validate` | they operate on the live schema-2 store and still pass; only the V1 parts were removed |
| schema 1 in `main_data_io.KNOWN_SCHEMA_VERSIONS` | `data/backups/main_data_v1_20261014/` and the `metadata_v1.json` sidecars are schema 1 |
| `axis1_chord` beat / tuning diagnostics | reported in `audio_diagnostics` |
| frontend `/api` proxy in `vite.config.js` | dead config, but outside the backend and outside "minimal frontend changes" |
| `backend/outputs/metrics.json` (Git-ignored) | an old local CLI output in the legacy format; data, not code; left for you to delete |

## Historical research that no longer runs against the working tree

None of these files were edited (frozen records and hashes are intact). Each reproduces at
`git checkout 6f15b546`:

| script | needs |
|---|---|
| `ml/audits/axis2_segmentation_tail/segmentation_tail_audit.py` | V1 `segment_notes_with_frame_indices` |
| `ml/audits/axis2_segmentation_v2/evaluate_segmentation_v2.py`, `synthetic_checks.py` | `note_segmentation_v2` (sweep configs) and V1 |
| `ml/experiments/axis1_backend_integration/parity_check.py`, `verify_legacy_unchanged.py` | legacy scorer, `run_backend`, profiles |
| `ml/experiments/axis1_chroma_evaluation/axis1_chroma_evaluation.py` | `RANK_*`, `GLOBAL_WEIGHT`, `score_key_compliance` |
| `ml/experiments/axis1_chord_compatibility/axis1_chord_compatibility.py` | `RANK_*`, `_to_rank`, `DEFAULT_SLACK_S` |
| `ml/experiments/axis1_tuning_and_accompaniment_fix/tuning_sweep.py` | `profile=` argument |
| `ml/experiments/axis1_synthetic_audio_validation/repro_tuning_units.py` | runs, but now shows the *fixed* chroma (it demonstrated the bug in the old `build_harmonic_context`) |

The frozen Axis 2 scripts (`ridge_baseline.py`, the natural-offset experiment, `dynamic_hybrid.py`,
`frozen_experts.py`) still import and run: they only need `_core_slice`, whose behaviour is unchanged
(bitwise feature parity). **One recorded hash is now stale by design:**
`ml/experiments/axis2_v3_final_test/final_model_manifest_{before,after}_test.json` record the SHA-256 of
`backend/note_segmentation.py` as it was at evaluation time. The file was rewritten as requested, so its
hash differs; the manifests themselves were not touched, the model artifacts' hashes still match (28/28
`ml/artifact_paths.py verify`), and `final_test_evaluation.py` refuses to run anyway (`TEST_OPENED`).

## Parity evidence for what was kept

| check | script → result file | result |
|---|---|---|
| canonical segmentation vs stored schema-2 notes, 63 songs, 31,803 notes, every scalar and contour array | `segmentation_parity.py` → `segmentation_parity.json` | bitwise identical |
| same, via the feature-store tool (`resegment_main_dataset.py stage` into /tmp) | content hashes vs stored metadata | 63/63 identical |
| `resegment_main_dataset.py validate` on the live store | — | all checks pass |
| Axis 1 `score_chord_v1` vs the `6f15b546` version, 63 songs × {no mask, random 10% local-reference mask}, every summary and per-note field | `axis1_parity.py` → `axis1_parity.json` | 126/126 identical (only the new `dominant_chord` field and the `interpretation` text differ) |
| Axis 2 features and inference vs the frozen research code | `axis2_parity.py` → `axis2_parity.json` | see `axis2_integration.md` |
