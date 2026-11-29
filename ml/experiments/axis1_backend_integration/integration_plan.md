# Axis 1 provisional backend integration — plan (as built)

**Goal.** Make the selected chord-based Axis 1 runnable inside the production backend as an **experimental, opt-in** method (`chord_v1`). Legacy remains the default and is unchanged. Nothing is switched over.

## Scope

| In | Out (deliberately) |
|---|---|
| a new self-contained module `backend/axis1_chord.py` | the frontend |
| an opt-in switch in `run_backend`, the CLI and `POST /analyze` | Axis 2, its models and its data |
| an extra experimental section in the report prompt, `chord_v1` mode only | the feature store; historical experiment code |
| unit, integration and API tests (`backend/tests/`) | switching production to v2 segmentation |
| parity against the frozen experiment code; a 63-song end-to-end run on saved features | any DSP change to beat tracking or tuning (diagnostics only, see `reliability_audit.md`) |

## Files

| File | Change |
|---|---|
| `backend/axis1_chord.py` | **new** (numpy only). Vocabulary, Table B, C bands, beat segments, excess-fit evidence, chord weights, note aggregation, context D, diagnostics, JSON-safe output |
| `backend/main.py` | `run_backend(..., axis1_method="legacy", axis1_debug=False)`, `AXIS1_METHODS`, `validate_axis1_method`, `build_report_prompt` (legacy prompt verbatim, plus an experimental section only in `chord_v1` mode), argparse CLI with `--axis1-method` / `--axis1-debug`. The `sys` import was removed (no longer used) |
| `backend/api.py` | optional multipart form field `axis1_method` (default `legacy`; 400 on an unknown value) |
| `backend/tests/` | **new**: `synthetic.py` (synthetic stems / pitch track), `test_axis1_chord.py` (32 unit tests), `test_integration.py` (12 integration/API tests) |
| `ml/experiments/axis1_backend_integration/` | **new**: `parity_check.py`, `verify_legacy_unchanged.py`, `reliability_audit.py`, `beat_synthetic_check.py`, result JSON files, these docs |
| `data/experiment_archives/axis1_backend_integration/` | Git-ignored: per-note CSV (31,803 rows), per-song JSON files |
| `CLAUDE.md` | integration entry |

**Not modified:** `harmony.py`, `note_segmentation*.py`, `scoring.py`, `preprocess.py`, `separation.py`, `evaluate.py`, the frontend, `scripts/`, `data/main_data/`, all earlier `ml/` directories.

## Data flow in `chord_v1` mode

```
separate → build_harmonic_context → detect_pitch → segment_notes (v1, unchanged)
         → score_key_compliance (legacy, unchanged) → score_intonation (unchanged)
         → build_graph_points → compute_metrics (unchanged)
         → score_chord_v1_from_context(segments, context)      ← new, read-only on both inputs
              uses ctx.salience (CENS), frame_times, beat_times, tempo, tuning, has_accompaniment
              uses each segment's start, end, target_note / pitch_class, core_median_cents (diagnostic only)
         → metrics["axis1_method"] = "chord_v1"; metrics["axis1_chord_v1"] = {...}
```

The chord distribution is estimated from the accompaniment chroma alone. The vocal's pitch class is read only after the chord vector exists (verified by a unit test: different sung notes give identical per-pitch-class vectors). Segments are not mutated, so Axis 2, the graph and every legacy field are computed exactly as before.

## Architectural choices

- **A port, not an import.** Production must not depend on `ml/` scripts. The module re-implements the frozen pipeline, and `parity_check.py` runs the original experiment functions side by side. All 63 songs match **bit for bit** (`parity_results.md`).
- **Hard-coded tables with provenance.** Table B and the C bands are literal tables copied from `compat_rules.B_IDX` / `BAND`. Import-time assertions check that chord tones are T1 and that every B cell lies inside its band. Parity checks equality with the experiment tables.
- **Additive response.** Legacy keys and values are untouched; `chord_v1` only adds keys. `verify_legacy_unchanged.py` shows legacy-mode output (metrics, graph, report, prompt, API body) is byte-identical to `HEAD`.
- **Segmentation.** It accepts the production segment schema, so it runs on v1 (production) or v2 notes. Production stays on v1. The v1/v2 comparison is in `parity_results.md`.

## One port fix

Experiment 3's `note_weights` indexed past the last segment for a note starting after the final chroma edge. The port clamps the start segment, so such a note falls back to its nearest segment at weight 1e-6, as zero-length notes already did. No saved note triggers this, so parity is unaffected. A unit test covers it.
