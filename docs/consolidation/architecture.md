> **Superseded for Axis 1 on 2026-12-01.** This is the record of the 2026-11-29 consolidated backend (Axis 1
> `chord_v1`, response schema 2.0). The current architecture, schema 3.0 and Axis 1 `chord_v2` are documented in
> `docs/research/backend-finalization/architecture.md`. Axis 2, segmentation and the guard are unchanged.

# Backend architecture after consolidation (2026-11-29)

One canonical pipeline. No method switches, no harmonic profiles, no legacy fields.

## Pipeline

`main.run_analysis(audio_path)` (CLI `python backend/main.py`, API `POST /analyze`):

| # | Step | Module / function | Notes |
|---|---|---|---|
| 0 | Load + hash-verify the Axis 2 model | `axis2_model.load_model` | Runs **before** Demucs, so a missing model fails in seconds. Cached per process. |
| 1 | Validate upload | `api.analyze` | filename, 9-suffix allowlist (415), non-empty (400), 60 MB limit enforced **while streaming** (413) |
| 2 | Separate | `separation.separate` | Demucs `htdemucs` → vocals / other / bass / drums. Undecodable audio → `ValueError` → 422 |
| 3 | Harmonic reference | `harmony.build_harmonic_context` | tuning estimate from `other`; CENS chroma of `other` with tuning converted to CQT-bin units; `accompaniment.assess_accompaniment` trust decision; A440 fallback when untrusted; beats on the drums stem |
| 4 | Vocal f0 | `preprocess.detect_pitch` | CREPE full, 20 ms, Viterbi, confidence gate 0.60, NaN = unvoiced |
| 5 | Notes | `note_segmentation.segment_notes` | canonical segmentation (the former v2 `CANONICAL_CONFIG`), targets on the step-3 tuning |
| 6 | Local reference | `harmony.local_reference_mask` | per note: accompaniment band level ≥ 0.01 × vocal within ±0.5 s |
| 7 | Axis 1 | `axis1_chord.score_chord_v1` | beat-segment chord estimation from chroma only, Table B tiers, rule band, identity spread, context rules |
| 8 | Axis 2 | `axis2_model.score_notes` | `axis2_features.extract` → RF + natural-offset HGB → dynamic gate → predicted signed deviation |
| 9 | Response | `main.analyze_stems` | two independently aggregated axes, diagnostics, per-note records, timelines; `json_safe` (no NaN/Inf) |
| 10 | Report (optional) | `reporting.generate_report` | Gemini, numeric fields only; off in every diagnostic script |

Demucs and CREPE run once. Both axes read the same `notes` list. Order is set by dependencies:
tuning (step 3) must exist before note targets (step 5); the local reference (6) needs notes.

**The only coupling between the axes** is the tuning reference: it is estimated from the
accompaniment and sets the note targets, so it shifts every raw cents value and therefore the
Axis 2 inputs. Everything else is separate: Axis 1 never reads cents, Axis 2 never reads chroma or
chords. `tests/test_integration.py::test_axes_are_independent` pins the tuning and verifies that
changing the chords leaves Axis 2 bit-identical, and that moving the vocal leaves every Axis 1 note
score unchanged. There is no combined score anywhere.

## Modules

```
backend/
  main.py                pipeline (run_analysis, analyze_stems), response schema, json_safe, CLI
  api.py                 FastAPI: POST /analyze (file, diagnostics), GET /health; loads the model at startup
  separation.py          Demucs -> Stems(vocals, other, bass, percussive)
  harmony.py             tuning, tuning-corrected CENS of `other`, trust decision + A440 fallback, beats,
                         local_reference_mask. Measures only; no scoring.
  accompaniment.py       accompaniment-presence guard (band level + chord evidence), per-note local level
  preprocess.py          CREPE f0 + voicing mask + coverage
  note_segmentation.py   canonical segmentation + shared pitch helpers (_core_slice, cents_diff, ...)
  axis1_chord.py         Axis 1: chord evidence, tiers, uncertainty, context, chord timeline, beat/tuning diagnostics
  axis2_features.py      exact port of the frozen Axis 2 feature code (24 RF, 71 natural, 20 gate)
  axis2_model.py         hash-verified cached loading, frozen inference, per-note and song-level Axis 2
  axis2_model_config.json  artifact hashes, versions, frozen hyperparameters, training ranges, index definition
  reporting.py           numeric-only Gemini prompt + graceful failure
  tests/                 82 unittest tests (see summary.md)
```

Nothing in `backend/` imports from `ml/` or reads experiment files. The model files are runtime
data (`data/models/axis2_v3/` or `AXIS2_MODEL_DIR`).

## Note record (production)

`segment_notes` returns plain dicts in time order:

| field | meaning |
|---|---|
| `note_id` | position in time order; shared by both axes and the response (`notes[i].id`) |
| `start`, `end` | first / last voiced frame time (s) |
| `duration_s` | `end - start` — note span. **The Axis 2 training feature and the Axis 1 weight** (unchanged semantics) |
| `voiced_duration_s` | `n_voiced_frames × hop` (20 ms) — voiced time inside the note; can exceed the span by one hop |
| `target_note`, `pitch_class`, `note_name` | rounded core-median semitone on the tuning-corrected grid |
| `n_voiced_frames` | voiced frames in the note |
| `median_cents`, `core_median_cents` | full / core (middle 60%) median cents from the target |
| `frame_indices`, `frame_times`, `f0_hz`, `cents`, `confidence` | per-frame contour (numpy; not serialized in normal responses) |

These are exactly the arrays the feature store's `notes.npz` holds; the canonical segmentation
reproduces all 63 stored songs bit for bit (`segmentation_parity.json`).

## Response schema (`schema_version` "2.0")

```
{
  "schema_version": "2.0",
  "axis1": { method, method_version, status, unscored_reason,
             harmonic_fit_index,            # primary: instantaneous expected tier, 0-1 ordinal
             context_adjusted_index,        # separate: with PASSING/NEIGHBOR/SUSPENSION/ANTICIPATION lifts
             rule_uncertainty_band,         # [lo, hi] over contested Table-B cells
             chord_identity_uncertainty: {mean_spread, note_time_share_spread_ge_1_3},
             evidence_distribution: {note_time_share_by_status, song_time_share_by_status},
             tier_distribution, notes_total, notes_scored, notes_without_local_reference,
             scored_note_coverage, context_rules, notes_context_lifted,
             weighting_check: {index_note_span_weighted, index_voiced_duration_weighted, ...},
             interpretation },
  "axis2": { status, model_version, notes_total, notes_scored, scored_note_coverage,
             mean_absolute_predicted_deviation_cents,   # primary, note-span-duration weighted
             median_absolute_predicted_deviation_cents, mean_signed_predicted_deviation_cents,
             deviation_distribution, intonation_index (provisional), intonation_index_status,
             intonation_index_definition, raw_target_deviation (a different measurement),
             model_reference, mean_gate_weight_rf, applicability_warnings, notes_with_applicability_flags },
  "audio_diagnostics": { voiced_coverage, tempo_bpm, tuning_offset_cents, tuning_estimate_cents,
             tuning_source, chroma_version, accompaniment{status, trusted, reason, level_ratio_band,
             chord_evidence_share, local_low_level_share, thresholds, limitations},
             beats{...}, tuning_grid{...}, notes_detected, notes_without_local_harmonic_reference,
             note_span_total_s, voiced_note_total_s },
  "notes": [ { id, start_s, end_s, duration_s, voiced_duration_s, n_voiced_frames, target_midi,
               pitch_name, pitch_class, raw_core_deviation_cents, raw_median_deviation_cents,
               axis1: {scored, harmonic_fit, evidence_status, reason_code, rule_band,
                       chord_identity_spread, context_rule, context_adjusted, dominant_chord,
                       beat_extrapolated_share, local_harmonic_reference, local_accompaniment_level},
               axis2: {scored, predicted_deviation_cents, predicted_abs_deviation_cents,
                       intonation_index, applicability_flags} } ],
  "visualizations": { intonation_timeline: [[t, |pred| cents | null]...],
                      harmonic_fit_timeline: [[t, H | null]...], units },
  "report": str | null,
  "diagnostics": {...}   # only with diagnostics=true: axis1_config, axis1_segments,
                         # axis1_note_hypotheses (top-3 chords per note), chord_timeline,
                         # axis2 {feature_names, per_note: rf/natural/gate + 24 + 71 features}
}
```

`null` always means "not measured" (no trusted accompaniment, abstention, unscorable note), never
zero. Every response passes `json.dumps(..., allow_nan=False)`.

The chart and the headline now read the same values: the timeline plots each note's unsmoothed
predicted |deviation| and the summary aggregates the same per-note numbers (the old
smoothed-chart vs unsmoothed-metric inconsistency is gone with the smoothing).

## Error contract

| condition | API |
|---|---|
| missing filename / empty file | 400 |
| unsupported suffix | 415 |
| > 60 MB (checked while streaming) | 413 |
| undecodable audio, no sung notes | 422 with message |
| Axis 2 model missing / hash mismatch / wrong sklearn | 503 (`/health` reports `degraded` + reason) |
| anything else | 500, detail server-side |

## Deployment requirements

- Python deps from `requirements.txt`; **scikit-learn must be exactly 1.7.1** (the pickled
  estimators); torch 2.13.0 recorded.
- The three model files, verified against `backend/axis2_model_config.json`, in
  `data/models/axis2_v3/` or a directory named by `AXIS2_MODEL_DIR`. A Git clone has none of them.
- Optional `GEMINI_API_KEY`.
- One request occupies one threadpool worker for ~1–2 min on Apple silicon (Paradise: 82 s); there is
  no job queue.
