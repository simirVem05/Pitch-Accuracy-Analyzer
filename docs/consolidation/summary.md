# Backend consolidation — summary (2026-11-29)

Pre-consolidation revision `6f15b546`. Nothing committed.

| document | contents |
|---|---|
| `architecture.md` | the canonical pipeline, modules, note record, response schema, error contract, deployment |
| `cleanup_report.md` | every file, function, constant, mode and dependency removed; what was kept and why; historical scripts that now need `6f15b546` |
| `axis2_integration.md` | model loading, feature port, input-availability audit, parity, output meaning, provisional index |
| `audio_pipeline_validation.md` | Demucs / CREPE / segmentation / chroma / beats / chords on Paradise and the 27 synthetic recordings |
| `paradise_results.md` | Paradise through the consolidated pipeline vs the previous run; F♯ notes; chord hypotheses; model predictions |

## What changed

- **One pipeline**: Demucs → tuning + corrected CENS of `other` + accompaniment guard + A440 fallback + beats → CREPE → canonical segmentation → chord-based Axis 1 → frozen V3 Axis 2. No method switch, no harmonic profile, no legacy fields.
- **Removed**: the chroma-rank Axis 1 (`score_key_compliance`, `RANK_LOW/HIGH`, `GLOBAL_WEIGHT`, slack windows), the historical profile (semitone tuning bug, RMS guard), V1 as a segmenter, the unused V2 sweep modes, Phase A (`scoring.py`), `evaluate.py`, legacy metrics/prompt/CLI/API fields, `Stems.harmony`, the `score_chord_v1_from_context` wrapper, `google-genai`.
- **Added**: `axis2_features.py` (exact feature port), `axis2_model.py` + `axis2_model_config.json` (hash-verified cached loading, frozen inference, aggregation), `reporting.py`, two new test files, the parity scripts, `scripts/analyze_real_audio.py`.
- **Kept on purpose**: V1's semitone-commit loop as a private step of the canonical V2 configuration (`mode="gap_v1"` uses it; removing it would change every training note).

## Verification

| check | result |
|---|---|
| unit/integration tests (`python -m unittest discover -s backend/tests`) | **82 run, 82 passed**, 0 skipped |
| frontend `eslint src`, `vite build` | clean / builds |
| canonical segmentation vs the 63-song store (31,803 notes) | **bitwise identical**; `resegment_main_dataset.py stage` content hashes 63/63 identical; `validate` passes |
| Axis 1 vs pre-consolidation code, 126 cases | **identical** (except the new `dominant_chord` field and interpretation text) |
| Axis 2 features (24 + 71) vs frozen research code, 18,700 validation examples | **bitwise identical** |
| Axis 2 expert / gate / final predictions vs frozen formula | identical (max diff 0.0); ≤ 5e-7 vs archived 6-decimal CSV |
| validation MAE through the runtime path | **12.970283420292777** (stored: identical) |
| live path pitch track → notes → features, 12 non-test songs | bitwise identical |
| sealed test split | never opened |
| model artifacts | 28/28 `ml/artifact_paths.py verify` |
| synthetic rerun, 27 recordings × clean/full | chords, beats, guard identical to before; 0 guard errors; recall/precision changes explained |
| Paradise, real Demucs + CREPE + model | ran; replay on previous stems identical |

## Paradise in one table

| | previous | consolidated |
|---|---|---|
| notes | 238 | 278 |
| note span / voiced in notes | 144.1 s / 88.5 s | 88.6 s / 88.0 s |
| harmonic-fit index | 0.694 | 0.748 |
| context-adjusted | 0.700 | 0.761 |
| rule band | 0.587–0.746 | 0.618–0.786 |
| note time CHORD / LOW | 21% / 79% | 16% / 84% |
| Axis 2 mean / median \|predicted deviation\| | — | 12.1 c / 10.4 c |
| Axis 2 provisional index | — | 0.757 |
| raw median \|core\| (different measurement) | 14.6 c | 15.8 c |

The Axis 1 rise is a weighting effect: V1 spans held 55.6 s of silence; unweighted note scores are unchanged
(0.619 → 0.615). The F♯ material is the same ~8 s of confidently pitched singing, now without the silence V1
attached to it; whether it is deliberate is a listening question.

## What still prevents trusting the scores

1. **No listener data** for either axis: Axis 1 tiers are music theory; the Axis 2 index is a provisional linear map.
2. **Chord recognition**: 34% exact / 80% root on crowd labels; power chords where triads sound (Paradise's most frequent chord is F5); 84% of Paradise's note time rests on low-evidence chord weights.
3. **Axis 2 is validated only on symbolic shifts of released vocals**: never on real mistuned singing; ~10 c floor; large deviations under-predicted.
4. **Coverage**: 40.6% of Paradise's frames are tracked; the rest is unscored.
5. **Heuristic guard and beat tracker** with known blind spots (melody-doubling accompaniment is scored against the melody; drumless sections; tempo octave); a cappella in a non-A440 key is measured against A440.
6. **One real recording.**

## Recommended next

1. Listen-through of the Paradise F♯ notes, the near-silent voiced frames, and a few low-evidence passages.
2. Decide on F5-vs-Fm: whether to keep the power-chord policy (both thirds T2) when the third is merely quiet in `other`.
3. Real a cappella and quiet-accompaniment recordings for the guard.
4. Listener-verified chord labels for ~10 songs before recalibrating γ or the tiers.
5. A small human-rated intonation set to replace the provisional index.
6. Inspect the remaining segmentation boundary changes (short-gap splits, absorbed onsets).
7. A new held-out set before any further Axis 2 model selection.
