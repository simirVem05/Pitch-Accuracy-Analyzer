# Legacy production code removed

**Pre-migration revision: `dcdc67e8`** ("bass tone research", the last commit with chord_v1 in production). Every
removed function is recoverable with `git show dcdc67e8:backend/axis1_chord.py`.

## Removed from the active backend

| removed | was | replaced by |
|---|---|---|
| `axis1_chord.score_chord_v1` | Axis 1 entry point (Pearson excess-fit weights) | `axis1_chord.score_harmonic_fit` (chord_v2) |
| `axis1_chord.segment_state`, `SegmentState` | per-segment Pearson fit, γ gate, status, weights | `chord_hmm.infer`, `ChordInference` |
| γ-gated excess-fit weight calculation (`W = max(c, 0)` normalized in `CHORD` beats) | chord weights | cosine + bass + forward–backward marginals |
| low-evidence softmax branch, `TAU = 0.02` | weights in `LOW_EVIDENCE` beats | none (one weighting rule for every beat) |
| `STATUS_CHORD`, `STATUS_LOW` (`CHORD` / `LOW_EVIDENCE`) | per-note and per-song evidence statuses | `reference_status` ∈ {SCORED, INSUFFICIENT, NO_HARMONIC_REFERENCE}; continuous diagnostics |
| `axis1_chord.segment_compatibility` | set-level H, rule band and spread from `VOCAB.tiers / band_lo / band_hi / interp_points` | interpretation-level H, band and spread in `chord_hmm.infer` |
| `ChordVocabulary.tiers`, `band_lo`, `band_hi`, `interp_points` | merged-set compatibility averages | each interpretation's own Table B row (`chord_vocabulary.ROWS / BAND_LO / BAND_HI`) |
| `axis1_chord.chord_timeline` (Pearson / excess-fit top-3 per beat) | diagnostic timeline | `axis1_chord.chord_timeline` over interpretations, also in the normal response (`visualizations.chord_timeline`) |
| `_dominant_chord` (set name and weight) | per-note dominant chord | top interpretation with root, quality, weight, root weight, bass |
| `accompaniment.chord_evidence_share` importing `axis1_chord.segment_state` | guard chord criterion | `chord_evidence.chord_evidence_share` (same definition, no dependency on any weighting code) |
| response `axis1.evidence_distribution` (note and song time by CHORD / LOW / INSUFF) | evidence summary | `axis1.harmonic_reference_coverage`, `mean_dominant_root_weight`, `bass_evidence` |
| per-note `axis1.evidence_status` | | `axis1.reference_status` |
| `diagnostics.chord_timeline` | | `visualizations.chord_timeline` (detail on request) + `diagnostics.chord_distributions` |
| report prompt "confidently identified chord" share | based on the CHORD status | harmonic-reference coverage, mean root weight, bass-reliable share |
| frontend "confident chords for X% of note time" | read `evidence_distribution.CHORD` | "harmonic reference for X% of the song" and a "Bass detected" row |
| `SCHEMA_VERSION` "2.0" | | "3.0" |

## Kept, with justification

- **Excess fit** (Pearson fit minus the 200-permutation null) and γ = 0.10, now in `chord_evidence.py`. It is the
  accompaniment guard's chord criterion, with the same definition and the same thresholds (the guard decisions are
  re-checked in `synthetic_validation.md`). It is also a per-beat diagnostic. It no longer weights chords.
- **The 112-set vocabulary** (`chord_vocabulary.SETS`). It supplies the binary templates, the set-mate mapping, the
  excess-fit diagnostic and the set-level weights for diagnostics.
- **Unchanged shared utilities:** beat segments, segment chroma, informativeness / κ, note overlaps and
  aggregation, Table B, the rule band, the context rules, the accompaniment masking.

There are no feature flags, no alternative Axis 1 or Axis 2 modes, and no legacy API parameters. The old
`axis1_method` form field is still ignored, as it was before.

**Dependencies.** None were removed. Every package in `requirements.txt` is still used: librosa (pYIN, CENS),
crepe, demucs, torch, scikit-learn, FastAPI, Gemini. None were added: pYIN is part of librosa.

## Historical scripts that import removed functions

They are not modified, because their recorded outputs must stay reproducible. Run them from a checkout of
**`dcdc67e8`**, for example `git worktree add /tmp/pam_premigration dcdc67e8` with `data/` linked in:

- **`ml/experiments/axis1_bass_aware_inference/*`, `ml/experiments/axis1_chord_inference_research/*`:**
  `common.py` / `cb.py` import `AX.segment_state`, `AX.VOCAB`, `AX.TABLE_B` and the rest from
  `backend/axis1_chord.py`.
- **`ml/experiments/backend_consolidation/axis1_parity.py`, `paradise_analysis.py`:** `score_chord_v1`.
- **`ml/experiments/axis1_backend_integration/*`, `axis1_compatibility_logic/*`, `axis1_global_context/*`,
  `axis1_hybrid_chroma_chords/*`, `axis1_chord_compatibility/*`, `axis1_real_chord_validation/*`,
  `axis1_pop909_compatibility/*`, `axis1_tuning_and_accompaniment_fix/*`:** various chord_v1 internals.

The Axis 2 research scripts and the segmentation / Axis 2 parity scripts are unaffected: they import only
`note_segmentation`, `axis2_features` and `axis2_model`, which are unchanged.

No historical result file was edited. The new results are in `ml/experiments/backend_finalization/results/`,
`ml/experiments/backend_finalization/synthetic/`, `data/real_audio_validation/*_final/` and
`data/experiment_archives/backend_finalization/`.
