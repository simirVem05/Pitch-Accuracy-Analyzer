# Implementation summary (2026-12-01)

The backend now implements the research recommendation of `docs/research/bass-aware-chord-inference/`:
configuration **F_pyin at the intermediate (MSE) operating point**. Production is one canonical pipeline, the old
chord_v1 weighting is removed, and Axis 2 is untouched. Pre-migration revision: **`dcdc67e8`**.

## Files

**New production files:**

| file | purpose |
|---|---|
| `backend/chord_vocabulary.py` | qualities, Table B, rule band (moved unchanged from `axis1_chord.py`); 132 interpretations with their own rows; 112 sets |
| `backend/chord_evidence.py` | beat segments, segment chroma, informativeness / κ (moved); excess fit (moved, renamed from `chord_evidence`); guard chord share (moved from `accompaniment.py`) |
| `backend/bass.py` | pYIN bass track, longest-run aggregation (port of research `pyin_track` + `aggregate(..., "longest", 0.1)`) |
| `backend/chord_hmm.py` | transition artifact loader (hash, version, shape), bass table, cosine, bass log-likelihood, forward–backward, `ChordInference` |
| `backend/axis1_transitions.json` | 11 × 12 × 11 unsmoothed chord-change counts from Billboard dev (39,192 changes), smoothing 1, SHA-256, provenance, reproduction |
| `backend/audio_input.py` | header probe and stem checks (duration 2 s – 20 min, silence) |

**Rewritten:** `backend/axis1_chord.py`, with `score_harmonic_fit` replacing `score_chord_v1`. Note aggregation,
the context rules and the beat and tuning diagnostics are carried over verbatim.

**Modified production files:**

| file | change |
|---|---|
| `main.py` | pipeline wiring, stage timings, new response fields, schema 3.0, artifacts loaded before Demucs |
| `api.py` | `Axis1ModelUnavailable` → 503; `/health` reports both artifacts |
| `accompaniment.py` | chord share now comes from `chord_evidence` |
| `reporting.py` | new numeric fields; no evidence statuses |
| `harmony.py` | docstrings only |
| `frontend/src/components/MetricsPanel.jsx` | coverage and bass rows instead of the CHORD share |

**Tests:**
- new: `test_bass.py`, `test_chord_hmm.py`;
- rewritten: `test_axis1_chord.py`;
- updated: `test_harmonic_reference.py`, `test_integration.py`, `synthetic.py` (bass stem, silent `other`, duration).

**Scripts:** `scripts/analyze_real_audio.py` and `scripts/run_synthetic_axis1_validation.py`. They now use the new
schema, write new run directories and record the bass track.

**New research tooling:** `ml/experiments/backend_finalization/`:
- `research_reference.py`
- `build_axis1_transitions.py`
- `axis1_parity.py`
- `abstention_changes.py`
- `bass_suite_regression.py`
- `paradise_review.py`
- `profile_stages.py`
- `rerun_axis2_parity.py` and `rerun_segmentation_parity.py` (verbatim copies with a new output path)

## Algorithm as implemented

The mathematics is in `architecture.md`. These constants are exactly the frozen research values:

| constant | value |
|---|---|
| cosine τ | 0.05 |
| bass β | 2.0 |
| bass root P | 0.60 |
| non-chord P | 0.02 |
| self-transition | 0.5 |
| learned switches | +1 smoothing |
| pYIN | 22,050 Hz, 30–400 Hz, frame 4096, hop 220, voiced probability ≥ 0.1 |
| κ | 0.013909029140657012 |
| identity-spread threshold | 0.1 (top 5 when diffuse) |

None was retuned.

## Integration corrections (deviations from the research implementation)

Each was introduced after research parity was established, is tested, and has a measured effect.

1. **All-zero chroma abstains** (`chord_evidence.informativeness`).
   - The entropy of an all-zero vector evaluates to 0, so the research and chord_v1 code called it maximally
     informative (1.0). A bass could then "decide" a chord over silence.
   - Effect: 1 of 22,384 fixture segments; 0 notes.
   - Test: `test_all_zero_chroma_abstains`.
2. **Exact neutrality at q = 0** (`chord_hmm.bass_loglik`).
   - Floating point left ±4.4e-16 logits that differed between interpretations. They are now set to exactly 0.
   - Effect: ≤ 1.5e-15 on weights.
   - Test: `test_zero_reliability_is_exactly_neutral`.
3. **Silent-accompaniment segments abstain** (`axis1_chord.silent_segments`, `SILENT_SEGMENT_LEVEL = 0.01`).
   - The finding (spec §6 gap tests): CENS of digitally silent or near-silent `other` is **not flat** (informativeness
     0.02–0.1 > κ). Silent stretches therefore received spurious chords, for example Bm7♭5 at weight 0.3–0.4 inside a
     4 s digital-silence gap. Notes there were already masked by the local-reference check, but the chord timeline
     and the coverage figures were wrong.
   - The rule: a segment whose mean 60–4000 Hz `other` band amplitude is below 1% of the song's median frame
     amplitude (−40 dB, the same ratio as the guard's `LEVEL_ABSENT`) abstains.
   - Effect on Paradise: 8 of 362 beats; index 0.75495776 → 0.75495779; notes scored unchanged (269).
   - Tests: `test_silent_accompaniment_segments_abstain`, `test_chord_change_across_silence`.

## Behaviour checked across gaps

This uses the research behaviour (flat emissions, then masking), which is kept.

| case | result |
|---|---|
| short uninformative interval (one flat beat inside C major) | the beat abstains; its neighbours stay C (`test_short_uninformative_interval`) |
| long silent interval, chord change across it (C → 2 s silence → F) | the silent beats abstain; F is read immediately after the gap; the note after the gap scores 1.0 against F (`test_chord_change_across_silence`). With p_stay = 0.5, context decays by half per beat, so nothing propagates across a gap: no long-gap reset is needed |
| sections with bass but no informative `other` | an all-zero or flat chroma abstains whatever the bass is (`test_all_zero_chroma_abstains`). With a bass-only accompaniment (`other` = separation residue), the guard rejects the song: no harmonic reference, Axis 2 still scored (`test_bass_only_accompaniment_is_not_a_harmonic_reference`) |
| one-beat chord change | a one-beat G7 between C chords is the top interpretation on its beat (`test_one_beat_chord_change_is_followed`) |

## Abstention change vs chord_v1 (`abstention_changes.py`)

chord_v1 abstained only when no chord passed γ **and** informativeness < κ. chord_v2 abstains when
informativeness < κ, plus corrections 1 and 3.

On the 63-song store:
- **Segments:** 68 of 29,199 (0.23%) newly abstain (23 songs) and none become newly scored.
- **Notes:** 62 of 31,803 (0.19%) become unscorable and none become scorable.

## Uncertainty, now at interpretation level

- **Rule band** = Σ_i w_i·band_lo_i … Σ_i w_i·band_hi_i, using each interpretation's own model-C band. It contains
  the point estimate by construction (`BAND_LO ≤ ROWS ≤ BAND_HI` is asserted at import). chord_v1 used set-level
  min/max over merged interpretations, which could not reflect a root choice.
- **Chord-identity spread** = range of the rows of the interpretations with w ≥ 0.1, so a Csus2/Gsus4 split shows
  as spread on the pitch classes where the two readings differ. A sus root ambiguity is therefore visible, not
  averaged away (`test_sus_root_ambiguity_is_kept`).
- Neither the band nor the spread is a statistical confidence interval. They describe rule ambiguity and chord
  ambiguity respectively, and are reported separately from the point estimate.

## Runtime behaviour

- Demucs, CREPE and pYIN each run once per upload. pYIN is skipped when the accompaniment is untrusted, because
  Axis 1 is then not scored.
- Chord inference runs once per beat segment, not per note.
- The transition artifact and the Axis 2 model are loaded once per process (cached) and verified before Demucs.
- No research dataset is needed at runtime.
- Per-stage timings are in `audio_diagnostics.processing_seconds` (`performance.md`).
