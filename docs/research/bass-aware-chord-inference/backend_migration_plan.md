# Backend migration plan (not implemented)

This is a plan for review. **No production file was changed by this investigation.** It implements
`proposed_final_algorithm.md` in the canonical pipeline. Scope is Axis 1 only: Table B, the context rules,
segmentation, Axis 2 and the guard thresholds stay as they are.

## 1. What changes in the pipeline

```
separate -> build_harmonic_context(other, drums, vocals)           unchanged
         -> NEW bass_evidence(stems.bass, ctx)                     pYIN on the bass stem, per beat segment
         -> detect_pitch / segment_notes / local_reference_mask    unchanged
         -> Axis 1 score_chord_v2(notes, ctx, bass)                cosine + bass + learned-transition HMM weights
         -> Axis 2                                                 unchanged
```

`Stems.bass` is already separated (`separation.py`) and currently discarded. The bass stem feeds **chord weights
only**. It never touches a sung note, the compatibility table, the context rules or Axis 2.

## 2. New and changed modules

| file | change |
|---|---|
| `backend/bass.py` (new) | `extract_bass_track(y, sr, tuning_semitones) -> BassTrack` (librosa pYIN 30–400 Hz, 22.05 kHz, frame 4096, hop 220, voiced probability as confidence; **no high-pass**). `aggregate_bass(track, edges) -> (b (n,12), q (n,))` with the `longest`-run rule, thr 0.1. A frozen `BassTrack` dataclass. Constants at module top with the measured reason. |
| `backend/chord_hmm.py` (new) | `INTERPRETATIONS` (132), `ROWS` (132×12 own Table B rows), `SET_OF`, `bass_loglik(b, q, table)`, `forward_backward(L, A_switch, p_stay)`, the loader for the transition artifact. |
| `backend/axis1_chord.py` | `score_chord_v2` beside the current `score_chord_v1`, sharing note aggregation, context rules, diagnostics and the output schema. Production call switches to v2; v1 stays importable only for parity tests and is removed in a follow-up. `METHOD_ID = "chord_v2"`. |
| `backend/axis1_transitions.json` (new, tracked) | Rotation-invariant switch counts (11 × 12 × 11) learned from Billboard dev references, smoothing 1. Plus provenance: source split, count, SHA-256, script. It is small (1,452 numbers), so it is tracked, not a model file. |
| `backend/main.py` | Call `bass.extract_bass_track` once after `build_harmonic_context`. Pass it to Axis 1. Add a `bass` block to `audio_diagnostics`. Add timing. |
| `backend/accompaniment.py` | **Unchanged in behaviour.** `chord_evidence_share` keeps using the excess-fit gate (`segment_state`) as the a cappella guard's chord criterion. The guard is a separate decision from the weights. |
| `backend/reporting.py` | Replace "confidently identified chord" (the CHORD share) with numeric fields that still exist: root-marginal confidence share and bass-reliable share. Keep the "tentative" wording rule. |

## 3. Functions and constants to remove or retire

From the **weighting path** of `axis1_chord.py`, after v2 passes its parity tests:
- **`TAU`** (0.02 low-evidence softmax temperature) and the `LOW_EVIDENCE` softmax branch of `segment_state`.
  Replaced by cosine / τ = 0.05 for every beat, with a single weighting rule.
- The **excess-fit weights**: `W[ch] = max(c, 0)` normalized in `CHORD` beats. `GAMMA`, `N_PERM`, `PERMS`,
  `PERM_SEED_BASE`, `_Tc/_Tn/_FLAT/_DENOM`, `EVIDENCE_CHUNK` and `chord_evidence` **stay**, as diagnostics and for
  the guard. They no longer weight chords.
- `evidence_status` per note (`CHORD` / `LOW_EVIDENCE`). Replace it with
  `INSUFFICIENT | SCORED | NO_HARMONIC_REFERENCE`, plus the continuous diagnostics (excess fit, root-marginal
  weight, bass reliability). `STATUS_CHORD` and `STATUS_LOW` survive only inside the excess-fit diagnostics.
- `VOCAB.tiers` as the source of H: H comes from interpretation weights × `ROWS`.

These **stay unchanged**: `VOCAB.band_lo/hi`, `interp_points`, `IDENTITY_MIN_WEIGHT` and the identity spread
(computed from set weights = sums of interpretation weights), `KAPPA`, `informativeness`, `beat_segments`,
`segment_mean_chroma`, `note_overlaps`, `aggregate`, `context_codes` and every `CTX_*` constant.

Abstention changes slightly. Production abstains when no chord passes γ **and** Ic < κ. v2 abstains when Ic < κ
alone, because the γ gate no longer exists for weighting. On the 63 stored songs and the suites, count the beats
whose status differs and report them in the parity record.

## 4. Constants (v2)

| constant | value | reason |
|---|---|---|
| `COSINE_TAU` | 0.05 | MSE operating point, dev-selected (BS dev + P2 dev) |
| `P_STAY` | 0.5 | same; equals D's, so v2 − D differs only by bass |
| `BASS_BETA` | 2.0 | same |
| `BASS_TABLE` | root 0.6; the other chord tones share 1 − 0.6 − 0.02·(12 − \|q\|) (triads: 0.22, sevenths: 0.24); 0.02 on each non-chord interval | `inversion` table; never pure root |
| `BASS_FMIN/FMAX` | 30 / 400 Hz | below E1 to above G4; Demucs bass stem |
| `BASS_FRAME/HOP` | 4096 / 220 at 22.05 kHz | 186 ms window for 30 Hz; 10 ms hop |
| `BASS_AGG_THR` | 0.1 | pYIN voiced probability per frame |
| `BASS_KAPPA` (bass-informed transitions) | 0 | not selected at this operating point |

## 5. Tests to add or change

1. `test_bass.py`:
   - synthetic sine and sawtooth bass at E1, A1, C2 and G3 (pitch class correct, no octave dependence);
   - silence and white noise (q ≈ 0 on every beat);
   - tuning offsets ±40 ¢ shared with `other`;
   - an empty stem;
   - a stereo/mono stem;
   - runtime under a budget on a 60 s stem.
2. `test_chord_hmm.py`:
   - forward–backward on a hand-checked 3-state case;
   - the batched and per-sequence results are identical;
   - rows sum to one;
   - `q = 0` ⇒ bass log-likelihood exactly 0 (weights identical to the no-bass configuration);
   - abstained beats are NaN and have flat emissions.
3. `test_axis1_chord.py`:
   - known-chord synthetic stems with root-position bass: root and compatibility as before or better;
   - an inversion case: report its H; don't assert a value;
   - one-beat changes: top chords follow the change;
   - the a cappella guard still returns `NO_HARMONIC_REFERENCE`;
   - a bass-only passage (bass stem with a confident line, `other` silent) is **abstained**, never assigned a chord.
4. **Axis independence** (`test_axes_are_independent`): extend so that changing the bass stem leaves Axis 2
   bit-identical, and changing the vocal leaves the Axis 1 weights bit-identical.
5. **Parity:** with β = 0, v2 must equal the research implementation `bassinf.infer` (cosine + learned HMM) to
   1e-12 on stored songs. With bass, it must match the research code on the BS and P2 recordings.

## 6. Response schema and frontend

- `axis1.config`: method `chord_v2`, the constants above, the transition-artifact hash, and the bass extractor.
- `audio_diagnostics.bass`:
  - extractor and runtime;
  - voiced share;
  - share of beats with q ≥ 0.5;
  - median q;
  - the share of reliable beats where the bass is the top interpretation's root, another chord tone, or neither;
  - a `limitations` list (Demucs bass loss for upright or synth basses, pedals, inversions).
- Per note, `dominant_chord` reports the top interpretation (root and quality), its weight, and the root-marginal
  weight. **Don't call either a probability.**
- `evidence_status` values change (section 3). `MetricsPanel.jsx` does not read them. `reporting.py` does, and is
  updated.
- The chord timeline in `diagnostics` gives the top 3 interpretations per beat, with the bass pitch class and q.

## 7. Cost

- pYIN on a Demucs bass stem: about 8 s of CPU per minute of audio uncontended, 13–21 s under load.
- The HMM over 132 states: under 0.1 s per song.
- Demucs (minutes) still dominates.

If pYIN's cost matters, the documented fallback is CREPE tiny with an energy gate on q. Without the gate, CREPE
reports confident bass on silence.

## 8. Order of work

1. Add `bass.py`, `chord_hmm.py` and the transition artifact, with their unit tests.
2. Add `score_chord_v2` and the parity tests against the research code.
3. Switch `main.py`. Re-run `scripts/analyze_real_audio.py` on Paradise and the synthetic suite
   (`run_synthetic_axis1_validation.py clean|full`), and record before/after.
4. Update `reporting.py`, `docs/consolidation/architecture.md` and `CLAUDE.md`.
5. Remove the retired weighting code (section 3) in a separate change once v2 is accepted.
