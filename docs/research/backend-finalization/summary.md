# Backend finalization (2026-12-01): summary

The canonical backend now implements the research recommendation for Axis 1: bass-aware chord inference over 132
interpretations with HMM context. This is configuration F_pyin at the intermediate operating point. chord_v1 is
removed from production; Axis 2 is untouched. One pipeline, no mode switches, no feature flags.
Pre-migration revision: `dcdc67e8`.

**The pipeline:**
- probe;
- Demucs, once;
- tuning, CENS, guard and beats from `other` and drums;
- CREPE, once;
- canonical segmentation;
- pYIN on the bass stem, once, only with a trusted accompaniment;
- **Axis 1:** per beat, logits g = cos/0.05 + 2·log-likelihood(bass), then forward–backward with self-transition 0.5
  and Billboard-dev switches, giving weights w over 132 interpretations. H = Σ w·own Table B row. Each note's score
  is the overlap-weighted H at its pitch class; context rules give a separate value;
- **Axis 2:** the frozen V3 model on the same notes;
- separate outputs, never combined.

## Verification

| check | result |
|---|---|
| backend tests | **124 / 124 pass** (82 before; 42 new or rewritten: bass, HMM, chord_v2, inputs, independence) |
| research → production parity, Axis 1 | transition matrix **bitwise**. Fresh pYIN f0 / probability / pitch class and b / q **exact** on 88 stems. Every inference stage ≤ **1.8e-15** on 176 recordings. Paradise index 0.754958 / 0.770841 **identical** |
| Axis 2 parity | output **identical** to the 2026-11-29 record. Validation MAE 12.970283420292777; features bitwise on 18,700 examples; 0 test songs opened |
| segmentation parity | 63 songs, 31,803 notes, bitwise |
| frozen artifacts | Axis 2 28/28 hash-verified; transition artifact hash-verified and reconstructs the research matrix bitwise |
| synthetic suite (27 cases × clean / full Demucs) | compatibility MAE vs oracle 0.0062 → **0.0031** (clean), 0.0206 → **0.0059** (full). Exact chords 0.871 → 0.940 (full). Guard 0 contradictions. Axis 2 identical in all 54 runs. One new clean-mode regression from half-time beat tracking at 180 BPM (4 notes) |
| bass suite through the production path | matches the research: bass resolves one-beat changes, hurts inversions and pedals slightly, is neutral when Demucs loses the bass |
| Paradise, full end to end | 278 notes (identical to 2026-11-29); harmonic fit 0.748 → **0.755**; context-adjusted 0.761 → **0.771**; Axis 2 **identical**; F5 27% → 0; 105 s on an idle machine |
| frontend | `npm run lint` passes, `npm run build` passes |
| repository search | no obsolete scoring code, statuses or modes in the active backend, scripts or frontend; only explanatory comments mention chord_v1 |

## Integration corrections (deviations from the research code)

All three are documented and tested, with measured effects (`implementation_summary.md`):
1. **All-zero chroma** is uninformative, not maximally informative: 1 segment of 22,384.
2. **Bass neutrality at q = 0** is now exact; the research code left ±4.4e-16.
3. **Silent-accompaniment segments abstain.** CENS of silence is not flat, and this was found by the gap tests.
   Paradise: 8 of 362 beats, index +3e-8.

**Abstention vs chord_v1** (63 stored songs): 68 of 29,199 segments and 62 of 31,803 notes become unscorable; none
become scorable.

## What this does not show

All validation reuses research or consolidation material: BS eval and P2 eval are consumed, and Paradise was a
diagnostic. **There is no new evidence of accuracy.** The remaining limitations are in `limitations.md`:
- a pedal bass biases chords (Paradise: 26% of beats change root);
- inversions lose root accuracy;
- Demucs loses difficult bass;
- the weights are not probabilities;
- no listener data;
- one real recording.

Listening timestamps are in `real_audio_validation.md`.

## Documents

| doc | content |
|---|---|
| `architecture.md` | pipeline, math of both axes, independence, response schema, errors, module map |
| `implementation_summary.md` | files, constants, integration corrections, gap behaviour, abstention change, uncertainty |
| `research_parity.md` | stage-by-stage parity with the frozen research implementation |
| `axis2_regression.md` | Axis 2 unchanged: artifacts, parity rerun, Paradise |
| `synthetic_validation.md` | 27-case suite, bass suite, tests |
| `real_audio_validation.md` | Paradise controlled and end to end, review timestamps |
| `performance.md` | stage runtimes and memory |
| `legacy_code_removal.md` | what was removed, what was kept and why, how to reproduce historical scripts |
| `limitations.md` | what remains |

**Reproduce:**

```
python -m unittest discover -s backend/tests
git worktree add /tmp/pam_premigration dcdc67e8 && ln -s "$PWD/data" /tmp/pam_premigration/data
python ml/experiments/backend_finalization/research_reference.py --premigration /tmp/pam_premigration
python ml/experiments/backend_finalization/build_axis1_transitions.py --verify
python ml/experiments/backend_finalization/axis1_parity.py
python ml/experiments/backend_finalization/rerun_axis2_parity.py
python ml/experiments/backend_finalization/rerun_segmentation_parity.py
python ml/experiments/backend_finalization/abstention_changes.py
python ml/experiments/backend_finalization/bass_suite_regression.py
python scripts/run_synthetic_axis1_validation.py clean && python scripts/run_synthetic_axis1_validation.py full \
  && python scripts/run_synthetic_axis1_validation.py compare
python scripts/analyze_real_audio.py "data/real_audio_validation/Sade - Paradise - Official - 1988.mp3" --save-stems
python ml/experiments/backend_finalization/paradise_review.py
python ml/experiments/backend_finalization/profile_stages.py
```
