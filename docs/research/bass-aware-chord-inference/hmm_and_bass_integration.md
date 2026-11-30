# Temporal model and bass integration

Code: `bassinf.py` (`emissions`, `forward_backward_tv`, `forward_backward_batch`, `interp_transitions`).

## Model

- **States:** 132 interpretations.
- **Emissions:** exp(A/τ + β·B), from cosine (A) and the bass log-likelihood ratio (B).
- **Transitions:** a self-transition p_t, otherwise a rotation-invariant switch distribution:
  - **uniform:** every other interpretation, 1/131;
  - **learned:** counts of (quality_from, root interval, quality_to) over reference changes in Billboard dev, with +1
    smoothing.
- **Posterior:** forward–backward marginals, never Viterbi.
- **Batched implementation:** verified identical to the per-song version (max difference 8e-16).

Three ways the bass could enter were compared:
1. **emission only:** β·B in the logits;
2. **bass-informed transitions:** p_t = p · (1 − κ_b · d_t), where d_t is the total-variation change of the
   reliability-mixed bass distribution between consecutive beats, so a bass change makes a chord change more likely;
3. **both.**

## What was found

1. **Learned transitions beat uniform ones on realistic data.**
   - D − C at the sharp point: P2 eval −0.010 [−0.014, −0.008], BB-CO −0.011 [−0.014, −0.008].
   - On the synthetic BS eval the difference is smaller (−0.0035).
   - The gain is larger than in the previous study because the states are now interpretations: the transitions can
     tell ii–V (min7 → dom7, +5 semitones) from arbitrary moves.
2. **Self-transition is the dominant HMM parameter.** It interacts with short chords: p_stay 0.95 at the sharp point
   costs one-beat chords (`short_chord_validation.md`). The dev grids chose p = 0.5–0.9, much lower than the previous
   study's 0.97. With bass in the emissions, less smoothing is needed to stabilise the chain.
3. **Bass-informed transitions are selected where the bass observation is noisy.**
   - **Demucs domain:** κ_b = 0 at the sharp and intermediate points, 0.5 at the calibrated point.
   - **Billboard (NNLS bass chroma):** κ_b = 0.5 (sharp) and 1.0 (intermediate and calibrated).

   A clean bass stem in the emissions already carries the change information, and a second use adds nothing on
   dev. On NNLS chroma, where per-beat bass identity is noisy, the change signal is still useful. It is not part of
   the recommended Demucs-domain configuration.
4. **Major-mode bias check.**
   - Learned transitions are counts of *relative* moves, so they cannot prefer a key.
   - Their quality marginals are learned from Billboard (major-heavy), but the stationary quality frequency enters
     only through which switches are likely, not as a prior on each beat.
   - Paradise (F minor) under D and F is mostly Fm7 / B♭7 / F7, not F major (`paradise_comparison.md`).
   - P2 eval contains minor-mode pieces, and its gains are uniform across pieces: F better than D on 22–24 of 24.

   A per-mode breakdown was not computed and remains a gap.
5. **Marginals are what H needs.** The forward–backward weights feed H = Σ w · row directly. The calibration of the
   root marginal (ECE 0.02–0.05) is a property of the marginals, which a Viterbi path would not provide.

## Interaction table

The bass effect with and without context, F − D vs B − A (compatibility MAE, intermediate point):

| | B − A (bass, no HMM) | F − D (bass, learned HMM) |
|---|---|---|
| P2 eval | −0.0082 | −0.0108 |
| BB-CO | −0.0096 | −0.0153 |
| BS eval | −0.0013 | +0.0011 |

On realistic material the bass helps more with temporal context than without. The chain carries a reliable bass
root across the beats where the bass is silent or passing.
