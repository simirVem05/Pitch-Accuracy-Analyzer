# Weighting operating points and uncertainty

Every family was tuned on dev three times:

| operating point | dev selection criterion |
|---|---|
| **sharp** | compatibility MAE |
| **intermediate** | compatibility MSE, the proper score for an expected-tier vector |
| **calibrated** | NLL of the reference interpretation |

Results are on the eval sets, Demucs stems (`results/eval_*.json`, `results/calibration_eval.json`). ECE uses 10
bins and is duration-weighted:
- **top ECE**: the top interpretation's weight against exact interpretation correctness;
- **root ECE**: the largest root marginal against root correctness.

## P2 eval

| family @ operating point | MAE | MSE | NLL (interp.) | severe errors (≥ 0.5) | mean max w | top accuracy | top ECE | root accuracy | root ECE |
|---|---|---|---|---|---|---|---|---|---|
| production baseline | 0.085 | 0.031 | 5.43 | 0.026 | 0.84 | 0.48 (set) | 0.37 | 0.83 | 0.10 |
| D @ sharp | 0.062 | 0.023 | 2.86 | 0.020 | 0.91 | 0.60 | 0.30 | 0.85 | 0.10 |
| D @ intermediate | 0.059 | 0.019 | 1.68 | 0.017 | 0.83 | 0.66 | 0.17 | 0.86 | 0.05 |
| D @ calibrated | 0.064 | 0.019 | 1.43 | 0.016 | 0.78 | 0.67 | 0.11 | 0.86 | 0.03 |
| F @ sharp (CREPE) | 0.048 | 0.018 | 2.14 | 0.017 | 0.93 | 0.70 | 0.23 | 0.93 | 0.06 |
| **F_pyin @ intermediate** (= F) | **0.048** | **0.016** | 1.54 | 0.015 | 0.88 | 0.72 | 0.17 | 0.92 | 0.05 |
| F @ calibrated (CREPE) | 0.046 | 0.015 | 1.13 | 0.014 | 0.86 | 0.75 | 0.11 | 0.93 | 0.02 |
| F_pyin @ calibrated | 0.048 | 0.015 | 1.19 | 0.014 | 0.85 | 0.73 | 0.12 | 0.93 | 0.03 |

## BS eval

| | MAE | MSE | NLL |
|---|---|---|---|
| D @ sharp | 0.003 | 0.0007 | 0.07 |
| F_pyin @ intermediate | 0.006 | 0.0010 | 0.07 |
| F @ calibrated | 0.010 | 0.0018 | 0.10 |
| production | 0.017 | 0.0033 | 0.45 |

## Findings

1. **Once bass and the learned HMM are both present, the sharp–calibrated conflict largely disappears on realistic
   material.** On P2, F at the calibrated point has the *lowest* MAE as well as the lowest NLL, MSE and
   severe-error share. The intermediate point is within 0.001–0.002 MAE of it. This repeats the previous study's
   finding (context removes most of the conflict), with a larger margin.
2. **Weights are still not calibrated probabilities.** Even at the calibrated point, the top interpretation's weight
   is over-confident: mean 0.85–0.86 against accuracy 0.73–0.75, ECE 0.11–0.12. **They must not be described as
   probabilities.**
3. **The root marginal is close to calibrated.** F at the calibrated and intermediate points has root ECE
   0.02–0.05. The bass makes the root a quantity the system is honestly confident about, while the exact quality
   (7th or not, sus or triad) is not. This suggests a reportable split: "root confidence" is defensible, "chord
   confidence" is not.
4. **The production weights are the worst calibrated of all:** top ECE 0.37, NLL 5.4.
5. **On the near-noiseless synthetic BS eval** every bass-aware operating point is within 0.007 MAE of D. The
   ordering there is driven by p_stay (`short_chord_validation.md`).

## Recommended operating point

The **intermediate (MSE) point of F_pyin**:
- τ = 0.05, p_stay = 0.5, learned transitions;
- bass β = 2 with the `inversion` table (root 0.6);
- pYIN · longest · 0.1 with the aggregated q;
- no bass-informed transitions.

Reasons:
- It is within 0.002 MAE of the best on P2.
- It is the only bass-aware point that leaves one-beat chords unchanged on BS eval.
- It equals D's τ and p_stay, so the only difference from D is the bass term. That makes it the cleanest ablation and
  the safest change.
- Its pYIN reliability is near zero on bass-free segments.

The calibrated point is a defensible alternative if lower NLL is wanted. It costs about 0.004 MAE on BS eval and
adds κ = 0.5 bass-informed transitions.

## Bass reliability in the weights

The bass enters as a mixture with the uniform distribution:

```
b~_t = q_t · b_t + (1 − q_t) / 12
```

Consequences:
- With q = 0 the bass score is exactly zero for every interpretation (`bassinf.bass_scores`).
- Unreliable bass therefore cannot change the weights or the abstention status (`abstention`, below).
- On Paradise, pYIN's q is low on most beats (median 0.31; only 16% of beats reach q ≥ 0.5), so F_pyin uses the
  bass only weakly there (`paradise_comparison.md`). This is a domain-calibration limit of the run-share
  reliability: a real, rhythmically articulated bass has shorter same-pitch runs per beat than the synthetic
  sustained notes q was characterized on.

## Abstention

The bass never creates a scored segment:
- Segments with chroma informativeness below κ (production's `KAPPA`) get flat emissions *before* the
  forward–backward pass and are set to NaN *after* it (`bassinf.emissions` / `finalize`).
- The accompaniment guard and the local-reference mask are unchanged, because they run upstream and downstream of
  the weights.
- A beat with a confident bass but no informative chroma (bass-only passages) is therefore abstained, not assigned a
  chord from the bass alone.

Abstention is identical for every method by construction. On the BS and P2 Demucs segments, 144 of 11,192
abstain (chroma informativeness below κ) under every method, including production.
