# Harmonic-fit consequences — compatibility-vector evaluation

For every segment with a supported reference chord (one of the 11 frozen qualities; 88% of Billboard, 100%
GuitarSet instructed, 72.5% GuitarSet performed), the reference vector is the frozen Table B row of the annotated
(quality, root); the predicted vector is Σ w_k · tiers_k (production's merged-set tiers). Errors are over all 12
pitch classes. Unsupported references are excluded, never scored with invented tiers. These vectors measure
agreement with our theory-based rules, **not** human judgements of harmonic fit.

## Billboard held-out, per reference tier

| | production | combined (sharp) | combined (calibrated) |
|---|---|---|---|
| mean |ΔH| over 12 pcs | 0.132 | **0.084** | 0.098 |
| … on chord tones (ref T1) | 0.119 | **0.077** | 0.097 |
| … on stable extensions (T2) | 0.115 | **0.071** | 0.082 |
| … on tensions (T3) | 0.135 | **0.080** | 0.090 |
| … on clashes (T4) | 0.170 | **0.117** | 0.136 |
| mean max |ΔH| per segment | 0.355 | **0.243** | 0.262 |
| share of (segment, pc) with |ΔH| ≥ 0.5 | 0.063 | 0.050 | **0.040** |
| chord tones scored < 0.5 (wrongly penalised) | 0.083 | 0.070 | **0.055** |
| clashes scored > 0.5 (wrongly rewarded) | 0.115 | 0.099 | **0.076** |
| Spearman rank agreement of the 12-vector | 0.757 | **0.832** | 0.831 |

- **Clashes are the weakest category everywhere**: wrongly rewarded clashes (a sung clash credited > 0.5) occur on
  ~10% of clash cells even with the best sharp model. These are the errors most likely to mislead a singer.
- The calibrated model makes fewer severe errors (penalised chord tones, rewarded clashes, |ΔH| ≥ 0.5) while the
  sharp model has the lower mean error: the same trade-off as in `chord_weighting_analysis.md`.

## Cross-dataset (held-out, mean |ΔH|)

| | Billboard | POP909 audio | POP909 symbolic | GuitarSet perf. | CASD vs one expert |
|---|---|---|---|---|---|
| production | 0.132 | 0.087 | 0.091 | 0.113 | 0.140 |
| best combined (sharp) | 0.084 | 0.036 | 0.032 | 0.073 | 0.092 |
| best combined (calibrated) | 0.098 | 0.039 | 0.036 | 0.109 | 0.105 |
| expert floor (CASD: one expert vs the others) | | | | | 0.078 |

## Which recognition errors matter (CASD, `casd_expert_ambiguity.md`)

Mean |ΔH| between two experts by kind of disagreement: inversion-only and notation-only 0.000; added tones within a
family (C vs Cmaj7, Am vs Am7) 0.123; same-root sus vs triad 0.156; overlapping sets on different roots 0.10–0.14;
weakly overlapping different roots 0.260; same-root major vs minor 0.276 (max 1.0); unrelated chords 0.397.
Exact-label accuracy treats all of these equally; for harmonic fit, root errors and major/minor flips matter
3–10× more than seventh/extension disagreements. A recognizer that loses exact accuracy by dropping sevenths but
gets the triad family right is better for us.
