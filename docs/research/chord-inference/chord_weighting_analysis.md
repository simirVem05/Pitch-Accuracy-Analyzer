# Chord weighting, the evidence gate, and what the weights mean

## The current weights are badly overconfident

Production (held-out): ECE of the top weight **0.45 Billboard, 0.48 GuitarSet, 0.36 POP909 audio**; NLL of the
annotated chord 6.65 / 5.15 / 5.28.
- In LOW_EVIDENCE segments (34% of Billboard time, 76% of GuitarSet, 77% of Paradise), the τ = 0.02 softmax over
  Pearson fits turns tiny fit margins into near-certainty: mean top weight 0.78–0.84, and **37–54% of LOW time has a
  top weight ≥ 0.9 while being right 24–37% of the time**. Paradise 2.90 s is this pattern: F5 r = 0.704 vs Fm
  r = 0.654 → exp(0.05 / 0.02) ≈ 12 → 92% F5 at excess fit −0.069.
- In CHORD segments the excess-fit share gives all weight to the few templates above γ; usually only one passes,
  so weights are ~1.0 (Billboard CHORD: 66% of time, exact 46%; GuitarSet: exact 62%).
- On CASD, 57% of production weight sits on chords no expert chose.

## Is the evidence gate useful? (post-hoc, `results/posthoc_evidence.json`)

| signal (production) | AUROC for top-1 correct: Billboard / GuitarSet / POP909 audio |
|---|---|
| best excess fit (the γ gate's statistic) | 0.68 / 0.70 / 0.57 |
| chroma informativeness (κ statistic) | 0.70 / 0.63 / 0.55 |
| Pearson fit margin | 0.63 / 0.65 / 0.54 |
| production top weight | 0.59 / 0.65 / 0.54 |
| top weight of the calibrated combined candidate | 0.74 / 0.79 / 0.77 |

The excess-fit statistic is a genuine but modest confidence signal (matching experiment 5's AUROC 0.79 against
crowd labels); the *weights* derived from it are worse than the statistic itself, and the calibrated context
model's weights are better than either. Accuracy of the most confident 25% of time: production 47% / 62% / 52%;
calibrated combined 83% / 93% / 92%.

## Calibrated probabilities vs sharp weights — the central trade-off

| operating point | what it optimises | Billboard held-out MAE / MSE / NLL / ECE | GuitarSet MAE / NLL | POP909 audio MAE / NLL |
|---|---|---|---|---|
| production | — | 0.132 / 0.057 / 6.65 / 0.45 | 0.113 / 5.15 | 0.087 / 5.28 |
| calibrated, acoustic only (τ by NLL) | likelihood of the annotated chord | 0.161 / 0.048 / 2.62 / 0.17 | 0.133 / 2.09 | 0.092 / 1.35 |
| sharp, acoustic only (τ by MAE) | compatibility MAE | 0.127 / 0.053 / 4.34 / 0.39 | 0.109 / 3.14 | 0.062 / 3.26 |
| calibrated + context | NLL | 0.098 / **0.036** / **1.83** / 0.16 | 0.109 / 1.61 | 0.039 / 0.88 |
| sharp + context | MAE | **0.084** / 0.041 / 4.49 / 0.37 | **0.073** / 3.50 | **0.036** / 2.43 |

- Without context, **calibration makes the compatibility MAE worse on every dataset** (+0.005 to +0.029): a
  calibrated but uninformative distribution spreads weight over many chords, and the expected tier of every pitch
  class drifts toward the middle. The same diffuse weights *reduce* severe errors (Billboard: penalised chord tones
  0.063 vs 0.081, rewarded clashes 0.080 vs 0.107 on dev) and the squared error.
- This is a property of the losses, not a defect of either method: H is an expectation, which is the optimal point
  estimate under squared error **if** the weights are calibrated; absolute error is minimised by the median, i.e.
  by committing to the most plausible chord.
- With good context the trade-off nearly disappears where recognition is accurate (POP909: 0.039 vs 0.036), and is
  ≈ 0.014 MAE on Billboard. On GuitarSet calibration of the HMM did not transfer (the calibrated combined is not
  significantly better than production).
- Against the CASD expert mixture both are equal (0.085 vs 0.087); the calibrated one matches the experts'
  distribution much better (cross-entropy 2.14 vs 5.34, JSD 0.238 vs 0.261).
- Diffuse weights are slightly more exposed to vocal leakage (see `vocal_independence_analysis.md`).

## Answers

- **Should the weights be called probabilities?** Not the production ones (ECE 0.45). The calibrated context
  model's weights are close to calibrated on in-domain data (ECE 0.10–0.16 Billboard/POP909) but not across domains
  (GuitarSet). They should be called **relative plausibility weights**; "calibrated" may be claimed only after a
  temperature is fit on labelled data from our own domain (Demucs `other` CENS), which does not exist yet.
- **Should the τ = 0.02 low-evidence softmax change?** Yes: it is the single largest source of overconfidence, and
  refitting it inside the gate barely helps (held-out: at the MAE-optimal τ, −0.0005 MAE; at the NLL-optimal τ, NLL 6.65 → 5.30 but MAE +0.002). The gate structure (excess-fit
  shares / softmax / abstain) should be replaced by one weighting rule for all segments (softmax over a cosine score
  followed by temporal marginals), with the temperature chosen by the decision below.
- **Should γ change?** As a weighting rule, γ should go: weights from excess-fit shares are overconfident and not
  better than a softmax. As an **evidence statistic**, excess fit is worth keeping as a reported diagnostic (AUROC
  0.68–0.70); κ abstention for uninformative chroma should stay (INSUFFICIENT is 1.6% of Paradise time and the
  experiments did not test removing it).
- **Weak evidence: broaden, use context, or abstain?** The data say *use context*: broadening alone (calibration
  without context) increases the error; abstaining was not better than context; context (temporal + chord-type)
  produced the largest gains on every dataset. Diffuse distributions are not automatically safe: they award
  arbitrary notes partial credit (all-pc MAE rises).
- **Decision needed from the project:** which loss defines a good H. If H is meant as "the expected tier under the
  plausible chords" (the documented definition), use calibrated weights + context and accept ≈ 0.01 higher MAE for
  much better calibration and lower squared error. If it is meant as "the tier under the most plausible chord", use
  the sharp operating point. The research cannot settle this without listener data.
