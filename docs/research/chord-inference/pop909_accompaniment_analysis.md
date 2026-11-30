# POP909-CL — can the annotated harmony be reconstructed from the accompaniment alone?

Reference: the human-reviewed `CHORDS` track (pitch sets + bass; root = the frozen-quality interpretation that
matches the set, preferring the bass). Inputs: `PIANO` and `PIANO`+`BRIDGE` notes only — `MELODY`, `CHORDS`, chord
markers and annotated keys never enter recognition (keys are used only to fit the dev chord-given-tonic table).
POP909 timing is a nominal 0.6 s beat; it is not the recordings' tempo. Split: experiment 7's (634 dev / 271
holdout; the holdout was used once before for a different question). Audio: a deterministic 15% subset (102 dev /
36 holdout) rendered with the project's own additive piano, sustain pedal not applied, then production tuning
estimation + corrected CENS. Scripts: `pop909_prep.py`, `pop909_experiments.py`.

## A. Symbolic upper bound (all 905 pieces, beats with ≥ 3-tone chords: 295,602; `results/pop909_symbolic_analysis.json`)

| | share of beats |
|---|---|
| every annotated chord tone sounds in `PIANO` | 64.4% |
| every annotated chord tone sounds in `PIANO` + `BRIDGE` | 71.1% |
| **the annotated third is absent from the whole accompaniment** | **19.8%** |
| some annotated chord tone absent | 28.9% |
| … of those, supplied by the melody (diagnostic only; never an input) | 24.8% |
| mean share of accompaniment note time on non-chord tones | 6.3% |
| lowest accompaniment pitch class = annotated root | 85.1% |
| lowest accompaniment pitch class = annotated bass | 88.0% |

So in human-arranged pop, a fifth of all beats carry a chord whose third the accompaniment never plays, and three
quarters of those are not resolved by the melody either: the annotator inferred the chord quality from context
(neighbouring harmony, key, convention). For those beats, accompaniment-only recognition is **fundamentally
ambiguous**, and a "power chord" reading of the accompaniment is literally accurate. Bass, by contrast, is highly
informative symbolically (85–88%).

## B/C. Recognition: symbolic vs rendered audio (holdout, frozen on dev)

| method | symbolic (271 pieces) MAE | Δ [95% CI] | audio CENS (36 pieces) MAE | Δ [95% CI] |
|---|---|---|---|---|
| production | 0.0912 | — | 0.0866 | — |
| acoustic only, sharp (learned templates) | 0.0754 | −0.016 [−0.018, −0.014] | 0.0619 | −0.025 [−0.031, −0.019] |
| calibrated τ only (learned templates) | 0.1073 | **+0.016** | 0.0917 | **+0.005** |
| + bass | 0.0752 | −0.016 | 0.0594 | −0.027 |
| + quality placebo | 0.0544 | −0.037 | 0.0487 | −0.038 |
| + key prior | 0.0469 | −0.044 | 0.0460 | −0.041 |
| + HMM uniform | 0.0613 | −0.030 | 0.0517 | −0.035 |
| + HMM learned | 0.0530 | −0.038 | 0.0494 | −0.037 |
| + repetition | 0.0606 | −0.031 | 0.0521 | −0.035 |
| combined (sharp) | **0.0317** | **−0.060 [−0.062, −0.057]** | **0.0355** | **−0.051 [−0.056, −0.046]** |
| + HMM learned (calibrated) | 0.0363 | −0.055 | 0.0403 | −0.046 |
| combined (calibrated) | 0.0359 | −0.055 | 0.0394 | −0.047 |

(all CIs exclude zero except where shown; full table in `ablation_results.md`). Exact accuracy: production 41.7%
symbolic / 48.4% audio → combined 81.3% / 80.0%; roots 91% → 93%.

- **Audio extraction is not the bottleneck on this material.** Production is about as good on rendered audio as
  on the exact note durations (0.087 vs 0.091) — the synthetic piano is an easy case (clean, no reverb, no other
  instruments), so this says nothing about Demucs stems.
- **Inference is the bottleneck:** with the exact notes, the production recognizer still gets the exact chord on
  only 42% of beats, and the gains from context (−0.06) are as large symbolically as from audio.
- On this dataset calibration and accuracy stop conflicting once context is added: the calibrated learned-HMM
  reaches MAE 0.036–0.040 with NLL 0.84–0.88 and ECE 0.10.
- Learned templates were selected here on dev (in-domain piano renders: dev 0.055 vs cosine 0.073 vs Pearson 0.077 on
  audio); they are domain-specific, worsened GuitarSet, and are not recommended for transfer
  (`chroma_representation_comparison.md`). At equal sharpness cosine beat Pearson by 0.003–0.004 here.
- The key prior here is learned from POP909's own dev keys (with mode); the quality placebo again reproduces most
  of its gain at the sharp point (−0.037 vs −0.044 symbolic), less at the calibrated point (−0.008 vs −0.023).
