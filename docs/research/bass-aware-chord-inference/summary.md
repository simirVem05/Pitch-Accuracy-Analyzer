# Summary — bass-aware chord inference (2026-11-30; research only, nothing integrated)

**Question.** How should cosine chroma of the Demucs `other` stem, bass evidence from the Demucs bass stem and
temporal context combine into chord weights w_t, so that H = Σ w · compat best matches the annotated harmony? Does
bass add anything once temporal context is present? The vocal is never an input.

**Answer.** Yes. On realistic material, bass adds a clear gain on top of a learned-transition HMM over
root-and-quality interpretations.
- **What helps is the root preference:** a separate bass observation P(bass interval | quality), favouring the
  root, entering as a reliability-mixed log-likelihood.
- **Missing bass is neutral by construction:** a lost or unreliable bass stem changes nothing.
- **Inversions and pedals are the cost.**

## Evaluation

The sets were opened once with configurations frozen on dev. Compatibility MAE at the recommended (intermediate)
operating point, with cluster 95% CIs:

| set | production | D: cosine + learned HMM | F: D + bass | F − D | root accuracy D → F |
|---|---|---|---|---|---|
| P2 eval (24 POP909 pieces, Demucs) | 0.085 | 0.059 | **0.048** | −0.011 [−0.015, −0.007] | 0.86 → 0.92 |
| BB-CO (72 Billboard entries, NNLS bass, follow-up) | 0.132 | 0.111 | **0.096** | −0.015 [−0.020, −0.011] | 0.73 → 0.81 |
| BS eval (20 synthetic, upright bass, Demucs) | 0.017 | 0.005 | 0.006 | +0.001 [−0.000, +0.003] | 1.00 → 0.99 |
| Billboard held-out (314, previously examined) | 0.132 | 0.116 | 0.103 | −0.013 [−0.015, −0.011] | +7 points |

All of the pre-registered criteria are met at the intermediate and calibrated operating points:
- F beats D on 2 of the 3 sets;
- the third set is not significantly worse;
- one-beat chords are not worse;
- results are vocal-independent;
- the cost is affordable.

They are **not** met at the sharp point, where a self-transition of 0.95 costs one-beat chords.

## Key findings

1. **Bass relationship (annotations).** The lowest note is the root for 77% of POP909 chord time, but only about 5%
   is labelled inverted. Annotators write root position over moving bass lines. The first bass note of a chord is
   the root 95% of the time; notes of ½ beat or less only 43%. Root share by style: funk 46%, jazz 60%, rock 77%.
2. **Extraction.**
   - **pYIN** on the Demucs bass stem is the most accurate frame tracker (0.88 on BS dev) and has the best
     reliability signal.
   - **CREPE `full`** is not better than CREPE `tiny`.
   - **CREPE `tiny`** reports confident bass on silence.
   - **Low-band chroma** has good pitch content but an unusable confidence.
   - **All trackers fail on a polyphonic guitar** (GuitarSet 0.34–0.57).
3. **Demucs is the bottleneck, and it fails by moving the bass into `other`.** Clean-stem pYIN is 0.96–0.98 in every
   condition. Through Demucs, an upright bass on pedals, modal or one-beat changes drops to 0.09–0.16, and a −18 dB
   bass is lost entirely.
4. **Per beat**, the bass pitch class is right 96–98% of the time when separation works. The `longest`-run
   aggregation gives the most useful reliability (AUROC 0.89–0.95).
5. **Scoring.** The root preference is what helps: constituent-only scoring gives about zero. Root-only,
   inversion-aware and learned tables are within 0.001. Log vs linear doesn't matter. Extractors differ by 0.001 or
   less after aggregation.
6. **Temporal.**
   - Learned rotation-invariant transitions over interpretations beat uniform ones: −0.010 to −0.011 on P2 and
     BB-CO.
   - Bass helps *more* with the HMM than without.
   - Bass-informed transitions help only with the noisy NNLS bass.
   - Self-transition must stay moderate (0.5) to keep one-beat chords.
7. **Sets vs interpretations:** equivalent within ±0.0006. Interpretations are kept, at no cost and with no invented
   compatibility.
8. **Inversions:** bass lowers root accuracy on genuinely inverted chords (P2 0.74 → 0.56; BB-CO MAE +0.02). The
   gain overall holds because inversions are about 5% of pop chord time.
9. **Weights are not probabilities:** top-interpretation ECE is 0.11–0.17. The root marginal is close to
   calibrated (ECE 0.02–0.05).
10. **Vocal independence:**
    - Clean stems: weights are bit-identical across vocal variants.
    - Through Demucs: zero top-chord changes and no bias toward sung pitch classes for any HMM method, with or
      without bass, including octave-doubled, reverberant and bright vocals.
11. **Paradise (diagnostic):**
    - The bass is an F pedal.
    - Bass-aware inference shifts B♭-family time toward F-rooted chords (35% → 23% with pYIN, 13% with CREPE).
    - F5 is gone (27% → 0), and flicker falls from 19 to 6 one-beat flips.
    - The index moves +0.007 while 42% of notes move by more than 0.1. Needs a listening check.

## Recommendation

- **Integrate F_pyin at the intermediate operating point** (`proposed_final_algorithm.md`):
  - cosine / τ 0.05 over 132 interpretations;
  - pYIN bass with `longest`-run reliability;
  - β 2 with the root-preferring `inversion` table;
  - learned-transition forward–backward with p_stay 0.5;
  - κ abstention unchanged.
- **Keep excess fit as a diagnostic and as the guard's chord criterion.**
- **Retire** the τ = 0.02 low-evidence softmax and the excess-fit weighting (`backend_migration_plan.md`).

**Before trusting it on real music:**
- a listening check of pedal and inversion passages (Paradise first);
- real multitrack bass stems with labels to calibrate q;
- new held-out material, since BS eval and P2 eval are now consumed.

## Documents

| doc | content |
|---|---|
| `research_protocol.md` | pre-registered protocol, splits, criteria, 10 deviations |
| `literature_review.md` | bass in chord recognition, bass extraction, temporal models (marked where unverified) |
| `bass_annotation_analysis.md` | bass vs chord statistics, P(bass interval \| quality) |
| `bass_extraction_comparison.md` | extractor comparison on every set |
| `bass_ground_truth_validation.md` | Demucs bass-stem reliability by condition |
| `bass_temporal_aggregation.md` | per-beat aggregation and reliability |
| `chord_scoring_experiments.md` | bass tables, forms, q modes, extractors (dev) |
| `inversion_and_root_inference.md` | sets vs interpretations, root resolution, inversions |
| `hmm_and_bass_integration.md` | transitions, bass-informed transitions, interaction |
| `short_chord_validation.md` | one-beat chords, boundaries, interiors |
| `weighting_and_uncertainty.md` | operating points, calibration, abstention |
| `vocal_independence.md` | vocal variants, clean and Demucs |
| `ablation_results.md` | Baseline/A–F on every eval set, verdict |
| `paradise_comparison.md` | Paradise diagnostic |
| `proposed_final_algorithm.md` | math and pseudocode |
| `backend_migration_plan.md` | what to add, change and remove (not implemented) |
| `limitations.md` | what this does not show |
