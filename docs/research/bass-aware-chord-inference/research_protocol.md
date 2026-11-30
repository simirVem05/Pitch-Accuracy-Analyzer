# Research protocol — bass-aware chord inference (written 2026-11-30, before any new candidate result)

Builds on `docs/research/chord-inference/` (2026-11-29). The production backend, Table B, context rules, Axis 2,
segmentation and the feature store stay frozen. Code: `ml/experiments/axis1_bass_aware_inference/`; bulky output:
`data/experiment_archives/axis1_bass_aware_inference/` (Git-ignored). Changes after results are listed under
"Deviations".

## Question

How should (A) cosine chroma evidence from the Demucs `other` stem, (B) bass evidence from the Demucs bass stem, and
(C) temporal context combine into weighted chord hypotheses w_t(c), so that H(n,t) = Σ w_t(c) · compat(n, c) is as
close as possible to the compatibility implied by the annotated harmony — without the vocal ever entering? Does
bass add anything once temporal context is present?

## Evaluation data and splits

The previous investigation consumed its held-out splits (Billboard held-out 314 entries, POP909 holdout, GuitarSet
`*3` progressions, CASD 40 aligned songs). New groups:

| set | role | content | split |
|---|---|---|---|
| **BS — controlled bass suite** (new, original) | bass extraction and chord inference with real Demucs bass stems and exact ground truth | 20 conditions (root position, sevenths, inversions, walking, chromatic passing, pedal, syncopation, anticipation, absent, quiet, loud, bright bass, sub-bass, rapid changes, major/minor, modal, shared tuning offset, contamination), each rendered twice | variant 1 (progression set 1, seed family 1) → **dev**; variant 2 (different progressions/keys, seed family 2) → **eval**; clean stems and full mix through Demucs |
| **P2 — POP909 audio with a bass stem** (new renders) | chord inference with Demucs-separated bass on human-arranged accompaniment | piano (`PIANO` + `BRIDGE`) plus a synthesized bass line derived from the lowest accompaniment notes (this is a constructed bass part, not a real bass-guitar stem), first 120 s, mixed and separated with Demucs | pieces not rendered before: 24 from the previous **dev** → dev; 24 from the previous **holdout** → eval. Their symbolic notes were examined in the previous investigation (labelled) |
| **BB-CO — Billboard CASD-overlap entries** | follow-up evaluation on real commercial mixes with NNLS bass chroma | the 72 Billboard entries (50 songs) whose groups contain a CASD song, with Billboard's own labels | never used for Billboard selection or held-out; their features were examined once (CASD weight evaluation) |
| Billboard dev (504) | selection for the NNLS-domain bass scoring | as before | dev |
| Billboard previous held-out (314) | follow-up only | | labelled "previously examined" |
| CASD 40 aligned | expert-mixture agreement | as before | evaluation only; previously examined |
| existing 27 synthetic recordings | bass extraction on root-position Demucs bass stems; follow-up | | previously examined |
| GuitarSet `comp` | low-register pitch extraction vs the lowest sounding string (guitar, not a bass instrument) | | all excerpts (bass extraction is a new question for this data) |
| Paradise | diagnostic only, after freezing | | never used for selection |

## Bass ground truth and annotation analysis

- Observed bass: lowest sounding pitch (POP909 symbolic, GuitarSet strings, synthetic note events); NNLS bass
  chroma (Billboard; not ground truth). Annotated bass: Harte inversions (Billboard, CASD, GuitarSet performed),
  CHORDS-track bass (POP909). These are reported separately.
- Categories per chord segment: bass = root; = other chord tone (third, fifth, seventh); = non-chord tone (passing /
  neighbour / pedal / other); none. Pedal = the same bass pitch class sustained across ≥ 2 different chords.
  Passing = a non-chord bass note lasting ≤ ½ beat between chord tones.

## Bass extraction candidates (each on the same stems)

A bass CQT chroma (low band, tuning-corrected; band, normalization, persistence variants) · B CREPE on the bass stem
(no 85 Hz high-pass; `full` and `tiny`) · C pYIN and YIN · D harmonic summation on a low-frequency CQT · E pitch tracker
+ chroma combination. Metrics: frame pitch-class accuracy, f0 within 50 ¢, octave accuracy, cents error, voicing
precision/recall, note-onset F1 (±50 ms), confidence AUROC, runtime per minute.

## Chord-inference candidates

Acoustic score A_t(c) = cosine(v_t, template) on beat-segment CENS of `other`. Bass evidence from the best extractor,
aggregated per beat (dominant, duration, confidence, duration × confidence, onset, longest, persistence). Bass scores:
root-only, constituent-tone, inversion-aware, empirical P(bass interval | quality); reliability q_t entering as a
mixture with a uniform bass distribution (neutral when unreliable); additive vs log-evidence. States: 112 sets vs 132
root-and-quality interpretations (compatibility of an interpretation = its own Table B row; never invented).
Temporal: uniform vs learned rotation-invariant transitions; bass-informed transitions (self-transition lowered when
the bass changes); forward–backward marginals only. No key prior, no standalone chord-frequency prior.

Ablation table (all at the same operating-point rule): Baseline (production) · A cosine · B cosine + bass · C cosine +
uniform HMM · D cosine + learned HMM · E cosine + bass + uniform HMM · F cosine + bass + learned HMM.

## Operating points

Each configuration's parameters (τ, p_stay, β, …) are selected on dev by three criteria and reported separately:
**sharp** (compatibility MAE), **intermediate** (compatibility MSE, the proper loss for an expected tier), **calibrated**
(NLL of the reference interpretation). Joint τ × p_stay grids.

## Metrics

Primary: compatibility-vector MAE over 12 pitch classes against frozen Table B references (supported references only).
Secondary: MSE, max error, penalized chord tones, rewarded clashes, Spearman; by reference quality; weak-third,
inverted vs root position, passing / pedal bass; exact / root / quality / family / top-k; boundary vs interior and
one-beat chords; NLL, ECE, entropy, max weight; CASD expert-mixture agreement; runtime. Song/recording-level
aggregation with cluster bootstrap CIs (2,000 resamples).

## Selection and evaluation discipline

Dev only for every choice; configurations frozen into `results/frozen_*.json` before each eval set is opened; each
eval set evaluated once. Synthetic variants, POP909 pieces, Billboard groups and GuitarSet progressions are the
grouping units.

## Recommendation criteria

Bass is recommended only if, on the fresh eval sets (BS eval, P2 eval) and the BB-CO follow-up, configuration F beats
D (bass after context) with a cluster CI excluding zero on the primary metric in at least two of the three, does not
worsen the third, does not reduce one-beat-chord accuracy, and remains vocal-independent. The extractor must cost
≤ ~10 s per minute of audio and add no heavy dependency.

## Deviations

1. **CREPE `full` is run on BS dev only.** It costs about 35 s of CPU per minute of audio, more than three times
   the cost criterion above, and running it on every set would have taken hours of shared CPU. It is kept as an
   accuracy reference on BS dev. Every other extractor runs on every set. A combined tracker is added for CREPE
   `tiny` + chroma, alongside CREPE `full` + chroma.
2. **Staged dev search instead of one joint grid,** to save compute (`select_cfg.py`). The stages are:
   - τ, or τ × p_stay;
   - then the bass parameters (β, table, bass configuration, q_mode) at that point;
   - then τ × p_stay (× the bass-informed transition κ for F) again.

   Each operating point carries its own stage-wise best forward.
3. **Billboard groups.** BB-CO is the manifest's `casd` split, the 72 entries.
4. **Demucs-domain transitions** are learned on Billboard dev references, not on BS or P2 dev. The empirical bass
   table is learned on P2 dev only: BS dev is inversion-heavy by design and would bias the table.
5. **Re-rendered P2 piece.** The ground truth of P2 piece 016 was truncated by the first render's crash; the piece was
   re-rendered deterministically before any features were computed.
6. **Analysis units.** Bass extraction is evaluated on a 10 ms grid against the lowest sounding rendered bass note.
   Per-beat bass aggregation is evaluated against the bass note with the largest overlap in the segment.
7. **BS-eval extraction numbers were seen early.** Frame-level bass-extraction metrics on BS eval were computed and
   viewed as part of the descriptive extraction comparison (`extraction_summary.py` prints every split) before the
   chord-inference configurations were frozen. The extractor, aggregation and every chord-inference parameter were
   still selected on dev only (`bass_aggregation.py`, `audio_select.py`). BS-eval chord-inference results stayed
   unseen until freezing.
8. **NaN serialisation fix.** The first extraction runs failed while writing NaN to JSON. All per-item results were
   cached and the row files were re-written from the caches; nothing was recomputed differently.
9. **F_pyin added before any evaluation.** The dev grid chose CREPE tiny as F's bass source for the sharp and
   calibrated operating points. The aggregation study had already shown that CREPE tiny reports confident bass on
   bass-free segments (q 0.54–0.98, against 0.06 for pYIN), which conflicts with the requirement that absent bass be
   neutral. A second candidate, **F_pyin**, was therefore added: F with the bass source restricted to
   `pyin · longest · 0.1`, selected by the same staged dev search (`add_pyin_variant.py`). It was appended to
   `frozen_audio.json` **before any evaluation set was opened**. Both F and F_pyin are reported. This decision was
   taken after seeing dev chord-inference results, and is labelled as such.
10. **Grid edges.** Two dev selections landed on the largest value in their grid:
    - β = 3, at several sharp operating points;
    - τ = 0.2, at the Billboard intermediate and calibrated points.

    The grids were not extended, so these optima may lie beyond the tested range.
11. **Outputs relocated.** Full evaluation records and per-recording extraction rows (1–2.4 MB each) were moved to
    the Git-ignored archive (`results_full/`). Compact summaries are tracked in `results/`
    (`summarize_eval.py`, `extraction_summary.py`). Nothing was recomputed.
12. **Follow-up evaluations run in addition.**
    - Billboard previously examined held-out (`eval_frozen.py bb_heldout`).
    - Calibration (`calib_eval.py`): computed on the frozen configurations after the main evaluation. It adds a
      metric only; no configuration was changed.
    - Dev-only descriptive bass-scoring comparison (`chord_scoring_dev.py`), run after the evaluations. It did not
      feed back into any frozen configuration.

