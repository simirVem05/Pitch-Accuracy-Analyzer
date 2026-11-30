# Research protocol — Axis 1 chord inference and hypothesis weighting

Written 2026-11-29 **before any candidate method was run on any dataset** (only format checks, the Chordino bin
order check, and the Paradise motivating segment had been looked at). Changes made after results were seen are
listed at the end under "Deviations".

## Question

Given instrumental information only, estimate per beat segment a set of plausible chords and nonnegative weights
summing to 1, so that the expected compatibility `H(n, t) = Σ w_i(t) · compat(n, c_i)` (frozen Table B) is as close
as possible to the compatibility implied by the annotated harmony. The vocal never enters chord inference. The
compatibility table, context rules, Axis 2 and the production backend are frozen.

## Datasets, inclusion, and splits

| dataset | used for | inclusion | split (fixed now) |
|---|---|---|---|
| CASD (50 songs × 4 experts, Chordify beat grid) | expert agreement, empirical chord distributions, compatibility impact of disagreement; evaluation of weights against expert mixtures (evaluation only, never tuning) | all 50 | evaluation only |
| McGill Billboard 2.0 (890 annotated entries; Chordino NNLS bass + treble chroma from the full mix) | harmonic statistics; recognition and weighting on real commercial mixes (different feature domain from ours) | annotated entries with chroma; duplicates grouped by normalized (title, artist) | groups containing a CASD song → **CASD-overlap set** (never dev). Others: `sha256("axis1cir:bb:"+group)` → dev if < 0.6 else **held-out**. All duplicates of a group stay together |
| POP909-CL (human `CHORDS` track; `PIANO`, `BRIDGE` inputs; `MELODY` excluded) | symbolic upper bound (pitch classes from MIDI); production CENS on accompaniment rendered with the project's own additive synthesizer | released pieces, human chords | experiment 7's split (634 dev / 271 holdout). The holdout was used once by experiment 7 for a *different* question (melody vs chords); it has never been used for accompaniment chord recognition, but it is **not** described as untouched |
| GuitarSet (360 excerpts; instructed + performed chords; per-string notes; beats; mono mic audio) | what chroma preserves; representation and window comparison on real instrumental audio (`comp` takes) | `comp` excerpts | grouped by progression: progressions `*3` (BN3, Funk3, Jazz3, Rock3, SS3) for all players → **held-out**; `*1`, `*2` → dev |
| synthetic recordings (project's own) | vocal independence (constant instrumental, varied vocal), clean stems and real Demucs | new renders | n/a |
| Paradise | diagnostic only, after everything else is frozen | — | never used for selection |

## Label handling

- Harte syntax parsed by `common.parse` (all 290 CASD and 976 Billboard labels parse).
- **Supported reference** = annotated chord whose interval set (inversion ignored) is exactly one of the 11 frozen
  qualities. Its reference compatibility vector is the Table B row of that (quality, root). Everything else is
  **unsupported**: reported as coverage, never scored with invented tiers.
- **Reduced reference** (secondary, labelled as an assumption): the largest frozen quality contained in the chord,
  preferring the label's base quality (C:9 → C7, C:maj6 → C, C:sus4(b7) → Csus4).
- N / X segments: excluded from recognition metrics; reported for abstention analysis.
- Recognition is evaluated on beat segments; the reference for a segment is the annotated chord covering most of it
  (segment purity reported). Chord boundaries are never runtime inputs; where an annotation-derived beat grid is
  used (Billboard bar lines, GuitarSet/POP909 beats) it stands in for a beat tracker and is labelled as such.

## Metrics (duration-weighted over segments, aggregated per song, CIs by song-cluster bootstrap, 2,000 resamples)

- **Primary — compatibility-vector error:** mean |H_pred − H_ref| over the 12 pitch classes per segment (supported
  references). Secondary: per reference tier (chord tones / extensions / tensions / clashes), maximum error,
  incorrectly penalized chord tones (ref T1, pred < 0.5), incorrectly rewarded clashes (ref T4, pred > 0.5),
  Spearman rank agreement of the 12-vector.
- Recognition: top-1 exact pitch-class set, root (any interpretation of the predicted set), family
  (maj/min/sus/power/dim/aug), Jaccard, top-3 / top-5 set coverage.
- Weighting: weight on the reference set, weight on reference-family sets, negative log of the reference weight
  (clipped at 1e-6), max-weight calibration (reliability bins, ECE), entropy. Against CASD expert mixtures:
  Jensen–Shannon divergence, Brier score, cross-entropy, weight on expert-supported chords.
- Evidence: accuracy by evidence status, AUROC of evidence measures for correctness, accuracy–coverage curves.
- Cost: runtime per minute of audio, extra dependencies.

## Candidates (each alone against the baseline first; combinations only afterwards)

- **Baseline:** production `axis1_chord.segment_state` on beat-segment mean chroma (γ = 0.10, κ, τ = 0.02).
- A — representation: production CENS, CQT chroma, STFT chroma, HPSS-harmonic CQT, log-compressed / unnormalized
  variants, bass/treble split (GuitarSet, POP909 audio); NNLS only where precomputed (Billboard).
- B — template scoring: Pearson (baseline), cosine, harmonic-weighted templates, learned mean templates
  (per quality, rotation-invariant, fit on dev), Gaussian log-likelihood with learned per-quality mean/variance.
- C — missing-note awareness: learned templates (B) and an explicit "absent vs contradictory" score; evaluated on
  segments where the reference third is weak.
- D — bass: bass chroma as a separate root / inversion prior (weight fit on dev); never summed into the treble.
- E — temporal context: forward–backward marginals of an HMM over segment scores (self-transition and, separately,
  learned root-motion/quality transitions); soft neighbour smoothing; windows of ½, 1, 2 beats and 1 bar.
- F — tonal context: soft key prior from whole-song accompaniment chroma (no hard diatonic filter).
- G — repetition: average scores with the k most similar segments elsewhere in the song.
- H — weighting: fixed temperature fit by dev NLL; production gate + refit τ; evidence-adaptive temperature;
  explicit uncertain state.
- I — vocabulary: coverage of annotated time by the 11 qualities; recognition with an extended set mapped back to
  frozen qualities only where the mapping is defined (otherwise reported as needing a compatibility extension).

## Parameter selection and evaluation

1. Exploratory analysis and every parameter choice on **dev** only (per dataset; thresholds are not transferred
   between CENS and NNLS).
2. Each candidate's configuration is frozen, then evaluated **once** on held-out.
3. Post-hoc analyses after held-out results are labelled post-hoc.

## Conditions for recommending a change

A candidate is recommended for integration only if, on held-out data:
- it lowers the primary compatibility-vector error with a song-cluster 95% CI excluding zero on **at least two**
  of {Billboard, POP909 audio, GuitarSet}, and does not significantly worsen the third;
- it does not increase sensitivity to the vocal in the Demucs vocal-independence test by more than the baseline's
  own variation;
- its cost is acceptable for a per-upload backend (≤ a few seconds per song, no new heavy dependency).
Candidates meeting only part of this are reported as promising or dataset-specific. Paradise never decides.

## Deviations (recorded as they happened)

1. **Two operating points instead of τ-by-NLL only.** The declared rule (fit τ by dev NLL) produced *worse*
   compatibility MAE than production on Billboard dev (diffuse weights). After seeing this on dev (stage 1, before any
   held-out run), every candidate was evaluated at two operating points: parameters by dev NLL ("calibrated") and by
   dev compatibility MAE ("sharp"). Both are reported; neither was chosen on held-out data.
2. **CASD alignment rule.** The pre-written acceptance rule (agreement ≥ 0.6, margin ≥ 0.25 over other lags; 30 songs)
   selects songs on agreement with Billboard's own annotation, biasing toward easy songs. After seeing the
   distribution, a peak-sharpness rule (agreement ≥ 0.45, margin ≥ 0.2; 40 songs) was adopted. CASD is evaluation-only,
   so no parameter depends on it.
3. **One CASD annotation excluded** (song 99, A1: semitone transposition against all three others), found by a check
   run after the first ambiguity pass.
4. **Placebo controls and grid extensions added on dev** (quality-frequency prior, wrong-key prior, uniform HMM + quality
   prior; extended p_stay / λ / α grids where optima sat at a grid edge) after the stage-1b results, before held-out.
   The frozen configurations were re-frozen once with these.
5. **Context fill and the weak-third analysis added on dev** (Billboard) after stage 1b, before held-out.
6. **GuitarSet context stage** used chord statistics learned from Billboard dev labels (cross-dataset), because
   GuitarSet's 10 dev progressions are too few to learn transitions; GuitarSet's selection grid did not include the
   gate variants.
7. **POP909 bass** in the audio condition is the symbolic lowest accompaniment note (no audio bass feature was built).
8. **Post-hoc analyses** after all held-out runs: evidence/calibration analysis (`posthoc_evidence.py`), the Paradise
   diagnostic, and the per-dataset summaries. They select nothing.
