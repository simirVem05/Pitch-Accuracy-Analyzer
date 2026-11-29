# Axis 1 Experiment 5 — real-song chord accuracy validation: protocol

Written 2026-11-28, **before any alignment score, chord accuracy or confidence statistic was computed**.

What had been done when this was written:
- the source search in `annotation_sources.md` (dataset indexes and per-song coverage only)
- one inspection of the Hooktheory record format

No annotation had been compared with any chroma or any prediction. Anything decided later is labelled post hoc in `summary.md`.

## Objective

Measure whether the deterministic chord recogniser identifies the **actual chords of real recordings**, using labels that are independent of our algorithm. The tests:
1. Is the local baseline accurate?
2. Does the repetition-aligned prior (M3r, β = 0.04) improve real accuracy, not merely self-consistency?
3. Does the excess-fit evidence separate correct from incorrect predictions?
4. How do chord errors propagate into per-note compatibility?

## Reference labels and their status

The source search (`annotation_sources.md`) found **no expert, research-grade, recording-matched chord annotation** for any of the 63 songs:
- Billboard, Uspop2002, RWC-Pop, JAAH, Robbie Williams, Chordify: no matching songs
- Isophonics Michael Jackson: structure only
- Isophonics Carole King "Natural Woman": structure only, and a different recording

The only source with coverage is the **Hooktheory TheoryTab dataset** as released with Sheet Sage (Donahue et al., 2022): `Hooktheory.json.gz`, SHA-256 `917b7cd5…e0c`, CC BY-NC-SA 3.0.

Its labels are **human-entered** (not produced by any chord-recognition model) and independent of this project. But they are:
- **crowd-sourced and not expert-verified**
- **section excerpts**, not whole songs
- **aligned to a particular YouTube upload**: by the user, then automatically refined by beat tracking in Sheet Sage

They are therefore treated as **independent but unverified reference labels**. Every result is reported as agreement with Hooktheory annotations, never as verified ground truth. Their reliability is measured where two independent tabs overlap (inter-annotation agreement).

**No label is ever derived from, corrected with, or selected by this project's chroma or predictions.** Manual verification by a listener (`ANNOTATING.md`) is the route to verified labels.

## Recording identity and alignment — vocal-only, chroma-free

A tab is usable only if its timing is shown to match **our** recording. Alignment uses only the saved **vocal** CREPE track (`vocal_f0_hz`, `vocal_voiced_mask`, `vocal_frame_times_s`) and the tab's **melody**. The instrumental chroma used for chord recognition is never touched, so alignment cannot inflate chord accuracy.

1. **Tab timeline.** Tab beats map to YouTube seconds through the refined alignment where present, otherwise the user alignment. The mapping is piecewise-linear interpolation, extrapolated linearly outside the anchors.
2. **Melody track.** Each melody note becomes a pitch class on a 20 ms grid.
   - Our vocal pitch class per voiced frame is `round(69 + 12·log2(f/440) − tuning_semitones) mod 12`, using the stored instrumental tuning, as production does.
3. **Score.** `S(δ, s)` = the share of melody frames where our vocal, at time t + δ, is voiced with pitch class (melody pc + s) mod 12.
   - s is a transposition (0–11). δ is the offset, YouTube time → our time, on a 0.02 s grid.
4. **Offset range, from durations only.**
   - δ ∈ [min(0, D_ours − D_yt) − 3, max(0, D_ours − D_yt) + 3] s, intersected with the range that keeps the tab inside our recording.
   - If the YouTube upload is X s longer, the extra material is somewhere at the start or end.
5. **Joint offset per YouTube upload.** All tabs of a song that reference the same YouTube id share one offset. δ* maximizes the melody-frame-weighted sum of their S(δ, 0). Tabs for different YouTube ids are aligned separately.
6. **Acceptance.** A tab is accepted only if all four hold:
   - (a) at δ*, s = 0 scores highest of the 12 transpositions
   - (b) S_tab(δ*, 0) ≥ 0.30
   - (c) peak distinctness: the group score at δ* is ≥ 1.5 × the best group score at any δ with 0.5 s ≤ |δ − δ*| inside the range (guards against repeated sections)
   - (d) no drift: offsets fitted separately to the first and second halves of the tab's melody, within δ* ± 0.5 s, differ by ≤ 0.15 s
   
   Tabs tagged `TEMPO_CHANGES` that have only a user alignment are excluded.
7. **Audit (reported, not used for acceptance).** Median distance from each shifted tab beat to our nearest saved beat; tempo ratio; δ*; the second-best peak; per-half offsets.

## Labels on our timeline

**Chord sets.** For each accepted harmony item:
- pitch-class set = `{root} ∪ {root + cumsum(intervals)} mod 12`
- the original fields (root pc, interval stack, inversion) are preserved verbatim
- inversion and bass are recorded but not used, since chroma has no octave

**Quality names** are assigned only for exact interval stacks:

| stack | quality |
|---|---|
| (4,3) | maj |
| (3,4) | min |
| (3,3) | dim |
| (4,4) | aug |
| (2,5) | sus2 |
| (5,2) | sus4 |
| (7,) | power |
| (4,3,3) | dom7 |
| (4,3,4) | maj7 |
| (3,4,3) | min7 |
| (3,3,4) | hdim7 |

Every other stack is **out of vocabulary (OOV)**. It keeps a descriptive name (e.g. `add9` for (4,3,7)) and is **never** replaced by a nearby template. An OOV set that happens to equal one of our 112 sets (e.g. C6 = Am7) is flagged `set_in_vocab`. Its pitch set can be compared exactly, but its **name** cannot. An empty stack (single pitch class) is `single_pc`, excluded from chord metrics and counted.

**Gaps** between harmony items inside a tab are **unannotated**, not "no chord". Hooktheory has no explicit N.C. label, so no-chord recognition **cannot be evaluated** with this source.

**Overlaps.** Where two accepted tabs cover the same time:
- if their pitch sets agree, the label is kept
- if they disagree, the time is `disputed`: excluded from primary metrics and used for inter-annotation agreement

**Key labels** come from the tab's `keys` (tonic and scale intervals). They are used for borrowed-chord and key-change analysis.
- **Diatonic** = chord set ⊆ the annotated scale. For aeolian (natural-minor) keys the raised 7th is added, as in experiment 4.
- **Near a key change** = within 8 beats of a key change inside a tab, or in a tab whose key differs from another accepted tab of the same song.

All labels are written in the **manual-annotation CSV format** (`annotation_template.csv`) with `source = hooktheory`, checked by `validate_annotations.py`, and read by the evaluation through that format alone. Listener-verified CSVs drop in unchanged.

## Evaluation unit

The unit is the algorithm's own: **beat segments** from `beat_segments(saved chroma times, saved beats)`.

**Segment label:**
- the annotated chord covering ≥ 50% of the segment's duration, provided annotated, non-disputed time covers ≥ 50% of the segment
- if annotated time covers ≥ 50% but no single chord does: `boundary` (excluded from primary metrics, reported)
- otherwise: unannotated

**Primary weighting is by segment duration** (seconds). Beat-count metrics are secondary. A MIREX-style time-weighted score over *all* annotated time, boundaries included, is also reported.

## Methods — fixed, nothing tuned on the annotations

| ID | Definition |
|---|---|
| **A** `local` | experiment 3/4 `Dchord_Bfb`, γ = 0.10, κ = 0.013909…, excess-fit weights in `CHORD` beats, softmax(r/0.02) in `LOW_EVIDENCE` beats, abstain in `INSUFFICIENT` |
| **B** `rep_b0.04` | A plus experiment 4's repetition-aligned prior (M3r), β = 0.04, R = 2, candidates more than 6 beats away, top 8, offsets ±3/±4. Computed on the whole song's saved chroma |
| **B0** `rep_b0` | the B code path with β = 0. **Must equal A exactly** |
| secondary (descriptive only) | M3r at β ∈ {0.01, 0.02, 0.08}; M3 vocab and M4 section at β = 0.04; M2 key at β = 0.01 |

- **Top-1** = argmax of the method's chord weights.
- **Ranking for top-k** = top-1 first, then the remaining chords by adjusted fit `r − β·pen`. For A that is r.
- **Abstention** (`INSUFFICIENT`) is counted as wrong in coverage-inclusive metrics. Coverage-conditional versions are also reported.

## Metrics

| | Metric |
|---|---|
| A | **Exact-set accuracy**: predicted pitch set = annotated set (annotated sets that are in vocabulary). **Exact-name accuracy**: annotated quality in vocabulary and (root, quality) among the predicted set's interpretations |
| B | **Root accuracy**: predicted root (any interpretation of a merged set; strict first-interpretation root also reported) = annotated root. All non-single-pc labels |
| C | **Jaccard** of predicted and annotated sets: mean, and share ≥ 0.5. All labels |
| D | **Top-3 / top-5 recall** of the exact annotated set |
| E | Every metric **duration-weighted** (primary) and per beat (secondary), overall and **per song**. The pooled figure is reported along with the song-mean, so one song cannot dominate unseen |
| F | **Confusion categories**, first match wins, defined in this order:<br>correct; abstain; same root major↔minor third; triad ↔ its seventh (same root, sets differ by one tone, one ⊂ other); sus ↔ power (same root); relative major/minor (roots 3 semitones apart, 2 shared tones); missing root (predicted ⊂ annotated, root absent); other subset/superset; root a fourth/fifth away; shares ≥ 2 pcs; shares ≤ 1 pc |
| | **No-chord**: not measurable with this source (stated) |

## Confidence analysis

**Per beat:** top prediction, label, correct (exact set), r_best, excess c_best, r margin (best − second), the top chord's posterior weight under softmax(r/0.02), I_c, the gate (c_best ≥ γ) and status.

| Analysis | What is reported |
|---|---|
| gate thresholds | γ ∈ {0.05, 0.075, 0.10, 0.125, 0.15, 0.20}: accuracy of accepted vs rejected beats, coverage |
| ranking power | AUROC of c_best, margin, posterior weight, r_best and I_c for predicting exact-set correctness, and for Jaccard ≥ 0.5 |
| coverage–accuracy curve | ordered by c_best |
| reliability | binned by c_best |
| overconfidence | wrong predictions with posterior weight ≥ 0.9; correct predictions in `LOW_EVIDENCE` |
| calibration | leave-one-song-out logistic calibration of P(correct \| c_best, margin): Brier score, reliability table. **Labelled "calibrated on these development annotations; not independently validated."** |

## Repetition-prior analysis

1. Change rate vs A.
2. Fixes, harms and net on annotated beats; song-cluster bootstrap 95% CI (10,000 resamples, seed 20261128).
3. Net split by:
   - local status
   - local margin bucket
   - recurring vs one-off annotated chords:
     - **one-off** = the annotated set occupies ≤ 2 annotated segments and ≤ 3% of that song's annotated segments
     - **recurring** = ≥ 10%
   - diatonic vs borrowed
   - near-key-change vs not
4. A β sweep (0.01, 0.02, 0.04, 0.08), **descriptive only**. The recommendation is not changed by choosing the best β on these labels.

## Compatibility effects

**Notes included:** a sung note qualifies if ≥ 80% of its duration lies in annotated, non-disputed time whose labels are all in-vocabulary sets.

**Two compatibility vectors per note:**
- **H_ref**: per segment, the overlap-weighted tier vectors of the annotated chords in that segment, aggregated over the note exactly like predictions
- **H_pred**: method A and method B

**Reported:**
- |H_pred(sung pc) − H_ref(sung pc)|: mean, share ≥ 1/3 (one tier), share ≥ 2/3
- mean |ΔH| over all 12 pcs
- the cross-tab of "chord wrong" × "sung-note score materially changed": wrong chord with |ΔH| < 0.1 = "label wrong, score right"
- production's calibrated score against H_ref, as a secondary reference

H_ref is **a reference under our own tier rules**, not perceived correctness.

## Outputs

| Kind | Files |
|---|---|
| this directory | `protocol.md`, `annotation_sources.md`, `ANNOTATING.md`, `annotation_template.csv`, `validate_annotations.py`, `prepare_hooktheory.py`, `real_chord_validation.py`, `report.py`, `results.json` |
| generated reports | `alignment_audit.md`, `chord_accuracy.md`, `confidence_analysis.md`, `repetition_prior_analysis.md`, `failure_examples.md` |
| handwritten | `failure_analysis.md`, `summary.md` |
| archive, `data/experiment_archives/axis1_real_chord_validation/` | the Hooktheory source copy (CC BY-NC-SA 3.0, not tracked by Git), aligned label CSV, per-beat and per-note tables |
