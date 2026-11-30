# Temporal, tonal and structural context

All context uses instrumental evidence only (accompaniment chroma) plus chord-label statistics learned from dev
annotations. No vocal, no annotated future chords, no annotated keys at runtime.

## Temporal context — the most robust improvement

| held-out Δ MAE vs production (sharp point) | Billboard | Billboard 0.5 s grid | POP909 audio | POP909 symbolic | GuitarSet perf. | GuitarSet instr. |
|---|---|---|---|---|---|---|
| HMM, uniform switches | −0.024 | −0.025 | −0.035 | −0.030 | −0.007 (n.s.) | −0.007 |
| HMM, learned root-motion/quality transitions | **−0.032** | **−0.032** | −0.037 | −0.038 | **−0.019** | **−0.018** |
| neighbour chroma smoothing (1, ½) | −0.014 | −0.017 | −0.016 | −0.020 | — | — |
| fixed bar window instead of beat (GuitarSet dev, production) | | | | | −0.016 | |

- Forward–backward **marginals** (not a Viterbi path) were used throughout, so each beat keeps a distribution.
- Learned transitions beat uniform switches on all six conditions; the learned table is rotation-invariant
  (quality → interval → quality counts) and transfers from Billboard labels to GuitarSet audio.
- Stickiness: the sharp operating point prefers very sticky chains (p_stay 0.85–0.993); the calibrated point
  prefers p_stay 0.3–0.5 with learned transitions. Billboard chords last a median 3 beats (p_stay ≈ 0.67 if
  geometric), so the sharp optimum is partly compensating for the sharp emissions.
- On Paradise, HMM candidates cut one-beat A–B–A flips from 19 to 3–4 and top-chord changes from 246 to 81–102.
- HMM smoothing makes chord inference **less** sensitive to vocal leakage (`vocal_independence_analysis.md`).
- Consistent with Cho & Bello (2014): temporal smoothing is among the most important components.

## Global tonal context — real but small, and mostly chord-type frequency

| held-out Δ MAE (sharp) | Billboard | POP909 audio | GuitarSet perf. |
|---|---|---|---|
| soft key prior (tonic from accompaniment chroma, chord-given-tonic table) | −0.030 | −0.041 | −0.034 |
| song-independent chord-quality frequency **placebo** | −0.025 | −0.038 | −0.031 |
| key prior rotated by a tritone (dev) | +0.013 | | |

- 85–93% of the key prior's gain is reproduced by a prior that knows nothing about the song: "chords are usually
  major/minor/dom7/min7, rarely power/sus/dim/aug". This repeats experiment 4's finding (≈ 40% placebo share of the
  vocabulary prior's gain) with external labels, and more strongly.
- The genuinely tonal part shows where it should: choosing major vs minor when the third is weak (Billboard weak
  thirds: family 0.646 vs 0.588 placebo).
- **Risks:** the Billboard table is mode-agnostic (Billboard annotates tonic, not mode) and the corpus is mostly
  major, so it can push an ambiguous F5 toward F major in a minor/modal song — which is what happened on Paradise
  (F major became a top chord on 65–77 beats under the key/quality priors, against chroma that supports F-dorian
  Fm7). The key prior is also the context most affected by vocal leakage (up to 19% top-chord changes), because
  the whole-song key estimate absorbs leaked vocal. A hard diatonic filter would be wrong for 14% of Billboard chord
  time; nothing here supports one.
- POP909's table has mode; its key prior was still mostly placebo-reproducible at the sharp point.

## Structural repetition

| held-out Δ MAE (sharp) | Billboard −0.026 | POP909 audio −0.035 | GuitarSet −0.003 (n.s.) |
|---|---|---|---|

Averaging logits with the 8 most similar 5-beat contexts elsewhere in the song helps whole songs (Billboard,
POP909) but not 20-second excerpts. It overlaps with the HMM (greedy combination added it on Billboard dev only
after the HMM and key prior). Repeated sections have identical chords only 53% of the time, so it must stay soft.

## How much should surrounding harmony influence a beat?

Enough to resolve ties, not enough to overwrite clear local evidence. In numbers: the best held-out systems
combine sharp local scores with sticky temporal marginals; on clear-third Billboard segments the combined model's
error is half the baseline's (0.055 vs 0.107), so context did not damage clear evidence on average. Where local
evidence is clear and context disagrees (e.g. a genuine one-beat passing chord), a sticky HMM will smooth it away;
11% of Billboard chords last ≤ 1 beat, and their accuracy was not analysed separately — see `limitations.md`.
