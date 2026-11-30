# Paradise (Sade) — diagnostic after freezing

Code: `paradise_bass.py` → `results/paradise_bass.json`; per-beat timelines in the archive. **This was never used for
selection or tuning, and there are no chord labels for this recording.** Paradise shows what a candidate does to a
real song. It cannot show what is right.

**Setup.**
- Same saved stems and the same 278 notes as production, 362 beats, tuning +12 ¢.
- Only the chord weights change. Note aggregation, the local-reference mask, informativeness abstention, Table B and
  the context rules are the production functions.
- **Check:** production weights reproduce the stored harmonic-fit index exactly (0.7483 / context-adjusted 0.7606).
- For interpretation-level candidates the per-segment point H comes from each interpretation's own Table B row.

## Bass on Paradise

- **The Demucs bass stem reads F on almost every beat.** On the beats where pYIN is reliable, 100% are F. CREPE tiny
  reads F on 74% of beats and E♭ on 25%. The bass is essentially an F pedal or F-rooted riff under the alternation
  that the chroma reads as F-minor and B♭ chords.
- **pYIN's reliability is low on this real bass:** q ≥ 0.5 on only 16% of beats, median q 0.31. CREPE reports
  reliable bass on 99% of beats. The bass-aware candidates therefore differ mainly in how strongly they let this
  F pedal act.

## Results

| candidate | index | context-adj. | F5 | Fm / Fm7 | B♭ triad | B♭7 | F family | B♭ family | one-beat flips | top changes | per-note \|ΔH\| mean / share > 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production | 0.748 | 0.761 | **0.27** | 0.13 | 0.22 | 0.01 | 0.47 | 0.32 | 19 | 246 | — |
| A cosine (sharp) | 0.749 | 0.758 | 0.02 | 0.26 | 0.07 | 0.05 | 0.43 | 0.33 | 28 | 262 | 0.07 / 26% |
| D learned HMM (sharp) | 0.765 | 0.780 | 0 | 0.38 | 0.06 | 0.19 | 0.51 | 0.35 | 4 | 99 | 0.13 / 36% |
| D (intermediate) | 0.760 | 0.774 | 0 | 0.35 | 0.04 | 0.25 | 0.49 | 0.35 | 3 | 108 | 0.13 / 38% |
| F, CREPE bass (sharp) | 0.743 | 0.758 | 0 | 0.25 | 0.04 | 0.07 | **0.87** | **0.13** | 3 | 43 | 0.17 / 51% |
| F, CREPE (calibrated) | 0.739 | 0.753 | 0 | 0.27 | 0.07 | 0.12 | 0.78 | 0.19 | 2 | 66 | 0.13 / 41% |
| F_pyin (sharp) | 0.751 | 0.770 | 0 | 0.43 | 0.06 | 0.10 | 0.74 | 0.22 | 3 | 67 | 0.14 / 41% |
| **F_pyin (intermediate, recommended)** | 0.755 | 0.771 | 0 | 0.41 | 0.06 | 0.15 | 0.74 | 0.23 | 6 | 82 | 0.14 / 42% |
| F_pyin (calibrated) | 0.747 | 0.760 | 0 | 0.41 | 0.05 | 0.15 | 0.78 | 0.19 | 5 | 67 | 0.14 / 44% |

"F family" and "B♭ family" are the top-chord time shares of the F-rooted and B♭-rooted chords. The top
interpretations of the recommended candidate are Fm7 145 beats, F7 89, B♭7 53, B♭ 23, Fmaj7 21, Gm7 11.

## Observations

1. **The F5 artifact is gone with every cosine-based candidate:** 27% → 0–2%. This was the previous study's result,
   and it holds with bass.
2. **Flicker:** temporal context cuts one-beat flips from 19 (production) and 28 (cosine alone) to 2–6. Top-chord
   changes fall from 246 to 43–108.
3. **The bass pulls the harmony toward F.**
   - With CREPE bass at the sharp point, B♭-family time falls from 35% (D) to 13%, and F-family time rises to 87%,
     including 88 beats of F:sus2.
   - That is the expected effect of a pedal under a strong bass weight: the bass makes "a chord on F" more likely
     than "B♭ over F".
   - With pYIN (weak q on this recording) the shift is moderate (B♭ family 22–23%).
   - **Which reading is right is not knowable without labels.** B♭/F over a pedal and an F-rooted sus/7th voicing
     contain largely the same pitch classes.
4. **B♭ vs B♭7:** D moves the production's B♭ triad (22%) to mostly B♭7 (19–25%). F_pyin keeps B♭7 at 10–15%. Since
   the E♭ that makes B♭ into B♭7 is also what the chroma sees as the ♭7 of Fm7, this is the same pitch-class
   ambiguity, not a bass effect.
5. **Fm vs Fm7:** all HMM candidates prefer Fm7 (35–43% of time) over Fm (0–0.6%).
6. **Index:**
   - The recommended candidate gives 0.755 (+0.007) and context-adjusted 0.771 (+0.010).
   - The CREPE-based F gives 0.743 (−0.006).
   - 41–51% of notes move by more than 0.1, and 11–17% by a full tier.

   **This is a large per-note change for a song-level index that moves by under 0.01.** It mostly reflects F7 vs
   Fm7 (A vs A♭) and B♭ vs F-rooted readings, which change the tier of A♭, A and D. None of these differences
   can be called an improvement without a listening check.

## Not done

Nothing was tuned on Paradise. The pedal behaviour (point 3) is a known risk of bass-aware inference
(`limitations.md`) and is a priority for the listening review.
