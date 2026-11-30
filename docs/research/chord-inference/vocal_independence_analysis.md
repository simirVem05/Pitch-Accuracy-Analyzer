# Vocal independence of chord inference

Script: `vocal_independence.py`; results `results/vocal_independence.json`. Two new original progressions
(I–vi7–IVmaj7–V7 in C; i–iv7–V7–i in A minor), 8 bars at 100 BPM, rendered with the project's synthesizer. The
instrumental (other / bass / drums) is **bit-identical** across variants (asserted); only the vocal changes:
chord tones, extensions (9/6/11), deliberate dissonance (♭9, ♭5, …), low register (C3 octave), high register (C5),
loud (+6 dB), quiet (−12 dB), none. Chord-statistics components come from Billboard dev labels; nothing reads the
vocal, and no method chooses chords by compatibility with the sung note.

## Level 1 — clean instrumental stems

Chord weights are **identical** across all 8 variants for every method (production, cosine sharp, uniform and
learned HMM, key prior, repetition, calibrated). Chord inference reads only `other`; the vocal reaches only the
accompaniment guard (status PRESENT for every vocal variant).

## Level 2 — full mixture through real Demucs (htdemucs, seeded)

Change of chord inference relative to the no-vocal run, averaged over the 7 vocal variants:

| method | JSD of weights (pop / minor) | top-1 changed (pop / minor) | mean |ΔH| (pop / minor) | change of H at the sung pitch classes (pop / minor) |
|---|---|---|---|---|
| production | 0.023 / 0.026 | 1.8% / 4.9% | 0.009 / 0.008 | −0.011 / −0.004 |
| cosine sharp | 0.011 / 0.024 | 1.8% / 4.5% | 0.004 / 0.008 | −0.010 / −0.005 |
| HMM uniform | 0.000 / 0.000 | 0% / 0% | 0.000 / 0.000 | 0.000 / 0.000 |
| HMM learned | 0.000 / 0.000 | 0% / 0% | 0.000 / 0.000 | 0.000 / 0.000 |
| key prior | 0.020 / 0.020 | 9.4% / 4.9% | 0.009 / 0.008 | −0.009 / −0.006 |
| repetition | 0.001 / 0.016 | 0% / 1.8% | 0.001 / 0.005 | 0.000 / −0.009 |
| calibrated (Pearson τ 0.1) | 0.007 / 0.010 | 1.8% / 4.9% | 0.014 / 0.015 | +0.002 / −0.008 |

Per variant (production / calibrated, pop progression), the change of H at the sung pitch classes ranges from
−0.042 (loud vocal) to +0.013 (high register) for production and up to **+0.035** (high register) for the
calibrated weights.

## Conclusions

- **No self-reinforcing bias in the baseline:** leakage mostly *lowers* the compatibility of the sung pitch classes
  (the leaked vocal adds pitch classes that do not fit the accompaniment's chord, so templates fit worse), rather than
  bending the harmony toward the singer.
- **Temporal marginals (HMM) make inference markedly more robust** to leakage — the per-beat perturbation does not
  survive the sticky chain.
- **The key prior is the most susceptible** (top-1 changes up to 9–19% per variant): its whole-song tonic estimate
  is computed from `other`, which contains leaked vocal. If a tonal prior is integrated, estimating the key from a
  vocal-free signal (or downweighting vocal-active frames) should be considered.
- **Diffuse (calibrated) weights show a small positive bias** in one condition (+0.035): with flat weights, a little
  leaked energy at the sung pitch class shifts mass toward chords containing it. Combined with temporal marginals
  this effect should shrink, but it was not measured for the calibrated HMM specifically.
- These are two synthetic progressions with a synthetic voice that Demucs separates well; real vocals with reverb
  and doubles leak more (Paradise: vocal/other envelope correlation 0.09 while voiced).
