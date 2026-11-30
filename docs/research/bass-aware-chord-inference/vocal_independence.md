# Vocal independence with bass evidence

Code: `vocal_independence_bass.py` → `results/vocal_independence_bass.json`. These are new original synthetic
recordings. Two progressions (I–vi–IV–V with 7ths, and i–iv–V–i) × 11 vocal variants:
- the previous eight: chord tones, extensions, dissonant, low register, high register, loud (+6 dB), quiet (−12 dB),
  none;
- three new ones: **timbre** (bright 'i' vowel throughout), **doubling** (an octave-lower double at −6 dB, which is
  the closest a vocal gets to the bass register), and **reverb** (1.5 s exponential tail, 50% wet).

The instrumental (`other`, `bass`, `drums`) is reused from one render per progression and is identical across
variants. Beat grid known, 32 beats per case. Bass tracks come from the (clean or Demucs) bass stem. Each variant
is compared with the "none" variant of the same progression.

**Level 1, clean stems.** Chord inference reads `other`, `bass` and `drums` only. Every method, bass-aware included,
gives **bit-identical weights** across all 11 variants (max JSD 0, max compatibility change 0).

**Level 2, full mix through Demucs** (seeded). Vocal leakage into `other` and into the bass stem is the only path.
Columns:
- **max JSD**: maximum per-beat JSD of the interpretation weights;
- **max Δcompat**: maximum change of any H value;
- **top-1 changes**: beats whose top interpretation changed, out of 2 × 10 × 32 = 640 compared beats;
- **sung-pc shift**: mean and maximum change of H at the sung pitch class. Positive means leakage favours the
  singer.

| method (operating point) | max JSD | max Δcompat | top-1 changes | sung-pc shift mean / max |
|---|---|---|---|---|
| production baseline | 0.311 | 0.404 | 19 | −0.007 / +0.013 |
| A cosine (sharp) | 0.536 | 0.631 | 16 | −0.006 / +0.005 |
| B cosine + bass (sharp) | 0.544 | 0.634 | 18 | −0.007 / +0.007 |
| C uniform HMM | 0.012 | 0.028 | 0 | 0.000 / +0.000 |
| D learned HMM | 0.035 | 0.104 | 0 | 0.000 / +0.001 |
| E bass + uniform HMM | 0.004 | 0.004 | 0 | 0.000 / +0.000 |
| F bass + learned HMM (CREPE) | 0.001 | 0.002 | 0 | 0.000 / +0.000 |
| F_pyin (sharp) | 0.009 | 0.010 | 0 | 0.000 / +0.000 |
| F_pyin (intermediate) | 0.041 | 0.055 | 0 | 0.000 / +0.001 |
| F_pyin (calibrated) | 0.051 | 0.088 | 0 | 0.000 / +0.001 |

Findings:
1. **Bass evidence does not make chord inference more vocal-sensitive.** No variant changes a top interpretation
   for any HMM method, with or without bass, and the bias toward sung pitch classes is at most +0.001.
2. **The largest vocal effects are on the frame-independent methods (baseline, A, B).** They come from the loud
   and chord-tone variants: up to 0.63 compatibility change on a single beat.
   - These shifts go **against** the sung pitch class on average (−0.006 to −0.04 for "loud"). Leakage blurs the
     chroma rather than adding the sung note to the chord.
   - Temporal context removes them.
3. **The doubling variant (octave-lower double) was never the worst case for any bass-aware method.** The worst
   cases were the high-register, quiet and extension variants, at ≤ 0.055 change for F_pyin. Neither the vocal
   double nor reverb leaked into the Demucs bass stem enough to move the bass evidence. The extraction suite's
   "contamination" condition (low, loud vocal plus a piano doubling the bass) separately gave Demucs pYIN bass
   accuracy 0.90 (`bass_ground_truth_validation.md`).

**Limits.**
- Synthetic formant voice, two progressions, one Demucs seed.
- Real vocals with strong low harmonics (bass singers, vocal fry, heavy chest voice near 80–120 Hz) are not
  represented.
