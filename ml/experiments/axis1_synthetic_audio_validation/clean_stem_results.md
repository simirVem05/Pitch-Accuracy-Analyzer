# Clean-stem results (separation bypassed; production chroma, beats, CREPE, segmentation, scoring)

**Mode `clean`:** `run_backend(full_mix.wav, axis1_method="chord_v1")` with `main.separate` replaced by a loader that returns the generated stems. Everything after separation is production code. Voice model v2 (see `full_pipeline_results.md` for why v1 was replaced). Raw data: `results.json → cases.*.clean`.

## Per case

- **beat F:** ±70 ms
- **notes R/P:** GT recall / detected precision
- **pc:** pitch-class accuracy of matched notes
- **chords:** time-weighted over the music, tracked beats (`exact (true beats)` = the same chroma segmented at the generated beats)
- **MAE:** |backend H − oracle H| per detected note, oracle = the same Table B rules on the generated chords
- **index:** chord_v1 song index; *oracle* = generated chords on detected notes; *intended* = generated chords and notes

| case | beat F | tempo | notes R/P | pc | root | exact (true beats) | MAE | index | oracle | intended | context idx | legacy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 01 major | 0.99 | correct | 1.00/0.95 | 1.00 | 1.000 | 0.999 (1.000) | 0.003 | 0.996 | 1.000 | 1.000 | 0.996 | 1.000 |
| 02 minor | 0.99 | correct | 1.00/0.96 | 1.00 | 1.000 | 1.000 (1.000) | 0.013 | 0.922 | 0.914 | 0.908 | 0.922 | 0.913 |
| 03 extensions | 0.99 | correct | 1.00/1.00 | 1.00 | 1.000 | 1.000 (1.000) | 0.001 | 0.786 | 0.786 | 0.780 | 0.786 | 0.690 |
| 04 conflicts | 0.99 | correct | 0.94/1.00 | 1.00 | 1.000 | 1.000 (1.000) | 0.016 | 0.813 | 0.810 | 0.810 | 0.813 | 0.779 |
| 05 passing/neighbour | 0.99 | correct | 1.00/1.00 | 1.00 | 1.000 | 0.980 (0.979) | 0.005 | 0.912 | 0.913 | 0.918 | 0.926 | 0.924 |
| 06 chord changes | 0.99 | correct | 1.00/1.00 | 1.00 | 1.000 | 1.000 (1.000) | 0.004 | 0.864 | 0.861 | 0.886 | 0.864 | 0.988 |
| 07 drumless | **0.56** | correct | 0.95/1.00 | 1.00 | 1.000 | 1.000 (1.000) | 0.007 | 0.995 | 0.998 | 1.000 | 0.995 | 1.000 |
| 08 70 BPM | 0.98 | correct | 1.00/0.95 | 1.00 | 1.000 | 1.000 (1.000) | 0.006 | 0.995 | 0.999 | 1.000 | 0.995 | 1.000 |
| 08 120 BPM | 0.99 | correct | 0.94/1.00 | 1.00 | 1.000 | 1.000 (1.000) | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.997 |
| 08 180 BPM | **0.67** | **half time** | 0.96/0.94 | 0.96 | 0.962 | **0.692** (0.972) | 0.028 | 0.976 | 0.997 | 1.000 | 0.976 | 0.999 |
| 09 +40 c | 0.99 | correct | 0.91/0.95 | 0.95 | 1.000 | 1.000 (1.000) | 0.004 | 0.996 | 0.999 | 1.000 | 0.996 | 0.965 |
| 09 −40 c | 0.99 | correct | 0.95/1.00 | 1.00 | 1.000 | **0.251** (0.250) | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.997 |
| 10a a cappella | no beats | — | 1.00/0.91 | 1.00 | — | — | — | **unscored** | — | — | — | **None** |
| 10b weak (−30 dB) | 0.99 | correct | 0.95/1.00 | 1.00 | — | (chroma 0.999 exact) | — | **unscored** | — | — | — | **None** |

## Aggregate (clean)

| metric | value |
|---|---|
| vocal notes matched | **369 / 380 (97.1%)**; detected precision 97.7%; pitch-class accuracy 99.4% |
| beat F (±70 ms), 13 cases with drums | mean 0.93, median 0.99 |
| chord root accuracy | **99.7%** (mean over 13 sounded cases) |
| exact chord-set agreement | 91.7% (tracked beats); 93.9% (true beats) |
| chord-set Jaccard | 0.977 |
| evidence status (music time) | `CHORD` ≥ 97% in every case except 180 BPM (83% `CHORD`, 17% `LOW_EVIDENCE`); `INSUFFICIENT` 0 |
| compatibility error vs oracle | MAE **0.007**; 2.6% of notes off by more than 0.1 |
| legacy fields and graph identical between legacy and chord_v1 modes | 14 / 14 |

## Does the score separate the intended categories? (pooled clean; matched notes)

| GT category (Table B under the generated chord) | n | chord_v1 mean H | expected | context-adjusted | legacy `key_compliance` |
|---|---|---|---|---|---|
| chord tone (T1) | 289 | **0.991** | 1.000 | 0.991 | 0.995 |
| extension (T2) | 13 | **0.669** | 0.667 | 0.669 | 0.534 |
| tension (T3) | 12 | **0.413** | 0.333 | 0.525 | 0.279 |
| clash (T4) | 6 | **0.047** | 0.000 | 0.047 | 0.000 |
| spans two chords | 6 | 0.718 | 0.756 | 0.718 | 0.977 |

**Paired A/B tests:** identical rhythm and accompaniment; only the listed notes differ.

| case | changed pairs | pass A H | pass B H | B < A (chord_v1) | B < A (legacy) |
|---|---|---|---|---|---|
| 02 minor (C#/Am, F#/Dm, G/E) | 3 | 0.991 | 0.204 (expected 0.111) | 3 / 3 | 3 / 3 |
| 04 conflicts (C#/C, A♭/F, G#/G, E♭/C) | 4 | 0.986 | 0.178 (expected 0.167) | 4 / 4 | 4 / 4 |
| 05 embellishment vs chromatic leap | 4 | 0.333 → **context 0.667** | 0.167 → context 0.167 | instantaneous 2 / 4, **context 4 / 4** | 1 / 4 |

**Context behaviour (case 05, clean):**
- All 4 intended embellishments were lifted from ⅓ to ⅔: F over C, B♭ over F and C over G (PASSING), and F# over C (NEIGHBOR).
- None of the 4 chromatic-leap substitutes, in the same rhythm, was lifted.
- **SUSPENSION and ANTICIPATION did not fire.** v1 segmentation merged each re-articulated same-pitch pair into one note: F 20.86–22.62 s, and C 26.30–28.06 s. Each merged note is scored duration-weighted across both chords (0.78 and 0.80 instead of ⅓). This is a segmentation interaction, not a rule defect, and the rules cannot be exercised on v1 notes.

**Chord changes (case 06):**
- chord_v1 tracks the duration-weighted oracle on the detected spans. Examples: B spanning G→C 0.775 vs oracle 0.772; F spanning F→G 0.548 vs 0.539.
- Notes beginning just after a change score 1.0, as expected.
- Detected spans start about 40–100 ms late (onset scoop and voicing gate), so they differ slightly from the intended spans.
- **Legacy scores all 7 boundary notes 0.86–1.0.** Its ±1-beat window shift picks the more favourable chord, so it cannot express a partial fit.

## Accompaniment-side failures with clean stems

1. **Half-time beat tracking at 180 BPM.** librosa reports 89.1 BPM (mean-IBI 90.0). Each segment is two beats long and, with a beat phase off by one, straddles chord changes. Recognition becomes F → Fmaj7 and Am → Am7: the union of adjacent chords. Exact agreement is 69% with tracked beats and **97% with the true beats**, so this is a beat-tracking failure. Compatibility is barely affected here (MAE 0.028) because the melody is all chord tones.
2. **Drumless intro and outro (07).** Beats are tracked only from 10.0–21.4 s (recall 38%; precision 100%). The median-IBI extrapolated grid lands within 70 ms of a true beat for 81% of its edges (median error 32 ms). Chords stay 100% exact because the synthetic tempo is constant. A real rubato intro would be harder.
3. **−40 c tuning: a production DSP bug, not a chord-model failure.**
   - The tuning estimate is right (−39 c), but the chroma receives only ⅓ of the correction (`repro_tuning_units.py`).
   - The residual −26 c leaks every chord tone into the pitch class below: C → B, G → F#. So C reads as Cmaj7, F as Fmaj7, G as Gmaj7, and exact agreement falls to **25%**. Roots stay 100% correct.
   - Recomputing CENS from the same `other` stem with the tuning in the right units (diagnostic only) gives **100% exact**.
   - At +40 c the leak goes upward (C → C#), which matches no vocabulary chord better, so recognition survived (100%).
   - Compatibility was unaffected in this case (MAE 0.000), because chord tones of C are also chord tones of Cmaj7. A sung B over C would have scored T1 instead of T2.
4. **The a cappella guard works on clean stems.** 10a has an `other` RMS of 0, and 10b has an `other`/vocal ratio of 0.0245, below 0.04. Both are unscored by legacy and chord_v1 (`NO_HARMONIC_REFERENCE`). For 10b this means a real, though −30 dB, accompaniment was not used. Its chroma would have given 99.9% exact chords.

## Vocal-side failures with clean stems

There were 11 unmatched notes (380 − 369), and 3 matched notes with the wrong pitch class (2 at 180 BPM, 1 in 09 +40 c).
- **Unmatched notes:** 04 C5 4.0 s; 07 C4 24.4 s and D4 27.4 s; 08-120 B4 6.4 s and 14.4 s; 08-180 C5 1.73 s and 8.73 s; 09+40 F4 12.4 s and C5 13.6 s; 09−40 C5 13.6 s; 10b C5 13.6 s.
- **The one inspected in detail,** C5 at 13.6 s in the case-01 material, which recurs in 3 cases: CREPE's confidence on the synthetic vowel fluctuated between 0.39 and 0.85 around the production 0.60 gate, so only 42% of the note survived voicing. The others were classified automatically: pitch frames wrong or unvoiced means pitch tracking; frames right means segmentation.

These are CREPE confidence-gating and v1 segmentation behaviours on this voice, not chord_v1.
