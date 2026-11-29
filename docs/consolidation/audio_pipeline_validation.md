# Audio-processing pipeline validation (consolidated backend)

Two sources of evidence, both run through the unmodified consolidated pipeline:

- **Paradise** (Sade, the one real recording on disk): real Demucs, real CREPE, Gemini off.
  Stage audit by `ml/experiments/backend_consolidation/paradise_analysis.py` (output Git-ignored in
  `data/real_audio_validation/paradise_consolidated/paradise_analysis.json`). No ground truth exists for
  it, so these are consistency and plausibility checks, not accuracy measurements.
- **27 synthetic recordings** with exact ground truth (`scripts/run_synthetic_axis1_validation.py`),
  clean stems and full pipeline (real Demucs). Summary in
  `ml/experiments/backend_consolidation/synthetic/results_summary.json`, compared with the last
  pre-consolidation results (v2 harmonic profile, V1 segmentation).

Verdict scale: **reliable** (measured, no open defect) · **usable with known limits** · **needs work** · **unverified**.

## Demucs separation — usable with known limits

| check | evidence | result |
|---|---|---|
| stems reconstruct the mix | Paradise: sum of stems vs the decoded MP3 after aligning a 1,105-sample (25 ms) decoder offset | residual 4.6% of mix RMS |
| alignment between stems | same model output, same length; fresh run vs previous run's saved stems | bit-identical (seeded); synthetic 27/27 bit-identical to the recorded stems |
| vocal leakage into `other` | Paradise: correlation of 20 ms envelopes of `vocals` and `other` while voiced | 0.09 (little vocal-shaped energy in `other`); band level ratio 0.65, a normal mix |
| instrumental leakage into `vocals` | Paradise: 14.4% of vocal-stem energy falls in CREPE-unvoiced frames; 23% of vocal-active frames (> −26 dB of the stem's p95) are unvoiced | not separable from consonants, breaths and gated backing vocals without listening — **unverified** |
| accompaniment-presence decisions | synthetic, both modes | **0 contradicting decisions** of 27 (identical to before); Paradise PRESENT |
| a cappella | 5 synthetic a cappella cases, both modes | all ABSENT → Axis 1 `null`, A440 |
| quiet accompaniment | synthetic `10b` (weak), `11b` (−20 dB), `11c` (−45 dB); unit test at −30 dB | 10b and 11b PRESENT_QUIET, 11c ABSENT (as intended); `11d` partial accompaniment PRESENT with the unaccompanied half abstaining per note |
| melody doubling | `11e_melody_doubling` (accompaniment = the melody only) | accepted as PRESENT, and its 20–21 notes score H ≈ 0.98 against the doubled melody: the known blind spot, and the only notes on the whole synthetic set scored without sounded harmony |

Known limits: the guard is a heuristic from synthetic data; an unrealistic voice can be routed entirely into `other`.

## CREPE pitch tracking — usable with known limits

| check | Paradise | synthetic |
|---|---|---|
| coverage | 40.6% of frames voiced (raw confidence ≥ 0.6 on 45%) | — |
| confidence of voiced frames | median 0.87, p10 0.65 | — |
| voiced frames while the vocal stem is near-silent (< −26 dB of p95) | 457 of 4,426 (10%) — quiet tails or false detections, **unverified** | — |
| octave errors | 11 adjacent-note octave jumps, 1 short A-B-A octave excursion | — |
| frames > 50 ¢ from their note's target | 12.8% (scoops, glides, wide vibrato) | — |
| within-note stability | cents std median 25 ¢, p90 92 ¢ | — |
| pitch class of matched notes | — | 0.963 clean / 0.953 full |

Low coverage on Paradise (40.6%, vs a 67.5% median on the 63-song store) is the main reason a large share of
the vocal is unscored. Whether the 10% of voiced frames in near-silent stem regions are real singing needs a listen.

## Note segmentation (canonical) — reliable for merging, needs work at boundaries

| check | evidence | result |
|---|---|---|
| reproduces the training notes | 63 songs, 31,803 notes vs stored schema-2 `notes.npz` | **bitwise identical** |
| false merging across silence | Paradise notes bridging a gap > 0.5 s | **0** (V1: 30, up to 3.5 s) |
| | synthetic ground-truth notes merged into one detected note | clean 22 → 12, full 86 → 45 |
| voiced vs span duration | Paradise | span 88.6 s vs voiced 88.0 s (V1: 144.1 s vs 88.5 s) |
| false splitting (vibrato / ornaments) | Paradise: short (< 0.15 s) A-B-A splits of 1–2 semitones | 14 of 278 notes; 73 notes < 0.1 s (6.3% of note time) |
| boundary accuracy | synthetic median onset error (median over cases) | 60 ms clean, 97 ms full (unchanged) |
| note recall (≥ 50% of a ground-truth note covered by one detected note) | synthetic | 0.968 → 0.930 clean, 0.863 → 0.812 full |
| frame → note mapping | unit tests; parity | contours equal the source frames; disjoint, time-ordered |
| same inputs to both axes | pipeline | one `notes` list; ids shared in the response |

The recall drop is mostly the metric rewarding V1's bridging: 69% of the newly unmatched ground-truth notes are
less than half voiced in CREPE's track (median 35%), so no segmentation that refuses to bridge silence can cover
50% of them. The remainder are genuine boundary changes — splits at short gaps whose medians differ by > 100 ¢,
and onsets absorbed into the previous note — and the inherited vibrato over-splitting. These are the next
segmentation issues to inspect; no change was made.

## Chroma extraction — reliable

| check | evidence | result |
|---|---|---|
| tuning units | unit test on ±40 ¢ triads; synthetic ±40–49 ¢ cases | chroma stays on the chord (< 0.1 non-chord mass); chord accuracy at ±40–49 ¢ unchanged from the post-fix results |
| pitch-class indexing | synthetic chord root accuracy | 0.950 clean / 0.987 full (identical to before) |
| timestamp alignment | CENS frames at hop 512 / 22,050 Hz; beat segments built on the same clock | Paradise beat segments: median 0.604 s = one beat at 99.4 BPM |
| weak accompaniment | Paradise `INSUFFICIENT` song time | 1.6% |
| contamination | Paradise: the most frequent top chord is F5 (95 of 362 segments) | consistent with the measured real-song error class "power chord for triad" (third quiet in `other`) — **needs work** in recognition, not in chroma |

## Beat tracking — usable with known limits

| check | Paradise | synthetic |
|---|---|---|
| tracked coverage | 334 beats, 1.09–201.57 s, 92% of the analysis span; 0.5% of note time on the extrapolated grid | beat F (70 ms) 0.765 clean / 0.926 full |
| tempo | 99.4 BPM reported, 99.7 from the mean IBI; not flagged | 180 BPM tracked as 89.9 (half time, flagged) |
| drumless sections | 1.09 s untracked lead | `07_drumless_sections`: extrapolated grid |
| chord segments vs musical changes | one-beat A-B-A top-chord flips | 19 of 362 segments |

## Chord recognition — needs work

| check | Paradise | synthetic |
|---|---|---|
| evidence | 21.8% of beat segments CHORD, 76.5% LOW_EVIDENCE, 1.7% INSUFFICIENT; 16.2% / 83.8% of note time | — |
| exact chord | no labels for Paradise | 0.936 clean / 0.871 full |
| progression | roots F (147 segments) and B♭ (111) dominate, consistent with a two-chord vamp; quality varies between F5 / Fm / Fm7 / Fsus2 and B♭ / B♭maj7 | — |
| B♭ vs B♭7 | B♭7 is top in 4 segments; where B♭ is top, B♭7 appears in its top 3 in only 14 of 79 with median weight ratio 0.07 | — |
| short events read as changes | 19 one-beat flips | — |

On real crowd labels (experiment 5) the same algorithm is 80% root / 34% exact. Paradise's evidence profile
(84% of note time low-evidence) means most of its harmonic-fit index rests on softmax-weighted hypotheses.

## Summary by stage

| stage | status |
|---|---|
| Demucs | usable; instrumental bleed into the vocal stem unverified |
| accompaniment guard | reliable on the synthetic set; heuristic for real music |
| CREPE | usable; low coverage on layered production; ~10% possibly spurious voiced frames on Paradise unverified |
| segmentation | reliable for gap merging (the V1 defect is gone); boundary splits and short fragments need a look |
| chroma + tuning | reliable |
| beats | usable; drumless sections and tempo octave are open |
| chord recognition | needs work (power chords, low evidence) |
