# Paradise (Sade) through the consolidated pipeline

Recording: `data/real_audio_validation/Sade - Paradise - Official - 1988.mp3`, the existing file (217.8 s).
Run: `python scripts/analyze_real_audio.py "<file>" --out data/real_audio_validation/paradise_consolidated --save-stems`
— real Demucs (`htdemucs`, MPS, seeded), real CREPE, canonical segmentation, corrected chroma, Axis 1
`chord_v1`, the frozen Axis 2 V3 model. Gemini off. 83 s. All outputs (metrics, notes, chord timeline,
graph points, Axis 2 features, Axis 1 hypotheses, stems, `paradise_analysis.json`) are in that Git-ignored directory.

**Controlled replay.** The same pipeline on the *previous* run's saved stems
(`paradise_consolidated/previous_stems_run/`) gives identical results, and the fresh stems are bit-identical to
the saved ones. Every difference below is therefore caused by the consolidation, not by Demucs.

**The previous V1 notes were re-derived exactly** before comparing: CREPE on the previous vocal stem + the
`6f15b546` V1 segmenter reproduces all 238 stored notes (start/end and pitch classes identical).

## Headline comparison

| metric | previous (V1 notes) | consolidated |
|---|---|---|
| Axis 1 harmonic-fit index (0–1 ordinal) | 0.6937 | **0.7483** |
| context-adjusted index | 0.6997 | **0.7606** |
| rule-uncertainty band | 0.5872–0.7458 | 0.6184–0.7857 |
| mean chord-identity spread | 0.085 | 0.084 |
| detected notes | 238 | **278** |
| Axis 1 scored notes | 233 | 269 (9 lack a local harmonic reference) |
| scored note-time share | 97.7% | 98.8% |
| note time CHORD / LOW_EVIDENCE | 21.0% / 79.0% | 16.2% / 83.8% |
| song time CHORD / LOW / INSUFFICIENT | 21.7% / 76.7% / 1.6% | identical (chords do not depend on notes) |
| voiced coverage | 40.6% | 40.6% |
| tuning | +12 c (accompaniment) | +12 c (accompaniment) |
| tempo | 99.4 BPM | 99.4 BPM |
| accompaniment | PRESENT, band level 0.65 | identical |
| raw median \|core\| from 12-TET (a different measurement) | 14.64 c | 15.84 c |
| old handcrafted intonation score | 0.9276 | — (deleted; not comparable) |
| **Axis 2 mean \|predicted deviation\|** (note-span weighted) | — | **12.13 c** |
| **Axis 2 median \|predicted deviation\|** | — | **10.42 c** |
| Axis 2 provisional index | — | 0.757 (`PROVISIONAL_UNCALIBRATED`) |

## Axis 1: why the index rose

**It is almost entirely the weighting.** The unweighted mean note score barely moved (0.619 → 0.615). What
changed is how much time each note is worth:

| | previous V1 | consolidated |
|---|---|---|
| total note span | 144.1 s | 88.6 s |
| voiced time inside notes | 88.5 s | 88.0 s |
| span that is silence | **55.6 s** | 0.5 s |
| notes bridging an unvoiced gap > 0.5 s | **30** (longest gap 3.48 s) | 0 |
| longest note | 4.88 s span, 2.32 s voiced | 3.10 s span, 2.80 s voiced |
| one example | a C at 15.84 s: 3.58 s span, **0.14 s voiced** | split at the gap |

V1 weighted each note by a span that included up to several seconds of silence, so the harmonic-fit index was
partly a measure of how long the singer rested after a note. With canonical segmentation span ≈ voiced time,
and the voiced-duration-weighted index is close to the span-weighted one (0.739 vs 0.748).

Decomposition: excluding F♯, the index moves 0.781 → 0.798; the F♯ notes' share of scored note time falls
from 13.2% to 8.1% (below). The scoring mathematics, tiers, thresholds and context rules are unchanged
(Axis 1 parity is exact on identical inputs).

Note-level mapping: 245 of 278 V2 notes have the same pitch class as the V1 note they overlap most; 35 V1
notes were split into several V2 notes; 1 V1 note has no V2 counterpart. Pitch-class time moved mostly
out of the notes that had absorbed silence (F: 64.6 → 40.7 s; G♯: 19.5 → 12.7 s; F♯: 18.8 → 7.5 s; C: 8.3 → 2.2 s).

## The F♯ / G♭ notes

| | previous V1 | consolidated |
|---|---|---|
| notes | 34 (33 scored = the 33 / 18.56 s quoted before) | 41 (38 scored) |
| span | 18.76 s | 7.52 s |
| voiced time | **8.28 s** | 8.10 s |
| mean harmonic fit (per note) | 0.17 | 0.13 |
| duration-weighted harmonic fit | 0.121 | 0.182 |

V2 did not remove them: it removed the silence V1 had attached to them. The voiced F♯ material is the same
~8 s; it is now split into more, shorter notes (median 0.14 s, p90 0.40 s). What the data say about them:

- **They are confidently pitched F♯/G♭, not tracking noise.** Frame confidence median 0.81; 87% of their frames
  lie within 50 c of F♯; median core deviation −4 c; only 10% of these notes have a core deviation beyond
  ±35 c (so they are not mis-rounded F or G). The Axis 2 model's mean |prediction| on them is 7.8 c — it
  considers them well centered.
- **Two registers:** F♯3 (24 notes) and F♯4 (17).
- **They mostly sit between F and G:** neighbour patterns F→F♯→F (7), G→F♯→G (5), F→F♯→G (5), G→F♯→F (3);
  59% are stepwise on both sides. That is the shape of chromatic neighbour/passing tones or slides.
- **The context rules rarely lift them:** only 5 of 41 (3 PASSING, 2 NEIGHBOR). 46% have both neighbour gaps
  ≤ 0.30 s (the rule's limit); the rest are separated from their neighbours by longer breaks.
- **The chords they sit on:** F5 (20), B♭ (4), Fsus2/Csus4 (3), Fm (2). Over an F-rooted chord F♯ is ♭9
  (T4 clash); over B♭ it is ♯5. Hence H ≈ 0.03–0.16.

Not concluded: whether they are deliberate chromatic embellishments, portamento captured as notes (the 3-frame,
60 ms ones are candidates), or a backing-voice line. That needs listening. The timestamps are in
`paradise_analysis.json` → `f_sharp.consolidated_detail.notes`. Scoring was not changed because of them.

## Chord hypotheses

| | segments (of 362) |
|---|---|
| F-rooted top chord (F5 95, Fm7 32, Fsus2/Csus4 21, Fm 16) | 147 (+ some sus spellings) |
| B♭-rooted (B♭ 79, B♭maj7 22, B♭5 6, B♭7 4) | 111 |
| D, G, C-rooted (Dm, Ddim, Gm7, Cdim, …) | the rest |

- The progression the estimator hears is an **F – B♭ vamp**. That is plausible for this song, but there is no
  independent label to check it against.
- **F minor vs F5:** the most frequent top chord is the power chord F5, ahead of Fm7 and Fm. That means the
  third (A♭) is weak or absent in the `other` chroma. This matches the dominant real-song error class from
  experiment 5 ("power chord for triad", 20% of time). It matters for Axis 1, because a sung A♭ over "F5"
  and over "Fm" are scored differently.
- **B♭ vs B♭7:** the estimator does not treat them as ambiguous. B♭7 is the top chord in only 4 segments.
  Where B♭ is top, B♭7 appears among the top 3 in only 14 of 79 segments, at a median weight 0.07 of B♭'s.
  If the arrangement actually carries A♭ over B♭, the chroma does not show it.
- **Evidence:** 77% of segments are LOW_EVIDENCE, so most hypotheses are softmax-weighted fits, not
  confidently identified chords. There are 19 one-beat A–B–A flips, i.e. short events read as chord changes.

## Axis 2: the model's predictions

| statistic | value |
|---|---|
| notes scored | 278 / 278 (none flagged outside the training ranges) |
| mean \|predicted\| (note-span weighted) | 12.13 c |
| median \|predicted\| | 10.42 c |
| \|predicted\| p10 / p25 / p75 / p90 | 2.0 / 4.8 / 18.0 / 26.3 c |
| note time with \|predicted\| ≤ 10 / 10–25 / 25–50 / > 50 c | 48% / 42% / 10% / 0% |
| mean signed predicted (weighted / unweighted) | +5.35 / +3.19 c |
| mean gate weight on the RF | 0.55 |
| RF / natural expert mean \|prediction\| | 11.9 / 15.4 c |
| correlation with the raw core deviation; slope; same sign | 0.87; 0.60; 86% |
| mean \|predicted\| by note length (< 0.2 s / 0.2–0.6 s / ≥ 0.6 s) | 12.6 / 12.1 / 12.0 c |

Reading:
- On the validation split the model reports 10.4 c mean / 8.4 c median for unmodified released vocals. That
  is its floor. Paradise lands just above it, i.e. roughly where a released professional vocal should.
- The small positive signed mean suggests a slight sharp lean relative to a reference rendition, not
  validated.
- **Raw deviation and model deviation are different measurements.** The raw median |core| is 15.8 c; the
  model's median is 10.4 c. The model discounts part of the raw deviation as expressive contour (slope 0.60).
  It also under-predicts large shifts by design.
- The provisional index 0.757 is a fixed linear map of these deviations. It is not comparable to the old
  0.9276, which was a hand-set curve over raw cents.

## Did V2 fix the suspicious duration behaviour?

Yes, that part. The 55.6 s of silence inside note spans is gone, no note bridges a gap over 0.5 s, and the
long F/C "notes" that were mostly unvoiced are split at their gaps. What V2 did not change, and was not meant
to change: the F♯ material itself, low coverage (40.6%), and the chord-evidence profile.

## Open questions this run raises

1. Listen to the 41 F♯ notes. Are they embellishments, glides, or backing vocals?
2. Is the 10% of voiced frames falling in near-silent vocal-stem regions real singing?
3. Is F5 standing in for Fm (a missing third in `other`)? It changes the tier of every sung A♭ and A.
4. Coverage is 40.6%. Which passages are unscored, and why (layering, low confidence)?
