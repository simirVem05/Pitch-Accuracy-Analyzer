# POP909-CL dataset audit

Location: `/Users/simirvempali/Desktop/personal-projects/POP909-CL-Dataset`. It was read only. All 906 release MIDI files and `metadata.csv` hash identically before and after the run (`results.json` → `verification`).

## What it is

POP909-CL (Yao, Chen, Dubnov, Berg-Kirkpatrick; BACHI, ICASSP 2026) is a chord-labelled, metadata-corrected release of POP909 (Wang et al., ISMIR 2020): 909 Chinese pop songs as piano arrangements. The corrections claim:
- 40.6% of misaligned start beats corrected
- 14.2% of missing key changes added
- 2.6% of time signatures fixed
- about 35% of chord-label errors corrected

Each `POP909_processed/NNN.mid` has five tracks: a meta track (tempo, time and key signatures, chord markers), `MELODY`, `BRIDGE`, `PIANO`, and `CHORDS` (human-annotated chords spelled as sustained notes).

## Licence

- **The POP909-CL repository is MIT** (`LICENSE`, © 2025 AndyWeasley2004).
- **POP909 itself** is distributed by its authors for research. Check the upstream POP909 repository's terms before any redistribution.
- **The songs are copyrighted commercial compositions.** This experiment uses the files for non-commercial analysis only. No MIDI content is copied into this repository; the archive holds only derived per-note features (Git-ignored).

## Coverage

| | count |
|---|---|
| pieces in metadata | 909 |
| released | 906 |
| **missing** (per the README) | 3: 553 (a duplicate of 543), 367 (no chord track), 658 (no score track) |
| **excluded here** | 1: 518, whose chords are flagged as *algorithmic*, not human |
| **eligible** | **905**: 634 dev / 271 holdout (`split.json`, seeded hash, created before any analysis) |
| other metadata flags (kept) | 9: single odd-meter bars, approximate meter changes, piano hands possibly misaligned, and two scores differing by 1–2 notes |
| PPQ | 480 in 892 files; 960 in 13 (x/8); 320 in 1 (092) |
| meters | 4/4 877, 3/4 15, 3/8 11, 6/8 3 |
| key-signature events | 1 in 777 pieces; 2–6 in 128 pieces (129 have key changes per metadata) |

Parsing used a small purpose-written MIDI reader (`pop909_io.py`). No MIDI library is installed, and none was installed. All 906 files parsed with **0 unmatched note-offs and 0 dangling note-ons** on every track.

## Timing conventions (and what they mean for this experiment)

- **One POP909 beat = 480 ticks = 0.6 s in every file.** The tempo events are scaled to keep this, so **"seconds" here are nominal (a 100 BPM grid), not the song's real tempo**, which this release does not carry. Any rule defined in seconds (experiment 6's 0.35 s embellishment limit) is therefore evaluated at *assumed* tempi of 70, 100 and 130 BPM.
- **All melody onsets lie on the 24-bin grid** (multiples of 20 ticks).
- **Durations are sounding (articulated) lengths, not notated values.** The most common are 0.5, 0.25, ⅓, 0.375 and 0.29 beats. Inter-onset intervals are recorded too.
- **`MELODY` is not strictly monophonic:**
  - 1,305 simultaneous onsets: the highest pitch is kept
  - 18,739 overlaps into the next note (median 0.04 beat, i.e. legato smear): truncated at the next onset
  - result: **306,710 melody notes**

## Chord annotations

**The label CSVs (`POP909_chord_labels/*.csv`) are not used as the reference.** Their `process_pop909.py` derives root and quality by *template matching* the CHORDS-track pitch classes, and two consequences are unsafe here:
1. **Chords matching no template are silently dropped.** `get_chord_quality` returns `other`, the block is skipped, and the previous label appears to continue.
2. **The root of symmetric sets is chosen by pitch-class order.** {C, D, G} is always "Csus2", never "Gsus4", so the sus2/sus4 distinction in the CSVs carries no annotator information.

**Used instead:** the CHORDS track itself. A block is the set of notes sharing an onset, spanning [onset, min(latest end, next onset)). From 115,697 blocks:
- only 260 gaps and 275 overlapping blocks
- the exact pitch-class set and the lowest note (bass) are kept for each block
- matched against our 112-set vocabulary; per-interval analyses use the interpretation whose root is the bass

| in-vocabulary (interpretation) | blocks |
|---|---|
| maj | 59,526 |
| min | 39,279 |
| min7 | 5,558 |
| sus2 | 3,681 |
| maj7 | 2,324 |
| sus4 | 1,975 |
| dom7 | 1,743 |
| dim | 665 |
| hdim7 | 228 |
| aug | 117 |
| power | 37 |

**Out of vocabulary: 564 blocks.** They are kept in descriptive counts and excluded from tier evaluation, never mapped to a "nearest" chord:

| type | blocks |
|---|---|
| unnamed sets | 301 |
| single notes | 119 |
| dyads (m3 / M3) | 68 |
| 7sus4 | 31 |
| minmaj7 | 25 |
| dim7 | 15 |
| aug7 | 4 |
| add9 | 1 |

They cover 833 notes (0.3%).

**Caveats that remain:**
- **Root ambiguity.** 12,182 blocks (7.7% of melody notes) have several interpretations: sus2/sus4, augmented, or a bass that is not a root.
- **Unmodelled 6 chords.** The set {x, x+4, x+7, x+9} (about 400 blocks, often with the bass on x, i.e. a 6 chord) can only be scored as min7 of x+9. This is the C6 ≡ Am7 issue experiment 6 identified.
- **Coarse chord rhythm.** Chord annotations are block-level (usually 1–2 beats), so fast harmonic rhythm and passing chords in the piano part may be absorbed into one chord. A melody note annotated as a non-chord tone may be a chord tone of an unannotated passing chord.
- **Keys are major/minor only** (MIDI key signatures). Modes (dorian, mixolydian) are not distinguished, so "function" relies on major/minor degree labels.
- **The melody is a transcription of sung vocals** (POP909's MELODY track), so ornaments and transcription noise are present. A "non-chord tone" can be a grace note or a quantization artefact.

## Verification of this experiment's code

The vectorized textbook classifier and context rules (`rules.py`) were compared with experiment 6's loop implementations on 25 dev pieces (8,278 notes × 12 pitch classes):
- **textbook: 0 mismatches**
- **context rules: 224 of 99,336 cells (0.23%)**. Every inspected one is an exact-threshold float tie in experiment 6's code: a gap of exactly 0.30 s, a duration of exactly 0.35 s, or a neighbour's support summing to 0.6666666666666665 < 2/3. The vectorized code applies the stated rule with a 1e-9 tolerance.
