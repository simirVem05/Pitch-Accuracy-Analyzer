# Axis 1 Experiment 7 — melody–chord compatibility patterns in POP909-CL: protocol

Written 2026-11-28, after the dataset audit checks (file structure, timing, overlaps, chord-set inventory) and the creation of `split.json`, and **before any melody–chord statistic was computed**.

**Inputs, all read-only:**
- POP909-CL at `/Users/simirvempali/Desktop/personal-projects/POP909-CL-Dataset` (MIT licence; the underlying songs are copyrighted Chinese pop compositions, so this is research use only, and no MIDI content is redistributed)
- experiments 2–6 code
- `data/main_data`

Nothing in production, Axis 2, the frontend, the feature store or earlier experiments changes.

## What the data is, and what it cannot tell us

**It is** 905 human-annotated pieces: a `MELODY` track, plus a `CHORDS` track whose notes spell the annotated chord tones, plus key-signature events.

**It is not compatibility labels.** A melody note is a composer's choice, not a judgement that it fits, and an absent note is not judged wrong. Two consequences:
- **Frequency is never read as compatibility.**
- Rules are judged by **structural behaviour** (does a non-chord tone resolve, is it sustained, is it metrically exposed) and by music-theory plausibility, never by how highly they score the original melody.

## Data handling (fixed)

| item | rule |
|---|---|
| **Pieces** | the 906 released, minus 518 (its chords are algorithmic labels, per the metadata flag) → 905. Other flags concern meter or piano alignment and are kept |
| **Split** (`split.json`) | holdout = sha256("axis1pop909:" + id) mod 10 < 3: **634 dev / 271 holdout** pieces. Patterns are discovered and candidate changes selected on dev only; holdout is reported once per candidate |
| **Chords** | from the `CHORDS` track, **not** the label CSVs (which drop non-template chords and choose sus roots by pitch-class order). A chord block = notes sharing an onset; span = [onset, min(latest end, next onset)); gaps = no chord |
| **Chord identity** | the exact pitch-class set and the bass. Our 112-set vocabulary match gives the *system's* view (merged-set mean tiers, as in production). For per-interval analysis the interpretation whose root equals the bass is used, else the first, flagged `root_ambiguous`. Sets outside the vocabulary (dim7, 6/add chords, dyads, single notes) are **out of vocabulary**: kept in descriptive counts, excluded from tier evaluations, never mapped to a "closest" chord |
| **Melody** | `MELODY` track, made monophonic: simultaneous onsets keep the highest pitch; a note overlapping the next onset is truncated there |
| **Note duration** | the sounding duration. Inter-onset interval (IOI) is recorded too |
| **Units** | **POP909 beats** (480 ticks = 0.6 s nominal in every file). Real tempo is not in this release, so **"seconds" are nominal (100 BPM)**; any seconds-based rule is evaluated at assumed tempi of 70, 100 and 130 BPM |
| **Context of each note** | chords overlapping the note (with overlap shares); the dominant chord; `crosses_change` (≥ 2 chords each ≥ 25% of the note); distance from onset to the nearest chord boundary; bar position from the time-signature events (downbeat / strong beat / on-beat / off-beat); previous and next melody notes (adjacent if the gap is ≤ 0.5 beat, the same as experiment 6's 0.30 s at 100 BPM); local key from key-signature events (major or minor) |
| **Function** | the chord root's degree in the local key (I, ii, iii, IV, V, vi, vii° in major; i, ii°, III, iv, v/V, VI, VII in minor; otherwise chromatic) |

**Textbook class of every non-chord tone.** Experiment 6's definitions, with support = chord tones of the chord at each note:
- PT, NT, SUS, RET, APP, ESC, ANT
- **UNEXPLAINED** if none apply

## Structural indices (fixed)

For each (quality, interval) cell with sufficient data:

| index | definition |
|---|---|
| explained share | share of occurrences that are textbook non-chord tones |
| **stability ratio SR** | P(sounding duration ≥ 1 beat and UNEXPLAINED \| cell) ÷ P(duration ≥ 1 beat \| chord tones of the same quality) |
| exposure | share of occurrences on a strong beat that are UNEXPLAINED |

SR measures how often composers use the note the way they use chord tones: long and structurally unprepared. A tension that needs resolution should have a low SR; a stable colour tone should have a higher one.

Usage share and **key-controlled lift** (observed ÷ the share expected from the key alone) are descriptive only.

## Comparisons (fixed)

| method | definition |
|---|---|
| CTO | chord tone = 1, else 0 |
| A | experiment 6's original table |
| B | experiment 6's revised table (six cells) |
| C | B plus the CST band |
| D | B plus experiment 6's final context rules: PASSING, exact-return NEIGHBOR, sung-prepared SUSPENSION, same-pitch ANTICIPATION; seconds limits evaluated at the assumed tempi |
| D′ | the candidate changes selected below |

**Metrics, on dev and holdout separately:**
1. On textbook-explained melody non-chord tones: share with a static score ≥ 2/3, and share with a context score ≥ 2/3.
2. On sustained unexplained melody non-chord tones: the tier distribution (descriptive).
3. On every one of the 11 alternatives at each melody position: the share of textbook-UNEXPLAINED alternatives scoring ≥ 2/3 (forgiveness of arbitrary alternatives); breadth (pitch classes ≥ 2/3 per note).
4. Spearman correlation between the method's tier and SR across cells with ≥ 50 occurrences.
5. For C: band width against the observed spread of SR across chord functions.

## Pre-registered decision rules for candidate changes

**Tier change** (one tier, one cell). Required:
- ≥ 50 dev occurrences in ≥ 10 dev pieces
- (i) dev SR is past the boundary: ≥ the median SR of the target tier's cells when promoting, ≤ it when demoting
- (ii) the same on holdout
- (iii) the target tier is inside experiment 6's CST range for the cell
- (iv) the direction holds in the majority of dev pieces with ≥ 5 occurrences
- (v) experiment 6's definitive scenarios gain no new failure, and the breadth limits hold

**Function-dependent cells** are reported and compared with experiment 6's D_key reading, but **a static tier is not changed on function grounds**.

**Embellishment duration.**
- **Candidate:** the PASSING / NEIGHBOR limit becomes θ beats, θ ∈ {0.25, 0.5, 0.75, 1.0}.
- **Selection, on dev:** maximize textbook PT/NT recall subject to forgiveness of unexplained alternatives ≤ that of the current 0.35 s rule at 100 BPM.
- **Holdout:** must show a recall gain and no more than +0.5 point extra forgiveness.
- **Also required:** experiment 6's synthetic phrases must keep their false-positive rate on unexplained dissonances ≤ 2%, and the 63-song sung-vs-alternative lift ratio must be ≥ D's.

**New context rule** (e.g. ESCAPE). Experiment 6's criterion: precision ≥ 0.90 against the textbook and ≤ 2% forgiveness of unexplained alternatives, on dev, replicated on holdout.

**If no candidate passes, the recommendation is "keep experiment 6's rules".**

## Audio-feature evaluation

D vs D′ on all 63 songs with M1 chord hypotheses (gate and prior unchanged), using the beat length of each note's dominant beat segment. Reported: lift of sung notes vs counterfactual pitch classes, and lift by duration.

**Agreement with compositions is never described as harmonic-fit accuracy.**
