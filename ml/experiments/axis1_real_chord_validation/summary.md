# Axis 1 Experiment 5 — real-song chord accuracy validation: summary

**Question.** Does the deterministic chord recogniser identify the **actual chords of real recordings**? And does experiment 4's repetition-aligned prior improve that, or only self-consistency?

## What the reference is, and what it is not

- **No expert, research-grade chord annotation exists for any of our 63 recordings** (`annotation_sources.md`):
  - Billboard (CC0), Uspop2002, RWC-Pop, JAAH, Robbie Williams and Chordify: no matching songs
  - Isophonics' "Billie Jean": structure only
  - Isophonics' "Natural Woman": structure only, and Carole King's recording rather than ours
- **The labels used are Hooktheory TheoryTabs** (Sheet Sage release, CC BY-NC-SA 3.0, hash-verified):
  - human, crowd-sourced chord and melody transcriptions of song *sections*
  - independent of this project and of any automatic chord recogniser
  - **not expert-verified**
  - every number below is **agreement with these labels**, not verified accuracy
- **Recording identity and timing were established with a chroma-free test.** Each tab's melody was matched against our saved vocal CREPE track. Pre-registered acceptance required:
  - transposition 0
  - melody match ≥ 0.30
  - a distinct peak (≥ 1.5×)
  - no drift
  - an offset range derived from durations only
  
  **27 of 75 tabs were accepted, in 15 songs.** A post-hoc label time-shift check peaks at 0 / +0.1 s, so the alignment is not off by a beat.
- **Coverage is excerpts, not whole songs:** 1,300 labelled beat segments (633 s, about 10.5 minutes); 1,271 have in-vocabulary pitch sets.
- **Not measurable with this source:**
  - inter-annotator agreement (no two accepted tabs overlap)
  - no-chord recognition (no explicit N labels)
  - key changes (no accepted tab contains one; only Tame Impala has tabs in two keys)

**Discipline.**
- `protocol.md` was written before any alignment score or accuracy was computed.
- Nothing was tuned on the labels. The β sweep and the extra priors are descriptive.
- Post-hoc diagnostics are in `posthoc_checks.py` / `.json` and marked as such.
- Implementation checks:
  - A equals experiment 3's `Dchord_Bfb` (1e-15)
  - B0 equals A exactly (0 top-chord mismatches)
  - B equals experiment 4's code
- Source files are unchanged.

| File | Contents |
|---|---|
| `protocol.md`, `annotation_sources.md` | design; the source search |
| `prepare_hooktheory.py`, `alignment.json`, `alignment_audit.md` | vocal-only alignment |
| `validate_annotations.py`, `annotation_template.csv`, `ANNOTATING.md` | annotation format, validator, manual workflow |
| `real_chord_validation.py`, `report.py`, `posthoc_checks.py` | evaluation (≈ 6 s) |
| `results.json`, `posthoc_checks.json` | results |
| `chord_accuracy.md`, `confidence_analysis.md`, `repetition_prior_analysis.md`, `failure_examples.md` | generated reports |
| `failure_analysis.md` | annotated examples |
| `data/experiment_archives/axis1_real_chord_validation/` | Hooktheory source, aligned labels CSV, per-beat and per-note tables (CC BY-NC-SA 3.0; not in Git) |

## Answers

### 1. How many songs and beats have independent annotations?

- **15 songs:** ariana_grande_into_you, billiejean, bruno_mars, christina_aguilera, demi_lovato, gotye, i_have_nothing, justin_bieber, kacey_musgraves, mariah_carey, miley_cyrus, ne_yo, one_dance, paramore, tame_impala.
- **1,300 beat segments, 633 s**, as 27 excerpts of roughly 15–35 s each.
- The label mix by time:

| quality | seconds |
|---|---|
| maj | 303 |
| min | 190 |
| min7 | 57 |
| maj7 | 31 |
| dom7 | 16 |
| hdim7 | 11 |
| sus2 / sus4 | 8 |
| out of vocabulary (min9, other) | 16 |

- The labels are crowd-sourced, not verified.

### 2. How accurate is the local recogniser (method A)?

Against the Hooktheory labels (duration-weighted):

| metric | value |
|---|---|
| **exact chord (pitch set)** | **34.4%** (song mean 33.4% [23.2, 43.4]) |
| root | **80.4%** |
| pitch-class Jaccard | 0.70 (84% of time ≥ 0.5) |
| top-3 | **63.9%** |
| top-5 | **75.6%** |
| coverage | 98.4% |

Songs range from 0% exact (`ariana_grande_into_you`) to 61% (`bruno_mars`, 94% root).

**It finds the root and most of the chord, but usually not exactly the annotated chord.**

### 3. Does the repetition-aligned prior help?

**Slightly.** B (β = 0.04) reaches 35.4% exact: **+1.0 point**, song-bootstrap CI [+0.3, +1.8].
- It changes the top chord on 70 labelled beats (5.4% of time): **26 fixes, 11 harms**, and 33 changes where both are wrong.
- Every change is at a local margin under 0.04, as the bound guarantees.
- **Gains are concentrated in `LOW_EVIDENCE` beats** (16% → 18% accurate). `CHORD` beats are essentially unchanged (54.1% → 54.3%).

Secondary, descriptive results:
- the plain global vocabulary prior: +1.4 [+0.6, +2.7]
- the section prior: +0.6 (CI includes 0)
- the key prior: −0.1
- M3r at β = 0.08: +2.2 points, but with 22 harms (not a selection)

**About a sixth of experiment 4's proxy gain (6.3 points) survives on independent labels.**

### 4. Which chord types produce the most errors?

| error type | share of evaluable time |
|---|---|
| **power chord in place of a triad (third missing)** | **20%** (post-hoc split) |
| **root a fourth or fifth away** | **17%** (the P4/P5 confusion from experiment 1) |
| seventh added | 8.7% |
| seventh missing | 3.4% |
| shares ≥ 2 tones | 3.9% |
| missing-root subset | 2.5% |
| major ↔ minor third | 0.9% |
| relative major/minor | 0.6% |

- Labelled **minor** triads are predicted as power chords 37% of the time, **major** triads 23% (plus maj7 16%, sus 15%).
- **Exact accuracy by label quality:** maj7 49%, maj 37%, min 36%, min7 21%, dom7 18%, hdim7 0%.
- **Two clear song-level causes:**
  - `billiejean` is tuned +42 ¢, near a quarter tone (8% exact)
  - beats on an **extrapolated grid** (outside the saved beat track's span, which covers only part of several songs) are 27% exact, against 36% inside it
- **Some "errors" are probably label simplifications.** Examples: a strong A# under "B" (Bmaj7), C–D–G under "C" (Csus2). That needs listening (`failure_analysis.md` §3).

### 5. How often is the correct chord in the top 3 / top 5?

**64% and 76%.** The compatibility score weights several chords, so it is less exposed than the 34% exact figure suggests.

### 6. Does excess-fit evidence separate correct from incorrect predictions?

**Yes; it is the best signal tested.**
- AUROC for exact correctness: **excess fit 0.79 [0.72, 0.84]**, best fit r 0.79, chroma informativeness 0.72, **posterior weight 0.61**, top-two margin 0.60.
- **Reliability rises with excess fit:**

| excess fit | exact |
|---|---|
| < 0 | 6% |
| 0–0.05 | 14% |
| 0.05–0.10 | 28% |
| 0.10–0.15 | 37% |
| 0.15–0.20 | 68% |
| ≥ 0.20 | 62% (n = 42) |

- **Leave-one-song-out logistic calibration** on excess fit and margin: Brier 0.175 against 0.226 for a constant base rate, and reasonably calibrated. But **no beat reaches a calibrated probability above ~0.65**. This is calibrated on these development labels and not independently validated.

### 7. Does the confidence threshold make sense on real recordings?

**Yes, as a gate. It does not certify a chord.**

| γ | coverage | exact (accepted) | exact (rejected) | Jaccard ≥ 0.5 (accepted / rejected) |
|---|---|---|---|---|
| 0.10 | 49% of time | **54%** | 15% | 96% / 73% |
| 0.15 | 28% | 67% | 22% | |
| 0.125 | 38% | 62% | | |

γ = 0.10–0.125 is a reasonable working range. Any revision must be made on verified labels and tested on others.

### 8. When does the algorithm become overconfident?

- **Whenever the softmax posterior is read as confidence.** 60% of labelled time has posterior ≥ 0.9, and only 41% of it is right. **55% of all errors carry posterior ≥ 0.9.**
- `LOW_EVIDENCE` beats are 16% accurate, yet their median posterior is 0.87.
- **Typical confident errors:**
  - open-fifth or sus/add9 sonorities in the stem: F5 for Fm, Csus2 for C (posterior 1.0)
  - an extra sustained tone: D under Am7 → Dsus2

### 9. Does repetition help with borrowed chords and key changes?

**Not measurably.**
- Borrowed or non-diatonic labels (91 beats): A 30.9%, B 31.6%, with 2 changes.
- One-off chords (13 beats) are almost never recognised (4.8%), and the prior never changes them. It neither rescues nor harms them.
- The only two-key song (Tame Impala, 69 beats) went 1 fix / 3 harms (69.6% → 66.6%). That is too small to conclude anything.
- **Key-change behaviour is unmeasured.**

### 10. How much do chord errors affect harmonic-fit scores?

Over 1,336 notes (442 s), compared with a reference compatibility built from the annotated chords under the same tier rules:

| | value |
|---|---|
| mean \|ΔH\| for the sung pitch class | **0.103** (B: 0.100) |
| correlation with the reference | 0.78 |
| note time shifted ≥ one tier | **10.7%** |
| note time shifted ≥ two tiers | 1.5% |
| **chord wrong but sung-note score within 0.1** | **36%** |
| chord right and score within 0.1 | 30% |

- Production's current score differs from the same reference by 0.21 on average (31% ≥ one tier). The reference uses the chord methods' own tiers, which favours them.
- **Under the annotated chords**, sung notes are chord tones 44% of the time, extensions 31%, tensions 14% and clashes 10%. Singers do not always pick maximally fitting notes, and short clash-tier notes are common.
- The reference is a **theory-rule reference, not perceived correctness**.

### 11. Should the repetition-aligned prior be in the final architecture?

**Not in the first backend integration.**
- Its real gain is +1 point and statistically positive. It costs about 0.002 s per song.
- It barely moves note scores (|ΔH| 0.103 → 0.100).
- It shows the frequency bias experiment 4 predicted (G → Em7, F#m → F#m7).
- A plain vocabulary prior does as well.

Keep it as an optional, off-by-default disambiguator for `LOW_EVIDENCE` near-ties, and revisit with verified labels. **β = 0.04 is a defensible conservative setting but not shown to be optimal.** A larger β looked better here (descriptive only), and any re-selection needs held-out verified annotations.

### 12. What to change before backend integration

1. **Never surface the softmax posterior as confidence.** Use excess fit, with γ ≈ 0.10–0.125 as the gate, and present `LOW_EVIDENCE` beats (16% accurate) as low-trust: down-weighted or flagged.
2. **Decide the power-chord policy explicitly.** The `other` stem often has no clear third.
   - The current semantics (both thirds at T2) under-credit a correctly sung third by one tier rather than penalizing it. That is honest, but it should be known and measured.
   - Do not "fix" it from the vocal stem (circular).
3. **Beat grid coverage.** Several saved beat tracks cover only part of the song, and the extrapolated grid costs about 9 points of accuracy. Tempo-octave mismatches are common too. Fixing this needs audio (re-run beat tracking on the mix or the `other` stem, then re-anchor the grid).
4. **Quarter-tone tuning** (`billiejean` at +42 ¢) wrecks the pitch-class assignment. Handle tuning near ±50 ¢ explicitly; this also needs audio.
5. **P4/P5 root confusions (17%)** remain the second error class, consistent with every earlier experiment.

### 13. What evidence is still needed to calibrate a 0–100 harmonic-fit score

1. **Listener-verified chord labels** (`ANNOTATING.md`):
   - check the existing 15 songs' passages first, especially Ariana Grande (0% exact), Gotye, Christina Aguilera and Billie Jean
   - include **two independent annotators** on some passages
   - add **key-change passages** (`you_raise_me_up`, `i_have_nothing` final choruses)
   - add **no-chord passages**
2. **A held-out set of verified songs**, kept separate from any γ or tier recalibration.
3. **Human ratings of sung-note fit** (the pilot recommended since experiment 1). The tier spacing and any 0–100 curve can only be set against perception, not against chord labels.
4. **The audio-dependent fixes** (beat grid, tuning) before re-measuring.

**Bottom line.** The recogniser finds the root about 80% of the time, has the right chord in its top 5 about 76% of the time, and its excess-fit evidence genuinely separates reliable from unreliable beats. But it matches the exact crowd-annotated chord only about a third of the time. Most misses are a missing third (power chords), a fifth-related root, or an added or missing seventh. Some of the misses may be the labels simplifying the recording.

The repetition prior's benefit on real labels is about 1 point. Because wrong chords often still support the sung pitch class, harmonic-fit scores are more robust than chord accuracy: about 11% of note time moves by a full tier.

None of this is verified ground truth yet; the first step is listening checks of the passages listed.

Production, the frontend, Axis 2, the feature store and the earlier experiments were not modified.
