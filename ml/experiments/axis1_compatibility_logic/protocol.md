# Axis 1 Experiment 6 — compatibility rules and melodic context audit: protocol

Written 2026-11-28 **after** the CST audit derivation (`compat_rules.py`), whose output defines table B, and **before** any variant was scored on the scenarios, phrases or songs.

**Scope:** the note–chord compatibility logic only, with chords given rather than recognised.
- Every input is read-only: experiments 2–5's code, `data/main_data`, and experiment 5's Hooktheory-aligned labels (CC BY-NC-SA 3.0).
- Nothing in production, Axis 2, the frontend, the feature store or earlier experiments changes.

## What is audited (exact current behaviour, read from code)

- **`chord_model.TIERS`:** 11 qualities × 12 intervals → T1 = 1, T2 = 2/3, T3 = 1/3, T4 = 0 (`TIER_VALUES_LINEAR`).
- **`tier_vector(tiers, root)`** rotates a quality's row to a root.
- **`build_vocabulary`:**
  - 132 (quality, root) pairs collapse to 112 pitch sets
  - **merged sets** (sus2(X) = sus4(X+7); aug(X) = aug(X+4) = aug(X+8)) take the **mean** of their interpretations' tier vectors
  - sets that are equal to an *unmodelled* quality (C6 = Am7, Cm6 = Am7♭5) carry only the modelled interpretation
- **Expected-tier aggregation:** `H = Σ_k w_k · tier_k`. The weights are excess-fit weights in `CHORD` beats and softmax(r/0.02) in `LOW_EVIDENCE` beats (`Dchord_Bfb`); notes are overlap-weighted over beats.
- **`context_adjust`** (experiment 2; the recommended architecture keeps only PASSING and NEIGHBOR). Rules apply only to candidates with H < 0.5 and lift them to 2/3; first match wins:

| rule | condition |
|---|---|
| PASSING | duration ≤ 0.35 s; neighbours supported (H ≥ 2/3); steps in the same direction |
| NEIGHBOR | duration ≤ 0.35 s; neighbours supported; step from previous; next note has the previous note's *pitch class* |
| SUSPENSION | duration ≤ 1 s; next supported and a step below; the harmony in the 0.5 s *before* supports the pc |
| STEP_RESOLUTION | duration ≤ 1 s; next supported and a step away |
| ANTICIPATION | duration ≤ 0.6 s; the harmony in the 0.5 s *after* supports the pc |
| CROSSES_CHANGE | the top chord differs between the note's halves; the note gets max(H_half1, H_half2) |

- **`KEY_TIERS`:** an experiment 2 key fallback, unused by `Dchord_Bfb`; noted, not audited.

## Independent reference for the table audit: chord-scale theory (CST)

**Readings.** Every scale that contains the chord's tones and does not contradict one of its degrees:
- the 7 church modes
- harmonic- and melodic-minor modes (phrygian dominant, lydian dominant, altered, locrian ♮2, …)
- whole-tone and whole–half diminished

A reading is invalid when an altered fifth is present but the scale holds the natural fifth, or when the chord has a minor third and the scale holds the major third.

**Tier within one reading:**
- chord tone → T1
- scale tone → T2 ("available tension"), unless it is a semitone above a chord tone → T3 ("avoid note")
- non-scale tone → T4, unless blues licence applies → T3

Blues licence:
- b3, b5 and b7 over major-third or no-third chords (no b7 over maj7)
- b5 over minor-third chords that have a perfect fifth

Sus4 convention: the major third over sus4 is capped at T3.

**A cell's CST range** = [harshest reading, most generous reading].

**Classification of each existing cell:**

| class | when |
|---|---|
| chord tone | the interval is a chord tone |
| strongly defensible | the range is a single tier equal to the existing one |
| context-dependent | the church modes alone disagree, and the existing tier is inside the range |
| style-dependent | the disagreement comes from minor-key, symmetric or blues readings |
| **questionable** | the existing tier is outside the range |

**Sources of the conventions:** Levine, *The Jazz Theory Book* (avoid notes; chord–scale relationships); Nettles & Graf, *The Chord Scale Theory and Jazz Harmony*; Kostka & Payne, *Tonal Harmony* (non-chord tones). These are one tradition's consensus, not perception data.

## Variants

| ID | Definition |
|---|---|
| **A** | the existing table, unchanged |
| **B** | A with every questionable cell moved to the nearest bound of its CST range. Computed: maj, sus2, sus4 and power ♭5/♯11 T4 → T3; dim 11 and ♭13 T3 → T2 |
| **C** | B's point value plus a separate **band** [CST harshest, CST most generous]. For merged sets, the union over interpretations, plus the *interpretation spread* (max − min of their B values). Under weighted hypotheses, the rule band and the chord-identity spread are reported separately and never averaged together |
| **D** | B plus **revised melodic-context rules**, output separately as H_ctx (instantaneous H is never overwritten) |
| D_key | exploratory: the single CST reading implied by a *known* key (the chord's diatonic position, with harmonic minor for V in minor). Falls back to B for non-diatonic chords |

**Revised rules in D** (all keep the existing duration limits, candidate threshold < 0.5 and lift to 2/3):

| rule | change from the existing rule |
|---|---|
| PASSING | unchanged |
| NEIGHBOR | must return to the *same MIDI pitch* by step |
| SUSPENSION | prepared by the *sung* previous note at the same pitch, which was supported under its own harmony; resolves down by step to a supported note |
| APPOGGIATURA | replaces STEP_RESOLUTION: approached by leap (≥ 3 semitones), resolved by step in the opposite direction to a supported note |
| ANTICIPATION | the next sung note must have the same pitch and be supported under the following harmony |
| CROSSES_CHANGE | dropped; per-beat duration-weighted aggregation already handles chord changes inside a note |

**Tier values are never retuned.** Classification and numerical spacing are separate problems; spacing needs listener data.

## Tests

1. **Known-chord scenarios** (`scenarios.py`): 62 single-note cases and 5 breadth cases. Each has acceptable tiers and an ambiguity flag, written from theory before scoring.
   - A, B and D_key pass when the tier is in the acceptable set.
   - Ambiguous cases are reported separately. C passes an ambiguous case when its band spans at least two of the acceptable tiers.
   - **These scenarios encode one author's theory judgement; they are not listener evidence.**
2. **Merged and equivalent sets:** every merged set's per-pc interpretations, averages and spreads; the unmodelled equivalents C6 ≡ Am7 and Cm6 ≡ Am7♭5.
3. **Weighted hypotheses:**
   - agreement
   - major/minor conflict
   - power ambiguity
   - same set with different qualities
   - correct chord at low weight
   - wrong chord at high weight
4. **Melodic context on generated phrases:**
   - 300 seeded phrases: diatonic progressions, 2 beats per chord, 70–130 BPM, chord-tone skeleton, with textbook non-chord tones inserted (PT, NT, SUS, APP, ESC, ANT) by construction
   - an **independent textbook classifier** (Kostka & Payne definitions; exact pitches; no H thresholds) labels every note, and every one of its 11 substitutions, as chord tone, a valid NCT type, or **unexplained dissonance**
   - for each existing and revised rule: firings, precision against textbook validity, false-positive rate on unexplained dissonances, and recall per NCT type
   - **Retention criterion for D (fixed now):** precision ≥ 0.90 **and** false-positive rate on unexplained dissonances ≤ 2%
5. **Experiment 5 Hooktheory excerpts:**
   - chord labels held fixed; A vs B vs C bands vs D on sung notes
   - context-rule lift rates for sung notes vs the 11 counterfactual pitch classes (a weak specificity proxy; the singer is not assumed correct)
   - textbook classification of sung non-chord tones
   - a ranked list of passages for a listening study
   - **Tier-based reference scores are not used as ground truth for B**, because they come from the rules being audited
6. **All 63 songs** (predicted M1 chord distributions, unchanged gate, no prior):
   - A vs B score distributions
   - changes by A-tier of the top chord
   - power-chord passages
   - short vs sustained notes
   - context lifts (existing vs D; sung vs alternatives)
   - share of notes with |ΔH| ≥ 0.1 and ≥ 1/3
   - breadth (pcs ≥ 0.5, notes with ≥ 10 such)
   - plausible-but-penalized candidates

**Not claimed:** perceptual accuracy. No human compatibility judgements exist.
