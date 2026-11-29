# Axis 1 Experiment 7 — melody–chord compatibility patterns in POP909-CL: summary

**Question.** Do the melodies of 905 human-annotated pop songs support, refine or contradict our deterministic note–chord compatibility rules (experiment 6's A/B tables, C bands, D context rules)?

**Data.** POP909-CL (MIT repo; copyrighted songs, research use):
- the `MELODY` track (306,710 monophonic notes)
- the human `CHORDS` track (115,697 chord blocks, exact pitch sets plus bass; *not* the template-derived label CSVs, which silently drop non-template chords)
- key-signature events

Split: 634 dev / 271 holdout pieces, fixed before any statistic (`split.json`).

**Discipline and limits:**
- `protocol.md` was written after the structural audit and before any melody–chord statistic.
- Every selection was made on dev and checked once on holdout. Post-hoc analyses are labelled (`posthoc_checks.py`).
- Experiment 6's code is reused unmodified. The vectorized reimplementation matches its textbook classifier exactly, and its context rules except for float ties at thresholds.
- The dataset is unchanged (hash-verified).
- **Composer choices are observations, not compatibility labels. Nothing here is listener-validated, and agreement with these compositions is not harmonic-fit accuracy.**
- POP909 "seconds" are a nominal 100 BPM grid (real tempo is absent); durations are sounding durations.

| File | Contents |
|---|---|
| `protocol.md`, `dataset_audit.md`, `split.json` | design, audit, split |
| `pop909_io.py`, `pop909_extract.py`, `rules.py`, `analyze.py`, `report.py`, `posthoc_checks.py` | reproducible pipeline (≈ 40 s) |
| `results.json`, `posthoc_checks.json`, `tier_scan_condition_v.json` | results |
| `melody_chord_patterns.md`, `extension_tension_analysis.md`, `melodic_context_analysis.md`, `rule_comparison.md` | generated reports |
| `proposed_improvements.md`, `failure_analysis.md` | written analysis |
| `data/experiment_archives/axis1_pop909_compatibility/notes.npz` | per-note table (derived features only) |

## Answers

### 1. The most consistent melody–chord relationships

**Chord tones dominate:**
- 66.8% of melody notes (dev), 67.9% (holdout)
- about 74% of melody time over major chords (root 22%, 3rd 23.5%, 5th 27.4%)
- they are mostly used 1.5–1.9× more than the local key alone predicts (key-controlled lift; the minor-chord fifth is the exception at 0.97×)

Shares are stable between dev and holdout.

### 2. The most common non-chord tones

Over major chords (dev time share):

| tone | share |
|---|---|
| **9** | 8.3% |
| **6** | 7.5% |
| 11 | 4.4% |
| maj7 | 3.3% |
| ♭7 | 1.6% |
| ♯11 | 0.8% |

Over minor chords:

| tone | share |
|---|---|
| **♭7** | 9.4% |
| 11 | 5.7% |
| 9 | 5.4% |
| ♭6 | 1.8% |
| 6 | 0.7% |

T4 cells are rare: ♭9 over major 0.1%, ♯5 over major 0.4%, major 3rd over minor 0.05%.

**About 40% of non-chord tones are textbook embellishments:**

| type | share of non-chord tones |
|---|---|
| passing | 13% |
| neighbour | 14% |
| appoggiatura | 6% |
| escape | 2.4% |
| anticipation | 2.2% |
| suspension / retardation | 1.4% |

The other ~60% are not explained by chord-tone support. Almost all of them have an extension as a neighbour or are free-standing colours.

### 3. Which current rules the data supports

- **Usage ordering is consistent with the tiers:**
  - chord tones ≫ T2 (key lift 0.4–0.7) > T3 > T4 (lift 0.1–0.4)
  - CTO gives a breadth of 3.1 strongly compatible pitch classes; A and B give 6.0–6.1
  - A/B credit 78% of textbook-explained non-chord tones statically at ≥ 2/3
- **Melodic behaviour, however, barely separates T2 from T3:**
  - same median duration (0.375 beat)
  - same share ≥ 1 beat (5–8%)
  - same explained share (~40%)
  - same next-step-to-chord-tone rate (~50%)
  - Spearman(tier, SR) is only 0.11–0.21

  So the data neither contradicts nor strongly supports the T2/T3 line. T4 is used more distinctly (it is rare and less often sustained).

- **Context rules:**

| rule | precision | false positives on unexplained alternatives | sung/alt lift |
|---|---|---|---|
| **SUSPENSION** (sung preparation) | 0.74 | ≈ 0.01% | 19× |
| **ANTICIPATION** (same next pitch) | 0.97 | ≈ 0.01% | 6× |
| PASSING | 0.45 | 2.5% | 4.8× |
| NEIGHBOR | 0.72 | 2.4% | 2.3× |

All of PASSING's and NEIGHBOR's strict-textbook "misses" are extension-supported (post hoc).

### 4. Overly restrictive or permissive classifications

- **Restrictive:** A's T4 for ♭5/♯11 over major (already fixed in B, see 8).
- **Possibly restrictive, function-dependent:**
  - the 6 over minor (iv6, dorian)
  - ♭7 over major (secondary dominants)
  - maj7 over major (IV)

  These are flagged by C's bands, but not reliably changeable in a static table.
- **No cell is shown to be too permissive.** The SR scan's demotions (9 over major and minor, ♭7 over minor, 9 over min7) rest on an index that cannot separate T2 from T3 (point 9).

### 5. How melodic movement changes interpretation

- **Prepared or repeated notes** (suspension, anticipation) are strongly specific to real melodies.
- **Stepwise passing and neighbour frames** are specific, but less so in this stepwise repertoire.
- **Geometry-only patterns** (escape tone; experiment 6's appoggiatura) forgive arbitrary substitutions. ESCAPE lifts alternatives twice as often as sung notes.

### 6. How duration influences non-chord tones

- **Embellishments are short in beats:** 91% of passing and neighbour tones last ≤ ½ beat, and 99% ≤ 1 beat.
- **Chord tones are longer:** median 0.42 beat, p90 1.33.
- **Extensions and tensions are about the same length as each other** (median 0.375, p90 ~0.75).
- **The seconds-based limit makes recall tempo-dependent:** 0.51 / 0.70 / 0.72 at 70 / 100 / 130 BPM.

### 7. Does harmonic function explain what the static table cannot?

Yes, descriptively:
- **♭7 over a major triad** concentrates on secondary dominants and V in minor (10–18% of melody time) rather than the diatonic V in major (2.3%).
- **maj7** is free over IV (10%) and rare over I (1.3%).
- **The 11 over V** is common and comparatively stable (the tonic as suspension), and mostly passing over I.
- **♯11 over IV is diatonic but used as a passing tension.**

**Experiment 6's D_key reading gets some of these wrong.** It calls ♯11 over IV a stable T2, and it misses secondary dominants. Function is real, but a key-membership rule is not the right model of it.

### 8. Are experiment 6's six corrections supported?

- **♭5/♯11 over major (T4 → T3): yes.**
  - 1,369 dev / 580 holdout notes in 279 / 111 pieces
  - 65–71% structured (mostly passing), rarely held
  - a tension with licence, not a clash and not a stable colour
- **Dim ♭13 → T2:** consistent but thin (101 / 27 notes).
- **Dim 11 → T2:** thin and inconsistent (SR 0.55 dev, 0.19 holdout).
- **♭5 over sus2, sus4 and power chords:** untestable (≤ 50 notes; power chords barely occur).

### 9. Precise improvements to make

**No tier or rule change is justified by this data.**
- **The duration limit:** a ½-beat limit is the musically motivated replacement for 0.35 s.
  - **It failed two pre-registered criteria:** −0.55 point holdout recall against the matched 100 BPM baseline, and 2.25% synthetic false positives against the 2% bar.
  - It passed the 63-song specificity check (4.85× vs 4.66×).
  - Adopt it only as a deliberate design choice once beat tracking is reliable, after a listening check.
- **ESCAPE:** rejected.
- **Four SR-scan tier changes passed the mechanical rule; none is recommended** (see 12).
- **6 chords:** model maj6/min6 as interpretations in a later rules revision.

### 10. Do the candidates preserve specificity?

- **The ½-beat rule does, practically:**
  - forgiveness of unexplained alternatives 4.8% vs 4.9% (dev) and 4.7% vs 4.8% (holdout)
  - 63-song sung/alt ratio 4.85× vs 4.66×
  - it is slightly above the 2% synthetic bar
- **ESCAPE does not:** sung/alt 0.47.
- **The tier changes would remove credit from widely used extensions** without evidence that they are less compatible.

### 11. Do the patterns generalise to held-out compositions?

- **Usage shares, function contrasts and the ♯11 profile:** yes.
- **SR values for individual cells:** often not (e.g. the 6 over minor: 0.55 dev → 0.28 holdout; dim 11: 0.55 → 0.19).
- **The duration findings** replicate almost exactly (91–92% of passing/neighbour tones within ½ beat on both splits).

### 12. What to adopt, and what remains uncertain

- **Adopt (confirmed):**
  - keep B (and with it experiment 6's ♭5/♯11 fix)
  - keep C bands for function-dependent cells
  - keep D's SUSPENSION, ANTICIPATION, PASSING and NEIGHBOR
  - do not add geometry-only rules
- **Uncertain:**
  - ½-beat duration limit (design choice; depends on beat tracking)
  - the 6 over minor, ♭7 over secondary dominants, maj7 over IV (function-dependent; need a function model, not a key-membership rule)
  - 11 over maj7 → T4 (thin)
  - the dim cells (thin)
- **Not supported by this data:** any demotion of 9ths and 7ths. The scan's demotions come from an index that measured *melodic style* (stepwise motion makes 9ths look like passing tones) rather than stability.

**Bottom line.** Real compositions confirm the broad architecture: chord tones are used most, extensions much more than clashes, and prepared or repeated non-chord tones are specific. They also confirm the one experiment 6 correction they can test. What they **cannot** do is fine-tune the T2/T3 boundary: composers' usage patterns don't separate those tiers. Several relationships depend on harmonic function, which a static table can't represent and the current key-aware reading models incorrectly.

**The next step is still listener judgements of sung notes**, not more corpus statistics.

Production, the frontend, Axis 2, the feature store, the dataset and earlier experiments were not modified.
