# Proposed improvements — tested, with verdicts

**Baseline** is experiment 6's strongest configuration:
- table **B**
- **C** bands
- context **D**: PASSING, exact-return NEIGHBOR, sung-prepared SUSPENSION, same-pitch ANTICIPATION, all in seconds

The evidence comes from POP909-CL melodies over *annotated* chords (dev 634 pieces / holdout 271), experiment 6's synthetic phrases, and experiment 1–6's 63 songs with *predicted* chords. Selection used dev only; holdout was read once per candidate (`protocol.md`).

**Reminder:** composer choices are observations, not compatibility labels. Nothing below is listener-validated.

| # | Candidate | Verdict |
|---|---|---|
| 1 | Keep experiment 6's ♭5/♯11 over major at **T3** | **Keep** (supported) |
| 2 | Beat-relative embellishment limit (½ beat) instead of 0.35 s | **Not adopted** under the pre-registered rules; listening check recommended |
| 3 | New ESCAPE-tone rule | **Rejected** |
| 4 | Data-driven tier changes from the SR scan | **None adopted** (4 cells pass the mechanical rule; reasons below) |
| 5 | Function-aware tiers (secondary dominants, maj7 over IV vs I, 11 over V vs I) | **Not adopted**; needs harmonic-function context the audio pipeline lacks |
| 6 | Keep PASSING/NEIGHBOR's extension support | **Keep**, with a documented caveat |
| 7 | Model 6 chords (maj6/min6) as their own interpretations | **Not tested**; small, recommended for a later rules revision |

---

## 1. ♭5/♯11 over a major triad stays T3 (experiment 6 correction)

| | |
|---|---|
| **Current** | A: T4 ("clash, no licence"). B: T3 |
| **Observed** | Dev **1,369** notes in **279** pieces; holdout 580 in 111. **65% (dev) / 71% (holdout) are textbook non-chord tones, mostly passing tones** (579 PT on dev). Sustained use is rare (3.7% / 1.9% of notes ≥ 1 beat; SR 0.10 / 0.06). Most occurrences are over IV (637) and VI in minor (518), where the note is diatonic (lydian) |
| **Interpretation** | A recurring, structured melodic tension (passing through ♯4 over IV), not an arbitrary clash. That matches T3 ("usable with context"), not T4. It is **not** a stable colour either: it is rarely held, which argues *against* experiment 6's D_key reading of T2 for IV |
| **Examples** | piece 480, beat 152.25: E passing F→D over B♭ (IV in F). Piece 490, beat 192.25: C# passing D→B over G (IV in D) |
| **False positives** | T3 gives 1/3, so a sustained, unprepared ♯11 still scores low. That is appropriate |
| **Needs more context?** | No, for the T3 point value |
| **Reliable enough?** | **Yes**: consistent on dev and holdout and with theory |

The other five experiment 6 corrections are essentially **untested** here:
- ♭5 over sus2: 32 + 18 notes
- ♭5 over sus4 and over power chords: no occurrences (power chords are 37 blocks in the whole corpus)
- dim 11 and ♭13: 84 / 101 dev notes and 31 / 27 holdout notes. ♭13 looks stable on both splits (SR 0.59 / 1.07). The 11 looks stable on dev (SR 0.55) but not on holdout (0.19). Too thin to confirm.

## 2. Beat-relative embellishment limit (θ = ½ beat) for PASSING / NEIGHBOR

| | |
|---|---|
| **Current** | Duration ≤ 0.35 s, regardless of tempo |
| **Observed** | Textbook passing and neighbour tones are short in *beats*: **91% ≤ ½ beat, 99% ≤ 1 beat** (dev and holdout alike). Under the seconds rule, the share of them inside the limit depends on tempo: **63% at 70 BPM, 92% at 100 BPM, 95% at 130 BPM**. Recall of D on dev is 0.51 / 0.70 / 0.72 at those tempi, so the same music is judged differently depending on tempo |
| **Proposed** | Duration ≤ θ beats, with θ chosen on dev under the constraint "no more forgiveness of unexplained alternatives than the current rule at 100 BPM" → **θ = ½ beat** |
| **Theory** | Embellishing tones are defined metrically (subdivisions of the beat), not in absolute time |
| **Results against the pre-registered criteria** | **holdout recall gain:** **−0.55 point** [−1.16, −0.10] against D at 100 BPM, **fails** · **forgiveness change:** −0.1 point, passes · **synthetic phrases false positives on unexplained dissonances:** **2.25%** against the 2% bar, **fails** (D: 1.73%) · **63-song specificity** (sung/alternative lift): **4.85 vs 4.66**, passes |
| **Why it "fails"** | At 100 BPM, 0.35 s = 0.58 beat, so a ½-beat limit is a slightly stricter version of the same rule. The pre-registered test could only show a gain at that matched tempo, and there isn't one. Its real benefit is **tempo invariance** (post hoc): at 70 BPM it would raise recall from 0.51 to 0.69, at a forgiveness cost of 3.3% → 4.8%. At 130 BPM it would lower recall from 0.72 to 0.69 |
| **False positives** | At slow tempi it forgives more than the seconds rule |
| **Needs more context?** | A beat estimate per note. In the audio pipeline that is the beat-segment length, which experiment 5 found to be extrapolated or tempo-octave-wrong in several songs. That is a real risk: a half-time beat track doubles the allowance |
| **Reliable enough?** | **Not adopted under the protocol.** It is a design choice: tempo-invariance vs dependence on beat-tracking quality. A listener check of slow-song passing tones would settle it |

## 3. ESCAPE-tone rule (step in, leap out the opposite way) — rejected

- Tested at θ ∈ {¼, ½, ¾, 1} beat.
- **Precision against the textbook: 0.45–0.46.**
- False positives on unexplained alternatives: 1.8–5.6%.
- **It lifts alternative pitch classes about twice as often as sung notes** (sung/alt ratio 0.47).
- On synthetic phrases it raises false positives to 4.7%.

Random wrong notes satisfy "step from a chord tone, then leap" very easily. This repeats experiment 6's APPOGGIATURA finding: rules defined only by interval geometry forgive arbitrary substitutions.

## 4. Data-driven tier changes — none adopted

**The pre-registered scan** used SR (sustained, unexplained use relative to chord tones) as the structural index. Seven cells passed conditions (i)–(iv); per-cell condition (v) (no new failures among experiment 6's scenarios, breadth limits held) left four:

| cell | change | dev SR / threshold | holdout SR / threshold | evidence |
|---|---|---|---|---|
| ♭7 over **minor** triad | T2 → T3 | 0.292 / 0.301 | 0.280 / 0.291 | 9,757 notes, 515 pieces |
| 9 over **min7** | T2 → T3 | 0.263 / 0.301 | 0.268 / 0.291 | 726 notes |
| maj7 over **sus2** | T3 → T2 | 0.637 / 0.329 | 0.977 / 0.290 | 81 notes; **1** piece with ≥ 5 |
| 11 over **maj7** | T3 → T4 | 0.000 / 0.117 | 0.000 / 0.224 | 56 notes; 3 pieces |

Rejected at (v): demoting the 9 over major (scenario EX1), the 9 over minor (EX3), and the 13 over min7 (EX11).

**Why none is recommended (a post-hoc judgement, labelled as such):**
- **The index cannot separate T2 from T3.** Median SR of B's T2 vs T3 cells is 0.33 vs 0.30 on dev and **0.29 vs 0.29 on holdout**, with heavily overlapping IQRs. Across 45 cells, the Spearman correlation between tier and SR is only 0.11–0.21. A threshold on a non-discriminating index cannot justify moving a cell across the T2/T3 boundary. The protocol should have required an index-validity check first.
- **♭7 over minor and 9 over min7 sit within 0.01 of the threshold.** Demoting the minor 7th, a near-universal colour (m7, minor pentatonic, 9.4% of melody time over minor chords), contradicts theory and the corpus's own heavy use of it.
- **The sus2 and maj7 cells rest on 1–3 pieces.**

The index separates T4 somewhat better: median 0.12 vs 0.30 on dev, 0.22 vs 0.29 on holdout. "11 over maj7 → T4" is consistent with the avoid-note reading (F rubs against E). Keep it as a watch item for a listener study, not a change.

## 5. Function-dependent behaviour — documented, not adopted

| cell | observation (dev; holdout agrees in direction) | theory |
|---|---|---|
| ♭7 over a major triad | Most frequent over **secondary dominants and V in minor**: II-major 13.8% of melody time, III-major 17.8%, minor-key V 10.1%. Over the **diatonic V in major** it is only 2.3% | the ♭7 belongs to *dominant-function* chords, but the diatonic V in this repertoire rarely carries it in the melody |
| maj7 over a major triad | Over **IV: 10.1%** of melody time (SR 0.49 / 0.65) vs over **I: 1.3%** | maj7 over IV is the key's 3rd; over I it is the leading tone |
| 4/11 over a major triad | Over **V: 10.6%** (SR 0.27) vs over **I: 1.8%**, mostly passing (SR 0.05) | over V the 11 is the tonic (a suspension tone); over I it is the classic avoid note |
| ♯11 over IV | diatonic, but **63% passing**, rarely held | diatonic ≠ stable |

**What this means:**
- **Function matters, and the static table cannot see it.** Experiment 6's C band already flags these cells (♭7 [T3..T2]; maj7 [T4..T2]).
- **D_key does not capture it correctly:**
  - it treats ♯11 over IV as a stable T2, against the data
  - it gives no credit to ♭7 over secondary dominants (non-diatonic chords fall back to B)
- **A better function model** would need secondary-dominant detection and a key estimate. Experiments 4–5 showed the audio pipeline's key estimate is weak.
- **Not adopted.** Keep reporting the C band for these cells.

## 6. PASSING / NEIGHBOR with extension support — keep, with a caveat

- **In POP909 the strict-textbook precision is low:** PASSING 0.45, NEIGHBOR 0.72.
- **The reason is definitional, as in experiment 6:** 100% of their textbook-"unexplained" firings have a T2 (extension) neighbour (dev 25,774 / 24,888; holdout 10,873 / 10,366). Chinese-pop melodies pass between 9ths and 6ths constantly, so accepting extension support is musically appropriate here.
- **The caveat: forgiveness of unexplained alternatives is 2.5% / 2.4% per rule,** slightly above experiment 6's 2% retention bar, which was set on synthetic phrases. They remain the most specific rules (sung/alt 4.8× and 2.3×).
- **Experiment 6's SUSPENSION and ANTICIPATION hold up:** precision 0.74 / 0.97; false positives ≈ 0.01%; sung/alt 19× / 6×.

## 7. Model 6 chords explicitly — recommended later, not tested

About **400 annotated blocks** are {x, x+4, x+7, x+9}, often with the bass on x (a 6 chord), and our vocabulary can score them only as min7 of x+9. Adding maj6/min6 interpretations would make root-dependent tiers honest for these blocks. Experiment 6 measured the effect as small (one cell differs).

---

## What to integrate

1. **Keep experiment 6's B, C and D as they are.** POP909 supports the one experiment 6 correction it can test (♭5/♯11 over major = T3) and contradicts none.
2. **Do not change any tier on this evidence.**
3. **Decide the duration limit by design and listening, not by this data.** If beat tracking is fixed (experiment 5), a ½-beat limit gives tempo-invariant behaviour at almost identical specificity.
4. **Do not add ESCAPE, APPOGGIATURA or other geometry-only rules.**
