# Axis 1 Experiment 4 — global and section harmonic context for local chord identification: summary

**Question.** Can the instrumental's whole-song chroma, its recurring chord vocabulary, or its section-level harmony resolve noisy or ambiguous local chroma, so that per-note compatibility `H[0..11]` becomes more musically meaningful? And can a chord-free method compete? Compatibility stays the objective; original-note ranking is a secondary diagnostic only.

**Scope.**
- Exploratory, on all 63 songs (31,803 v2 notes), with read-only `harmony.npz` / `notes.npz`.
- **No real chord labels exist.** Chord accuracy is measured only on synthetic audio. Real-song results are descriptive, or come from a label-free recovery proxy.
- Nothing here is evidence of perceptual validity or of generalization beyond this corpus.

**Discipline.**
- `protocol.md` was written before any code ran.
- Revision 1 was made during implementation, before any output existed. It covers the repetition-prior separation, the G1/G2/G7 retention wording and the R0 definition.
- Smoke tests checked shapes and crashes on a few songs. One single-song synthetic accuracy was visible in them, and nothing was changed afterwards.
- Every free parameter was fitted on synthetic data: the prior strength β, M5's affine map, and M6's λ and pf_single. **No analysis here is post hoc.**
- The feature store is unchanged: SHA-256 of all 126 source files is identical before and after.
- Experiments 2 and 3's modules were imported unmodified (hashes in `results.json`).
- A second, output-relocation-only rerun reproduced every reported number exactly.

| File | Contents |
|---|---|
| `protocol.md` | design, pre-registered rules and expectations, Revision 1 |
| `global_context_model.py`, `synthetic_songs.py`, `axis1_global_context.py`, `report.py` | implementation (≈ 135 s end to end) |
| `results.json` | all results |
| `synthetic_tests.md`, `method_comparison.md`, `recovery_proxy.md`, `failure_analysis.md` | generated reports |
| `data/experiment_archives/axis1_global_context/` | per-note, per-beat, synthetic-beat and recovery tables, plus `details.json.gz` (battery checks, all sampled flips). SHA-256 in `results.json` |

## Design in one paragraph

The baseline (M1) is experiment 3's confidence-gated chord-only `Dchord_Bfb` (γ = 0.10), reproduced to 1.1e-15 on every real note and 4.4e-16 inside experiment 3's battery.

Each context prior gives every chord a penalty in [0, 1] at each beat. With strength β (in correlation units) the penalty is subtracted from the baseline's **own local quantities**: excess fit in `CHORD` beats, Pearson fit in `LOW_EVIDENCE` beats. Three consequences follow, by construction:
- **Local evidence stays primary.** A prior can change a beat's top chord only where the local fit margin is below β. On real songs there were **0** flips at margin ≥ β. In `CHORD` beats no locally ineligible chord can gain weight.
- **Evidence stays separate from compatibility.** Status, coverage and abstention are identical for every β.
- **β = 0 is exactly M1.**

All global and section statistics are computed **leave-neighbourhood-out** (beats j ± 2 excluded), so a beat's own CENS-smoothed content is never counted as independent context.

Methods:
- **M2:** soft key/scale prior from the whole-song KK posterior
- **M3:** global chord vocabulary
- **M3r:** repetition-aligned vocabulary (chords at the 8 beats whose surrounding context best matches)
- **M4:** section vocabulary (±16 beats)
- **M5a / M5b:** chord-free interval kernels (Huron dyadic consonance; Tonnetz)
- **M6:** sparse non-negative template fitting

Controls:
- wrong-key placebo
- another song's vocabulary
- a song-independent corpus chord-*quality* prior (the "just favour common chords" control)
- a no-exclusion (R0) ablation

## 1. Synthetic songs (truth known)

The synthetic set has 144 songs, plus 7 explicit cases, in two layers: **S** (audio through the production CENS call) and **T** (idealized chroma). The families:
- diatonic loops
- recurring borrowed chords
- a borrowed chord appearing once
- modulations (+1, +2, +3, +5)
- named progressions (pop, ii–V–I, 12-bar blues, Andalusian, Mixolydian, Dorian)
- noisy songs with noise-only beats

25% of chord instances were degraded: dyad, 0 dB noise, foreign tone, or bleed of the previous chord.

**Primary β (pre-registered rule; audio layer):**

| prior | primary β | admissible? | net fix on ambiguous beats (F1–F4, song bootstrap 95% CI) | max clean-beat harm | non-diatonic clean retention |
|---|---|---|---|---|---|
| M2 key | 0.01 | yes (0.02 and 0.04 are **not**: they overrode a clean single borrowed chord, 1 of 40 beats in F2o) | **+0.0007 [−0.0022, +0.0039]** | 0.000 | 1.000 |
| M3 vocab | 0.04 | yes | +0.041 [+0.032, +0.051] | 0.009 | 0.995 |
| **M3r repetition** | 0.04 | yes | **+0.057 [+0.047, +0.069]** | 0.008 | 0.990 |
| M4 section | 0.04 | yes | +0.042 [+0.032, +0.051] | 0.007 | 0.995 |
| wrong-key placebo | — | — | +0.0015 [−0.0020, +0.0051] at β = 0.01 | | |

- **Ambiguous-beat accuracy, M1 → method:**
  - S layer, F1–F4: M1 0.537 → M3 0.577, M4 0.577, M3r 0.593; M2 0.538
  - T layer: M1 0.611 → M3r 0.669; M2 0.605, slightly *worse*
  - Gains hold in every family, including modulation (F3: M3r +0.070, M4 +0.049, M2 −0.005)
- **Clean beats are not harmed:**
  - S layer, F1–F4: 0.976 → 0.981. The T layer stays at 1.000.
  - The clean borrowed-chord and blues cases (G1, G2, G7) keep the locally correct chord for all 29 method/β combinations in both layers.
- **Vocabulary-type priors do not merely favour diatonic chords.** On ambiguous non-diatonic truth chords (S layer, n = 213):
  - M3r fixes 3.8% and harms 0.0%
  - M3 fixes 1.9%, harms 0.0%; M4 fixes 2.8%, harms 0.0%
  - **M2 fixes 0.0% and harms 0.5%**
- **Compatibility against the truth tiers** improves slightly. On ambiguous beats, tier concordance goes 0.925 → 0.934 (M3r) and tier MAE 0.084 → 0.075.
- **β = 0.04 sits at the edge of admissibility.** Clean harm was 0.007–0.009 against a limit of 0.010. M4 with W = 32 already exceeds it at 0.04 (0.012), and larger β was not tested.

**Explicit cases — what the bound costs.**
- **G3 (F rendered as the dyad {A, C}) fails.** Every method still says Am. The local Am margin (0.06–0.16) exceeds β, so the repetition prior cannot act, which is exactly what the bound is designed to do.
- **G4 (C rendered as {C, G}):** C5 stays C5 under every method (margin 0.04–0.13). Musically harmless, because C5's tiers leave both thirds as T2.
- **G5 (modulation; F#m dyad in the new key):**
  - layer T: every method is wrong
  - layer S: M1 is right, and **M4 at β = 0.04 flips one beat to A**. A is more frequent in that section window, and the local margin was only 0.009.
  
  That is the section prior's characteristic failure: it encodes chord frequency, not position.
- **G6 (noise-only beats) in layer S:** CENS leakage gives the noise beats `CHORD` status locally (C, F) for **every** method, including M1. This is a local-evidence limitation, not a context effect; the priors did not change it.
- **Noise beats (F5, layer S):** 58.5% receive `CHORD` status locally for the same reason. The priors leave their top mass essentially unchanged (0.867 → 0.877).

## 2. Real songs — how much the priors actually change

Beat status: `CHORD` 49.8%, `LOW_EVIDENCE` 47.8%, `INSUFFICIENT` 2.5%. 34% of beats have a local fit margin under 0.04, so only those can be touched at all.

| primary β | top-chord changes (all / CHORD / LOW beats) | changes → more / less diatonic | mean \|ΔH\| vs M1 | notes with sung ΔH > 0.1 |
|---|---|---|---|---|
| M2 key 0.01 | 0.3% / 0.1% / 0.5% | 67 / 1 | 0.0006 | 0.0% |
| M2 key 0.04 (inadmissible) | 1.0% / 0.3% / 1.9% | **233 / 2** | 0.0022 | — |
| M3 vocab 0.04 | 5.6% / 2.7% / 8.9% | 194 / 54 | 0.0086 | 1.4% |
| M3r repetition 0.04 | 6.6% / 3.0% / 10.7% | 199 / 110 | 0.0099 | 2.0% |
| M4 section 0.04 | 4.8% / 2.7% / 7.3% | 110 / 55 | 0.0069 | 1.2% |
| placebo: corpus quality 0.04 | 4.0% / 1.6% / 6.7% | 212 / 129 | 0.0062 | 0.9% |

- **Compatibility aggregates do not move** at two decimals: pcs ≥ 0.75 is 3.25, pcs ≥ 0.5 is 6.52, graded share 0.49, H by tier .97/.65/.34/.05. Stability is unchanged too (noise |ΔH| 0.0065–0.0071 vs 0.0068).
- **The secondary win rate** goes 0.638 → 0.639.
- **The key prior changes chords almost only toward the diatonic set.** It sometimes acts on a wrong key estimate: in `at_last` it turned a locally-best G into Gm "because F major".
- **Low-evidence beats are not turned into "the key".** Their entropy falls slightly (0.69 → 0.61–0.65 bits). Key-likeness of H barely moves (0.617 → 0.627), and status never changes.
- **Leave-neighbourhood-out barely matters for whole-song vocabularies.** R0 differs from M3 by at most 0.004 in every real aggregate, including recovery (0.332 with the beat included vs 0.328 without). One beat is about 1/230 of the support. It is cheap insurance, and section windows are more exposed.
- **Modulation indicator** (section-window key MAP vs whole-song key MAP; median scale disagreement 0.30): the highest are `you_raise_me_up` (0.92), `tennessee_whiskey` (0.82) and `i_have_nothing` (0.71). By general knowledge, the first and third have well-known key changes; nothing here verifies that from the data. The key estimate itself is noisy (60% accurate on synthetic data).

## 3. Real-song recovery proxy (the only real-song test of "correcting ambiguity")

**Setup.**
- 1,804 confidently-estimated real beats (`CHORD`, c_best ≥ 0.15), each degraded 4 ways (drop a chord tone, add a foreign tone, noise σ = 0.6, 50/50 mix with a distant beat) → 7,216 items.
- 55% of degraded items fall to `LOW_EVIDENCE`.
- The pseudo-label is M1's chord on the clean beat. **It is not ground truth.**
- Priors come from the rest of the song (j ± 2 excluded).

| method (primary β) | recovery top-1 | Δ vs M1 [95% CI] | Δ vs other-song vocab | Δ vs corpus-quality prior | Δ on non-diatonic labels (10%) |
|---|---|---|---|---|---|
| M1 local | 0.282 | — | | | |
| M2 key 0.01 | 0.291 | +0.010 [+0.007, +0.013] | (vs wrong key: +0.012 [+0.008, +0.015]) | | −0.003 [−0.013, +0.007] |
| M2 key 0.04 | 0.296 | +0.014 [+0.010, +0.018] | | | **−0.010 [−0.029, +0.007]** (harm 2.7% > fix 1.5%) |
| M3 vocab 0.04 | 0.328 | +0.046 [+0.040, +0.052] | +0.043 [+0.037, +0.050] | +0.028 [+0.022, +0.034] | +0.017 [−0.000, +0.033] |
| **M3r repetition 0.04** | **0.347** | **+0.063 [+0.055, +0.072]** | +0.061 [+0.053, +0.069] | **+0.045 [+0.038, +0.052]** | **+0.052 [+0.023, +0.080]** |
| M4 section 0.04 | 0.319 | +0.037 [+0.030, +0.043] | +0.034 [+0.027, +0.041] | +0.019 [+0.012, +0.025] | +0.023 [+0.003, +0.044] |
| placebo: corpus quality 0.04 | 0.302 | (+0.020) | | | |
| M6 NNLS | 0.227 | −0.055 | | | |

- **The song's own vocabulary beats another song's and beats a song-independent "common chord type" prior**, with CIs excluding 0. So the gain is song-specific context, not only a generic bias.
- **About 40% of M3's gain is generic bias, though.** The quality placebo alone recovers +0.020 of M3's +0.046.
- **Repetition alignment** keeps the largest song-specific margin and improves non-diatonic labels the most.
- **Absolute recovery stays low (≤ 0.35).** Dropping one chord tone is recovered only 6% (M1) to 13% (M3r) of the time. Local evidence quality, not context, is the bottleneck.
- **Circularity caveat.** The vocabularies are built from M1's estimates of other beats. Systematic M1 errors (for example, its power/sus "partial match" classes, 37% of top chords) are shared by the pseudo-labels and the priors. A gain means *more consistent with the song's confidently-estimated harmony*, not *more correct*.

## 4. Pre-registered decision rule

| criterion | M2 key | M3 vocab | M3r repetition | M4 section |
|---|---|---|---|---|
| 1. admissible, and synthetic ambiguous net fix CI > 0 | **fails** (CI includes 0) | ✓ | ✓ | ✓ |
| 2. real recovery beats every applicable placebo (CI > 0) | ✓ | ✓ | ✓ | ✓ |
| 3. non-diatonic recovery not > 2 pts below M1 | ✓ (−0.3) | ✓ | ✓ | ✓ |
| 4. specificity and stability not worse | ✓ | ✓ | ✓ | ✓ |
| **verdict** | **not demonstrated** | meets rule | **meets rule (strongest)** | meets rule |

Section **key** (M4 with M2's prior on a window) behaves like M2: +0.009 recovery, ≈ 0 synthetic net at its admissible β.

## 5. Chord-free methods (M5)

**Assumption.** A pitch class fits to the extent that it forms consonant intervals with the sounding pitch classes, weighted by their energy. Root, function, voicing and register are ignored.

**The Tonnetz centroid reduces to the same form.** Its dot product is an interval kernel: unison 2.25, P4/P5 0.74, M3 0.38, m3 0.25, M2 −0.63, m2 −0.99, tritone −1.75. So both M5 variants are "chroma convolved with an interval-consonance kernel", differing only in the kernel.

| | M5a Huron | M5b Tonnetz | M1 |
|---|---|---|---|
| experiment 3 battery (T / S of 17) | 10 / 11 | 11 / 11 | 15 / 15 |
| synthetic tier concordance (ambiguous / clean) | 0.880 / 0.932 | 0.876 / 0.910 | 0.925 / 0.994 |
| clean synthetic H at true clash tones | 0.24 | 0.27 | 0.03 |
| real pcs ≥ 0.75 / graded share | 1.53 / 0.80 | 1.44 / 0.82 | 3.25 / 0.49 |
| real noise \|ΔH\| | **0.0029** | **0.0024** | 0.0068 |
| recovery concordance | 0.826 | 0.839 | 0.863 |

- **They are the most stable methods tested** and degrade gracefully, but they are **not specific**:
  - Over a clean C major, the clash G# scores 0.33 (Huron) or 0.48 (Tonnetz), close to the tensions.
  - Over G7, the chord's own 7th, F, scores only 0.53–0.57, because it forms a tritone with B inside the chord.
- They fail battery cases 1, 2, 3, 15 and 17 (chord tones high, clash suppression). That is the same profile experiment 3 found for raw chroma.
- **Conclusion: a chord-free interval model is not a substitute for chord-aware tiers.** Pairwise consonance cannot represent which tones a chord licenses.

## 6. Sparse template fitting (M6 ablation)

- **Configuration:** selected λ = 0.05, pf_single = 1.5. **λ sits at the top edge of the pre-registered grid, and accuracy was still rising**, so a better λ may exist.
- **Frames:**
  - B clean: 0.997 vs Pearson 0.982
  - B degraded: 0.780 vs 0.870
- **Synthetic songs:**
  - clean beats: 0.982 vs 0.976
  - **ambiguous beats: 0.311 vs 0.537**
- **Real songs:**
  - it changes 47% of top chords
  - it shifts the quality mix toward 7ths (maj7 26%, min7 20%, against 14% and 13%)
  - it is less specific (H at T4 0.28; 1.2% of notes have ≥ 10 pcs ≥ 0.5)
  - real recovery is worse (0.227 vs 0.282)
- **Diagnosis:** with single-pc atoms available, NNLS explains partial or noisy chroma with larger templates or scattered atoms rather than the intended chord. **Not recommended** in this form.

## 7. Cost

Per song, excluding Demucs and CREPE:

| step | time |
|---|---|
| local evidence | 0.030 s |
| **all eleven priors together** | **0.004 s** (repetition prior alone 0.002 s) |
| all prior-weighted variants | 0.005 s |
| NNLS | 0.050 s |
| interval kernels | < 0.001 s |

Everything is trivially cheap for the API.

## Answers

1. **Does whole-song chroma (the key/scale prior) improve local chord identification? No.**
   - On synthetic data its admissible strength gives no measurable gain (+0.0007, CI includes 0), and stronger settings override clean borrowed chords.
   - On real songs its changes are 233:2 toward diatonic chords, and it lowers recovery of non-diatonic labels at β = 0.04.
   - **It mainly biases toward diatonic chords.** Section-level key behaves the same.
2. **Do recurring chord patterns help? Yes, modestly, and more than generic bias explains.**
   - Vocabulary, section-vocabulary and especially **repetition-aligned** priors raise ambiguous-beat accuracy on synthetic songs by 4–6 points without harming clean or borrowed chords.
   - On the real recovery proxy they beat both an other-song and a corpus-quality placebo, and they *improve* non-diatonic recovery.
   - About 40% of the global-vocabulary gain is reproduced by a song-independent "common chord type" prior, so part of it is bias.
3. **Section-level context:** M4 handles modulation on synthetic data (F3 +0.049 vs M2 −0.005). But it can prefer the more frequent of two plausible chords within a section (G5), and it is not better than global vocabulary on real songs.
4. **Does global information correct genuine ambiguity, or bias everything? It depends on the prior.**
   - The key prior biases.
   - Vocabulary and repetition priors correct, within the β bound.
   - None can fix a *confidently* wrong local estimate (G3, G4), by design.
5. **Uncertainty is preserved.** Status, coverage and abstention are local and unchanged. Low-evidence beats become only slightly sharper (−0.04 to −0.08 bits) and no more key-like. Noise beats the local evidence mislabels as `CHORD` (CENS leakage) remain a local-evidence problem.
6. **Effect on the user-visible score is small.** At the strongest admissible setting, 2% of sung notes change by > 0.1, and every compatibility aggregate is unchanged at two decimals. Context priors are a refinement, not a fix for Axis 1's main weaknesses: about 48% of real beats are low-evidence, and short notes still score near chance.
7. **Chord-free alternative:** the most stable, but not specific. It cannot suppress clashes and it mis-scores dominant 7ths. Not competitive for the compatibility objective.
8. **Sparse template fitting:** better on clean frames, much worse under ambiguity. Not recommended as implemented.

## Recommendation

**Keep M1 (local, confidence-gated chord-only compatibility) as the Axis 1 core.** If context is added, use the **repetition-aligned vocabulary prior (M3r)**. It has the strongest and most specific evidence of the methods tested, with these settings:
- β ≤ 0.04, applied only through the bounded shift, so it acts only on near-tie beats
- leave-neighbourhood-out
- a reason code (e.g. `CONTEXT_RESOLVED`, with the local and contextual chords) wherever it changes the top chord
- status, evidence and abstention kept strictly local

**Do not use a global key/scale prior** for chord identification.

Before any of this enters production, the step already recommended by experiments 2 and 3 matters even more: **beat-level chord annotations for about 10 real songs**. Include borrowed chords and at least two modulating songs, for example `you_raise_me_up` and `i_have_nothing`. Only real labels can tell whether the proxy gains are gains in accuracy or in self-consistency. The larger remaining lever is still better *local* evidence: the real-stem evidence calibration, short-note policy and unsmoothed chroma once audio is available. That matches the repo's standing lesson that new information beats new ways of combining the same information.

Production scoring, the backend, the frontend, Axis 2, the feature store and the earlier experiments were not modified.
