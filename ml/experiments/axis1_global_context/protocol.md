# Axis 1 Experiment 4 — global and section harmonic context for local chord identification: protocol

Written 2026-11-28, **before any code in this directory was run**. What the author had already seen: the three earlier Axis 1 experiments, all of whose real-song results are public in their directories (in particular experiment 3's real excess-fit distribution and acceptance rates). Anything decided after the first run is labelled post hoc in `summary.md`.

**Scope.** Exploratory method development on all 63 songs (31,803 v2 notes). Read-only inputs: `data/main_data/<song>/notes.npz` and `harmony.npz`. No audio is reprocessed, the feature store is not modified, and nothing in `backend/`, `frontend/`, Axis 2 or the earlier experiments is changed. Experiments 2 and 3's modules are imported unmodified; their SHA-256 hashes are recorded in `results.json`.

## Question

Can the instrumental's **whole-song** chroma, its **recurring chord vocabulary**, or its **section-level** harmony help interpret noisy or ambiguous **local** chroma, so that the per-note compatibility vector `H[0..11]` is more musically meaningful? And can a **chord-free** method do as well?

The objective is harmonic compatibility. Several pitch classes may fit the same harmony; the original singer's rank among the 12 is a secondary diagnostic only and is never optimized.

## Baseline (M1) — fixed, not re-tuned

Experiment 3's post-hoc recommendation `Dchord_Bfb`, reproduced exactly:
- per beat segment (mean CENS between saved beats), Pearson fit `r_k` to the 112 merged binary chord sets; null median `m` over 200 fixed permutations; excess fit `c_k = r_k − m`; informativeness `I_c`
- **status** (local only): `CHORD` if some `c_k ≥ γ = 0.10`; else `LOW_EVIDENCE` if `I_c ≥ κ = 0.013909…` (experiment 3's synthetic noise p99); else `INSUFFICIENT` (abstain)
- `CHORD`: weights `w_k ∝ c_k` over the eligible set `S = {k : c_k ≥ γ}`
- `LOW_EVIDENCE`: weights `softmax(r_k / 0.02)` over all chords (experiment 2's posterior, renormalized without N)
- `H = Σ_k w_k · tier_k` (T1 1, T2 2/3, T3 1/3, T4 0); notes = overlap-weighted mean of their beat segments, abstaining segments excluded

Verification: M1 must equal experiment 3's `Dchord_Bfb` (γ = 0.10) to within 1e-12 on all 31,803 notes.

## How a context prior enters (M2–M4): a bounded penalty in correlation units

Each prior gives every chord a penalty `pen_jk ∈ [0, 1]` at beat j. With **prior strength β** (correlation units), the baseline's own local quantities are shifted:
- `CHORD` beats: `w_k ∝ (c_k − β·pen_jk)` over the **same locally eligible set S** (β ≤ 0.04 < γ, so every weight stays positive)
- `LOW_EVIDENCE` beats: `w_k ∝ softmax((r_k − β·pen_jk) / 0.02)`
- `INSUFFICIENT` beats: abstain, unchanged

Consequences, by construction:
1. **Local evidence stays primary.** The prior can change a beat's top chord only where the local fit margin to that chord is smaller than β. A chord locally ahead by ≥ β is never overridden. In `CHORD` beats, no chord outside the locally eligible set can gain weight.
2. **Evidence is kept separate from compatibility.** Status, `c_best`, `I_c` and coverage are computed from local chroma only and are identical for every β. A beat with no local evidence stays flagged `LOW_EVIDENCE` or `INSUFFICIENT`; the prior never upgrades it.
3. **β = 0 is exactly M1.**

**Strength grid:** β ∈ {0, 0.01, 0.02, 0.04}. For scale: experiment 3 measured a median real excess fit of 0.10 and a synthetic clean–degraded gap of about 0.05.

**No double counting: leave-neighbourhood-out.** Every global and section statistic for beat j excludes beats j−R … j+R, with **R = 2**. CENS smooths over 41 frames (≈ 0.95 s), so a beat's own content leaks into about one neighbour on each side; R = 2 gives margin at fast tempi. An `R = 0` ablation (beat j included) measures the double-counting effect.

## Methods

| ID | Prior / estimator | `pen_jk` |
|---|---|---|
| **M1** `local` | none (baseline) | 0 |
| **M2** `key` | soft global key/scale prior | expected fraction of chord k's tones outside the key scale, under the key posterior of the leave-neighbourhood-out whole-song profile. KK profiles, τ_key = 0.1 (experiment 2). Scales: major = diatonic 7; minor = natural minor + raised 7th (8 pcs, so V and vii° in minor are in scale) |
| **M3** `vocab` | global chord-vocabulary prior | `ρ · clip(log10(f_max / max(f_k, 1e-6)), 0, 1)`, where `f_k` is chord k's share of the excess-fit weights summed over all `CHORD` beats outside the neighbourhood: a chord 10× rarer elsewhere in the song than the song's most common chord gets the full penalty. Reliability `ρ = min(1, n_conf / 16)`, where n_conf = the number of `CHORD` beats in the support |
| **M3r** `vocab_rep` (ablation) | repetition-aligned vocabulary | as M3, but the support is the 8 `CHORD` beats (with \|j′−j\| > 4) whose **context** best matches beat j's (cosine of concatenated segment chroma at offsets −4, −3, +3, +4, outside the neighbourhood), weighted by similarity; ρ = 1 when ≥ 4 such beats exist, else n/4 |
| **M4** `section` | section-level vocabulary | as M3, with support R < \|j′−j\| ≤ W, **W = 16 beats**; ρ = min(1, n_conf / 8). Ablations: W ∈ {8, 32}; `section_key` (M2 computed on the same window) |
| **M5a** `interval_huron` | chord-free interval kernel | `S(p) = Σ_q v̂_q K(p − q)`, with v̂ the L1-normalized segment chroma. K = Huron's (1994) interval-class consonance values: ic1 −1.428, ic2 −0.582, ic3 +0.594, ic4 +0.386, ic5 +1.240, ic6 −0.453; unison set to +1.240 (assumption: a doubled pitch class is at least as consonant as a fifth) |
| **M5b** `tonnetz` | chord-free tonal-centroid geometry | `S(p) = φ(p) · ζ`, where `ζ = Σ_q v̂_q φ(q)` is Harte et al.'s (2006) 6-D tonal centroid (fifths, minor-thirds and major-thirds circles; radii 1, 1, 0.5) |
| **M6** `nnls` (chord-estimation ablation) | sparse non-negative template fitting | `min ½‖v̂₂ − Da‖² + λ Σ pf_i a_i`, a ≥ 0 (FISTA, 400 iterations). D = the 112 unit-norm chord templates plus 12 single-pitch-class atoms (pf = `pf_single`; chords pf = 1), so stray or foreign tones can be absorbed without breaking a chord fit. Chord weights `w ∝ a_chord`; status is M1's local status. If every chord coefficient is 0, M1's weights are used |

**M5 musical assumptions** (stated, not tested): compatibility is the energy-weighted sum of **pairwise interval relations** between a candidate pitch class and the sounding pitch classes. It ignores chord root and function, voicing and register (a fourth above the bass counts as consonant), and is linear in chroma, so loud sounding tones always contribute. M5a takes the relations from perceptual dyad ratings; M5b from Tonnetz geometry. Note that M5b's dot product reduces to an interval kernel too: `K_T(i) = cos(7πi/6) + cos(3πi/2) + ¼cos(2πi/3)`. **Calibration to [0, 1]:** an affine map `a·S + b`, fitted by least squares to the tier values on experiment 2's synthetic set A clean frames (2 parameters, never on real songs), then clipped. Abstention: `I_c < κ`. M5 has no chord evidence; `I_c` and the baseline status are reported alongside it.

**M6 selection:** λ ∈ {0.005, 0.01, 0.02, 0.05} × pf_single ∈ {1.5, 3}, choosing max mean top-1 accuracy (argmax chord coefficient) over synthetic set A clean (seed 101) and a new degraded set (seed 102, the same generator, not used before). Reported on experiments 2/3's evaluation sets B (202) and degraded B (203).

**Controls (placebo priors; same β grid and same penalty forms):**

| ID | Construction | What it tests |
|---|---|---|
| `key_shift` | own leave-neighbourhood-out key posterior rolled by a seeded non-zero shift | is the *right* key what helps? |
| `vocab_other` | vocabulary from a different song (fixed seeded derangement, whole song) | is the *song's own* vocabulary what helps? |
| `quality` | root-agnostic corpus frequency of each chord *quality*, from the other 62 songs' `CHORD` beats (leave-one-song-out) | does a prior "help" merely by favouring common chord types? |
| `vocab_R0` | M3 with R = 0 (beat and neighbours included) | double counting |

## Primary strength per method — chosen on synthetic data only

For each prior method (M2, M3, M3r, M4), among β ∈ {0.01, 0.02, 0.04} choose the β with the highest **net fix rate on ambiguous beats** (share fixed − share harmed relative to M1, top-1 chord) pooled over the audio-layer families F1–F4, **subject to**:
- (a) harm rate on clean beats ≤ 1% in every family F1–F5
- (b) retention of clean, locally correct, non-diatonic truth chords ≥ 98% (F2, F2o, F3, F4)

If no β is admissible, the method is reported at β = 0.01 and marked **inadmissible**.

## Synthetic evaluation

### Synthetic songs (truth known)

Rendered through the exact production chroma call (layer **S**, audio → CENS), and as idealized chroma (layer **T**, no CENS smoothing). Each song has a regular beat grid, tempo U(90, 130) and chords lasting 2 beats (4 in blues), with timbres and voicings from experiment 2's generator.

| Family | Songs | Construction |
|---|---|---|
| F1 diatonic | 24 | Section A (4-chord diatonic loop × 4) – B (another loop × 4) – A × 2, random key and mode; 7th variants as in experiment 2 |
| F2 borrowed, recurring | 24 | as F1, with one loop slot replaced by a borrowed or chromatic chord (major keys: bVII, iv, bVI, II (V/V), bIII; minor keys: IV major, bII) |
| F2o borrowed, once | 24 | F1 songs plus a single borrowed-chord instance in the final A section |
| F3 modulation | 24 | loop × 4 in key k, then the same loop × 4 in key k + s, s ∈ {+1, +2, +3, +5} |
| F4 named progressions | 24 | I–V–vi–IV; ii7–V7–Imaj7–vi7; 12-bar blues (dominant 7ths, 4-beat chords); Andalusian i–bVII–bVI–V; Mixolydian I–bVII–IV–I; Dorian i–IV. 6 × 4 random keys, repeated to ≥ 64 beats |
| F5 noisy | 24 | F1 songs at 10 dB SNR, with 10% of chord instances replaced by white noise (truth: no chord) |

**Ambiguity injection** (every family): 25% of chord instances, seeded, receive one degradation, cycled in order:
- (i) **dyad**: one chord tone removed (the third for triads, the fifth for 7ths)
- (ii) **noise**: that instance at 0 dB SNR
- (iii) **foreign tone**: a non-chord pitch class at equal amplitude
- (iv) **bleed**: the previous chord mixed in at 0.6 amplitude

The truth label stays the intended chord.

**Metrics per family, layer and beat class** (clean / ambiguous / noise):
- top-1 chord accuracy (exact merged pitch set); related-chord accuracy (top set ⊆ or ⊇ truth)
- fix, harm and net rates against M1
- **tier concordance**: the share of pitch-class pairs with different truth tiers ordered correctly by H, ties ½. Scale-free; applies to M5 too
- tier MAE; mean H at truth T1 / T2 / T3 / T4
- status shares
- on noise beats: entropy and top mass of the chord weights, the share with top mass ≥ 0.9, and key-likeness (Pearson correlation of H with the key tier vector)
- **diatonic bias**: fixes and harms split by whether the truth chord is diatonic to the true section key

Caveat fixed now: tier MAE and concordance use the tier table that the chord methods share, which favours them over M5 by construction. M5's comparison therefore leans on concordance (ordinal) and on the experiment 3 battery.

### Explicit cases (pass/fail, audio layer and template layer)

| # | Case | Requirement |
|---|---|---|
| G1 | clean recurring bVII (Bb in a C-major loop) | Bb is top chord on every clean instance, for every method and β |
| G2 | clean single Fm in a C-major song | Fm is top chord at that instance, every method and β |
| G3 | C–Am–F–G loop; one F instance rendered as the dyad {A, C} | **repetition prior** (M3r) makes F the top chord at β ≤ 0.04. Expectation, not a requirement, for M2 and M3: no resolution, because F and Am are both diatonic and equally common |
| G4 | C-major loop; one C instance rendered as the dyad {C, G} | report the top chord per method. Expectation: M3/M4 move it toward C (C is common, C5 is not); M2 cannot, because C5 and C are both in key |
| G5 | C loop × 4, then D loop × 4; one F#m instance in the D section rendered as {A, C#} | M4 accuracy ≥ M2 on that instance |
| G6 | a white-noise beat pair inside a C-major song | status ≠ `CHORD` for all β (prior never certifies evidence); top mass and key-likeness reported |
| G7 | clean 12-bar blues in C (C7, F7, G7) | every clean chord retained as top for every method and β |

### Regression battery

Experiment 3's 17 pre-registered single-context checks (`axis1_hybrid.py:synthetic_tests`, imported, not edited) are run for every new method. They are applied by wrapping experiment 3's `run_pipeline` so that its checks read the new methods' note vectors.

## Real songs (63; no labels; nothing is tuned here)

**1. Descriptive**, per method at its primary β and across the β grid:
- coverage and status shares (identical by construction for M1–M4)
- pitch classes ≥ 0.75 and ≥ 0.5; ≥ 10-pc share; graded share
- mean H by reference tier, under the dominant beat's best-fitting template (the same for every method)
- stability: CENS noise σ = 0.1, ±50 ms note shift, +50 ms beat-grid shift
- top-chord change rate vs M1, by status and by local-margin bucket
- diatonic share of top chords; quality mix; switches per beat; flicker
- `LOW_EVIDENCE` entropy and key-likeness (does the prior make low-evidence beats look like "the key"?)
- the agreement of section key and global key, as a modulation indicator
- secondary: sung vs alternative mean H, win rate, P4/P5 gap
- runtime per song

**2. Recovery proxy (the only real-song test of "does context correct ambiguity").**
- **Pseudo-labels:** per song, up to 30 `CHORD` beats with `c_best ≥ 0.15`, sampled with seed `sha256("axis1gc:{song}")`; the pseudo-label is M1's top chord there.
- **Degradations:** each beat's segment chroma is degraded four ways, matching the synthetic ones:
  - drop one pseudo-label chord tone (set to the segment minimum)
  - add a random non-chord pitch class at the segment maximum
  - multiplicative lognormal noise, σ = 0.6
  - a 50/50 mix with another beat of the same song ≥ 8 beats away
- **Scoring:** evidence and status are recomputed for the degraded vector. Priors come from the rest of the song, outside the neighbourhood. For every method, β and placebo: top-1 recovery of the pseudo-label, tier concordance against its tier vector, and fix/harm against M1.
- **Uncertainty:** song-cluster bootstrap (10,000 resamples, seed 20261128) for (own prior − M1) and (own prior − placebo), split by whether the pseudo-label is diatonic to the leave-neighbourhood-out key MAP.
- **Limitation fixed now:** the pseudo-labels are M1's own confident estimates, not ground truth. M3/M4 vocabularies are built from M1's estimates of other beats, so they share M1's systematic errors. A gain here shows **consistency with the song's confidently-estimated harmony**, not chord accuracy.

## Decision rule (fixed now)

A context prior is reported as **meaningfully improving local chord identification** only if all of the following hold:
1. At its primary β it is admissible, and its audio-layer ambiguous-beat net fix rate (F1–F4 pooled) is positive, with a song-cluster bootstrap CI excluding 0.
2. On the real-song recovery proxy, its gain over M1 **exceeds the gain of every applicable placebo** (`key_shift` for M2; `vocab_other` and `quality` for M3/M3r/M4), with the CI of the difference excluding 0.
3. Its recovery on **non-diatonic** pseudo-labels does not fall by more than 2 points below M1's.
4. Real-song specificity is not worse than M1's (≥ 10-pc share ≤ 1%; pcs ≥ 0.5 within ±0.5 of M1), and noise stability is not worse than 1.25× M1's.

Otherwise the result is "not demonstrated", with the failing criterion named. Methods passing (1) but failing (2) are described as **biasing toward common or diatonic chords** rather than correcting ambiguity.

The **chord-free** methods are compared on:
- the experiment 3 battery
- synthetic tier concordance
- real specificity, grading and stability

No chord accuracy is ever claimed on real songs.

## Revision 1 (2026-11-28, during implementation, before any experiment output existed)

1. **M3r candidate separation: |j′−j| > 6, not > 4.** With > 4, a candidate j′ = j + 6 has context beat j′ − 4 = j + 2, which carries beat j's own CENS-smoothed content. That would leak the target beat into its own prior. With > 6, no candidate's context touches j's ±2 neighbourhood.
2. **G1, G2 and G7 are retention tests:** "on every clean target beat where M1's top chord is the truth, the method's top chord is still the truth". Absolute correctness is reported alongside. The cases test whether context *overrides* clear local evidence. Beat-level local accuracy is about 0.97 even on clean synthetic audio (experiment 2), so an absolute requirement would fail every method for reasons unrelated to context.
3. **R = 0 ablation implemented as "no exclusion at all"** (beat j and its neighbours included), matching the description above. Internally this is radius −1.

Implementation smoke tests (crash and shape checks on a few synthetic and real songs) were run before the full run. Their outputs were not used for any decision.

## Outputs

- `protocol.md`
- code: `global_context_model.py`, `synthetic_songs.py`, `axis1_global_context.py`, `report.py`
- `results.json`
- generated reports: `synthetic_tests.md`, `method_comparison.md`, `recovery_proxy.md`, `failure_analysis.md`
- `summary.md`
- bulky per-note and per-beat tables in `data/experiment_archives/axis1_global_context/` (SHA-256 recorded in `results.json`)
