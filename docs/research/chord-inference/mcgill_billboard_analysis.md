# McGill Billboard — popular-music harmony and recognition on real mixes

Data: 890 annotated entries, 740 distinct songs (1958–1991 charts), Chordino NNLS chroma (bass + treble) from the
**full mix** — a different feature domain from our Demucs `other` CENS, so thresholds are not transferred and
absolute numbers are not our production numbers. Split by (title, artist) group: dev 504 entries, held-out 314,
CASD-overlap 72 (never dev). Beat grid from the salami bar lines: **94% of annotated chord changes fall on a derived
beat** (median offset 0 s), so it behaves like an oracle beat tracker aligned with chord changes; a runtime-realistic
fixed 0.5 s grid was evaluated with the same frozen configurations. Scripts: `prep_billboard.py`,
`bb_harmony_stats.py`, `bb_stage.py`, `bb_context_checks.py`, `bb_missing_third.py`.

## A. Harmonic structure (descriptive; one entry per song; `results/billboard_harmony_stats.json`)

- Chord time by frozen quality: maj 51.2%, min 13.0%, dom7 9.9%, min7 8.0%, maj7 2.7%, power 1.8%, sus4 1.0%,
  sus2/dim/hdim7/aug ≤ 0.2% each. **88.2% of chord time is one of the 11 frozen qualities**, 9.9% reduces to one
  (maj6, min9, maj9, 9, 11, 13, min11, min6, …), 2.0% does not; 5.0% of all time is N.
- Families: major 68.9%, minor 22.8%, sus 3.1%, single-note 1.8%, power 1.8%. Inversions: 7.5% of chord time.
- Durations: median chord 1.6 s / **3.0 beats** (p10 1.0, p90 8.0); 11.3% last ≤ 1 beat, 44.2% ≥ 4 beats;
  median 26 changes per minute.
- Root motion at changes: up a fourth (IV) 26.2%, up a fifth (V) 20.3%, up a tone 14.3%, down a tone (♭VII) 10.7%,
  same root (quality change) 9.8%. Top trigrams relative to the tonic: I–IV–I, IV–I–IV, IV–V–I, V–I–IV, I–V–I; ♭VII–IV–I
  is the most common non-diatonic progression.
- **14% of chord time is outside the diatonic major / natural-minor collection of the annotated tonic**; two thirds
  of dominant-seventh time is *not* on V (secondary dominants, blues I7/IV7); 67 songs change tonic. A hard key
  filter would mislabel at least 14% of chord time.
- Repeated sections (3,913 later instances of a lettered section) have **identical chords only 52.6% of the time**:
  repetition is a soft cue, not a constraint.

Useful context, in order of what the experiments below confirmed: strong chord persistence (median 3 beats) and a
skewed chord-type distribution > root-motion regularities > tonal centre > repetition.

## C. Recognition on NNLS chroma — baseline and candidates

Production recognizer, held-out: compatibility MAE 0.132, exact 37.2%, root 69.2%, family 50.9%, top-5 57.2%, NLL
6.65, ECE 0.45. Evidence: 66% of time CHORD (exact 46%), 34% LOW_EVIDENCE (exact 20%; 37% of that time has a top
weight ≥ 0.9, and those beats are right 24% of the time). Excess fit predicts correctness with AUROC 0.68
(informativeness 0.70, production max weight 0.59).

Held-out results (frozen on dev; song-cluster CIs; full table in `ablation_results.md`):

| method | MAE | Δ vs production [95% CI] | exact | root | NLL | MSE |
|---|---|---|---|---|---|---|
| production | 0.1323 | — | 0.372 | 0.692 | 6.65 | 0.0571 |
| cosine, sharp τ = 0.02 | 0.1271 | −0.005 [−0.006, −0.005] | 0.377 | 0.685 | 4.34 | 0.0532 |
| calibrated τ (NLL) | 0.1613 | **+0.029** [+0.026, +0.031] | 0.368 | 0.708 | 2.62 | 0.0476 |
| + bass (root prior from bass chroma) | 0.1247 | −0.008 [−0.009, −0.007] | 0.399 | 0.741 | 4.33 | 0.0527 |
| + quality-frequency placebo | 0.1070 | −0.025 [−0.028, −0.023] | 0.517 | 0.690 | 3.57 | 0.0491 |
| + key prior | 0.1028 | −0.030 [−0.033, −0.026] | 0.530 | 0.702 | 3.78 | 0.0480 |
| + HMM, uniform switches | 0.1080 | −0.024 [−0.026, −0.022] | 0.443 | 0.715 | 5.26 | 0.0486 |
| + HMM, learned transitions | 0.1005 | −0.032 [−0.034, −0.030] | 0.487 | 0.726 | 4.87 | 0.0458 |
| + repetition | 0.1065 | −0.026 [−0.028, −0.024] | 0.446 | 0.721 | 5.88 | 0.0492 |
| + neighbour smoothing | 0.1182 | −0.014 [−0.016, −0.012] | 0.381 | 0.695 | 3.75 | 0.0469 |
| + context fill | 0.1207 | −0.012 [−0.013, −0.010] | 0.371 | 0.689 | 3.87 | 0.0478 |
| combined, placebo priors (sharp) | 0.0865 | −0.046 [−0.049, −0.042] | 0.600 | 0.784 | 4.64 | 0.0434 |
| **combined (sharp)** | **0.0837** | **−0.049 [−0.052, −0.045]** | 0.598 | 0.792 | 4.49 | 0.0408 |
| combined (calibrated) | 0.0976 | −0.035 [−0.038, −0.032] | 0.579 | 0.755 | **1.83** | **0.0355** |

Sharp combined = cosine + learned-transition HMM (p_stay 0.993) + key prior (λ = 1) + repetition (α = 1) + bass
(β = 2); calibrated combined = learned templates (τ 0.15) + learned-transition HMM (p 0.5) + bass (β 0.5, tone mode).

Same frozen configurations on the **fixed 0.5 s grid** (no annotation-derived timing): production 0.137 →
combined sharp 0.088 (−0.049), calibrated 0.100 — the gains are not an artifact of the oracle-like beat grid.

**The placebo controls change how the context gains must be read:**
- key prior −0.030 vs song-independent chord-quality frequency −0.025 vs **wrong-key (tritone) prior +0.013 on dev**:
  about 85% of the "key" gain is chord-type frequency; the genuinely tonal part is ≈ −0.004 to −0.007;
- learned transitions −0.032 vs uniform switches −0.024 (dev: uniform + quality prior beat the learned table at the
  sharp operating point, −0.038 vs −0.028; at the calibrated point learned transitions were clearly better, NLL
  −0.93 vs −0.46);
- combined with genuine priors 0.0837 vs combined with placebo priors 0.0865: real tonal/sequential knowledge
  adds ≈ 0.003 beyond smoothing + chord-type frequency.

## Weak thirds (dev; `results/bb_missing_third.json`)

**20.9%** of the time of supported major/minor-family references has the annotated third below 0.3 × max in the
treble chroma. On those segments the production recognizer chooses a power or sus chord **67.9%** of the time,
gets the family right 14.3%, puts 1.9% of its weight on the reference family, and has compatibility MAE 0.235
(vs 0.107 where the third is clear).

| method | family correct | weight on ref family | top-1 power/sus | MAE (weak third) | MAE (clear third) |
|---|---|---|---|---|---|
| production | 0.143 | 0.019 | 0.679 | 0.235 | 0.107 |
| cosine sharp | 0.192 | 0.044 | 0.564 | 0.234 | 0.099 |
| + quality placebo | 0.588 | 0.262 | 0.062 | 0.214 | 0.076 |
| + key prior | 0.646 | 0.328 | 0.017 | 0.198 | 0.071 |
| + HMM uniform | 0.353 | 0.191 | 0.423 | 0.202 | 0.081 |
| context fill | 0.218 | 0.089 | 0.541 | 0.217 | 0.094 |
| combined (sharp) | 0.649 | 0.429 | 0.126 | **0.164** | **0.055** |
| combined, placebo priors | 0.719 | 0.470 | 0.013 | 0.167 | 0.055 |
| combined (calibrated) | 0.649 | 0.362 | 0.167 | 0.167 | 0.074 |

The tonal prior is where the genuinely tonal information shows: on weak-third segments it chooses the right
major/minor family more often than the chord-type placebo (0.646 vs 0.588) and lowers error (0.198 vs 0.214).
