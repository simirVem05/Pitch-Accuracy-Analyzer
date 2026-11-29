# Chord accuracy (generated)

**Reference = Hooktheory crowd-sourced human annotations**: independent of this project, aligned by vocal melody only, **not expert-verified**. Every accuracy below is agreement with those labels.

Labelled: **15 songs, 1300 beat segments, 633 s** (excerpts, not whole songs). Pitch set in our vocabulary: 1271; out of vocabulary: 29; boundary segments excluded: 7; disputed: 0. Inter-annotation agreement: **not measurable** (0 segments covered by two accepted tabs). No-chord: not measurable: the Hooktheory source has no explicit no-chord labels (gaps are unannotated).

Label time by quality (s): maj 303, min 190, min7 57, maj7 31, dom7 16, OOV:min9 13, hdim7 11, sus4 4, sus2 4, OOV:other 3

Duration-weighted unless marked. Exact = predicted pitch set equals the annotated set (in-vocabulary labels); name = (root, quality) match; root = any interpretation of the predicted (possibly merged) set has the annotated root; strict = first interpretation. Abstentions count as wrong.

| method | coverage | exact set | exact (per beat) | exact name | root | root strict | Jaccard | Jaccard ≥ .5 | top-3 | top-5 |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 0.984 | 0.344 | 0.352 | 0.344 | 0.804 | 0.778 | 0.701 | 0.841 | 0.639 | 0.756 |
| B0 | 0.984 | 0.344 | 0.352 | 0.344 | 0.804 | 0.778 | 0.701 | 0.841 | 0.639 | 0.756 |
| B | 0.984 | 0.354 | 0.363 | 0.354 | 0.808 | 0.783 | 0.708 | 0.846 | 0.646 | 0.758 |
| rep_b0.01 | 0.984 | 0.346 | 0.353 | 0.346 | 0.805 | 0.779 | 0.703 | 0.841 | 0.642 | 0.757 |
| rep_b0.02 | 0.984 | 0.351 | 0.358 | 0.351 | 0.808 | 0.781 | 0.705 | 0.843 | 0.645 | 0.757 |
| rep_b0.08 | 0.984 | 0.366 | 0.375 | 0.366 | 0.816 | 0.792 | 0.715 | 0.854 | 0.651 | 0.766 |
| vocab_b0.04 | 0.984 | 0.358 | 0.366 | 0.358 | 0.804 | 0.780 | 0.707 | 0.844 | 0.649 | 0.759 |
| section_b0.04 | 0.984 | 0.350 | 0.356 | 0.350 | 0.805 | 0.780 | 0.704 | 0.844 | 0.642 | 0.759 |
| key_b0.01 | 0.984 | 0.343 | 0.351 | 0.343 | 0.807 | 0.781 | 0.703 | 0.843 | 0.641 | 0.756 |

A = local baseline; B = repetition prior β = 0.04; B0 = repetition code path at β = 0 (equals A). Other rows are secondary/descriptive.

Song-mean exact (A): +0.334 [+0.232, +0.434]; (B): +0.344 [+0.238, +0.447] (song bootstrap; values are means, not differences).

## Per song

| song | beats | s | exact A | exact B | root | Jaccard | top-3 | top-5 | largest error type (A, share) | tuning ¢ |
|---|---|---|---|---|---|---|---|---|---|---|
| ariana_grande_into_you_official_video | 96 | 53 | 0.00 | 0.00 | 0.75 | 0.53 | 0.16 | 0.48 | triad_vs_seventh (0.52) | +4 |
| billiejean_mj_full_song | 48 | 25 | 0.08 | 0.08 | 0.46 | 0.51 | 0.25 | 0.46 | other_subset_superset (0.25) | +42 |
| bruno_mars_when_i_was_your_man_audio | 161 | 65 | 0.61 | 0.65 | 0.94 | 0.86 | 0.94 | 0.96 | triad_vs_seventh (0.29) | +0 |
| christina_aguilera_hurt_audio | 125 | 49 | 0.25 | 0.28 | 0.86 | 0.70 | 0.74 | 0.88 | triad_vs_seventh (0.52) | +0 |
| demi_lovato_stone_cold_audio_only | 72 | 30 | 0.42 | 0.43 | 0.86 | 0.80 | 0.86 | 0.97 | triad_vs_seventh (0.43) | +1 |
| gotye_somebody_that_i_used_to_know_2015_remaster | 156 | 73 | 0.11 | 0.11 | 0.86 | 0.58 | 0.37 | 0.51 | triad_vs_seventh (0.39) | -23 |
| i_have_nothing | 61 | 24 | 0.58 | 0.58 | 0.65 | 0.76 | 0.70 | 0.81 | oov_label (0.30) | +4 |
| justin_bieber_baby_ft_ludacris | 32 | 15 | 0.13 | 0.13 | 0.44 | 0.51 | 0.47 | 0.60 | triad_vs_seventh (0.22) | +2 |
| kacey_musgraves_rainbow_official_audio | 48 | 22 | 0.50 | 0.54 | 0.89 | 0.82 | 0.96 | 0.98 | triad_vs_seventh (0.35) | +1 |
| mariah_carey_all_i_want_for_christmas_is_you | 90 | 72 | 0.35 | 0.35 | 0.75 | 0.68 | 0.65 | 0.75 | triad_vs_seventh (0.27) | +5 |
| miley_cyrus_party_in_the_u_s_a_audio | 76 | 47 | 0.46 | 0.47 | 0.80 | 0.74 | 0.73 | 0.81 | triad_vs_seventh (0.34) | +3 |
| ne_yo_so_sick | 32 | 20 | 0.38 | 0.38 | 0.75 | 0.60 | 0.50 | 0.50 | root_fourth_fifth_away (0.50) | +0 |
| one_dance_drake_full_song | 42 | 18 | 0.12 | 0.12 | 0.83 | 0.60 | 0.21 | 0.49 | triad_vs_seventh (0.43) | +3 |
| paramore_the_only_exception_audio | 137 | 60 | 0.44 | 0.44 | 0.79 | 0.77 | 0.82 | 0.93 | triad_vs_seventh (0.28) | +2 |
| tame_impala_let_it_happen_official_audio | 124 | 60 | 0.60 | 0.60 | 0.91 | 0.82 | 0.85 | 0.89 | triad_vs_seventh (0.21) | +8 |

## By annotated quality

| label quality | beats | exact A | exact B | root | Jaccard | top-3 | top-5 |
|---|---|---|---|---|---|---|---|
| OOV | 29 | — | — | 0.503 | 0.598 | — | — |
| dom7 | 26 | 0.183 | 0.183 | 0.758 | 0.653 | 0.401 | 0.662 |
| hdim7 | 24 | 0.000 | 0.000 | 0.000 | 0.539 | 0.283 | 0.649 |
| maj | 633 | 0.366 | 0.385 | 0.849 | 0.717 | 0.662 | 0.781 |
| maj7 | 68 | 0.490 | 0.504 | 0.799 | 0.761 | 0.775 | 0.814 |
| min | 393 | 0.358 | 0.353 | 0.856 | 0.715 | 0.667 | 0.763 |
| min7 | 111 | 0.213 | 0.221 | 0.637 | 0.610 | 0.443 | 0.588 |
| sus2 | 8 | 0.258 | 0.258 | 1.000 | 0.753 | 1.000 | 1.000 |
| sus4 | 8 | 0.500 | 0.620 | 0.753 | 0.713 | 0.873 | 1.000 |

## Annotated quality → predicted quality (method A, share of time)

| label | s | predicted |
|---|---|---|
| min | 190 | min 0.37, power 0.37, sus2+sus4 0.08, min7 0.05, maj7 0.04, maj 0.03 |
| maj | 303 | maj 0.38, power 0.23, maj7 0.16, sus2+sus4 0.15, min7 0.03, min 0.02 |
| min7 | 57 | min7 0.22, power 0.20, min 0.19, sus2+sus4 0.12, maj 0.10, maj7 0.07 |
| dom7 | 16 | maj 0.31, sus2+sus4 0.19, dom7 0.18, min7 0.15, maj7 0.15, power 0.02 |
| maj7 | 31 | maj7 0.53, maj 0.19, sus2+sus4 0.10, power 0.08, min 0.07, dim 0.02 |
| OOV | 16 | min7 0.27, maj7 0.17, dom7 0.15, sus2+sus4 0.15, hdim7 0.10, min 0.10 |
| sus2 | 4 | power 0.74, sus2+sus4 0.26 |
| hdim7 | 11 | power 0.45, min 0.39, sus2+sus4 0.16 |
| sus4 | 4 | sus2+sus4 0.50, maj7 0.25, min 0.13, min7 0.13 |

## Confusion categories (share of evaluable time; pre-registered, first match wins)

| category | A | B |
|---|---|---|
| correct | 0.336 | 0.346 |
| triad_vs_seventh | 0.320 | 0.317 |
| root_fourth_fifth_away | 0.172 | 0.173 |
| shares_ge2 | 0.039 | 0.035 |
| shares_le1 | 0.027 | 0.026 |
| missing_root_subset | 0.025 | 0.026 |
| oov_label | 0.025 | 0.025 |
| other_subset_superset | 0.024 | 0.021 |
| abstain | 0.016 | 0.016 |
| major_vs_minor_third | 0.009 | 0.009 |
| relative_major_minor | 0.006 | 0.006 |

**Post hoc split of `triad_vs_seventh`** (the pre-registered rule also catches power ↔ triad), as share of all evaluable time:

| kind | A | B |
|---|---|---|
| third_missing | 0.203 | 0.196 |
| seventh_added | 0.087 | 0.088 |
| seventh_missing | 0.034 | 0.036 |
| other_one_tone(iv=2) | 0.005 | 0.005 |

Most common label → prediction pairs per song (post hoc, seconds):

| song | pairs |
|---|---|
| ariana_grande_into_you_official_video | D:maj -> Dsus2/Asus4 (8.3); D:maj -> D5 (7.8); A:maj -> A5 (6.1); D:maj -> Dmaj7 (5.6); F#:min -> F#5 (4.5) |
| billiejean_mj_full_song | Ab:min7 -> G#5 (6.2); B:min7 -> D (3.6); Ab:min7 -> abstain (3.6); F#:min -> F#5 (1.0); B:min7 -> Gsus2/Dsus4 (1.0) |
| bruno_mars_when_i_was_your_man_audio | C:maj -> C (11.7); G:maj -> G (8.8); D:min -> D5 (5.4); A:min -> A5 (4.8); E:min -> Em (4.1) |
| christina_aguilera_hurt_audio | E:min -> E5 (15.8); B:maj -> B (5.9); E:min -> Em (2.8); E:min -> Esus2/Bsus4 (2.4); A:min -> A5 (2.4) |
| demi_lovato_stone_cold_audio_only | Eb:maj -> D#maj7 (4.2); C#:maj -> C#maj7 (4.2); C#:maj -> C# (4.2); F:min -> Fm (4.2); Ab:maj -> G# (3.3) |
| gotye_somebody_that_i_used_to_know_2015_remaster | C:maj -> Csus2/Gsus4 (17.6); D:min -> D5 (14.4); C:maj -> C5 (6.6); D:min -> Dm (5.5); C:maj -> abstain (3.3) |
| i_have_nothing | B:min7 -> Bm7 (4.7); C:maj7 -> Cmaj7 (2.7); A:min7 -> D7 (1.2); D:maj -> D5 (1.1); A:min7 -> Am7 (1.1) |
| justin_bieber_baby_ft_ludacris | Eb:maj -> D#maj7 (1.9); Bb:maj -> Gm (1.8); C:min -> Cm (1.4); Ab:maj -> G#maj7 (1.4); Bb:maj -> G5 (0.9) |
| kacey_musgraves_rainbow_official_audio | Eb:maj -> D# (4.6); Ab:sus2 -> G#5 (2.8); C:min -> C5 (1.9); G:dom7 -> G7 (1.9); C:min7 -> Cm7 (1.8) |
| mariah_carey_all_i_want_for_christmas_is_you | G:maj -> G (12.8); C:min7 -> Cm (6.4); E:min -> Em (5.6); B:dom7 -> B (4.0); C:maj -> C (2.4) |
| miley_cyrus_party_in_the_u_s_a_audio | Eb:min -> D#m (14.8); F#:maj -> F#5 (5.0); F#:maj -> F#maj7 (4.4); Eb:min -> D#5 (3.8); Bb:min -> A#m (3.7) |
| ne_yo_so_sick | B:maj7 -> Bmaj7 (3.2); Eb:min7 -> G#5 (1.9); B:maj7 -> Bsus2/F#sus4 (1.9); Ab:min7 -> G#m7 (1.9); C#:maj -> C# (1.9) |
| one_dance_drake_full_song | Eb:min -> D#5 (6.1); Eb:min -> D#sus2/A#sus4 (2.3); Bb:min -> A#m (2.1); Bb:min7 -> A#m (1.3); Bb:min -> D#5 (1.3) |
| paramore_the_only_exception_audio | B:maj -> B (14.9); B:maj -> B5 (13.2); E:maj7 -> Emaj7 (8.3); Eb:hdim7 -> F#5 (4.9); Eb:hdim7 -> F#m (3.5) |
| tame_impala_let_it_happen_official_audio | Eb:min -> D#m (7.2); C#:maj -> C# (6.7); Ab:maj -> G# (6.2); F#:min -> F#m (5.8); A:maj -> A (5.8) |

