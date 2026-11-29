# Failure examples (generated; commentary in failure_analysis.md)

**Reference = Hooktheory crowd-sourced human annotations**: independent of this project, aligned by vocal melody only, **not expert-verified**. Every accuracy below is agreement with those labels.

## correct_clear

| song | t | label | label_raw | key | A | B | top5_A | status | c_best | margin | post_top | chroma_top5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bruno_mars_when_i_was_your_man_audio | 53.27-53.68 | F:maj7 | F:maj7 | C:major | Fmaj7 | Fmaj7 | ["Fmaj7", "F", "Am", "F7", "Dm7"] | CHORD | 0.251 | 0.0707 | 0.972 | [["A", 0.58], ["F", 0.575], ["C", 0.437], ["E", 0.362], ["G#", 0.064]] |
| bruno_mars_when_i_was_your_man_audio | 52.83-53.27 | F:maj7 | F:maj7 | C:major | Fmaj7 | Fmaj7 | ["Fmaj7", "F", "Am", "F7", "A5"] | CHORD | 0.231 | 0.1272 | 0.998 | [["A", 0.571], ["F", 0.542], ["E", 0.428], ["C", 0.4], ["D#", 0.1]] |
| tame_impala_let_it_happen_official_audio | 46.76-47.23 | F#:min | F#:min | A:lydian | F#m | F#m | ["F#m", "F#m7", "Dmaj7", "F#5", "D#m7b5"] | CHORD | 0.224 | 0.1069 | 0.995 | [["C#", 0.598], ["A", 0.567], ["F#", 0.461], ["G#", 0.213], ["E", 0.162]] |
| kacey_musgraves_rainbow_official_audio | 33.20-33.65 | G:dom7 | G:7 | Eb:major | G7 | G7 | ["G7", "Bdim", "Gm7", "G", "Fsus2/Csus4"] | CHORD | 0.22 | 0.2199 | 1.0 | [["F", 0.655], ["G", 0.536], ["D", 0.379], ["B", 0.358], ["F#", 0.069]] |
| tame_impala_let_it_happen_official_audio | 35.25-35.71 | F#:min | F#:min | A:lydian | F#m | F#m | ["F#m", "F#m7", "Dmaj7", "A", "D#m7b5"] | CHORD | 0.215 | 0.0908 | 0.989 | [["A", 0.578], ["C#", 0.575], ["F#", 0.448], ["G#", 0.216], ["E", 0.193]] |
| kacey_musgraves_rainbow_official_audio | 32.23-32.74 | G:dom7 | G:7 | Eb:major | G7 | G7 | ["G7", "G", "Gm7", "G5", "Fsus2/Csus4"] | CHORD | 0.213 | 0.225 | 1.0 | [["G", 0.642], ["F", 0.524], ["B", 0.351], ["D", 0.346], ["G#", 0.098]] |

## wrong_clear_confident

| song | t | label | label_raw | key | A | B | top5_A | status | c_best | margin | post_top | chroma_top5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| demi_lovato_stone_cold_audio_only | 2.11-2.53 | F:min | F:min | F:minor | F5 | F5 | ["F5", "Fm", "Fsus2/Csus4", "F", "A#sus2/Fsus4"] | CHORD | 0.233 | 0.1044 | 0.995 | [["F", 0.773], ["C", 0.603], ["G#", 0.175], ["E", 0.042], ["G", 0.004]] |
| demi_lovato_stone_cold_audio_only | 18.00-18.41 | F:min | F:min | F:minor | F5 | F5 | ["F5", "Fm", "Fm7", "Fsus2/Csus4", "F"] | CHORD | 0.226 | 0.0733 | 0.975 | [["F", 0.81], ["C", 0.538], ["G#", 0.213], ["D#", 0.043], ["E", 0.011]] |
| bruno_mars_when_i_was_your_man_audio | 30.19-30.56 | D:min | D:min | C:major | D5 | D5 | ["D5", "Dm", "Dsus2/Asus4", "Dm7", "D"] | CHORD | 0.226 | 0.0617 | 0.953 | [["A", 0.687], ["D", 0.655], ["F", 0.248], ["E", 0.18], ["F#", 0.034]] |
| tame_impala_let_it_happen_official_audio | 86.61-87.10 | B:maj | B:maj | Eb:minor | Bmaj7 | Bmaj7 | ["Bmaj7", "D#m", "D#m7", "D#5", "B"] | CHORD | 0.217 | 0.0717 | 0.973 | [["D#", 0.553], ["A#", 0.525], ["F#", 0.465], ["B", 0.367], ["C#", 0.172]] |
| mariah_carey_all_i_want_for_christmas_is_you | 75.37-76.16 | G:min | G:min | G:major | G | G | ["G", "Gmaj7", "G7", "Em7", "G5"] | CHORD | 0.217 | 0.0344 | 0.848 | [["G", 0.581], ["B", 0.558], ["D", 0.507], ["F#", 0.236], ["A", 0.145]] |
| christina_aguilera_hurt_audio | 28.49-28.89 | E:min | E:min | E:minor | E5 | E5 | ["E5", "Esus2/Bsus4", "Asus2/Esus4", "Em", "Emaj7"] | CHORD | 0.216 | 0.2161 | 1.0 | [["E", 0.808], ["B", 0.529], ["D#", 0.239], ["F", 0.048], ["F#", 0.042]] |

## ambiguous_voicing_in_top3

| song | t | label | label_raw | key | A | B | top5_A | status | c_best | margin | post_top | chroma_top5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ariana_grande_into_you_official_video | 10.63-11.19 | A:maj | A:maj | F#:minor | A5 | Amaj7 | ["A5", "Amaj7", "A", "C#+/F+/A+", "Am"] | LOW_EVIDENCE | -0.149 | 0.001 | 0.513 | [["A", 0.62], ["G#", 0.393], ["A#", 0.351], ["E", 0.259], ["F", 0.234]] |
| kacey_musgraves_rainbow_official_audio | 35.04-35.55 | C:min7 | C:min7 | Eb:major | A#sus2/Fsus4 | A#sus2/Fsus4 | ["A#sus2/Fsus4", "C7", "Cm7", "A#5", "Edim"] | LOW_EVIDENCE | 0.021 | 0.0013 | 0.501 | [["A#", 0.687], ["C", 0.431], ["G", 0.298], ["F", 0.26], ["E", 0.239]] |
| christina_aguilera_hurt_audio | 74.68-75.07 | E:min | E:min | E:minor | E5 | E5 | ["E5", "Em", "Cmaj7", "Esus2/Bsus4", "C#m7b5"] | CHORD | 0.103 | 0.0015 | 0.512 | [["B", 0.667], ["E", 0.45], ["G", 0.335], ["D#", 0.245], ["F#", 0.244]] |
| christina_aguilera_hurt_audio | 83.36-83.75 | C:maj | C:maj | E:minor | Cmaj7 | Cmaj7 | ["Cmaj7", "C", "C+/E+/G#+", "Am", "Fmaj7"] | LOW_EVIDENCE | 0.002 | 0.0015 | 0.519 | [["E", 0.635], ["C", 0.604], ["B", 0.278], ["F", 0.214], ["G", 0.205]] |
| bruno_mars_when_i_was_your_man_audio | 59.03-59.42 | C:maj | C:maj | C:major | C5 | C | ["C5", "C", "Am7", "Fsus2/Csus4", "Cmaj7"] | CHORD | 0.128 | 0.0016 | 0.513 | [["G", 0.701], ["C", 0.562], ["E", 0.318], ["A", 0.168], ["F", 0.161]] |
| paramore_the_only_exception_audio | 32.72-33.16 | B:maj | B:maj | B:mixolydian | B5 | B5 | ["B5", "Esus2/Bsus4", "B", "Bsus2/F#sus4", "Bm"] | LOW_EVIDENCE | 0.053 | 0.0023 | 0.506 | [["B", 0.628], ["F#", 0.504], ["E", 0.327], ["D#", 0.279], ["C#", 0.247]] |

## prior_fixes

| song | t | label | label_raw | key | A | B | top5_A | status | c_best | margin | post_top | chroma_top5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mariah_carey_all_i_want_for_christmas_is_you | 76.97-77.76 | C:maj | C:maj | G:major | Cmaj7 | C | ["Cmaj7", "C", "C5", "Em", "C7"] | CHORD | 0.2 | 0.0044 | 0.554 | [["G", 0.526], ["E", 0.499], ["C", 0.498], ["B", 0.307], ["C#", 0.188]] |
| miley_cyrus_party_in_the_u_s_a_audio | 30.77-31.39 | Eb:min | Eb:min | F#:major | D#m7 | D#m | ["D#m7", "D#m", "D#5", "D#m7b5", "Cm7b5"] | LOW_EVIDENCE | 0.0 | 0.0158 | 0.686 | [["D#", 0.613], ["F#", 0.39], ["D", 0.347], ["C#", 0.307], ["A#", 0.306]] |
| miley_cyrus_party_in_the_u_s_a_audio | 35.76-36.36 | Eb:min | Eb:min | F#:major | D#5 | D#m | ["D#5", "D#m", "D#m7", "G#sus2/D#sus4", "Bmaj7"] | LOW_EVIDENCE | 0.089 | 0.0186 | 0.712 | [["D#", 0.605], ["A#", 0.434], ["F#", 0.323], ["D", 0.272], ["C#", 0.244]] |
| kacey_musgraves_rainbow_official_audio | 29.95-30.44 | Bb:maj | Bb:maj | Eb:major | A#5 | A# | ["A#5", "A#", "A#maj7", "Gm7", "D#sus2/A#sus4"] | LOW_EVIDENCE | 0.091 | 0.0024 | 0.495 | [["A#", 0.55], ["F", 0.494], ["D", 0.321], ["A", 0.248], ["D#", 0.245]] |
| tame_impala_let_it_happen_official_audio | 81.80-82.29 | C#:maj | C#:maj | Eb:minor | C#maj7 | C# | ["C#maj7", "C#", "Fm", "C#5", "A#m7"] | CHORD | 0.157 | 0.0157 | 0.687 | [["G#", 0.616], ["F", 0.515], ["C#", 0.459], ["C", 0.305], ["D#", 0.157]] |
| tame_impala_let_it_happen_official_audio | 82.29-82.78 | C#:maj | C#:maj | Eb:minor | C#maj7 | C# | ["C#maj7", "C#", "Fm", "A#m7", "C#7"] | CHORD | 0.118 | 0.0048 | 0.559 | [["G#", 0.619], ["F", 0.573], ["C#", 0.406], ["C", 0.286], ["F#", 0.14]] |
| gotye_somebody_that_i_used_to_know_2015_remaster | 107.58-108.04 | C:maj | C:maj | D:minor | Em7 | C | ["Em7", "E5", "Dsus2/Asus4", "C", "Fmaj7"] | LOW_EVIDENCE | -0.33 | 0.0239 | 0.471 | [["E", 0.558], ["D#", 0.418], ["D", 0.416], ["F", 0.343], ["C", 0.308]] |
| kacey_musgraves_rainbow_official_audio | 18.39-18.85 | C:min7 | C:min7 | Eb:major | D# | Cm7 | ["D#", "Cm7", "D#maj7", "Gm", "D#7"] | CHORD | 0.162 | 0.0041 | 0.509 | [["A#", 0.596], ["G", 0.566], ["D#", 0.426], ["C", 0.275], ["D", 0.233]] |
| gotye_somebody_that_i_used_to_know_2015_remaster | 100.12-100.59 | C:maj | C:maj | D:minor | Cmaj7 | C | ["Cmaj7", "Am", "C", "E5", "Em7"] | LOW_EVIDENCE | -0.2 | 0.0192 | 0.447 | [["E", 0.479], ["C", 0.42], ["D", 0.398], ["D#", 0.324], ["B", 0.299]] |
| paramore_the_only_exception_audio | 32.28-32.72 | E:maj7 | E:maj7 | B:mixolydian | E5 | Emaj7 | ["E5", "Emaj7", "Esus2/Bsus4", "Em", "Asus2/Esus4"] | LOW_EVIDENCE | 0.052 | 0.0155 | 0.676 | [["E", 0.543], ["B", 0.43], ["D#", 0.421], ["F", 0.285], ["F#", 0.265]] |

## prior_harms

| song | t | label | label_raw | key | A | B | top5_A | status | c_best | margin | post_top | chroma_top5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mariah_carey_all_i_want_for_christmas_is_you | 96.94-97.73 | G:maj | G:maj | G:major | G | Em7 | ["G", "Em7", "Gmaj7", "G5", "G7"] | CHORD | 0.194 | 0.0161 | 0.643 | [["G", 0.574], ["D", 0.527], ["B", 0.47], ["E", 0.257], ["F#", 0.223]] |
| miley_cyrus_party_in_the_u_s_a_audio | 38.89-39.52 | Eb:min | Eb:min | F#:major | D#m | D#m7 | ["D#m", "D#m7", "Cm7b5", "D#5", "Bmaj7"] | CHORD | 0.125 | 0.0064 | 0.58 | [["D#", 0.501], ["F#", 0.472], ["A#", 0.374], ["C#", 0.284], ["F", 0.234]] |
| tame_impala_let_it_happen_official_audio | 41.47-41.96 | F#:min | F#:min | A:lydian | F#m | F#m7 | ["F#m", "F#m7", "A", "F#5", "Dmaj7"] | CHORD | 0.2 | 0.0027 | 0.533 | [["C#", 0.542], ["A", 0.536], ["F#", 0.495], ["E", 0.287], ["G#", 0.195]] |
| tame_impala_let_it_happen_official_audio | 46.28-46.76 | F#:min | F#:min | A:lydian | F#m | F#m7 | ["F#m", "F#m7", "A", "Amaj7", "Dmaj7"] | CHORD | 0.137 | 0.0125 | 0.651 | [["C#", 0.57], ["A", 0.562], ["F#", 0.416], ["E", 0.275], ["G#", 0.215]] |
| gotye_somebody_that_i_used_to_know_2015_remaster | 50.60-51.06 | D:min | D:min | D:minor | Dm | D5 | ["Dm", "D5", "Dsus2/Asus4", "Dmaj7", "Ddim"] | LOW_EVIDENCE | -0.004 | 0.0136 | 0.651 | [["D", 0.628], ["C#", 0.339], ["F", 0.33], ["A", 0.318], ["E", 0.271]] |
| gotye_somebody_that_i_used_to_know_2015_remaster | 108.04-108.51 | D:min | D:min | D:minor | Dm | Dsus2/Asus4 | ["Dm", "Dsus2/Asus4", "D5", "Bdim", "Ddim"] | LOW_EVIDENCE | -0.128 | 0.005 | 0.523 | [["D", 0.768], ["F", 0.334], ["E", 0.329], ["D#", 0.277], ["C#", 0.231]] |
| paramore_the_only_exception_audio | 67.11-67.57 | B:maj | B:maj | B:mixolydian | B | B5 | ["B", "B5", "Bmaj7", "Esus2/Bsus4", "G#m7"] | CHORD | 0.165 | 0.0063 | 0.577 | [["B", 0.739], ["F#", 0.551], ["D#", 0.329], ["A#", 0.108], ["E", 0.091]] |
| demi_lovato_stone_cold_audio_only | 24.26-24.68 | C#:maj | C#:maj | F:minor | C# | C#maj7 | ["C#", "C#maj7", "C#5", "C#7", "A#m7"] | CHORD | 0.157 | 0.0028 | 0.535 | [["C#", 0.623], ["G#", 0.569], ["F", 0.456], ["C", 0.265], ["D#", 0.036]] |
| christina_aguilera_hurt_audio | 46.65-47.04 | E:min | E:min | E:minor | Em | E5 | ["Em", "E5", "Cmaj7", "Em7", "Asus2/Esus4"] | LOW_EVIDENCE | 0.094 | 0.0028 | 0.499 | [["E", 0.569], ["B", 0.49], ["G", 0.339], ["C", 0.267], ["A", 0.256]] |

## posterior_ge_0.9_wrong

| song | t | label | label_raw | key | A | B | top5_A | status | c_best | margin | post_top | chroma_top5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gotye_somebody_that_i_used_to_know_2015_remaster | 101.52-102.01 | C:maj | C:maj | D:minor | Csus2/Gsus4 | Csus2/Gsus4 | ["Csus2/Gsus4", "C5", "G5", "C", "Dm7"] | LOW_EVIDENCE | 0.079 | 0.2536 | 1.0 | [["C", 0.554], ["D", 0.495], ["G", 0.304], ["C#", 0.288], ["B", 0.239]] |
| tame_impala_let_it_happen_official_audio | 76.05-76.53 | F#:maj | F#:maj | Eb:minor | F#sus2/C#sus4 | F#sus2/C#sus4 | ["F#sus2/C#sus4", "F#5", "C#5", "G#7", "G#m7"] | CHORD | 0.177 | 0.2521 | 1.0 | [["F#", 0.669], ["G#", 0.586], ["C#", 0.379], ["G", 0.187], ["F", 0.11]] |
| tame_impala_let_it_happen_official_audio | 76.53-77.02 | F#:maj | F#:maj | Eb:minor | F#sus2/C#sus4 | F#sus2/C#sus4 | ["F#sus2/C#sus4", "F#5", "C#5", "C#sus2/G#sus4", "G#7"] | CHORD | 0.131 | 0.2389 | 1.0 | [["F#", 0.591], ["G#", 0.543], ["C#", 0.391], ["D#", 0.27], ["G", 0.237]] |
| i_have_nothing | 78.72-79.11 | A:min7 | A:min7 | G:major | Dsus2/Asus4 | Dsus2/Asus4 | ["Dsus2/Asus4", "D5", "A5", "Am", "Em7"] | CHORD | 0.128 | 0.2403 | 1.0 | [["D", 0.564], ["E", 0.54], ["A", 0.407], ["C", 0.282], ["G", 0.22]] |
| gotye_somebody_that_i_used_to_know_2015_remaster | 105.26-105.72 | C:maj | C:maj | D:minor | Csus2/Gsus4 | Csus2/Gsus4 | ["Csus2/Gsus4", "Dm7b5", "Dm7", "G5", "C5"] | LOW_EVIDENCE | 0.014 | 0.226 | 1.0 | [["D", 0.51], ["C", 0.497], ["G", 0.299], ["F", 0.291], ["C#", 0.287]] |
| ne_yo_so_sick | 70.38-71.01 | C#:maj | C#:maj | Eb:minor | F#sus2/C#sus4 | F#sus2/C#sus4 | ["F#sus2/C#sus4", "G#7", "C#5", "G#m7", "C#sus2/G#sus4"] | CHORD | 0.147 | 0.2238 | 1.0 | [["G#", 0.628], ["F#", 0.581], ["C#", 0.33], ["D#", 0.27], ["F", 0.137]] |

## low_evidence_correct

| song | t | label | label_raw | key | A | B | top5_A | status | c_best | margin | post_top | chroma_top5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| paramore_the_only_exception_audio | 30.02-30.49 | E:maj7 | E:maj7 | B:mixolydian | Emaj7 | Emaj7 | ["Emaj7", "G#5", "Fm7b5", "Esus2/Bsus4", "G#m7"] | LOW_EVIDENCE | -0.195 | 0.1159 | 0.996 | [["E", 0.517], ["D#", 0.439], ["F", 0.367], ["F#", 0.348], ["G#", 0.328]] |
| gotye_somebody_that_i_used_to_know_2015_remaster | 22.69-23.15 | D:min | D:min | D:minor | Dm | Dm | ["Dm", "Ddim", "D", "Gm7", "A#"] | LOW_EVIDENCE | -0.172 | 0.0313 | 0.811 | [["F", 0.406], ["F#", 0.369], ["D", 0.364], ["E", 0.326], ["G", 0.294]] |
| miley_cyrus_party_in_the_u_s_a_audio | 50.78-51.39 | Eb:min | Eb:min | F#:major | D#m | D#m | ["D#m", "D#5", "D#sus2/A#sus4", "Cdim", "Cm7b5"] | LOW_EVIDENCE | -0.159 | 0.0307 | 0.776 | [["D#", 0.549], ["E", 0.387], ["F#", 0.325], ["D", 0.295], ["F", 0.285]] |
| gotye_somebody_that_i_used_to_know_2015_remaster | 108.04-108.51 | D:min | D:min | D:minor | Dm | Dsus2/Asus4 | ["Dm", "Dsus2/Asus4", "D5", "Bdim", "Ddim"] | LOW_EVIDENCE | -0.128 | 0.005 | 0.523 | [["D", 0.768], ["F", 0.334], ["E", 0.329], ["D#", 0.277], ["C#", 0.231]] |
| christina_aguilera_hurt_audio | 93.23-93.62 | E:min | E:min | E:minor | Em | Em | ["Em", "Am7", "Esus2/Bsus4", "A5", "F#m7b5"] | LOW_EVIDENCE | -0.088 | 0.0327 | 0.787 | [["E", 0.489], ["G", 0.459], ["F#", 0.412], ["A", 0.358], ["B", 0.261]] |
| one_dance_drake_full_song | 21.66-22.08 | Bb:min | Bb:min | Bb:minor | A#m | A#m | ["A#m", "A#maj7", "A#5", "A#m7", "A#dim"] | LOW_EVIDENCE | -0.075 | 0.0987 | 0.986 | [["A#", 0.668], ["C#", 0.399], ["A", 0.39], ["F", 0.254], ["D", 0.204]] |

## oov_labels

| song | t | label | label_raw | key | A | B | top5_A | status | c_best | margin | post_top | chroma_top5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mariah_carey_all_i_want_for_christmas_is_you | 144.08-144.89 | A:(0,2,3,7,10) | A:(2,b3,5,b7) | G:major | Am | Am | ["Am", "F#m7b5", "Am7", "Cmaj7", "Asus2/Esus4"] | LOW_EVIDENCE | 0.058 | 0.051 | 0.868 | [["C", 0.509], ["A", 0.458], ["E", 0.456], ["B", 0.401], ["F#", 0.236]] |
| mariah_carey_all_i_want_for_christmas_is_you | 93.74-94.55 | D:(0,1,4,7,10) | D:(b2,3,5,b7) | G:major | Am7b5 | Am7b5 | ["Am7b5", "Adim", "Am7", "Am", "Gsus2/Dsus4"] | LOW_EVIDENCE | 0.039 | 0.0608 | 0.925 | [["A", 0.536], ["C", 0.444], ["G", 0.338], ["D", 0.336], ["D#", 0.318]] |
| i_have_nothing | 64.20-64.60 | A:(0,2,3,7,10) | A:(2,b3,5,b7) | G:major | Am7 | Am7 | ["Am7", "Cmaj7", "Asus2/Esus4", "Em7", "Em"] | LOW_EVIDENCE | 0.055 | 0.0712 | 0.92 | [["E", 0.472], ["A", 0.471], ["G", 0.45], ["B", 0.395], ["C", 0.301]] |
| i_have_nothing | 64.97-65.36 | A:(0,2,3,7,10) | A:(2,b3,5,b7) | G:major | Cmaj7 | Cmaj7 | ["Cmaj7", "Am7", "C5", "C", "Em"] | LOW_EVIDENCE | 0.08 | 0.076 | 0.976 | [["G", 0.538], ["C", 0.481], ["B", 0.435], ["A", 0.355], ["E", 0.287]] |

## long_notes_across_chord_changes

| song | t | dur | sung_pc | label(dominant) | A(dominant) | B(dominant) | H_ref | H_A | H_B | prod | label_sets_in_note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bruno_mars_when_i_was_your_man_audio | 46.20-48.90 | 2.7 | F | Bb:maj | A# | A# | 0.963 | 0.963 | 0.963 | 1.0 | 2 |
| i_have_nothing | 78.00-80.62 | 2.62 | A | A:min7 | Dsus2/Asus4 | Dsus2/Asus4 | 1.0 | 1.0 | 1.0 | 1.0 | 2 |
| tame_impala_let_it_happen_official_audio | 87.06-89.34 | 2.28 | D# | B:maj | Bmaj7 | Bmaj7 | 0.883 | 0.851 | 0.867 | 0.823 | 2 |
| gotye_somebody_that_i_used_to_know_2015_remaster | 22.42-24.64 | 2.22 | D | C:maj | C5 | C5 | 0.857 | 0.866 | 0.86 | 1.0 | 2 |
| tame_impala_let_it_happen_official_audio | 64.06-66.28 | 2.22 | D# | B:maj | Bmaj7 | Bmaj7 | 0.883 | 0.873 | 0.878 | 0.559 | 2 |
| kacey_musgraves_rainbow_official_audio | 35.84-38.04 | 2.2 | C | F:maj | F5 | F5 | 1.0 | 0.993 | 0.999 | 1.0 | 2 |
| miley_cyrus_party_in_the_u_s_a_audio | 36.06-38.22 | 2.16 | F# | Eb:min | C#sus2/G#sus4 | C#sus2/G#sus4 | 1.0 | 0.867 | 0.888 | 1.0 | 2 |
| gotye_somebody_that_i_used_to_know_2015_remaster | 29.68-31.76 | 2.08 | A | C:maj | C5 | C5 | 0.847 | 0.652 | 0.645 | 0.0 | 2 |

## notes_largest_score_change_from_misidentification

| song | t | dur | sung_pc | label(dominant) | A(dominant) | B(dominant) | H_ref | H_A | H_B | prod | label_sets_in_note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mariah_carey_all_i_want_for_christmas_is_you | 88.44-88.54 | 0.1 | E | A:hdim7 | Em | Em | 0.0 | 1.0 | 1.0 | 1.0 | 1 |
| ariana_grande_into_you_official_video | 25.12-25.30 | 0.18 | A | F#:min | G#maj7 | G#maj7 | 1.0 | 0.01 | 0.01 | 1.0 | 1 |
| ariana_grande_into_you_official_video | 30.82-30.90 | 0.08 | D# | B:min | D#maj7 | D#maj7 | 0.0 | 0.989 | 0.989 | 1.0 | 1 |
| ariana_grande_into_you_official_video | 7.42-7.50 | 0.08 | A | F#:min | G#maj7 | G#maj7 | 1.0 | 0.066 | 0.066 | 1.0 | 1 |
| one_dance_drake_full_song | 17.52-17.60 | 0.08 | F# | Eb:min | D#sus2/A#sus4 | D#sus2/A#sus4 | 1.0 | 0.183 | 0.211 | 0.0 | 1 |
| ariana_grande_into_you_official_video | 25.32-25.48 | 0.16 | F# | F#:min | G#maj7 | G#maj7 | 1.0 | 0.21 | 0.21 | 1.0 | 1 |
| gotye_somebody_that_i_used_to_know_2015_remaster | 20.46-20.64 | 0.18 | F# | D:min | D5 | D5 | 0.0 | 0.788 | 0.695 | 0.0 | 1 |
| mariah_carey_all_i_want_for_christmas_is_you | 149.50-149.98 | 0.48 | G | E:min | B | B | 0.756 | 0.059 | 0.009 | 1.0 | 2 |
| mariah_carey_all_i_want_for_christmas_is_you | 155.68-156.56 | 0.88 | G | E:min | B | B | 0.694 | 0.0 | 0.0 | 1.0 | 2 |
| ariana_grande_into_you_official_video | 21.98-22.04 | 0.06 | G# | E:maj | Fsus2/Csus4 | Fsus2/Csus4 | 1.0 | 0.307 | 0.308 | 0.587 | 1 |

## wrong_chord_same_score

| song | t | dur | sung_pc | label(dominant) | A(dominant) | B(dominant) | H_ref | H_A | H_B | prod | label_sets_in_note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i_have_nothing | 78.00-80.62 | 2.62 | A | A:min7 | Dsus2/Asus4 | Dsus2/Asus4 | 1.0 | 1.0 | 1.0 | 1.0 | 2 |
| tame_impala_let_it_happen_official_audio | 87.06-89.34 | 2.28 | D# | B:maj | Bmaj7 | Bmaj7 | 0.883 | 0.851 | 0.867 | 0.823 | 2 |
| gotye_somebody_that_i_used_to_know_2015_remaster | 22.42-24.64 | 2.22 | D | C:maj | C5 | C5 | 0.857 | 0.866 | 0.86 | 1.0 | 2 |
| tame_impala_let_it_happen_official_audio | 64.06-66.28 | 2.22 | D# | B:maj | Bmaj7 | Bmaj7 | 0.883 | 0.873 | 0.878 | 0.559 | 2 |
| kacey_musgraves_rainbow_official_audio | 35.84-38.04 | 2.2 | C | F:maj | F5 | F5 | 1.0 | 0.993 | 0.999 | 1.0 | 2 |
| christina_aguilera_hurt_audio | 75.96-77.86 | 1.9 | B | E:min | E5 | E5 | 1.0 | 0.998 | 1.0 | 1.0 | 2 |
| bruno_mars_when_i_was_your_man_audio | 75.46-77.14 | 1.68 | C | C:maj | Fsus2/Csus4 | C | 1.0 | 1.0 | 1.0 | 1.0 | 2 |
| miley_cyrus_party_in_the_u_s_a_audio | 26.96-28.38 | 1.42 | F# | F#:maj | F#5 | F#5 | 0.941 | 0.941 | 0.941 | 1.0 | 2 |

## Compatibility effect summary

Notes ≥ 80% inside in-vocabulary labelled time: 1336 (442 s). Sung-note tier under the annotated chord: T1 chord tone 0.44, T2 extension 0.31, T3 tension 0.14, T4 clash 0.10

| method | mean abs ΔH sung | ≥ 1/3 | ≥ 2/3 | mean abs ΔH 12 pcs | corr | chord right & close | chord wrong & close (<0.1) | chord wrong & off | chord wrong & ≥ 1/3 |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.103 | 0.107 | 0.015 | 0.113 | 0.777 | 0.300 | 0.360 | 0.200 | 0.107 |
| B | 0.100 | 0.104 | 0.014 | 0.110 | 0.784 | 0.317 | 0.358 | 0.191 | 0.104 |

Production (calibrated) vs the same reference: mean abs ΔH 0.212, ≥ 1/3 0.307, corr 0.618. The reference uses the chord methods' own tier rules, which favours A/B over production by construction.

