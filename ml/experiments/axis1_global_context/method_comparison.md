# Method comparison — real songs (generated from results.json)

63 songs, 31,803 notes. No chord labels exist: everything here is descriptive or a label-free proxy.

Verification: sources unchanged = True (126 files); M1 vs experiment 3 Dchord_Bfb max |ΔH| 1.11e-15, abstention mismatches 0; prior flips at beats with local margin ≥ β: 0 (guarantee: 0).

Beat status shares (local; identical for M1–M4): CHORD 0.498, LOW_EVIDENCE 0.478, INSUFFICIENT 0.025

Local fit-margin (r_best − r_second) bucket shares: [0,0.01) 0.093, [0.01,0.02) 0.085, [0.02,0.04) 0.165, [0.04,inf) 0.657

- CHORD: [0,0.01) 0.050, [0.01,0.02) 0.049, [0.02,0.04) 0.122, [0.04,inf) 0.779
- LOW_EVIDENCE: [0,0.01) 0.138, [0.01,0.02) 0.121, [0.02,0.04) 0.208, [0.04,inf) 0.533

## Main comparison (primary β)

H by reference tier uses the dominant beat's best-fitting template (the same for every method; circular for chord methods). Stability = mean |ΔH| under CENS noise σ=0.1 / ±50 ms note shift / +50 ms beat grid.

| method | coverage | pcs ≥.75 | pcs ≥.5 | ≥10 share | graded | H T1/T2/T3/T4 | noise | note shift | beat shift | |ΔH| vs M1 | sung ΔH>0.1 | secondary: sung/alt, win |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 local (baseline) | 0.977 | 3.25 | 6.52 | 0.000 | 0.49 | 0.97 / 0.65 / 0.34 / 0.05 | 0.0068 | 0.0107 | 0.0266 | — | — | 0.68/0.51, 0.638 |
| M2 key β=0.01 | 0.977 | 3.25 | 6.52 | 0.000 | 0.49 | 0.97 / 0.65 / 0.34 / 0.05 | 0.0068 | 0.0107 | 0.0265 | 0.0006 | 0.000 | 0.68/0.51, 0.638 |
| M3 vocab β=0.04 | 0.977 | 3.25 | 6.52 | 0.000 | 0.49 | 0.97 / 0.65 / 0.34 / 0.05 | 0.0065 | 0.0104 | 0.0259 | 0.0086 | 0.014 | 0.68/0.51, 0.639 |
| M3r repetition β=0.04 | 0.977 | 3.25 | 6.53 | 0.000 | 0.49 | 0.97 / 0.65 / 0.34 / 0.05 | 0.0071 | 0.0105 | 0.0267 | 0.0099 | 0.020 | 0.68/0.51, 0.639 |
| M4 section β=0.04 | 0.977 | 3.25 | 6.52 | 0.000 | 0.49 | 0.97 / 0.65 / 0.34 / 0.05 | 0.0070 | 0.0105 | 0.0264 | 0.0069 | 0.012 | 0.68/0.51, 0.639 |
| M4 W=8 β=0.04 | 0.977 | 3.25 | 6.52 | 0.000 | 0.49 | 0.97 / 0.65 / 0.34 / 0.05 | 0.0069 | 0.0106 | 0.0265 | 0.0048 | 0.007 | 0.68/0.51, 0.638 |
| M4 W=32 β=0.04 | 0.977 | 3.25 | 6.52 | 0.000 | 0.49 | 0.97 / 0.65 / 0.34 / 0.05 | 0.0069 | 0.0105 | 0.0262 | 0.0082 | 0.014 | 0.68/0.51, 0.639 |
| M4 section key β=0.04 | 0.977 | 3.25 | 6.52 | 0.000 | 0.49 | 0.97 / 0.65 / 0.34 / 0.05 | 0.0067 | 0.0106 | 0.0264 | 0.0023 | 0.002 | 0.68/0.51, 0.639 |
| M3 no exclusion (R0) β=0.04 | 0.977 | 3.25 | 6.52 | 0.000 | 0.49 | 0.97 / 0.65 / 0.34 / 0.05 | 0.0065 | 0.0104 | 0.0259 | 0.0086 | 0.014 | 0.68/0.51, 0.639 |
| placebo: wrong key β=0.01 | 0.977 | 3.25 | 6.52 | 0.000 | 0.49 | 0.97 / 0.65 / 0.34 / 0.05 | 0.0068 | 0.0107 | 0.0266 | 0.0013 | 0.000 | 0.68/0.51, 0.638 |
| placebo: other song's vocab β=0.04 | 0.977 | 3.25 | 6.52 | 0.000 | 0.49 | 0.97 / 0.65 / 0.34 / 0.05 | 0.0068 | 0.0107 | 0.0264 | 0.0034 | 0.004 | 0.68/0.51, 0.638 |
| placebo: corpus quality β=0.04 | 0.977 | 3.24 | 6.53 | 0.000 | 0.49 | 0.97 / 0.65 / 0.34 / 0.05 | 0.0068 | 0.0107 | 0.0265 | 0.0062 | 0.009 | 0.68/0.51, 0.638 |
| M6 sparse NNLS | 0.977 | 2.14 | 6.58 | 0.012 | 0.71 | 0.79 / 0.58 / 0.41 / 0.28 | 0.0043 | 0.0069 | 0.0138 | 0.1485 | 0.586 | 0.62/0.52, 0.639 |
| M5a interval (Huron) | 0.975 | 1.53 | 6.39 | 0.001 | 0.80 | 0.73 / 0.55 / 0.44 / 0.33 | 0.0029 | 0.0061 | 0.0100 | 0.1882 | 0.681 | 0.60/0.52, 0.638 |
| M5b Tonnetz | 0.975 | 1.44 | 6.51 | 0.007 | 0.82 | 0.74 / 0.52 / 0.45 / 0.35 | 0.0024 | 0.0056 | 0.0090 | 0.1949 | 0.752 | 0.60/0.52, 0.639 |
| production | 1.000 | 4.81 | 5.50 | 0.000 | 0.12 | 0.95 / 0.44 / 0.24 / 0.14 | — | — | — | 0.2450 | 0.550 | 0.66/0.44, 0.628 |

## β sweep (beat-level top-chord changes vs M1)

| method | change rate | in CHORD beats | in LOW beats | |ΔH| vs M1 | pcs ≥.5 | H at T4 | diatonic share of top | changes → more / less diatonic | noise |ΔH| |
|---|---|---|---|---|---|---|---|---|---|
| M2 key β=0.01 | 0.003 | 0.001 | 0.005 | 0.0006 | 6.52 | 0.053 | 0.871 | 67/1 | 0.0068 |
| M2 key β=0.02 | 0.005 | 0.002 | 0.009 | 0.0011 | 6.52 | 0.053 | 0.872 | 116/2 | 0.0068 |
| M2 key β=0.04 | 0.010 | 0.003 | 0.019 | 0.0022 | 6.52 | 0.053 | 0.875 | 233/2 | 0.0067 |
| M3 vocab β=0.01 | 0.016 | 0.008 | 0.024 | 0.0022 | 6.52 | 0.053 | 0.870 | 48/12 | 0.0067 |
| M3 vocab β=0.02 | 0.030 | 0.016 | 0.047 | 0.0044 | 6.52 | 0.053 | 0.872 | 111/32 | 0.0066 |
| M3 vocab β=0.04 | 0.056 | 0.027 | 0.089 | 0.0086 | 6.52 | 0.053 | 0.874 | 194/54 | 0.0065 |
| M3r repetition β=0.01 | 0.019 | 0.011 | 0.029 | 0.0026 | 6.52 | 0.053 | 0.870 | 63/28 | 0.0068 |
| M3r repetition β=0.02 | 0.036 | 0.018 | 0.058 | 0.0051 | 6.52 | 0.053 | 0.871 | 116/54 | 0.0068 |
| M3r repetition β=0.04 | 0.066 | 0.030 | 0.107 | 0.0099 | 6.53 | 0.053 | 0.872 | 199/110 | 0.0071 |
| M4 section β=0.01 | 0.013 | 0.007 | 0.019 | 0.0017 | 6.52 | 0.053 | 0.870 | 28/10 | 0.0068 |
| M4 section β=0.02 | 0.025 | 0.015 | 0.037 | 0.0034 | 6.52 | 0.053 | 0.870 | 50/23 | 0.0068 |
| M4 section β=0.04 | 0.048 | 0.027 | 0.073 | 0.0069 | 6.52 | 0.053 | 0.871 | 110/55 | 0.0070 |
| M4 W=8 β=0.01 | 0.010 | 0.006 | 0.014 | 0.0012 | 6.52 | 0.053 | 0.870 | 20/12 | 0.0068 |
| M4 W=8 β=0.02 | 0.019 | 0.013 | 0.026 | 0.0024 | 6.52 | 0.053 | 0.870 | 41/20 | 0.0068 |
| M4 W=8 β=0.04 | 0.035 | 0.023 | 0.050 | 0.0048 | 6.52 | 0.053 | 0.870 | 81/52 | 0.0069 |
| M4 W=32 β=0.01 | 0.015 | 0.008 | 0.023 | 0.0021 | 6.52 | 0.053 | 0.870 | 47/17 | 0.0068 |
| M4 W=32 β=0.02 | 0.029 | 0.017 | 0.043 | 0.0041 | 6.53 | 0.053 | 0.871 | 80/32 | 0.0068 |
| M4 W=32 β=0.04 | 0.054 | 0.028 | 0.084 | 0.0082 | 6.52 | 0.053 | 0.872 | 159/80 | 0.0069 |
| M4 section key β=0.01 | 0.003 | 0.001 | 0.005 | 0.0006 | 6.52 | 0.053 | 0.870 | 49/2 | 0.0068 |
| M4 section key β=0.02 | 0.005 | 0.002 | 0.010 | 0.0012 | 6.52 | 0.053 | 0.872 | 99/2 | 0.0068 |
| M4 section key β=0.04 | 0.011 | 0.003 | 0.020 | 0.0023 | 6.52 | 0.053 | 0.874 | 195/8 | 0.0067 |
| M3 no exclusion (R0) β=0.01 | 0.016 | 0.008 | 0.024 | 0.0022 | 6.52 | 0.053 | 0.870 | 49/16 | 0.0067 |
| M3 no exclusion (R0) β=0.02 | 0.030 | 0.016 | 0.047 | 0.0044 | 6.52 | 0.053 | 0.872 | 112/32 | 0.0066 |
| M3 no exclusion (R0) β=0.04 | 0.056 | 0.027 | 0.090 | 0.0086 | 6.52 | 0.053 | 0.874 | 198/59 | 0.0065 |
| placebo: wrong key β=0.01 | 0.009 | 0.004 | 0.015 | 0.0013 | 6.52 | 0.053 | 0.869 | 35/40 | 0.0068 |
| placebo: wrong key β=0.02 | 0.017 | 0.007 | 0.027 | 0.0027 | 6.52 | 0.053 | 0.868 | 50/67 | 0.0068 |
| placebo: wrong key β=0.04 | 0.033 | 0.015 | 0.054 | 0.0054 | 6.52 | 0.054 | 0.868 | 101/135 | 0.0068 |
| placebo: other song's vocab β=0.01 | 0.006 | 0.003 | 0.010 | 0.0008 | 6.52 | 0.053 | 0.869 | 19/13 | 0.0068 |
| placebo: other song's vocab β=0.02 | 0.012 | 0.007 | 0.018 | 0.0017 | 6.52 | 0.053 | 0.869 | 41/30 | 0.0068 |
| placebo: other song's vocab β=0.04 | 0.023 | 0.011 | 0.036 | 0.0034 | 6.52 | 0.053 | 0.869 | 75/56 | 0.0068 |
| placebo: corpus quality β=0.01 | 0.011 | 0.005 | 0.019 | 0.0016 | 6.52 | 0.053 | 0.871 | 73/37 | 0.0068 |
| placebo: corpus quality β=0.02 | 0.021 | 0.009 | 0.035 | 0.0032 | 6.52 | 0.054 | 0.872 | 125/76 | 0.0068 |
| placebo: corpus quality β=0.04 | 0.040 | 0.016 | 0.067 | 0.0062 | 6.53 | 0.054 | 0.874 | 212/129 | 0.0068 |

M1 diatonic share of top chords: 0.869.

## Where the priors act (by local margin) and what low-evidence beats look like

| method | change, margin [0,0.01) | change, margin [0.01,0.02) | change, margin [0.02,0.04) | change, margin [0.04,inf) | switches/beat | flicker/beat | LOW entropy | LOW key-likeness | CHORD key-likeness |
|---|---|---|---|---|---|---|---|---|---|
| M1 local (baseline) | 0.000 | 0.000 | 0.000 | 0.000 | 0.578 | 0.043 | 0.69 | 0.617 | 0.670 |
| M2 key β=0.01 | 0.031 | 0.000 | 0.000 | 0.000 | 0.578 | 0.043 | 0.69 | 0.619 | 0.670 |
| M3 vocab β=0.04 | 0.342 | 0.180 | 0.054 | 0.000 | 0.559 | 0.042 | 0.64 | 0.627 | 0.671 |
| M3r repetition β=0.04 | 0.338 | 0.226 | 0.093 | 0.000 | 0.557 | 0.040 | 0.61 | 0.622 | 0.670 |
| M4 section β=0.04 | 0.274 | 0.164 | 0.052 | 0.000 | 0.564 | 0.044 | 0.65 | 0.620 | 0.670 |
| M4 W=8 β=0.04 | 0.210 | 0.114 | 0.037 | 0.000 | 0.567 | 0.044 | 0.67 | 0.619 | 0.670 |
| M4 W=32 β=0.04 | 0.314 | 0.179 | 0.059 | 0.000 | 0.560 | 0.043 | 0.64 | 0.622 | 0.671 |
| M4 section key β=0.04 | 0.107 | 0.013 | 0.000 | 0.000 | 0.577 | 0.043 | 0.68 | 0.623 | 0.670 |
| M3 no exclusion (R0) β=0.04 | 0.345 | 0.183 | 0.052 | 0.000 | 0.557 | 0.042 | 0.64 | 0.627 | 0.671 |
| placebo: wrong key β=0.01 | 0.097 | 0.000 | 0.000 | 0.000 | 0.578 | 0.043 | 0.69 | 0.617 | 0.670 |
| placebo: other song's vocab β=0.04 | 0.128 | 0.086 | 0.021 | 0.000 | 0.578 | 0.043 | 0.68 | 0.618 | 0.670 |
| placebo: corpus quality β=0.04 | 0.311 | 0.088 | 0.020 | 0.000 | 0.574 | 0.042 | 0.67 | 0.617 | 0.670 |
| M6 sparse NNLS | 0.689 | 0.668 | 0.611 | 0.372 | 0.613 | 0.045 | 2.99 | 0.649 | 0.707 |

Quality mix of top chords:

| method | quality shares |
|---|---|
| M1 local (baseline) | power 0.23, maj 0.20, maj7 0.14, sus2+sus4 0.14, min7 0.13, min 0.12, dom7 0.02, dim 0.01 |
| M2 key β=0.01 | power 0.23, maj 0.20, maj7 0.14, sus2+sus4 0.14, min7 0.13, min 0.12, dom7 0.02, dim 0.01 |
| M3 vocab β=0.04 | power 0.22, maj 0.21, maj7 0.14, sus2+sus4 0.13, min7 0.13, min 0.12, dom7 0.02, dim 0.01 |
| M4 section β=0.04 | power 0.22, maj 0.20, maj7 0.14, sus2+sus4 0.14, min7 0.13, min 0.12, dom7 0.02, dim 0.01 |
| M6 sparse NNLS | maj7 0.26, min7 0.20, sus2+sus4 0.16, maj 0.10, power 0.10, min 0.07, dim 0.05, dom7 0.03 |

## Modulation indicator (section-window key MAP vs whole-song key MAP)

| song | key MAP disagree | scale disagree | global key (modal MAP) |
|---|---|---|---|
| you_raise_me_up | 0.923 | 0.923 | A# major |
| chris_stapleton_tennessee_whiskey_official_audio | 0.817 | 0.817 | F# minor |
| i_have_nothing | 0.706 | 0.706 | G major |
| dangerously_in_love | 0.624 | 0.624 | F# major |
| bruno_mars_when_i_was_your_man_audio | 0.617 | 0.617 | C major |
| mark_ronson_uptown_funk_official_audio_ft_bruno_mars | 0.612 | 0.612 | D minor |
| at_last | 0.610 | 0.610 | F major |
| lately | 0.598 | 0.598 | G# major |
| luis_miguel_hasta_que_me_olvides_video_con_letra | 0.560 | 0.560 | A# major |
| kelly_clarkson_because_of_you_audio | 0.523 | 0.523 | D# major |
| work_rihanna_full_song | 0.498 | 0.498 | F# major |
| if_i_ain_t_got_you_alicia_keys_hq_audio | 0.469 | 0.469 | G major |

Median scale disagreement across songs: 0.302.

## By group

| group | method | pcs ≥.5 | graded | H sung | H alt | win rate |
|---|---|---|---|---|---|---|
| axis2_50 | M1 local (baseline) | 6.52 | 0.49 | 0.672 | 0.515 | 0.631 |
| axis2_50 | M2 key β=0.01 | 6.52 | 0.49 | 0.672 | 0.515 | 0.631 |
| axis2_50 | M3 vocab β=0.04 | 6.52 | 0.49 | 0.673 | 0.515 | 0.632 |
| axis2_50 | M4 section β=0.04 | 6.52 | 0.49 | 0.672 | 0.515 | 0.631 |
| axis2_50 | M6 sparse NNLS | 6.53 | 0.67 | 0.625 | 0.521 | 0.634 |
| axis2_50 | M5a interval (Huron) | 6.28 | 0.77 | 0.607 | 0.515 | 0.636 |
| axis2_50 | production | 5.46 | 0.12 | 0.650 | 0.441 | 0.622 |
| excluded_13 | M1 local (baseline) | 6.55 | 0.50 | 0.712 | 0.512 | 0.669 |
| excluded_13 | M2 key β=0.01 | 6.55 | 0.50 | 0.712 | 0.512 | 0.669 |
| excluded_13 | M3 vocab β=0.04 | 6.55 | 0.50 | 0.716 | 0.512 | 0.671 |
| excluded_13 | M4 section β=0.04 | 6.54 | 0.50 | 0.713 | 0.512 | 0.669 |
| excluded_13 | M6 sparse NNLS | 6.81 | 0.86 | 0.609 | 0.521 | 0.661 |
| excluded_13 | M5a interval (Huron) | 6.84 | 0.91 | 0.588 | 0.517 | 0.645 |
| excluded_13 | production | 5.66 | 0.14 | 0.705 | 0.453 | 0.652 |
| dev | M1 local (baseline) | 6.50 | 0.49 | 0.676 | 0.515 | 0.635 |
| dev | M2 key β=0.01 | 6.50 | 0.49 | 0.676 | 0.515 | 0.636 |
| dev | M3 vocab β=0.04 | 6.50 | 0.49 | 0.677 | 0.514 | 0.636 |
| dev | M4 section β=0.04 | 6.50 | 0.49 | 0.677 | 0.514 | 0.636 |
| dev | M6 sparse NNLS | 6.52 | 0.67 | 0.627 | 0.521 | 0.638 |
| dev | M5a interval (Huron) | 6.27 | 0.77 | 0.610 | 0.515 | 0.640 |
| dev | production | 5.48 | 0.12 | 0.651 | 0.442 | 0.623 |
| holdout | M1 local (baseline) | 6.57 | 0.49 | 0.656 | 0.518 | 0.615 |
| holdout | M2 key β=0.01 | 6.57 | 0.49 | 0.656 | 0.518 | 0.615 |
| holdout | M3 vocab β=0.04 | 6.57 | 0.49 | 0.657 | 0.518 | 0.616 |
| holdout | M4 section β=0.04 | 6.56 | 0.49 | 0.657 | 0.518 | 0.616 |
| holdout | M6 sparse NNLS | 6.57 | 0.68 | 0.617 | 0.524 | 0.622 |
| holdout | M5a interval (Huron) | 6.31 | 0.78 | 0.595 | 0.516 | 0.619 |
| holdout | production | 5.42 | 0.12 | 0.643 | 0.438 | 0.621 |
| robustness | M1 local (baseline) | 6.55 | 0.50 | 0.712 | 0.512 | 0.669 |
| robustness | M2 key β=0.01 | 6.55 | 0.50 | 0.712 | 0.512 | 0.669 |
| robustness | M3 vocab β=0.04 | 6.55 | 0.50 | 0.716 | 0.512 | 0.671 |
| robustness | M4 section β=0.04 | 6.54 | 0.50 | 0.713 | 0.512 | 0.669 |
| robustness | M6 sparse NNLS | 6.81 | 0.86 | 0.609 | 0.521 | 0.661 |
| robustness | M5a interval (Huron) | 6.84 | 0.91 | 0.588 | 0.517 | 0.645 |
| robustness | production | 5.66 | 0.14 | 0.705 | 0.453 | 0.652 |

## By duration (mean H of the sung pitch class)

| duration (s) | notes | M1 local (baseline) | M2 key β=0.01 | M3 vocab β=0.04 | M4 section β=0.04 | M6 sparse NNLS | M5a interval (Huron) | M5b Tonnetz | production |
|---|---|---|---|---|---|---|---|---|---|
| [0,0.1) | 8036 | 0.579 | 0.579 | 0.579 | 0.578 | 0.557 | 0.547 | 0.544 | 0.532 |
| [0.1,0.2) | 9127 | 0.664 | 0.665 | 0.666 | 0.664 | 0.612 | 0.594 | 0.586 | 0.643 |
| [0.2,0.4) | 7169 | 0.712 | 0.712 | 0.713 | 0.713 | 0.642 | 0.619 | 0.612 | 0.716 |
| [0.4,0.8) | 4890 | 0.754 | 0.755 | 0.757 | 0.756 | 0.669 | 0.646 | 0.637 | 0.758 |
| [0.8,inf) | 2581 | 0.807 | 0.807 | 0.809 | 0.808 | 0.708 | 0.686 | 0.673 | 0.782 |

## Cost per song (seconds, mean; excludes Demucs/CREPE)

Mean 463 beat segments and 505 notes per song.

| step | seconds |
|---|---|
| beat_segments_and_local_evidence | 0.0298 |
| all_priors | 0.0044 |
| prior_key | 0.0001 |
| prior_vocab | 0.0004 |
| prior_vocab_rep | 0.0018 |
| prior_section | 0.0004 |
| prior_section_W8 | 0.0004 |
| prior_section_W32 | 0.0004 |
| prior_section_key | 0.0001 |
| prior_vocab_R0 | 0.0004 |
| prior_key_shift | 0.0000 |
| prior_vocab_other | 0.0000 |
| prior_quality | 0.0000 |
| prior_weights_all_variants | 0.0054 |
| nnls | 0.0493 |
| tiers_and_kernels | 0.0007 |
| note_aggregation_all_methods | 0.0087 |

