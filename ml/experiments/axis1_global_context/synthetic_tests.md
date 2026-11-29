# Synthetic tests (generated from results.json)

Truth is known here. Layer **S** = synthetic audio through the production CENS call; layer **T** = idealized chroma. Beat-level evaluation; `ambiguous` = beats of deliberately degraded chord instances (dyad, 0 dB noise, foreign tone, bleed), truth still the intended chord.

## Calibration (synthetic frames only)

M5 affine maps (fit on experiment 2 set A clean): `interval_huron`: a=0.6114, b=0.4618, `tonnetz`: a=0.4825, b=0.5233

| method | concordance B clean | concordance B degraded | tier MAE B clean | tier MAE B degraded |
|---|---|---|---|---|
| M5a interval (Huron) | 0.899 | 0.870 | 0.165 | 0.194 |
| M5b Tonnetz | 0.870 | 0.847 | 0.179 | 0.206 |
| M1 local (baseline) | 0.996 | 0.984 | 0.020 | 0.024 |

Local estimator top-1 on these frames: B clean 0.982, B degraded 0.870.

NNLS grid (every 3rd frame; top-1 = argmax chord coefficient):

| λ | pf_single | A clean | A degraded (102) | B clean | B degraded | nonzero chords (B deg.) | single-atom mass (B deg.) |
|---|---|---|---|---|---|---|---|
| 0.005 | 1.5 | 0.991 | 0.720 | 0.994 | 0.704 | 8.86 | 0.111 |
| 0.005 | 3.0 | 0.990 | 0.713 | 0.994 | 0.696 | 9.37 | 0.083 |
| 0.01 | 1.5 | 0.992 | 0.730 | 0.994 | 0.728 | 8.36 | 0.098 |
| 0.01 | 3.0 | 0.994 | 0.721 | 0.995 | 0.711 | 8.75 | 0.052 |
| 0.02 | 1.5 | 0.994 | 0.753 | 0.995 | 0.747 | 7.85 | 0.078 |
| 0.02 | 3.0 | 0.994 | 0.736 | 0.996 | 0.721 | 8.18 | 0.019 |
| 0.05 | 1.5 | 0.995 | 0.786 | 0.997 | 0.781 | 7.05 | 0.036 |
| 0.05 | 3.0 | 0.995 | 0.779 | 0.997 | 0.776 | 7.21 | 0.000 |

Selected: λ = 0.05, pf_single = 1.5 (max mean top-1 over A_clean and A_degraded_seed102; ties -> smaller lambda). Full-set top-1: B clean 0.997, B degraded 0.780. FISTA 400 vs 2000 iterations: max |Δcode| 1.99e-02, top-1 agreement 1.000.

## Primary β per prior (pre-registered rule, audio layer)

| prior | β | admissible | max clean harm (≤ .01) | min non-diatonic retention (≥ .98) | net fix, ambiguous F1–F4 |  |
|---|---|---|---|---|---|---|
| M2 key | 0.01 | **yes** | 0.000 | 1.000 | 0.0009 | ← primary |
| M2 key | 0.02 | no | 0.002 | 0.975 | 0.0045 |  |
| M2 key | 0.04 | no | 0.002 | 0.975 | 0.0053 |  |
| M3 vocab | 0.01 | **yes** | 0.002 | 1.000 | 0.0160 |  |
| M3 vocab | 0.02 | **yes** | 0.005 | 0.995 | 0.0272 |  |
| M3 vocab | 0.04 | **yes** | 0.009 | 0.995 | 0.0405 | ← primary |
| M3r repetition | 0.01 | **yes** | 0.001 | 0.995 | 0.0232 |  |
| M3r repetition | 0.02 | **yes** | 0.005 | 0.995 | 0.0347 |  |
| M3r repetition | 0.04 | **yes** | 0.008 | 0.990 | 0.0561 | ← primary |
| M4 section | 0.01 | **yes** | 0.002 | 1.000 | 0.0183 |  |
| M4 section | 0.02 | **yes** | 0.005 | 1.000 | 0.0280 |  |
| M4 section | 0.04 | **yes** | 0.007 | 0.995 | 0.0405 | ← primary |
| M4 W=8 | 0.01 | **yes** | 0.002 | 1.000 | 0.0142 |  |
| M4 W=8 | 0.02 | **yes** | 0.004 | 0.995 | 0.0205 |  |
| M4 W=8 | 0.04 | **yes** | 0.006 | 0.995 | 0.0334 | ← primary |
| M4 W=32 | 0.01 | **yes** | 0.005 | 1.000 | 0.0160 |  |
| M4 W=32 | 0.02 | **yes** | 0.005 | 1.000 | 0.0258 | ← primary |
| M4 W=32 | 0.04 | no | 0.012 | 0.995 | 0.0383 |  |
| M4 section key | 0.01 | **yes** | 0.000 | 1.000 | 0.0018 | ← primary |
| M4 section key | 0.02 | no | 0.002 | 0.975 | 0.0040 |  |
| M4 section key | 0.04 | no | 0.002 | 0.975 | 0.0062 |  |
| M3 no exclusion (R0) | 0.01 | **yes** | 0.001 | 1.000 | 0.0165 |  |
| M3 no exclusion (R0) | 0.02 | **yes** | 0.004 | 0.995 | 0.0254 |  |
| M3 no exclusion (R0) | 0.04 | **yes** | 0.008 | 0.995 | 0.0392 | ← primary |
| placebo: wrong key | 0.01 | **yes** | 0.004 | 1.000 | 0.0013 |  |
| placebo: wrong key | 0.02 | **yes** | 0.004 | 1.000 | 0.0036 | ← primary |
| placebo: wrong key | 0.04 | **yes** | 0.006 | 1.000 | 0.0036 |  |

## Layer S — ambiguous beats: top-1 (net vs M1)

| method | F1 (n=482) | F2 (n=481) | F2o (n=481) | F3 (n=385) | F4 (n=417) | F5 (n=433) | F1-F4 (n=2246) |
|---|---|---|---|---|---|---|---|
| M1 local (baseline) | 0.562 | 0.518 | 0.514 | 0.532 | 0.561 | 0.487 | 0.537 |
| M2 key β=0.01 | 0.564 (+0.002) | 0.522 (+0.004) | 0.514 (+0.000) | 0.527 (-0.005) | 0.564 (+0.002) | 0.490 (+0.002) | 0.538 (+0.001) |
| M3 vocab β=0.04 | 0.602 (+0.039) | 0.559 (+0.042) | 0.551 (+0.037) | 0.579 (+0.047) | 0.600 (+0.038) | 0.517 (+0.030) | 0.577 (+0.041) |
| M3r repetition β=0.04 | 0.618 (+0.056) | 0.572 (+0.054) | 0.568 (+0.054) | 0.603 (+0.070) | 0.609 (+0.048) | 0.524 (+0.037) | 0.593 (+0.056) |
| M4 section β=0.04 | 0.608 (+0.046) | 0.553 (+0.035) | 0.549 (+0.035) | 0.582 (+0.049) | 0.600 (+0.038) | 0.517 (+0.030) | 0.577 (+0.041) |
| M4 W=8 β=0.04 | 0.600 (+0.037) | 0.545 (+0.027) | 0.547 (+0.033) | 0.569 (+0.036) | 0.595 (+0.034) | 0.517 (+0.030) | 0.570 (+0.033) |
| M4 W=32 β=0.04 | 0.602 (+0.039) | 0.557 (+0.040) | 0.541 (+0.027) | 0.579 (+0.047) | 0.602 (+0.041) | 0.515 (+0.028) | 0.575 (+0.038) |
| M4 section key β=0.04 | 0.575 (+0.012) | 0.522 (+0.004) | 0.522 (+0.008) | 0.530 (-0.003) | 0.568 (+0.007) | 0.494 (+0.007) | 0.543 (+0.006) |
| M3 no exclusion (R0) β=0.04 | 0.604 (+0.041) | 0.557 (+0.040) | 0.545 (+0.031) | 0.579 (+0.047) | 0.600 (+0.038) | 0.513 (+0.025) | 0.576 (+0.039) |
| placebo: wrong key β=0.01 | 0.562 (+0.000) | 0.520 (+0.002) | 0.514 (+0.000) | 0.535 (+0.003) | 0.564 (+0.002) | 0.487 (+0.000) | 0.538 (+0.001) |
| M6 sparse NNLS | 0.320 (-0.243) | 0.285 (-0.233) | 0.254 (-0.260) | 0.332 (-0.200) | 0.379 (-0.182) | 0.293 (-0.194) | 0.311 (-0.226) |
| M2 key β=0.02 | 0.568 (+0.006) | 0.526 (+0.008) | 0.518 (+0.004) | 0.530 (-0.003) | 0.566 (+0.005) | 0.490 (+0.002) | 0.541 (+0.004) |
| M2 key β=0.04 | 0.573 (+0.010) | 0.524 (+0.006) | 0.522 (+0.008) | 0.525 (-0.008) | 0.568 (+0.007) | 0.499 (+0.012) | 0.542 (+0.005) |
| M3 vocab β=0.01 | 0.579 (+0.017) | 0.538 (+0.021) | 0.530 (+0.017) | 0.545 (+0.013) | 0.573 (+0.012) | 0.497 (+0.009) | 0.553 (+0.016) |
| M3 vocab β=0.02 | 0.595 (+0.033) | 0.543 (+0.025) | 0.536 (+0.023) | 0.566 (+0.034) | 0.583 (+0.022) | 0.501 (+0.014) | 0.564 (+0.027) |
| M3r repetition β=0.01 | 0.585 (+0.023) | 0.547 (+0.029) | 0.538 (+0.025) | 0.556 (+0.023) | 0.576 (+0.014) | 0.503 (+0.016) | 0.560 (+0.023) |
| M3r repetition β=0.02 | 0.600 (+0.037) | 0.555 (+0.037) | 0.547 (+0.033) | 0.569 (+0.036) | 0.590 (+0.029) | 0.513 (+0.025) | 0.572 (+0.035) |
| M4 section β=0.01 | 0.585 (+0.023) | 0.538 (+0.021) | 0.532 (+0.019) | 0.548 (+0.016) | 0.573 (+0.012) | 0.499 (+0.012) | 0.555 (+0.018) |
| M4 section β=0.02 | 0.600 (+0.037) | 0.541 (+0.023) | 0.536 (+0.023) | 0.569 (+0.036) | 0.583 (+0.022) | 0.508 (+0.021) | 0.565 (+0.028) |

## Layer S — clean beats: top-1 (net vs M1)

| method | F1 (n=1446) | F2 (n=1453) | F2o (n=1443) | F3 (n=1160) | F4 (n=1254) | F5 (n=1303) | F1-F4 (n=6756) |
|---|---|---|---|---|---|---|---|
| M1 local (baseline) | 0.981 | 0.967 | 0.974 | 0.984 | 0.974 | 0.956 | 0.976 |
| M2 key β=0.01 | 0.981 (+0.000) | 0.967 (+0.000) | 0.974 (+0.000) | 0.984 (+0.001) | 0.974 (+0.000) | 0.956 (+0.000) | 0.976 (+0.000) |
| M3 vocab β=0.04 | 0.983 (+0.001) | 0.969 (+0.002) | 0.981 (+0.007) | 0.985 (+0.002) | 0.987 (+0.014) | 0.952 (-0.004) | 0.981 (+0.005) |
| M3r repetition β=0.04 | 0.988 (+0.006) | 0.969 (+0.002) | 0.981 (+0.007) | 0.985 (+0.002) | 0.985 (+0.011) | 0.955 (-0.002) | 0.981 (+0.006) |
| M4 section β=0.04 | 0.983 (+0.001) | 0.970 (+0.003) | 0.979 (+0.005) | 0.986 (+0.003) | 0.986 (+0.013) | 0.958 (+0.002) | 0.981 (+0.005) |
| M4 W=8 β=0.04 | 0.983 (+0.002) | 0.972 (+0.006) | 0.977 (+0.003) | 0.984 (+0.001) | 0.982 (+0.008) | 0.959 (+0.003) | 0.980 (+0.004) |
| M4 W=32 β=0.04 | 0.983 (+0.002) | 0.970 (+0.003) | 0.979 (+0.004) | 0.986 (+0.003) | 0.986 (+0.012) | 0.950 (-0.006) | 0.980 (+0.005) |
| M4 section key β=0.04 | 0.981 (+0.000) | 0.967 (+0.000) | 0.974 (+0.000) | 0.983 (-0.001) | 0.974 (+0.001) | 0.955 (-0.002) | 0.976 (+0.000) |
| M3 no exclusion (R0) β=0.04 | 0.983 (+0.002) | 0.970 (+0.003) | 0.981 (+0.006) | 0.986 (+0.003) | 0.986 (+0.012) | 0.953 (-0.003) | 0.981 (+0.005) |
| placebo: wrong key β=0.01 | 0.981 (-0.001) | 0.968 (+0.001) | 0.974 (+0.000) | 0.984 (+0.000) | 0.974 (+0.000) | 0.953 (-0.003) | 0.976 (+0.000) |
| M6 sparse NNLS | 0.986 (+0.005) | 0.979 (+0.012) | 0.986 (+0.012) | 0.984 (+0.001) | 0.972 (-0.002) | 0.926 (-0.030) | 0.982 (+0.006) |
| M2 key β=0.02 | 0.981 (+0.000) | 0.966 (-0.001) | 0.974 (-0.001) | 0.984 (+0.001) | 0.974 (+0.000) | 0.955 (-0.002) | 0.975 (-0.000) |
| M2 key β=0.04 | 0.981 (-0.001) | 0.965 (-0.002) | 0.974 (+0.000) | 0.985 (+0.002) | 0.974 (+0.001) | 0.955 (-0.002) | 0.976 (-0.000) |
| M3 vocab β=0.01 | 0.985 (+0.003) | 0.970 (+0.003) | 0.978 (+0.003) | 0.986 (+0.003) | 0.977 (+0.003) | 0.955 (-0.001) | 0.979 (+0.003) |
| M3 vocab β=0.02 | 0.985 (+0.003) | 0.970 (+0.003) | 0.979 (+0.005) | 0.987 (+0.003) | 0.981 (+0.007) | 0.952 (-0.004) | 0.980 (+0.004) |
| M3r repetition β=0.01 | 0.985 (+0.003) | 0.968 (+0.001) | 0.977 (+0.003) | 0.986 (+0.003) | 0.976 (+0.002) | 0.959 (+0.003) | 0.978 (+0.003) |
| M3r repetition β=0.02 | 0.987 (+0.006) | 0.969 (+0.002) | 0.979 (+0.005) | 0.986 (+0.003) | 0.979 (+0.006) | 0.956 (+0.000) | 0.980 (+0.004) |
| M4 section β=0.01 | 0.984 (+0.003) | 0.969 (+0.002) | 0.976 (+0.002) | 0.985 (+0.002) | 0.977 (+0.003) | 0.955 (-0.001) | 0.978 (+0.002) |
| M4 section β=0.02 | 0.984 (+0.003) | 0.972 (+0.006) | 0.979 (+0.004) | 0.987 (+0.003) | 0.979 (+0.006) | 0.955 (-0.001) | 0.980 (+0.004) |

## Layer T — ambiguous beats: top-1 (net vs M1)

| method | F1 (n=482) | F2 (n=481) | F2o (n=481) | F3 (n=385) | F4 (n=417) | F5 (n=433) | F1-F4 (n=2246) |
|---|---|---|---|---|---|---|---|
| M1 local (baseline) | 0.624 | 0.620 | 0.578 | 0.571 | 0.659 | 0.566 | 0.611 |
| M2 key β=0.01 | 0.629 (+0.004) | 0.607 (-0.012) | 0.570 (-0.008) | 0.561 (-0.010) | 0.655 (-0.005) | 0.566 (+0.000) | 0.605 (-0.006) |
| M3 vocab β=0.04 | 0.668 (+0.044) | 0.651 (+0.031) | 0.607 (+0.029) | 0.621 (+0.049) | 0.688 (+0.029) | 0.600 (+0.035) | 0.647 (+0.036) |
| M3r repetition β=0.04 | 0.687 (+0.062) | 0.672 (+0.052) | 0.628 (+0.050) | 0.652 (+0.081) | 0.710 (+0.050) | 0.607 (+0.042) | 0.669 (+0.058) |
| M4 section β=0.04 | 0.680 (+0.056) | 0.655 (+0.035) | 0.613 (+0.035) | 0.626 (+0.055) | 0.686 (+0.026) | 0.607 (+0.042) | 0.652 (+0.041) |
| M4 W=8 β=0.04 | 0.674 (+0.050) | 0.663 (+0.044) | 0.609 (+0.031) | 0.621 (+0.049) | 0.688 (+0.029) | 0.607 (+0.042) | 0.651 (+0.041) |
| M4 W=32 β=0.04 | 0.668 (+0.044) | 0.647 (+0.027) | 0.611 (+0.033) | 0.629 (+0.057) | 0.683 (+0.024) | 0.600 (+0.035) | 0.647 (+0.037) |
| M4 section key β=0.04 | 0.629 (+0.004) | 0.615 (-0.004) | 0.570 (-0.008) | 0.561 (-0.010) | 0.655 (-0.005) | 0.568 (+0.002) | 0.606 (-0.004) |
| M3 no exclusion (R0) β=0.04 | 0.666 (+0.041) | 0.644 (+0.025) | 0.607 (+0.029) | 0.608 (+0.036) | 0.688 (+0.029) | 0.600 (+0.035) | 0.643 (+0.032) |
| placebo: wrong key β=0.01 | 0.624 (+0.000) | 0.607 (-0.012) | 0.565 (-0.012) | 0.561 (-0.010) | 0.659 (+0.000) | 0.564 (-0.002) | 0.604 (-0.007) |
| M6 sparse NNLS | 0.432 (-0.193) | 0.328 (-0.291) | 0.308 (-0.270) | 0.395 (-0.177) | 0.434 (-0.225) | 0.335 (-0.231) | 0.377 (-0.234) |
| M2 key β=0.02 | 0.629 (+0.004) | 0.611 (-0.008) | 0.570 (-0.008) | 0.556 (-0.016) | 0.655 (-0.005) | 0.568 (+0.002) | 0.605 (-0.006) |
| M2 key β=0.04 | 0.629 (+0.004) | 0.615 (-0.004) | 0.570 (-0.008) | 0.556 (-0.016) | 0.655 (-0.005) | 0.568 (+0.002) | 0.606 (-0.005) |
| M3 vocab β=0.01 | 0.639 (+0.015) | 0.626 (+0.006) | 0.582 (+0.004) | 0.577 (+0.005) | 0.659 (+0.000) | 0.573 (+0.007) | 0.617 (+0.006) |
| M3 vocab β=0.02 | 0.645 (+0.021) | 0.636 (+0.017) | 0.586 (+0.008) | 0.582 (+0.010) | 0.659 (+0.000) | 0.584 (+0.018) | 0.622 (+0.012) |
| M3r repetition β=0.01 | 0.651 (+0.027) | 0.638 (+0.019) | 0.584 (+0.006) | 0.592 (+0.021) | 0.659 (+0.000) | 0.577 (+0.012) | 0.626 (+0.015) |
| M3r repetition β=0.02 | 0.658 (+0.033) | 0.644 (+0.025) | 0.586 (+0.008) | 0.603 (+0.031) | 0.659 (+0.000) | 0.584 (+0.018) | 0.630 (+0.020) |
| M4 section β=0.01 | 0.633 (+0.008) | 0.632 (+0.012) | 0.584 (+0.006) | 0.577 (+0.005) | 0.659 (+0.000) | 0.575 (+0.009) | 0.618 (+0.007) |
| M4 section β=0.02 | 0.643 (+0.019) | 0.640 (+0.021) | 0.586 (+0.008) | 0.587 (+0.016) | 0.659 (+0.000) | 0.587 (+0.021) | 0.624 (+0.013) |

## Layer T — clean beats: top-1 (net vs M1)

| method | F1 (n=1446) | F2 (n=1453) | F2o (n=1443) | F3 (n=1160) | F4 (n=1254) | F5 (n=1303) | F1-F4 (n=6756) |
|---|---|---|---|---|---|---|---|
| M1 local (baseline) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| M2 key β=0.01 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M3 vocab β=0.04 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M3r repetition β=0.04 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M4 section β=0.04 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M4 W=8 β=0.04 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M4 W=32 β=0.04 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M4 section key β=0.04 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M3 no exclusion (R0) β=0.04 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| placebo: wrong key β=0.01 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M6 sparse NNLS | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M2 key β=0.02 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M2 key β=0.04 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M3 vocab β=0.01 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M3 vocab β=0.02 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M3r repetition β=0.01 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M3r repetition β=0.02 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M4 section β=0.01 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |
| M4 section β=0.02 | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) | 1.000 (+0.000) |

## Compatibility against the truth tiers (layer S, F1–F4 pooled)

Concordance = share of differently-tiered pitch-class pairs ordered correctly (scale-free; 0.5 = chance). H by truth tier = mean H at the true chord's T1/T2/T3/T4 pitch classes. The tier table is the chord methods' own, which favours them over M5 by construction.

**ambiguous**

| method | concordance | tier MAE | H at T1 / T2 / T3 / T4 |
|---|---|---|---|
| M1 local (baseline) | 0.925 | 0.084 | 0.94 / 0.65 / 0.36 / 0.10 |
| M2 key β=0.01 | 0.926 | 0.083 | 0.94 / 0.65 / 0.36 / 0.10 |
| M3 vocab β=0.04 | 0.932 | 0.077 | 0.95 / 0.65 / 0.36 / 0.09 |
| M3r repetition β=0.04 | 0.934 | 0.075 | 0.95 / 0.65 / 0.36 / 0.09 |
| M4 section β=0.04 | 0.933 | 0.076 | 0.95 / 0.65 / 0.36 / 0.09 |
| M4 W=8 β=0.04 | 0.932 | 0.077 | 0.95 / 0.65 / 0.36 / 0.09 |
| M4 W=32 β=0.04 | 0.932 | 0.076 | 0.95 / 0.65 / 0.36 / 0.09 |
| M4 section key β=0.04 | 0.927 | 0.083 | 0.94 / 0.65 / 0.36 / 0.10 |
| M3 no exclusion (R0) β=0.04 | 0.932 | 0.077 | 0.95 / 0.65 / 0.36 / 0.09 |
| placebo: wrong key β=0.01 | 0.925 | 0.084 | 0.94 / 0.65 / 0.36 / 0.10 |
| M6 sparse NNLS | 0.912 | 0.154 | 0.83 / 0.63 / 0.39 / 0.23 |
| M5a interval (Huron) | 0.880 | 0.192 | 0.78 / 0.55 / 0.42 / 0.29 |
| M5b Tonnetz | 0.876 | 0.197 | 0.78 / 0.53 / 0.42 / 0.32 |

**clean**

| method | concordance | tier MAE | H at T1 / T2 / T3 / T4 |
|---|---|---|---|
| M1 local (baseline) | 0.994 | 0.019 | 0.99 / 0.67 / 0.32 / 0.03 |
| M2 key β=0.01 | 0.994 | 0.019 | 0.99 / 0.67 / 0.32 / 0.03 |
| M3 vocab β=0.04 | 0.996 | 0.017 | 0.99 / 0.67 / 0.32 / 0.03 |
| M3r repetition β=0.04 | 0.996 | 0.016 | 0.99 / 0.67 / 0.32 / 0.02 |
| M4 section β=0.04 | 0.996 | 0.017 | 0.99 / 0.67 / 0.32 / 0.03 |
| M4 W=8 β=0.04 | 0.996 | 0.017 | 0.99 / 0.67 / 0.32 / 0.03 |
| M4 W=32 β=0.04 | 0.996 | 0.017 | 0.99 / 0.67 / 0.32 / 0.03 |
| M4 section key β=0.04 | 0.994 | 0.019 | 0.99 / 0.67 / 0.32 / 0.03 |
| M3 no exclusion (R0) β=0.04 | 0.996 | 0.017 | 0.99 / 0.67 / 0.32 / 0.03 |
| placebo: wrong key β=0.01 | 0.994 | 0.019 | 0.99 / 0.67 / 0.32 / 0.03 |
| M6 sparse NNLS | 0.990 | 0.065 | 0.94 / 0.68 / 0.33 / 0.09 |
| M5a interval (Huron) | 0.932 | 0.139 | 0.87 / 0.56 / 0.36 / 0.24 |
| M5b Tonnetz | 0.910 | 0.156 | 0.88 / 0.53 / 0.36 / 0.27 |

## Diatonic bias (layer S, F1–F4 pooled, ambiguous beats)

Fixes and harms relative to M1, split by whether the truth chord is diatonic to its section key.

| method | fix diatonic (n=2033) | harm diatonic | fix non-diatonic (n=213) | harm non-diatonic |
|---|---|---|---|---|
| M2 key β=0.01 | 0.003 | 0.001 | 0.000 | 0.005 |
| M3 vocab β=0.04 | 0.047 | 0.004 | 0.019 | 0.000 |
| M3r repetition β=0.04 | 0.060 | 0.001 | 0.038 | 0.000 |
| M4 section β=0.04 | 0.046 | 0.004 | 0.028 | 0.000 |
| M4 W=8 β=0.04 | 0.040 | 0.006 | 0.028 | 0.000 |
| M4 W=32 β=0.04 | 0.045 | 0.004 | 0.019 | 0.000 |
| M4 section key β=0.04 | 0.009 | 0.002 | 0.005 | 0.005 |
| M3 no exclusion (R0) β=0.04 | 0.045 | 0.004 | 0.019 | 0.000 |
| placebo: wrong key β=0.01 | 0.004 | 0.002 | 0.005 | 0.005 |
| M6 sparse NNLS | 0.028 | 0.252 | 0.009 | 0.244 |
| M2 key β=0.02 | 0.007 | 0.001 | 0.000 | 0.005 |
| M2 key β=0.04 | 0.009 | 0.003 | 0.005 | 0.005 |
| M3 vocab β=0.01 | 0.017 | 0.001 | 0.019 | 0.000 |
| M3 vocab β=0.02 | 0.030 | 0.001 | 0.019 | 0.000 |
| M3r repetition β=0.01 | 0.023 | 0.000 | 0.028 | 0.000 |
| M3r repetition β=0.02 | 0.036 | 0.000 | 0.028 | 0.000 |
| M4 section β=0.01 | 0.018 | 0.000 | 0.023 | 0.000 |
| M4 section β=0.02 | 0.031 | 0.003 | 0.023 | 0.000 |

## Song-level net fix on ambiguous beats (layer S, F1–F4; song-cluster bootstrap 95% CI)

| method | mean net fix [95% CI] |
|---|---|
| M2 key β=0.01 | +0.0007 [-0.0022, +0.0039] |
| M2 key β=0.02 | +0.0043 [+0.0005, +0.0082] |
| M2 key β=0.04 | +0.0050 [+0.0004, +0.0098] |
| placebo: wrong key β=0.01 | +0.0015 [-0.0020, +0.0051] |
| placebo: wrong key β=0.02 | +0.0036 [-0.0008, +0.0082] |
| placebo: wrong key β=0.04 | +0.0038 [-0.0014, +0.0092] |
| M6 sparse NNLS | -0.2238 [-0.2452, -0.2020] |
| M4 section β=0.01 | +0.0182 [+0.0126, +0.0243] |
| M4 section β=0.02 | +0.0286 [+0.0219, +0.0357] |
| M4 section β=0.04 | +0.0415 [+0.0324, +0.0508] |
| M4 W=32 β=0.01 | +0.0161 [+0.0106, +0.0220] |
| M4 W=32 β=0.02 | +0.0264 [+0.0195, +0.0338] |
| M4 W=32 β=0.04 | +0.0394 [+0.0299, +0.0495] |
| M4 W=8 β=0.01 | +0.0145 [+0.0096, +0.0199] |
| M4 W=8 β=0.02 | +0.0208 [+0.0141, +0.0282] |
| M4 W=8 β=0.04 | +0.0341 [+0.0257, +0.0430] |
| M4 section key β=0.01 | +0.0018 [-0.0007, +0.0046] |
| M4 section key β=0.02 | +0.0041 [+0.0005, +0.0079] |
| M4 section key β=0.04 | +0.0060 [+0.0017, +0.0105] |
| M3 vocab β=0.01 | +0.0160 [+0.0107, +0.0217] |
| M3 vocab β=0.02 | +0.0277 [+0.0211, +0.0347] |
| M3 vocab β=0.04 | +0.0414 [+0.0318, +0.0513] |
| M3 no exclusion (R0) β=0.01 | +0.0166 [+0.0115, +0.0220] |
| M3 no exclusion (R0) β=0.02 | +0.0258 [+0.0197, +0.0324] |
| M3 no exclusion (R0) β=0.04 | +0.0402 [+0.0306, +0.0500] |
| M3r repetition β=0.01 | +0.0232 [+0.0172, +0.0298] |
| M3r repetition β=0.02 | +0.0352 [+0.0276, +0.0434] |
| M3r repetition β=0.04 | +0.0574 [+0.0467, +0.0685] |

## Noise beats (F5; truth = no chord)

Layer S: 193 beats; local status shares CHORD 0.585, LOW_EVIDENCE 0.000, INSUFFICIENT 0.415

| method | entropy (bits) | top mass | share top mass ≥ 0.9 | key-likeness |
|---|---|---|---|---|
| M1 local (baseline) | 0.18 | 0.867 | 0.409 | 0.703 |
| M2 key β=0.01 | 0.18 | 0.867 | 0.409 | 0.703 |
| M3 vocab β=0.04 | 0.18 | 0.876 | 0.409 | 0.706 |
| M3r repetition β=0.04 | 0.18 | 0.876 | 0.409 | 0.705 |
| M4 section β=0.04 | 0.18 | 0.877 | 0.409 | 0.705 |
| M4 W=8 β=0.04 | 0.18 | 0.875 | 0.409 | 0.705 |
| M4 W=32 β=0.04 | 0.18 | 0.875 | 0.409 | 0.705 |
| M4 section key β=0.04 | 0.18 | 0.868 | 0.409 | 0.704 |
| M3 no exclusion (R0) β=0.04 | 0.18 | 0.877 | 0.409 | 0.706 |
| placebo: wrong key β=0.01 | 0.18 | 0.868 | 0.409 | 0.703 |
| M6 sparse NNLS | 3.17 | 0.043 | 0.000 | 0.678 |
| M5a interval (Huron) | — | — | — | — |
| M5b Tonnetz | — | — | — | — |

Layer T: 193 beats; local status shares CHORD 0.036, LOW_EVIDENCE 0.000, INSUFFICIENT 0.964

| method | entropy (bits) | top mass | share top mass ≥ 0.9 | key-likeness |
|---|---|---|---|---|
| M1 local (baseline) | 0.00 | 1.000 | 0.036 | -0.231 |
| M2 key β=0.01 | 0.00 | 1.000 | 0.036 | -0.231 |
| M3 vocab β=0.04 | 0.00 | 1.000 | 0.036 | -0.231 |
| M3r repetition β=0.04 | 0.00 | 1.000 | 0.036 | -0.231 |
| M4 section β=0.04 | 0.00 | 1.000 | 0.036 | -0.231 |
| M4 W=8 β=0.04 | 0.00 | 1.000 | 0.036 | -0.231 |
| M4 W=32 β=0.04 | 0.00 | 1.000 | 0.036 | -0.231 |
| M4 section key β=0.04 | 0.00 | 1.000 | 0.036 | -0.231 |
| M3 no exclusion (R0) β=0.04 | 0.00 | 1.000 | 0.036 | -0.231 |
| placebo: wrong key β=0.01 | 0.00 | 1.000 | 0.036 | -0.231 |
| M6 sparse NNLS | 0.20 | 0.026 | 0.000 | -0.130 |
| M5a interval (Huron) | — | — | — | — |
| M5b Tonnetz | — | — | — | — |

## Explicit cases

### Layer T

**G1_recurring_bVII** — target beats 16; local status {'CHORD': 64, 'LOW_EVIDENCE': 1, 'INSUFFICIENT': 0}
- local accuracy on target beats: 1.000
- retention pass: 29/29 methods

**G2_single_Fm** — target beats 2; local status {'CHORD': 64, 'LOW_EVIDENCE': 1, 'INSUFFICIENT': 0}
- local accuracy on target beats: 1.000
- retention pass: 29/29 methods

**G3_F_as_AC_dyad** — target beats 2; local status {'CHORD': 62, 'LOW_EVIDENCE': 3, 'INSUFFICIENT': 0}
- truth F; local status ['LOW_EVIDENCE', 'LOW_EVIDENCE']; local margin [0.0605, 0.0605]
- top chords: M1 local (baseline): Am, Am; M6 sparse NNLS: Am, Am; M2 key β=0.01: Am, Am; M2 key β=0.02: Am, Am; M2 key β=0.04: Am, Am; M3 vocab β=0.01: Am, Am; M3 vocab β=0.02: Am, Am; M3 vocab β=0.04: Am, Am; M3r repetition β=0.01: Am, Am; M3r repetition β=0.02: Am, Am; M3r repetition β=0.04: Am, Am; M4 section β=0.01: Am, Am; M4 section β=0.02: Am, Am; M4 section β=0.04: Am, Am; M4 section key β=0.01: Am, Am; M4 section key β=0.02: Am, Am; M4 section key β=0.04: Am, Am
- requirement: {'vocab_rep_b0.01': False, 'vocab_rep_b0.02': False, 'vocab_rep_b0.04': False}

**G4_C_as_CG_dyad** — target beats 2; local status {'CHORD': 64, 'LOW_EVIDENCE': 1, 'INSUFFICIENT': 0}
- truth C; local status ['CHORD', 'CHORD']; local margin [0.126, 0.126]
- top chords: M1 local (baseline): C5, C5; M6 sparse NNLS: C5, C5; M2 key β=0.01: C5, C5; M2 key β=0.02: C5, C5; M2 key β=0.04: C5, C5; M3 vocab β=0.01: C5, C5; M3 vocab β=0.02: C5, C5; M3 vocab β=0.04: C5, C5; M3r repetition β=0.01: C5, C5; M3r repetition β=0.02: C5, C5; M3r repetition β=0.04: C5, C5; M4 section β=0.01: C5, C5; M4 section β=0.02: C5, C5; M4 section β=0.04: C5, C5; M4 section key β=0.01: C5, C5; M4 section key β=0.02: C5, C5; M4 section key β=0.04: C5, C5

**G5_modulation_Fsm_dyad** — target beats 2; local status {'CHORD': 62, 'LOW_EVIDENCE': 3, 'INSUFFICIENT': 0}
- truth F#m; local status ['LOW_EVIDENCE', 'LOW_EVIDENCE']; local margin [0.0586, 0.0586]
- top chords: M1 local (baseline): A, A; M6 sparse NNLS: A, A; M2 key β=0.01: A, A; M2 key β=0.02: A, A; M2 key β=0.04: A, A; M3 vocab β=0.01: A, A; M3 vocab β=0.02: A, A; M3 vocab β=0.04: A, A; M3r repetition β=0.01: A, A; M3r repetition β=0.02: A, A; M3r repetition β=0.04: A, A; M4 section β=0.01: A, A; M4 section β=0.02: A, A; M4 section β=0.04: A, A; M4 section key β=0.01: A, A; M4 section key β=0.02: A, A; M4 section key β=0.04: A, A
- requirement: {'b0.01': True, 'b0.02': True, 'b0.04': True}

**G6_noise_beats** — target beats 2; local status {'CHORD': 62, 'LOW_EVIDENCE': 1, 'INSUFFICIENT': 2}
- truth noise; local status ['INSUFFICIENT', 'INSUFFICIENT']; local margin [0.0188, 0.0675]
- top chords: M1 local (baseline): abstain, abstain; M6 sparse NNLS: abstain, abstain; M2 key β=0.01: abstain, abstain; M2 key β=0.02: abstain, abstain; M2 key β=0.04: abstain, abstain; M3 vocab β=0.01: abstain, abstain; M3 vocab β=0.02: abstain, abstain; M3 vocab β=0.04: abstain, abstain; M3r repetition β=0.01: abstain, abstain; M3r repetition β=0.02: abstain, abstain; M3r repetition β=0.04: abstain, abstain; M4 section β=0.01: abstain, abstain; M4 section β=0.02: abstain, abstain; M4 section β=0.04: abstain, abstain; M4 section key β=0.01: abstain, abstain; M4 section key β=0.02: abstain, abstain; M4 section key β=0.04: abstain, abstain
- requirement: {'local': True, 'key_b0.01': True, 'key_b0.02': True, 'key_b0.04': True, 'vocab_b0.01': True, 'vocab_b0.02': True, 'vocab_b0.04': True, 'vocab_rep_b0.01': True, 'vocab_rep_b0.02': True, 'vocab_rep_b0.04': True, 'section_b0.01': True, 'section_b0.02': True, 'section_b0.04': True, 'section_W8_b0.01': True, 'section_W8_b0.02': True, 'section_W8_b0.04': True, 'section_W32_b0.01': True, 'section_W32_b0.02': True, 'section_W32_b0.04': True, 'section_key_b0.01': True, 'section_key_b0.02': True, 'section_key_b0.04': True, 'vocab_R0_b0.01': True, 'vocab_R0_b0.02': True, 'vocab_R0_b0.04': True, 'key_shift_b0.01': True, 'key_shift_b0.02': True, 'key_shift_b0.04': True, 'nnls': True}
- top mass: M1 local (baseline) [None, None]; M2 key β=0.01 [None, None]; M3 vocab β=0.04 [None, None]; M3r repetition β=0.04 [None, None]; M4 section β=0.04 [None, None]
- key-likeness: M1 local (baseline) [None, None]; M2 key β=0.01 [None, None]; M3 vocab β=0.04 [None, None]; M3r repetition β=0.04 [None, None]; M4 section β=0.04 [None, None]

**G7_blues_C** — target beats 80; local status {'CHORD': 96, 'LOW_EVIDENCE': 1, 'INSUFFICIENT': 0}
- local accuracy on target beats: 1.000
- retention pass: 29/29 methods

### Layer S

**G1_recurring_bVII** — target beats 16; local status {'CHORD': 64, 'LOW_EVIDENCE': 0, 'INSUFFICIENT': 0}
- local accuracy on target beats: 1.000
- retention pass: 29/29 methods

**G2_single_Fm** — target beats 2; local status {'CHORD': 63, 'LOW_EVIDENCE': 1, 'INSUFFICIENT': 0}
- local accuracy on target beats: 1.000
- retention pass: 29/29 methods

**G3_F_as_AC_dyad** — target beats 2; local status {'CHORD': 63, 'LOW_EVIDENCE': 1, 'INSUFFICIENT': 0}
- truth F; local status ['CHORD', 'LOW_EVIDENCE']; local margin [0.1615, 0.0717]
- top chords: M1 local (baseline): Am, Am; M6 sparse NNLS: Am, Am; M2 key β=0.01: Am, Am; M2 key β=0.02: Am, Am; M2 key β=0.04: Am, Am; M3 vocab β=0.01: Am, Am; M3 vocab β=0.02: Am, Am; M3 vocab β=0.04: Am, Am; M3r repetition β=0.01: Am, Am; M3r repetition β=0.02: Am, Am; M3r repetition β=0.04: Am, Am; M4 section β=0.01: Am, Am; M4 section β=0.02: Am, Am; M4 section β=0.04: Am, Am; M4 section key β=0.01: Am, Am; M4 section key β=0.02: Am, Am; M4 section key β=0.04: Am, Am
- requirement: {'vocab_rep_b0.01': False, 'vocab_rep_b0.02': False, 'vocab_rep_b0.04': False}

**G4_C_as_CG_dyad** — target beats 2; local status {'CHORD': 64, 'LOW_EVIDENCE': 0, 'INSUFFICIENT': 0}
- truth C; local status ['CHORD', 'CHORD']; local margin [0.0379, 0.1308]
- top chords: M1 local (baseline): C5, C5; M6 sparse NNLS: C5, C5; M2 key β=0.01: C5, C5; M2 key β=0.02: C5, C5; M2 key β=0.04: C5, C5; M3 vocab β=0.01: C5, C5; M3 vocab β=0.02: C5, C5; M3 vocab β=0.04: C5, C5; M3r repetition β=0.01: C5, C5; M3r repetition β=0.02: C5, C5; M3r repetition β=0.04: C5, C5; M4 section β=0.01: C5, C5; M4 section β=0.02: C5, C5; M4 section β=0.04: C5, C5; M4 section key β=0.01: C5, C5; M4 section key β=0.02: C5, C5; M4 section key β=0.04: C5, C5

**G5_modulation_Fsm_dyad** — target beats 2; local status {'CHORD': 62, 'LOW_EVIDENCE': 2, 'INSUFFICIENT': 0}
- truth F#m; local status ['LOW_EVIDENCE', 'LOW_EVIDENCE']; local margin [0.0595, 0.0086]
- top chords: M1 local (baseline): F#m, F#m; M6 sparse NNLS: C#5, C#5; M2 key β=0.01: F#m, F#m; M2 key β=0.02: F#m, F#m; M2 key β=0.04: F#m, F#m; M3 vocab β=0.01: F#m, F#m; M3 vocab β=0.02: F#m, F#m; M3 vocab β=0.04: F#m, F#m; M3r repetition β=0.01: F#m, F#m; M3r repetition β=0.02: F#m, F#m; M3r repetition β=0.04: F#m, F#m; M4 section β=0.01: F#m, F#m; M4 section β=0.02: F#m, F#m; M4 section β=0.04: F#m, A; M4 section key β=0.01: F#m, F#m; M4 section key β=0.02: F#m, F#m; M4 section key β=0.04: F#m, F#m
- requirement: {'b0.01': True, 'b0.02': True, 'b0.04': False}

**G6_noise_beats** — target beats 2; local status {'CHORD': 63, 'LOW_EVIDENCE': 1, 'INSUFFICIENT': 0}
- truth noise; local status ['CHORD', 'CHORD']; local margin [0.0401, 0.1042]
- top chords: M1 local (baseline): C, F; M6 sparse NNLS: Am7, Bm7b5; M2 key β=0.01: C, F; M2 key β=0.02: C, F; M2 key β=0.04: C, F; M3 vocab β=0.01: C, F; M3 vocab β=0.02: C, F; M3 vocab β=0.04: C, F; M3r repetition β=0.01: C, F; M3r repetition β=0.02: C, F; M3r repetition β=0.04: C, F; M4 section β=0.01: C, F; M4 section β=0.02: C, F; M4 section β=0.04: C, F; M4 section key β=0.01: C, F; M4 section key β=0.02: C, F; M4 section key β=0.04: C, F
- requirement: {'local': False, 'key_b0.01': False, 'key_b0.02': False, 'key_b0.04': False, 'vocab_b0.01': False, 'vocab_b0.02': False, 'vocab_b0.04': False, 'vocab_rep_b0.01': False, 'vocab_rep_b0.02': False, 'vocab_rep_b0.04': False, 'section_b0.01': False, 'section_b0.02': False, 'section_b0.04': False, 'section_W8_b0.01': False, 'section_W8_b0.02': False, 'section_W8_b0.04': False, 'section_W32_b0.01': False, 'section_W32_b0.02': False, 'section_W32_b0.04': False, 'section_key_b0.01': False, 'section_key_b0.02': False, 'section_key_b0.04': False, 'vocab_R0_b0.01': False, 'vocab_R0_b0.02': False, 'vocab_R0_b0.04': False, 'key_shift_b0.01': False, 'key_shift_b0.02': False, 'key_shift_b0.04': False, 'nnls': False}
- top mass: M1 local (baseline) [1.0, 1.0]; M2 key β=0.01 [1.0, 1.0]; M3 vocab β=0.04 [1.0, 1.0]; M3r repetition β=0.04 [1.0, 1.0]; M4 section β=0.04 [1.0, 1.0]
- key-likeness: M1 local (baseline) [0.939, 0.646]; M2 key β=0.01 [0.939, 0.646]; M3 vocab β=0.04 [0.939, 0.646]; M3r repetition β=0.04 [0.939, 0.646]; M4 section β=0.04 [0.939, 0.646]

**G7_blues_C** — target beats 80; local status {'CHORD': 96, 'LOW_EVIDENCE': 0, 'INSUFFICIENT': 0}
- local accuracy on target beats: 1.000
- retention pass: 29/29 methods

## Experiment 3 battery (17 checks per layer; imported unmodified)

M1 vs experiment 3's Dchord_Bfb inside the battery: max |ΔH| = 4.44e-16, abstention mismatches 0.

| method | T | S | failed cases |
|---|---|---|---|
| M1 local (baseline) | 15/17 | 15/17 | S6, S9, T6, T9 |
| M6 sparse NNLS | 14/17 | 14/17 | S6, S7, S9, T6, T8, T9 |
| M5a interval (Huron) | 10/17 | 11/17 | S1, S15, S17, S2, S3, S9, T1, T15, T17, T2, T3, T8, T9 |
| M5b Tonnetz | 11/17 | 11/17 | S1, S15, S17, S2, S3, S9, T1, T15, T17, T2, T3, T9 |
| M2 key β=0.01 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M2 key β=0.02 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M2 key β=0.04 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M3 vocab β=0.01 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M3 vocab β=0.02 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M3 vocab β=0.04 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M3r repetition β=0.01 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M3r repetition β=0.02 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M3r repetition β=0.04 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M4 section β=0.01 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M4 section β=0.02 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M4 section β=0.04 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M4 W=8 β=0.01 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M4 W=8 β=0.02 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M4 W=8 β=0.04 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M4 W=32 β=0.01 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M4 W=32 β=0.02 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M4 W=32 β=0.04 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M4 section key β=0.01 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M4 section key β=0.02 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M4 section key β=0.04 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M3 no exclusion (R0) β=0.01 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M3 no exclusion (R0) β=0.02 | 15/17 | 15/17 | S6, S9, T6, T9 |
| M3 no exclusion (R0) β=0.04 | 15/17 | 15/17 | S6, S9, T6, T9 |
| placebo: wrong key β=0.01 | 15/17 | 15/17 | S6, S9, T6, T9 |
| placebo: wrong key β=0.02 | 15/17 | 15/17 | S6, S9, T6, T9 |
| placebo: wrong key β=0.04 | 15/17 | 15/17 | S6, S9, T6, T9 |
| Dchord_Bfb_ref | 15/17 | 15/17 | S6, S9, T6, T9 |

