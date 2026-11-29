# Alignment audit (generated)

Tabs were aligned to our recordings using **only** the saved vocal CREPE track against each tab's melody (no instrumental chroma). Acceptance (pre-registered): best transposition 0; score ≥ 0.3; peak ≥ 1.5× any offset ≥ 0.5 s away; half-tab offsets within 0.15 s. Offset search range from durations only (± 3.0 s pad).

75 tabs considered, **27 accepted** in 15 songs. Output: `data/experiment_archives/axis1_real_chord_validation/hooktheory_aligned.csv` (403 chord rows, SHA-256 `e394444a12dc8d14…`).

| song | tab | alignment | melody match | best transp. | δ* (s) | peak ratio | drift (s) | tab beat (s) | our beat (s) | decision |
|---|---|---|---|---|---|---|---|---|---|---|
| ariana_grande_into_you_official_video | DpgvlXkkoad | refined | 0.115 | 10 | 0.22 | 1.51 | 0.00 | 0.560 | 0.557 | failed a_transposition_zero_best, b_score_ge_0.30 |
| ariana_grande_into_you_official_video | QLgnMbPym-V | user | 0.611 | 0 | 0.22 | 1.51 | 0.00 | 0.555 | 0.557 | **accepted** |
| ariana_grande_into_you_official_video | Rzoj-OajxDe | user | 0.568 | 0 | 0.22 | 1.51 | 0.10 | 0.557 | 0.557 | **accepted** |
| ariana_grande_into_you_official_video | ZOxVPGVymdq | user | 0.231 | 0 | 0.22 | 1.51 | 0.02 | 0.612 | 0.557 | failed b_score_ge_0.30 |
| demi_lovato_stone_cold_audio_only | WeglazvaxrY | user | 0.422 | 0 | 0.19 | 1.99 | 0.18 | 0.429 | 0.418 | failed d_drift_le_0.15s |
| demi_lovato_stone_cold_audio_only | bWgMBGrExlX | user | 0.491 | 0 | 0.19 | 1.99 | 0.12 | 0.437 | 0.418 | **accepted** |
| i_have_nothing | VMgJRZXagqK | user | 0.445 | 0 | -0.13 | 1.61 | 0.40 | 0.404 | 0.395 | failed d_drift_le_0.15s |
| i_have_nothing | Wegldd_vgrY | user | 0.521 | 0 | -0.13 | 1.61 | 0.08 | 0.389 | 0.395 | **accepted** |
| you_raise_me_up | ROmNwGrngNw | refined | 0.530 | 0 | 0.00 | 1.43 | 0.10 | 1.020 | 1.022 | failed c_peak_distinct_ge_1.5 |
| billiejean_mj_full_song | WeglMwYvxrY | refined | 0.228 | 0 | -1.13 | 2.51 | 0.12 | 0.510 | 0.511 | failed b_score_ge_0.30 |
| billiejean_mj_full_song | YAg-Z-jaxle | refined | 0.000 | 1 | -1.13 | 2.51 | 0.00 | 0.515 | 0.511 | failed a_transposition_zero_best, b_score_ge_0.30 |
| billiejean_mj_full_song | ZbgOYNLkonY | refined | 0.367 | 0 | -1.13 | 2.51 | 0.02 | 0.510 | 0.511 | **accepted** |
| billiejean_mj_full_song | yvgP_-LYmYq | refined | 0.201 | 0 | -1.13 | 2.51 | 0.04 | 0.510 | 0.511 | failed b_score_ge_0.30 |
| black_beatles | VMgJBJyAgqK | refined | 0.291 | 0 | 0.00 | 1.07 | 0.06 | 0.410 | 0.418 | failed b_score_ge_0.30, c_peak_distinct_ge_1.5 |
| black_beatles | zngRqlYAmJj | refined | 0.157 | 0 | 0.00 | 1.07 | 0.14 | 0.410 | 0.418 | failed b_score_ge_0.30, c_peak_distinct_ge_1.5 |
| gotye_somebody_that_i_used_to_know_2015_remaster | AaoGBAZPxeQ | refined | 0.723 | 0 | -0.02 | 1.88 | 0.00 | 0.470 | 0.464 | **accepted** |
| gotye_somebody_that_i_used_to_know_2015_remaster | dPoDjkaRgnM | refined | 0.024 | 0 | -0.02 | 1.88 | 0.08 | 0.470 | 0.464 | failed b_score_ge_0.30 |
| gotye_somebody_that_i_used_to_know_2015_remaster | nJmBjZEWmAV | refined | 0.591 | 0 | -0.02 | 1.88 | 0.04 | 0.460 | 0.464 | **accepted** |
| gotye_somebody_that_i_used_to_know_2015_remaster | nZgWJaBQmry | refined | 0.656 | 0 | -0.02 | 1.88 | 0.18 | 0.465 | 0.464 | failed d_drift_le_0.15s |
| gotye_somebody_that_i_used_to_know_2015_remaster | veoYZRAVmdn | refined | 0.847 | 0 | -0.02 | 1.88 | 0.06 | 0.470 | 0.464 | **accepted** |
| kelly_clarkson_because_of_you_audio | KexEMJQex_B | refined | 0.615 | 0 | -2.68 | 1.23 | 0.02 | 0.860 | 0.859 | failed c_peak_distinct_ge_1.5 |
| kelly_clarkson_because_of_you_audio | WeglkDG-mrY | refined | 0.586 | 0 | -2.68 | 1.23 | 0.02 | 0.860 | 0.859 | failed c_peak_distinct_ge_1.5 |
| kelly_clarkson_because_of_you_audio | bWgMMyNlglX | refined | 0.150 | 0 | -2.68 | 1.23 | 0.26 | 0.860 | 0.859 | failed b_score_ge_0.30, c_peak_distinct_ge_1.5, d_drift_le_0.15s |
| kelly_clarkson_because_of_you_audio | jDgXzJqdoKl | user | 0.108 | 0 | -2.68 | 1.23 | 0.54 | 0.849 | 0.859 | failed b_score_ge_0.30, c_peak_distinct_ge_1.5, d_drift_le_0.15s |
| kacey_musgraves_rainbow_official_audio | nvgyPZDRmkA | refined | 0.615 | 0 | -0.08 | 1.54 | 0.04 | 0.920 | 0.464 | **accepted** |
| mariah_carey_all_i_want_for_christmas_is_you | AaoGBwDAxeQ | refined | 0.407 | 0 | 0.19 | 2.46 | 0.08 | 0.400 | 0.789 | **accepted** |
| mariah_carey_all_i_want_for_christmas_is_you | Wegl_MDamrY | refined | 0.507 | 0 | 0.19 | 2.46 | 0.06 | 0.400 | 0.789 | **accepted** |
| mariah_carey_all_i_want_for_christmas_is_you | ZbgORDXQmnY | refined | 0.099 | 0 | 0.19 | 2.46 | 0.32 | 0.830 | 0.789 | failed b_score_ge_0.30, d_drift_le_0.15s |
| mariah_carey_all_i_want_for_christmas_is_you | nZgWJAZQmry | refined | 0.391 | 0 | 0.19 | 2.46 | 0.02 | 0.400 | 0.789 | **accepted** |
| paramore_the_only_exception_audio | AaoGwXLRoeQ | user | 0.690 | 0 | 0.15 | 2.31 | 0.08 | 0.441 | 0.441 | **accepted** |
| paramore_the_only_exception_audio | VMgJWvbaxqK | user | 0.663 | 0 | 0.15 | 2.31 | 0.02 | 0.435 | 0.441 | **accepted** |
| paramore_the_only_exception_audio | _Ngbb_MXgQA | user | 0.000 | 7 | 0.15 | 2.31 | 0.70 | 0.435 | 0.441 | failed a_transposition_zero_best, b_score_ge_0.30, d_drift_le_0.15s |
| paramore_the_only_exception_audio | yvmr_XyagOW | user | 0.729 | 0 | 0.15 | 2.31 | 0.04 | 0.435 | 0.441 | **accepted** |
| miley_cyrus_party_in_the_u_s_a_audio | -kwxAK-AmKG | refined | 0.013 | 2 | 1.53 | 2.03 | 0.26 | 0.630 | 0.627 | failed a_transposition_zero_best, b_score_ge_0.30, d_drift_le_0.15s |
| miley_cyrus_party_in_the_u_s_a_audio | _NgbezjDmQA | refined | 0.595 | 0 | 1.53 | 2.03 | 0.00 | 0.625 | 0.627 | **accepted** |
| miley_cyrus_party_in_the_u_s_a_audio | yvmrqMyloOW | refined | 0.547 | 0 | 1.53 | 2.03 | 0.02 | 0.625 | 0.627 | **accepted** |
| ne_yo_so_sick | KyvmrlVvxOW | refined | 0.490 | 0 | -2.37 | 1.62 | 0.02 | 0.630 | 0.627 | **accepted** |
| norah_jones_don_t_know_why | EzngRpKAoJj | — | — | — | — | — | — | — | — | no melody (cannot align without chroma) |
| norah_jones_don_t_know_why | EzngRqJEmJj | refined | 0.088 | 0 | 0.41 | 1.49 | 0.34 | 0.680 | 0.673 | failed b_score_ge_0.30, c_peak_distinct_ge_1.5, d_drift_le_0.15s |
| norah_jones_don_t_know_why | yvgPONQKmYq | refined | 0.404 | 0 | 0.41 | 1.49 | 0.00 | 0.680 | 0.673 | failed c_peak_distinct_ge_1.5 |
| norah_jones_don_t_know_why | yvmrVMwdmOW | refined | 0.741 | 0 | 0.41 | 1.49 | 0.04 | 0.680 | 0.673 | failed c_peak_distinct_ge_1.5 |
| one_dance_drake_full_song | nLgadDZZmYp | refined | 0.656 | 0 | 0.16 | 2.59 | 0.08 | 0.580 | 0.441 | **accepted** |
| jeff_buckley_hallelujah | kwxAyadXxKG | user | 0.689 | 0 | 0.35 | 1.39 | 0.04 | 0.292 | 0.325 | failed c_peak_distinct_ge_1.5 |
| jeff_buckley_hallelujah | nvgyJJbrxkA | user | 0.537 | 0 | 0.35 | 1.39 | 0.24 | 0.293 | 0.325 | failed c_peak_distinct_ge_1.5, d_drift_le_0.15s |
| love_of_my_life | JNgqJqGrxrz | — | — | — | — | — | — | — | — | no YouTube alignment |
| love_of_my_life | YAg-_jODole | — | — | — | — | — | — | — | — | no harmony |
| justin_bieber_baby_ft_ludacris | eWxLEnMMoaK | user | 0.670 | 0 | 0.73 | 1.81 | 0.00 | 0.460 | 0.464 | **accepted** |
| if_i_ain_t_got_you_alicia_keys_hq_audio | RzojBPpLoDe | — | — | — | — | — | — | — | — | no melody (cannot align without chroma) |
| if_i_ain_t_got_you_alicia_keys_hq_audio | YAg-GrOwole | — | — | — | — | — | — | — | — | no melody (cannot align without chroma) |
| if_i_ain_t_got_you_alicia_keys_hq_audio | ZwxKGPDjxed | — | — | — | — | — | — | — | — | no melody (cannot align without chroma) |
| adele_hello | RzojXakNgDe | refined | 0.420 | 0 | -74.27 | 1.16 | 0.00 | 0.760 | 0.766 | failed c_peak_distinct_ge_1.5 |
| adele_hello | ZwxKnBRZged | refined | 0.351 | 0 | -74.27 | 1.16 | 0.00 | 0.760 | 0.766 | failed c_peak_distinct_ge_1.5 |
| adele_hello | veoYBMEzmdn | refined | 0.314 | 0 | -74.27 | 1.16 | 0.08 | 0.755 | 0.766 | failed c_peak_distinct_ge_1.5 |
| adele_hello | veoYONXGgdn | refined | 0.413 | 0 | -74.27 | 1.16 | 0.04 | 0.760 | 0.766 | failed c_peak_distinct_ge_1.5 |
| bruno_mars_when_i_was_your_man_audio | YAg-LzBKmle | refined | 0.547 | 0 | -16.33 | 1.85 | 0.02 | 0.820 | 0.395 | **accepted** |
| bruno_mars_when_i_was_your_man_audio | veoYqvzjodn | refined | 0.588 | 0 | -16.33 | 1.85 | 0.00 | 0.820 | 0.395 | **accepted** |
| bruno_mars_when_i_was_your_man_audio | yvmrXPwaxOW | refined | 0.767 | 0 | -16.33 | 1.85 | 0.10 | 0.820 | 0.395 | **accepted** |
| christina_aguilera_hurt_audio | QLgnMlvBm-V | refined | 0.477 | 0 | -25.78 | 1.81 | 0.02 | 0.820 | 0.395 | **accepted** |
| christina_aguilera_hurt_audio | ZbgOqWakonY | refined | 0.557 | 0 | -25.78 | 1.81 | 0.00 | 0.810 | 0.395 | **accepted** |
| christina_aguilera_hurt_audio | eWxLqdqKoaK | refined | 0.165 | 0 | -25.78 | 1.81 | 0.04 | 0.845 | 0.395 | failed b_score_ge_0.30 |
| christina_aguilera_hurt_audio | qveoYMJkodn | refined | 0.539 | 0 | -25.78 | 1.81 | 0.16 | 0.820 | 0.395 | failed d_drift_le_0.15s |
| lady_gaga_million_reasons_official_audio | KexEGv-Vm_B | refined | 0.023 | 9 | -49.89 | 1.22 | 0.92 | 0.468 | 0.697 | failed a_transposition_zero_best, b_score_ge_0.30, c_peak_distinct_ge_1.5, d_drift_le_0.15s |
| lady_gaga_million_reasons_official_audio | VMgJqvBEmqK | refined | 0.268 | 0 | -49.89 | 1.22 | 0.50 | 0.920 | 0.697 | failed b_score_ge_0.30, c_peak_distinct_ge_1.5, d_drift_le_0.15s |
| lady_gaga_million_reasons_official_audio | d_gwWObKgGV | refined | 0.650 | 0 | -49.89 | 1.22 | 0.02 | 0.920 | 0.697 | failed c_peak_distinct_ge_1.5 |
| lady_gaga_million_reasons_official_audio | yvmrlWYzxOW | refined | 0.630 | 0 | -49.89 | 1.22 | 0.00 | 0.920 | 0.697 | failed c_peak_distinct_ge_1.5 |
| don_t | yvgPnYOjoYq | refined | 0.034 | 1 | 2.73 | 1.03 | 0.08 | 0.630 | 0.929 | failed a_transposition_zero_best, b_score_ge_0.30, c_peak_distinct_ge_1.5 |
| the_weeknd_starboy_audio_ft_daft_punk | VMgJRkGagqK | refined | 0.644 | 0 | -41.08 | 1.46 | 0.02 | 0.640 | 0.488 | failed c_peak_distinct_ge_1.5 |
| luis_fonsi_despacito_lyrics_lyric_video_ft_daddy_yankee | nvgyMVNRgkA | user | 0.124 | 0 | -6.84 | 1.02 | 0.50 | 0.440 | 0.673 | failed b_score_ge_0.30, c_peak_distinct_ge_1.5, d_drift_le_0.15s |
| marc_anthony_ahora_quien_cover_audio_video | dVMgJKyKxqK | refined | 0.470 | 0 | 1.30 | 1.20 | 0.02 | 0.920 | 0.464 | failed c_peak_distinct_ge_1.5 |
| wild_thoughts | ZwxKvlqVged | refined | 0.043 | 0 | -13.84 | 1.56 | 0.50 | 0.610 | 0.604 | failed b_score_ge_0.30, d_drift_le_0.15s |
| work_rihanna_full_song | VMgJnW-kgqK | refined | 0.497 | 0 | -3.04 | 1.01 | 0.02 | 0.650 | 0.488 | failed c_peak_distinct_ge_1.5 |
| work_rihanna_full_song | WeglaRWaxrY | — | — | — | — | — | — | — | — | no YouTube alignment |
| tame_impala_let_it_happen_official_audio | JNgqKEzEorz | refined | 0.000 | 0 | 13.54 | 1.63 | 0.00 | 0.480 | 0.488 | failed b_score_ge_0.30 |
| tame_impala_let_it_happen_official_audio | nZgWKZnwgry | refined | 0.741 | 0 | 13.54 | 1.63 | 0.02 | 0.480 | 0.488 | **accepted** |
| tame_impala_let_it_happen_official_audio | yvmrXJVdxOW | refined | 0.708 | 0 | 13.54 | 1.63 | 0.02 | 0.480 | 0.488 | **accepted** |

## Label boundaries vs our beat segments (accepted songs)

Our segments come from the saved beat track; where it does not cover the song, `beat_segments` extrapolates a median-interval grid. Several tracks cover only part of the song, and some run at half or double the tab's beat rate.

| song | label boundaries | median distance to segment edge (s) | share ≤ 0.1 s | saved beats | beat-tracked span (s) | median segment (s) |
|---|---|---|---|---|---|---|
| ariana_grande_into_you_official_video | 38 | 0.134 | 0.29 | 389 | 22.9–238.4 | 0.557 |
| billiejean_mj_full_song | 19 | 0.089 | 0.58 | 550 | 0.2–281.6 | 0.511 |
| bruno_mars_when_i_was_your_man_audio | 35 | 0.043 | 0.66 | 517 | 0.2–206.0 | 0.395 |
| christina_aguilera_hurt_audio | 19 | 0.093 | 0.58 | 61 | 162.7–186.5 | 0.395 |
| demi_lovato_stone_cold_audio_only | 24 | 0.096 | 0.50 | 334 | 29.7–170.9 | 0.418 |
| gotye_somebody_that_i_used_to_know_2015_remaster | 81 | 0.193 | 0.41 | 511 | 5.0–241.5 | 0.464 |
| i_have_nothing | 19 | 0.039 | 0.74 | 620 | 16.7–259.5 | 0.395 |
| justin_bieber_baby_ft_ludacris | 9 | 0.013 | 1.00 | 408 | 15.4–203.2 | 0.464 |
| kacey_musgraves_rainbow_official_audio | 14 | 0.043 | 0.93 | 436 | 0.1–200.4 | 0.464 |
| mariah_carey_all_i_want_for_christmas_is_you | 51 | 0.387 | 0.16 | 214 | 54.6–224.8 | 0.789 |
| miley_cyrus_party_in_the_u_s_a_audio | 38 | 0.023 | 0.68 | 305 | 11.4–201.4 | 0.627 |
| ne_yo_so_sick | 15 | 0.007 | 1.00 | 302 | 11.6–201.7 | 0.627 |
| one_dance_drake_full_song | 7 | 0.176 | 0.29 | 377 | 1.9–168.3 | 0.441 |
| paramore_the_only_exception_audio | 26 | 0.057 | 0.88 | 525 | 25.8–254.1 | 0.441 |
| tame_impala_let_it_happen_official_audio | 35 | 0.008 | 1.00 | 941 | 9.8–461.5 | 0.488 |

## Post-hoc diagnostic: label time shift (not pre-registered; uses chroma; changes nothing)

Method A exact-set accuracy with every label shifted by Δ. A vocal alignment that was off by a beat would peak away from 0.

| Δ (s) | -1.0 | -0.9 | -0.8 | -0.7 | -0.6 | -0.5 | -0.4 | -0.3 | -0.2 | -0.1 | -0.0 | +0.1 | +0.2 | +0.3 | +0.4 | +0.5 | +0.6 | +0.7 | +0.8 | +0.9 | +1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact set | 0.186 | 0.212 | 0.220 | 0.252 | 0.274 | 0.282 | 0.297 | 0.309 | 0.333 | 0.342 | 0.344 | 0.344 | 0.339 | 0.315 | 0.287 | 0.272 | 0.266 | 0.245 | 0.224 | 0.204 | 0.190 |
| root | 0.454 | 0.507 | 0.534 | 0.593 | 0.648 | 0.667 | 0.710 | 0.735 | 0.790 | 0.806 | 0.812 | 0.771 | 0.760 | 0.700 | 0.658 | 0.615 | 0.591 | 0.557 | 0.505 | 0.475 | 0.462 |

Beat-track coverage (post hoc): extrapolated_grid: 109 s labelled, accuracy 0.272; inside_beat_span: 508 s labelled, accuracy 0.360

