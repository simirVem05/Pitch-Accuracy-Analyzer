# Repetition-aligned prior (generated)

**Reference = Hooktheory crowd-sourced human annotations**: independent of this project, aligned by vocal melody only, **not expert-verified**. Every accuracy below is agreement with those labels.

1271 labelled beats (in-vocabulary sets). Net = duration-weighted exact-set accuracy change vs A; CI = song-cluster bootstrap of per-song net.

| method | beats changed | changed time share | fixes | harms | changed, both wrong | net (time) | per-song net [95% CI] |
|---|---|---|---|---|---|---|---|
| B | 70 | 0.054 | 26 | 11 | 33 | 0.0102 | +0.0097 [+0.0029, +0.0176] |
| rep_b0.01 | 21 | 0.016 | 6 | 4 | 11 | 0.0015 | +0.0029 [-0.0014, +0.0096] |
| rep_b0.02 | 42 | 0.033 | 14 | 6 | 22 | 0.0063 | +0.0068 [+0.0013, +0.0137] |
| rep_b0.08 | 142 | 0.112 | 51 | 22 | 69 | 0.0219 | +0.0280 [+0.0143, +0.0438] |
| vocab_b0.04 | 62 | 0.049 | 23 | 5 | 34 | 0.0142 | +0.0162 [+0.0064, +0.0273] |
| section_b0.04 | 39 | 0.031 | 17 | 11 | 11 | 0.0057 | +0.0055 [-0.0015, +0.0136] |
| key_b0.01 | 8 | 0.007 | 0 | 1 | 7 | -0.0008 | -0.0005 [-0.0016, +0.0000] |
| B0 | 0 | 0.000 | 0 | 0 | 0 | 0.0000 | +0.0000 [+0.0000, +0.0000] |

β sweep rows (0.01, 0.02, 0.08) and other priors are **descriptive**; β was not re-selected on these labels.

## B (β = 0.04) by condition

| split | beats | s | acc A | acc B | changed | fixes | harms |
|---|---|---|---|---|---|---|---|
| status:CHORD | 642 | 305 | 0.541 | 0.543 | 15 | 8 | 6 |
| status:LOW_EVIDENCE | 609 | 302 | 0.157 | 0.177 | 55 | 18 | 5 |
| margin:[0,0.01) | 107 | 53 | 0.173 | 0.182 | 35 | 8 | 7 |
| margin:[0.01,0.02) | 103 | 51 | 0.217 | 0.267 | 23 | 10 | 4 |
| margin:[0.02,0.04) | 207 | 102 | 0.270 | 0.303 | 12 | 8 | 0 |
| margin:[0.04,inf) | 854 | 411 | 0.400 | 0.400 | 0 | 0 | 0 |
| recurring | 1082 | 519 | 0.349 | 0.357 | 65 | 22 | 11 |
| intermediate | 176 | 88 | 0.347 | 0.371 | 5 | 4 | 0 |
| one_off | 13 | 10 | 0.048 | 0.048 | 0 | 0 | 0 |
| diatonic | 1180 | 566 | 0.347 | 0.358 | 68 | 25 | 11 |
| borrowed_non_diatonic | 91 | 51 | 0.309 | 0.316 | 2 | 1 | 0 |
| near_key_change | 69 | 33 | 0.696 | 0.666 | 5 | 1 | 3 |

One-off = set in ≤ 2 labelled beats and ≤ 3% of the song's labelled beats; recurring = ≥ 10%. Borrowed = not in the annotated key's scale (raised 7th added in minor). Near key change: only `tame_impala_let_it_happen` has accepted tabs in two keys (A lydian / E♭ minor); no accepted tab contains a key change, so this split is one song.

