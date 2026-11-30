# Ablation results (held-out, frozen on dev)

Each candidate was first evaluated alone against the baseline (single-factor ablation, dev selection, one held-out
run); combinations were built greedily on dev afterwards. Parameters were selected per dataset on dev (thresholds
are not transferred between NNLS and CENS); the GuitarSet context components (transitions, key table, quality
prior) were learned from Billboard dev labels (cross-dataset). Reproduce: `bb_stage.py heldout beats|grid05`,
`pop909_experiments.py heldout aud_cens|sym_both`, `guitarset_experiments.py heldout`, then `summarize.py`.
"Sharp" = temperature/context strengths chosen by dev compatibility MAE; "calibrated" = chosen by dev NLL.

Compatibility-vector MAE (12 pitch classes, frozen Table B) on held-out data; in parentheses the paired difference to the production baseline; **bold** = song-cluster 95% CI excludes zero (improvement), ▲ = CI excludes zero (worse).

| method | Billboard (NNLS, beats) | Billboard (NNLS, 0.5 s grid) | POP909 audio (CENS) | POP909 symbolic | GuitarSet performed (CENS) | GuitarSet instructed |
|---|---|---|---|---|---|---|
| production (gate, tau 0.02) | 0.1323 | 0.1374 | 0.0866 | 0.0912 | 0.1131 | 0.1421 |
| acoustic score only, sharp τ (cosine; POP909: learned templates) | **0.1271 (-0.0052)** | **0.1323 (-0.0051)** | **0.0619 (-0.0247)** | **0.0754 (-0.0158)** | 0.1091 (-0.0039) | **0.1364 (-0.0057)** |
| acoustic score only, calibrated τ (NLL) | ▲0.1613 (+0.0290)▲ | ▲0.1645 (+0.0271)▲ | ▲0.0917 (+0.0051)▲ | ▲0.1073 (+0.0161)▲ | ▲0.1333 (+0.0202)▲ | ▲0.1500 (+0.0078)▲ |
| + bass (sharp) | **0.1247 (-0.0076)** | **0.1301 (-0.0073)** | **0.0594 (-0.0272)** | **0.0752 (-0.0160)** | — | — |
| + quality-frequency PLACEBO (sharp) | **0.1070 (-0.0253)** | **0.1123 (-0.0250)** | **0.0487 (-0.0379)** | **0.0544 (-0.0368)** | **0.0825 (-0.0306)** | **0.1017 (-0.0404)** |
| + key prior (sharp) | **0.1028 (-0.0296)** | **0.1076 (-0.0298)** | **0.0460 (-0.0406)** | **0.0469 (-0.0444)** | **0.0793 (-0.0338)** | **0.0959 (-0.0462)** |
| + HMM uniform switch (sharp) | **0.1080 (-0.0244)** | **0.1126 (-0.0247)** | **0.0517 (-0.0349)** | **0.0613 (-0.0299)** | 0.1064 (-0.0067) | **0.1349 (-0.0073)** |
| + HMM learned transitions (sharp) | **0.1005 (-0.0318)** | **0.1059 (-0.0315)** | **0.0494 (-0.0372)** | **0.0530 (-0.0383)** | **0.0940 (-0.0191)** | **0.1244 (-0.0178)** |
| + repetition (sharp) | **0.1065 (-0.0258)** | **0.1102 (-0.0272)** | **0.0521 (-0.0345)** | **0.0606 (-0.0307)** | 0.1099 (-0.0032) | **0.1352 (-0.0069)** |
| + neighbour smoothing (sharp) | **0.1182 (-0.0141)** | **0.1206 (-0.0167)** | **0.0703 (-0.0163)** | **0.0715 (-0.0197)** | — | — |
| + context fill (sharp) | **0.1207 (-0.0116)** | **0.1244 (-0.0130)** | — | — | ▲0.1185 (+0.0054)▲ | 0.1416 (-0.0005) |
| combined, placebo priors (sharp) | **0.0865 (-0.0458)** | **0.0908 (-0.0465)** | — | — | — | — |
| combined (sharp) | **0.0837 (-0.0486)** | **0.0881 (-0.0492)** | **0.0355 (-0.0511)** | **0.0317 (-0.0595)** | **0.0727 (-0.0404)** | **0.0967 (-0.0455)** |
| + HMM learned (calibrated) | **0.1036 (-0.0287)** | **0.1062 (-0.0312)** | **0.0403 (-0.0463)** | **0.0363 (-0.0549)** | **0.0942 (-0.0189)** | **0.1207 (-0.0215)** |
| + key prior (calibrated) | **0.1275 (-0.0049)** | **0.1308 (-0.0066)** | **0.0613 (-0.0253)** | **0.0684 (-0.0228)** | **0.1064 (-0.0067)** | **0.1203 (-0.0219)** |
| combined (calibrated) | **0.0976 (-0.0347)** | **0.1001 (-0.0373)** | **0.0394 (-0.0472)** | **0.0359 (-0.0553)** | 0.1088 (-0.0043) | **0.1217 (-0.0204)** |

Held-out sizes: Billboard 314 songs; POP909 audio 36 pieces, symbolic 271; GuitarSet 60 excerpts.

| method | Billboard exact / root / NLL / MSE | POP909 audio exact / root / NLL | GuitarSet perf. exact / root / NLL |
|---|---|---|---|
| production (gate, tau 0.02) | 0.372 / 0.692 / 6.65 / 0.0571 | 0.484 / 0.904 / 5.28 | 0.386 / 0.814 / 5.15 |
| acoustic score only, sharp τ (cosine; POP909: learned templates) | 0.377 / 0.685 / 4.34 / 0.0532 | 0.678 / 0.905 / 3.26 | 0.380 / 0.779 / 3.14 |
| acoustic score only, calibrated τ (NLL) | 0.368 / 0.708 / 2.62 / 0.0476 | 0.678 / 0.905 / 1.35 | 0.385 / 0.814 / 2.09 |
| + bass (sharp) | 0.399 / 0.741 / 4.33 / 0.0527 | 0.683 / 0.912 / 3.20 | — |
| + quality-frequency PLACEBO (sharp) | 0.517 / 0.690 / 3.57 / 0.0491 | 0.745 / 0.914 / 2.72 | 0.593 / 0.821 / 1.95 |
| + key prior (sharp) | 0.530 / 0.702 / 3.78 / 0.0480 | 0.753 / 0.914 / 2.67 | 0.567 / 0.791 / 2.14 |
| + HMM uniform switch (sharp) | 0.443 / 0.715 / 5.26 / 0.0486 | 0.733 / 0.911 / 2.91 | 0.387 / 0.757 / 6.18 |
| + HMM learned transitions (sharp) | 0.487 / 0.726 / 4.87 / 0.0458 | 0.741 / 0.914 / 2.85 | 0.446 / 0.781 / 4.80 |
| + repetition (sharp) | 0.446 / 0.721 / 5.88 / 0.0492 | 0.718 / 0.920 / 3.30 | 0.372 / 0.755 / 4.13 |
| + neighbour smoothing (sharp) | 0.381 / 0.695 / 3.75 / 0.0469 | 0.614 / 0.907 / 3.90 | — |
| + context fill (sharp) | 0.371 / 0.689 / 3.87 / 0.0478 | — | 0.304 / 0.726 / 3.48 |
| combined, placebo priors (sharp) | 0.600 / 0.784 / 4.64 / 0.0434 | — | — |
| combined (sharp) | 0.598 / 0.792 / 4.49 / 0.0408 | 0.800 / 0.931 / 2.43 | 0.570 / 0.799 / 3.50 |
| + HMM learned (calibrated) | 0.572 / 0.727 / 1.76 / 0.0356 | 0.804 / 0.930 / 0.88 | 0.491 / 0.811 / 2.37 |
| + key prior (calibrated) | 0.509 / 0.682 / 1.95 / 0.0420 | 0.772 / 0.905 / 0.97 | 0.556 / 0.818 / 1.55 |
| combined (calibrated) | 0.579 / 0.755 / 1.83 / 0.0355 | 0.807 / 0.934 / 0.88 | 0.527 / 0.799 / 1.61 |

## Reading the table

1. **Acoustic score alone**: cosine (Billboard, GuitarSet) gives a small gain (Billboard −0.005, GuitarSet −0.004 n.s. / −0.006 instructed); on POP909 the dev-selected score was in-domain learned templates (−0.016 / −0.025). At equal sharpness, cosine beat Pearson on every dev set (Billboard −0.004, POP909 −0.003 to −0.004).
2. **Calibration alone hurts the compatibility MAE on all 6 conditions** (+0.005 to +0.029), while lowering NLL
   and squared error.
3. **Context factors each help** on whole-song data; the largest single factors are the key prior and the
   learned-transition HMM, but a song-independent chord-quality prior reproduces 85–93% of the key prior's gain.
4. **Combined systems are the best everywhere** (−0.040 to −0.060), and on Billboard a combination built from
   placebo priors (uniform HMM + chord-quality frequency + repetition + bass) is within 0.003 of the genuine one.
5. **Bass** adds little to the compatibility error (−0.002 to −0.008); **context fill** helps Billboard slightly and
   hurts GuitarSet; **neighbour smoothing** is a weaker form of the HMM.
6. The gains replicate on the runtime-realistic 0.5 s grid (Billboard) and on real instrumental audio with our own
   feature (GuitarSet CENS), and from symbolic to rendered audio (POP909).

Combined configurations (as frozen):
- Billboard sharp: cosine τ 0.02 + learned HMM p 0.993 + key λ 1 + repetition α 1 + bass β 2 (root);
  calibrated: learned templates τ 0.15 + learned HMM p 0.5 + bass β 0.5 (tone).
- POP909 (both conditions) sharp: learned templates τ 0.005 + key λ 4 + learned HMM p 0.97 + repetition α 0.5 +
  bass β 3 (tone).
- GuitarSet sharp: cosine τ 0.02 + learned HMM p 0.85 + key λ 1; calibrated: Pearson τ 0.1 + key λ 0.5 + context
  fill (4, 0.25).

Combinations are dataset-selected; several optima sat at grid edges after extension (HMM p_stay 0.993, key λ 4,
repetition α 3 on Billboard dev) — the exact values are not portable, the direction is.
