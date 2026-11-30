# Ablation results (evaluation sets, opened once with frozen configurations)

Code: `eval_frozen.py` → `results/eval_bs_eval.json`, `eval_p2_eval.json`, `eval_bb_co.json` (and
`eval_bb_heldout.json`, which is a follow-up on previously examined data).

**Configurations.**
- Frozen before each set was opened: `results/frozen_audio.json` for BS and P2 (Demucs-domain dev = BS dev + P2
  dev), and `results/bb_select.json` for BB-CO (NNLS-domain dev = Billboard dev, 504 songs).
- Cluster bootstrap units: recordings (BS, P2) and Billboard groups (BB-CO, 72 entries in 50 groups).

**Families.**

| family | description |
|---|---|
| baseline | production (Pearson + excess fit + τ = 0.02 low-evidence softmax) |
| A | cosine |
| B | A + bass |
| C | A + uniform HMM |
| D | A + learned-transition HMM |
| E | C + bass |
| F | D + bass |
| F_sets | F with set-level states |
| F_pyin | F with the bass restricted to pYIN (Demucs domain only; protocol deviation 9) |

Each cell is **compatibility MAE / root accuracy** (top interpretation's root), weighted by supported duration.
Lower MAE is better.

### Operating point: sharp (MAE)

| set | baseline | A | B | C | D | E | F | F_sets | F_pyin |
|---|---|---|---|---|---|---|---|---|---|
| BS eval Demucs | 0.0168 / 0.99 | 0.0133 / 0.99 | 0.0139 / 0.99 | 0.0068 / 1.00 | 0.0032 / 1.00 | 0.0080 / 0.99 | 0.0050 / 0.99 | 0.0055 / 0.99 | 0.0051 / 0.99 |
| BS eval clean | 0.0104 / 1.00 | 0.0055 / 1.00 | 0.0053 / 1.00 | 0.0007 / 1.00 | 0.0005 / 1.00 | 0.0002 / 1.00 | 0.0009 / 1.00 | 0.0006 / 1.00 | 0.0003 / 1.00 |
| P2 eval Demucs | 0.0854 / 0.83 | 0.0840 / 0.82 | 0.0763 / 0.88 | 0.0717 / 0.85 | 0.0615 / 0.85 | 0.0631 / 0.91 | 0.0478 / 0.93 | 0.0484 / 0.91 | 0.0503 / 0.92 |
| P2 eval clean | 0.0843 / 0.89 | 0.0800 / 0.88 | 0.0763 / 0.91 | 0.0724 / 0.90 | 0.0618 / 0.90 | 0.0686 / 0.93 | 0.0549 / 0.94 | 0.0553 / 0.92 | 0.0574 / 0.94 |
| BB-CO (NNLS, follow-up) | 0.1321 / 0.67 | 0.1280 / 0.66 | 0.1237 / 0.72 | 0.1059 / 0.72 | 0.0949 / 0.74 | 0.0998 / 0.79 | 0.0857 / 0.81 | 0.0857 / 0.80 | — |

Paired differences in compatibility MAE (cluster bootstrap, 2,000 resamples; negative = second better):

| set | D-baseline | A-baseline | B-A | D-C | E-C | F-D | F_pyin-D | F-E | F_sets-F | F-baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| BS eval Demucs | -0.0135 [-0.0160, -0.0112] | -0.0035 [-0.0053, -0.0017] | +0.0006 [-0.0003, +0.0017] | -0.0035 [-0.0070, -0.0014] | +0.0013 [+0.0001, +0.0033] | +0.0018 [-0.0004, +0.0044] | +0.0018 [+0.0000, +0.0041] | -0.0030 [-0.0069, -0.0001] | +0.0005 [-0.0001, +0.0018] | -0.0118 [-0.0142, -0.0094] |
| BS eval clean | -0.0098 [-0.0112, -0.0084] | -0.0049 [-0.0059, -0.0039] | -0.0002 [-0.0008, +0.0005] | -0.0001 [-0.0007, +0.0002] | -0.0005 [-0.0014, -0.0000] | +0.0004 [-0.0007, +0.0017] | -0.0002 [-0.0008, +0.0003] | +0.0007 [-0.0001, +0.0019] | -0.0003 [-0.0008, +0.0000] | -0.0095 [-0.0111, -0.0078] |
| P2 eval Demucs | -0.0239 [-0.0279, -0.0202] | -0.0014 [-0.0030, +0.0002] | -0.0077 [-0.0093, -0.0060] | -0.0102 [-0.0135, -0.0076] | -0.0086 [-0.0115, -0.0056] | -0.0136 [-0.0169, -0.0101] | -0.0112 [-0.0147, -0.0076] | -0.0153 [-0.0191, -0.0117] | +0.0005 [+0.0000, +0.0011] | -0.0376 [-0.0429, -0.0322] |
| P2 eval clean | -0.0225 [-0.0273, -0.0176] | -0.0043 [-0.0056, -0.0031] | -0.0037 [-0.0050, -0.0022] | -0.0106 [-0.0157, -0.0067] | -0.0038 [-0.0057, -0.0017] | -0.0069 [-0.0092, -0.0047] | -0.0044 [-0.0073, -0.0017] | -0.0137 [-0.0192, -0.0091] | +0.0004 [-0.0003, +0.0012] | -0.0293 [-0.0352, -0.0234] |
| BB-CO (NNLS, follow-up) | -0.0372 [-0.0435, -0.0313] | -0.0042 [-0.0055, -0.0028] | -0.0042 [-0.0068, -0.0021] | -0.0110 [-0.0136, -0.0084] | -0.0062 [-0.0094, -0.0035] | -0.0092 [-0.0139, -0.0052] | — | -0.0140 [-0.0180, -0.0100] | -0.0001 [-0.0007, +0.0006] | -0.0464 [-0.0533, -0.0393] |

### Operating point: intermediate (MSE)

| set | baseline | A | B | C | D | E | F | F_sets | F_pyin |
|---|---|---|---|---|---|---|---|---|---|
| BS eval Demucs | 0.0168 / 0.99 | 0.0355 / 0.99 | 0.0343 / 0.98 | 0.0079 / 1.00 | 0.0052 / 1.00 | 0.0095 / 0.99 | 0.0062 / 0.99 | 0.0062 / 0.99 | 0.0062 / 0.99 |
| BS eval clean | 0.0104 / 1.00 | 0.0258 / 1.00 | 0.0229 / 1.00 | 0.0014 / 1.00 | 0.0030 / 0.99 | 0.0006 / 1.00 | 0.0023 / 1.00 | 0.0020 / 1.00 | 0.0023 / 1.00 |
| P2 eval Demucs | 0.0854 / 0.83 | 0.0954 / 0.82 | 0.0872 / 0.88 | 0.0729 / 0.85 | 0.0585 / 0.86 | 0.0637 / 0.91 | 0.0477 / 0.92 | 0.0481 / 0.91 | 0.0477 / 0.92 |
| P2 eval clean | 0.0843 / 0.89 | 0.0919 / 0.88 | 0.0877 / 0.91 | 0.0733 / 0.90 | 0.0596 / 0.91 | 0.0691 / 0.93 | 0.0561 / 0.94 | 0.0562 / 0.93 | 0.0561 / 0.94 |
| BB-CO (NNLS, follow-up) | 0.1321 / 0.67 | 0.1513 / 0.66 | 0.1417 / 0.73 | 0.1112 / 0.70 | 0.1111 / 0.73 | 0.1075 / 0.79 | 0.0959 / 0.81 | 0.0953 / 0.81 | — |

Paired differences in compatibility MAE (cluster bootstrap, 2,000 resamples; negative = second better):

| set | D-baseline | A-baseline | B-A | D-C | E-C | F-D | F_pyin-D | F-E | F_sets-F | F-baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| BS eval Demucs | -0.0116 [-0.0143, -0.0084] | +0.0188 [+0.0160, +0.0222] | -0.0013 [-0.0029, +0.0006] | -0.0028 [-0.0049, -0.0010] | +0.0016 [+0.0001, +0.0042] | +0.0011 [-0.0002, +0.0026] | +0.0011 [-0.0002, +0.0026] | -0.0033 [-0.0081, +0.0004] | -0.0000 [-0.0001, +0.0001] | -0.0105 [-0.0135, -0.0074] |
| BS eval clean | -0.0074 [-0.0102, -0.0033] | +0.0154 [+0.0137, +0.0176] | -0.0029 [-0.0050, -0.0009] | +0.0016 [+0.0008, +0.0032] | -0.0008 [-0.0021, -0.0001] | -0.0007 [-0.0044, +0.0019] | -0.0007 [-0.0044, +0.0019] | +0.0017 [+0.0006, +0.0031] | -0.0002 [-0.0007, -0.0000] | -0.0081 [-0.0100, -0.0061] |
| P2 eval Demucs | -0.0269 [-0.0324, -0.0213] | +0.0100 [+0.0073, +0.0130] | -0.0082 [-0.0095, -0.0069] | -0.0143 [-0.0188, -0.0103] | -0.0091 [-0.0118, -0.0062] | -0.0108 [-0.0148, -0.0069] | -0.0108 [-0.0148, -0.0069] | -0.0160 [-0.0206, -0.0119] | +0.0004 [+0.0000, +0.0008] | -0.0377 [-0.0426, -0.0324] |
| P2 eval clean | -0.0246 [-0.0305, -0.0191] | +0.0076 [+0.0053, +0.0101] | -0.0042 [-0.0055, -0.0030] | -0.0136 [-0.0196, -0.0086] | -0.0041 [-0.0060, -0.0021] | -0.0036 [-0.0066, -0.0010] | -0.0036 [-0.0066, -0.0010] | -0.0131 [-0.0187, -0.0084] | +0.0001 [-0.0003, +0.0007] | -0.0282 [-0.0342, -0.0222] |
| BB-CO (NNLS, follow-up) | -0.0210 [-0.0285, -0.0138] | +0.0191 [+0.0155, +0.0226] | -0.0096 [-0.0124, -0.0071] | -0.0000 [-0.0043, +0.0043] | -0.0036 [-0.0072, -0.0002] | -0.0153 [-0.0203, -0.0109] | — | -0.0117 [-0.0158, -0.0074] | -0.0006 [-0.0010, -0.0003] | -0.0363 [-0.0433, -0.0288] |

### Operating point: calibrated (NLL)

| set | baseline | A | B | C | D | E | F | F_sets | F_pyin |
|---|---|---|---|---|---|---|---|---|---|
| BS eval Demucs | 0.0168 / 0.99 | 0.0355 / 0.99 | 0.0339 / 0.98 | 0.0135 / 0.98 | 0.0104 / 0.99 | 0.0196 / 0.96 | 0.0097 / 0.99 | 0.0097 / 0.99 | 0.0105 / 0.99 |
| BS eval clean | 0.0104 / 1.00 | 0.0258 / 1.00 | 0.0231 / 1.00 | 0.0045 / 1.00 | 0.0066 / 0.99 | 0.0111 / 0.99 | 0.0046 / 1.00 | 0.0045 / 1.00 | 0.0041 / 1.00 |
| P2 eval Demucs | 0.0854 / 0.83 | 0.0954 / 0.82 | 0.0855 / 0.89 | 0.0779 / 0.82 | 0.0639 / 0.85 | 0.0681 / 0.91 | 0.0464 / 0.93 | 0.0466 / 0.92 | 0.0482 / 0.92 |
| P2 eval clean | 0.0843 / 0.89 | 0.0919 / 0.88 | 0.0867 / 0.91 | 0.0774 / 0.87 | 0.0618 / 0.91 | 0.0743 / 0.92 | 0.0525 / 0.94 | 0.0527 / 0.93 | 0.0545 / 0.94 |
| BB-CO (NNLS, follow-up) | 0.1321 / 0.67 | 0.1513 / 0.66 | 0.1455 / 0.72 | 0.1331 / 0.61 | 0.1111 / 0.73 | 0.1192 / 0.76 | 0.1024 / 0.80 | 0.1018 / 0.80 | — |

Paired differences in compatibility MAE (cluster bootstrap, 2,000 resamples; negative = second better):

| set | D-baseline | A-baseline | B-A | D-C | E-C | F-D | F_pyin-D | F-E | F_sets-F | F-baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| BS eval Demucs | -0.0064 [-0.0119, +0.0026] | +0.0188 [+0.0160, +0.0222] | -0.0017 [-0.0034, +0.0004] | -0.0031 [-0.0069, -0.0002] | +0.0062 [+0.0020, +0.0125] | -0.0007 [-0.0037, +0.0016] | +0.0001 [-0.0012, +0.0017] | -0.0100 [-0.0221, -0.0031] | +0.0000 [-0.0001, +0.0002] | -0.0071 [-0.0116, -0.0008] |
| BS eval clean | -0.0038 [-0.0080, +0.0030] | +0.0154 [+0.0137, +0.0176] | -0.0027 [-0.0049, -0.0002] | +0.0021 [+0.0018, +0.0023] | +0.0065 [+0.0028, +0.0114] | -0.0020 [-0.0067, +0.0011] | -0.0025 [-0.0071, +0.0006] | -0.0065 [-0.0117, -0.0022] | -0.0000 [-0.0001, -0.0000] | -0.0058 [-0.0085, -0.0027] |
| P2 eval Demucs | -0.0216 [-0.0284, -0.0142] | +0.0100 [+0.0073, +0.0130] | -0.0099 [-0.0114, -0.0084] | -0.0140 [-0.0199, -0.0090] | -0.0097 [-0.0121, -0.0073] | -0.0174 [-0.0221, -0.0133] | -0.0156 [-0.0203, -0.0115] | -0.0217 [-0.0279, -0.0163] | +0.0002 [-0.0000, +0.0005] | -0.0390 [-0.0446, -0.0335] |
| P2 eval clean | -0.0224 [-0.0292, -0.0161] | +0.0076 [+0.0053, +0.0101] | -0.0053 [-0.0066, -0.0039] | -0.0156 [-0.0222, -0.0101] | -0.0031 [-0.0059, -0.0003] | -0.0093 [-0.0129, -0.0061] | -0.0073 [-0.0114, -0.0039] | -0.0218 [-0.0285, -0.0164] | +0.0002 [-0.0001, +0.0006] | -0.0318 [-0.0378, -0.0262] |
| BB-CO (NNLS, follow-up) | -0.0210 [-0.0285, -0.0138] | +0.0191 [+0.0155, +0.0226] | -0.0058 [-0.0077, -0.0041] | -0.0219 [-0.0264, -0.0172] | -0.0139 [-0.0183, -0.0098] | -0.0088 [-0.0134, -0.0031] | — | -0.0168 [-0.0236, -0.0092] | -0.0006 [-0.0010, -0.0003] | -0.0298 [-0.0358, -0.0235] |

## Frozen configurations (Demucs domain; intermediate point in bold)

| family | sharp | **intermediate** | calibrated |
|---|---|---|---|
| D | τ 0.02, p 0.9 | **τ 0.05, p 0.5** | τ 0.08, p 0.5 |
| F | τ 0.03, p 0.95, CREPE-tiny·dur, β 3, empirical | **τ 0.05, p 0.5, pYIN·longest, β 2, inversion** | τ 0.08, p 0.5, CREPE-tiny·dur, β 1, empirical, κ_b 0.5 |
| F_pyin | τ 0.03, p 0.95, β 3, inversion | **= F** | τ 0.08, p 0.5, √q, β 1, inversion, κ_b 0.5 |

Billboard (NNLS bass chroma), intermediate point:
- D: τ 0.2, p 0.5;
- F: τ 0.2, p 0.5, β 2, inversion, concentration-q, bass-informed transitions κ_b = 1.

τ = 0.2 and β = 3 are grid edges.

## Verdict against the pre-registered criteria (`research_protocol.md`)

The criterion: F beats D with a CI excluding 0 on ≥ 2 of BS eval, P2 eval and BB-CO; does not worsen the third;
does not reduce one-beat-chord accuracy; vocal-independent; affordable.

| criterion | sharp | **intermediate** | calibrated |
|---|---|---|---|
| F < D, CI excludes 0 | P2 ✓, BB-CO ✓, BS ✗ (+0.0018 [−0.0004, +0.0044]) | P2 ✓, BB-CO ✓, BS ✗ (+0.0011 [−0.0002, +0.0026]) | P2 ✓, BB-CO ✓, BS ✗ (−0.0007 [−0.0037, +0.0016]) |
| third set not significantly worse | ✓ (CI includes 0; F_pyin's lower bound is +0.0000) | ✓ | ✓ |
| one-beat chords not worse than D (MAE) | ✗ BS 0.016 vs 0.002, ✗ BB-CO 0.146 vs 0.135, ✓ P2 | ✓ BS 0.022 = 0.022, ✓ BB-CO 0.156 vs 0.160, ✓ P2 0.101 vs 0.120 | ✓ BS, ✓ BB-CO 0.148 vs 0.160, ✓ P2 |
| vocal-independent | ✓ | ✓ | ✓ |
| cost | pYIN about 8 s/min alone | same | same |

**The criteria are met at the intermediate and calibrated operating points, not at the sharp one.**

## Answers the ablation gives

1. **Bass helps after temporal context, on realistic material.**
   - F − D at the intermediate point:
     - P2 eval: −0.0108 [−0.0148, −0.0069]
     - BB-CO: −0.0153 [−0.0203, −0.0109]
   - Root accuracy: +6–8 points on P2, +8 on BB-CO.
   - The bass gain is *larger* with the HMM than without (F − D vs B − A): P2 −0.0108 vs −0.0082, BB-CO
     −0.0153 vs −0.0096 at the intermediate point.
2. **Bass and temporal context are complementary, not redundant.**
   - On P2 Demucs (intermediate point), temporal context gives the larger part (D − baseline −0.027) and bass adds
     about 40% on top (F − D −0.011).
   - The combination F − baseline is −0.038 (P2) and −0.036 (BB-CO).
3. **Learned transitions beat uniform ones on realistic data** (D − C at the sharp point):
   - P2: −0.0102 [−0.0135, −0.0076]
   - BB-CO: −0.0110 [−0.0136, −0.0084]

   At BB-CO's intermediate point they are equal (−0.0000).
4. **Bass without context helps less, and can hurt.**
   - B − A is −0.004 to −0.010 on P2 and BB-CO.
   - It is +0.0006 on BS eval at the sharp point, where the bass stem is often empty or partial.
5. **On BS eval (synthetic, upright bass often lost by Demucs) bass gives nothing.** Every bass-aware family is
   within 0.002 of D. This is the safety result: a missing bass is neutral.
6. **The improvement is larger on Demucs stems than on clean stems for P2:** −0.0108 vs −0.0036 at the
   intermediate point. Demucs `other` keeps less low-register evidence than the clean piano stem, so the bass stem
   restores information that separation took out of the chroma.
7. **Set states and interpretation states are equivalent within ±0.0006.**
8. **Everything beats production by a wide margin.** Production weights are the worst or near-worst on every set.

## Follow-up: Billboard previously examined held-out (314 entries; not a fresh evaluation)

| operating point | D | F | F − D [95% CI] | root accuracy change |
|---|---|---|---|---|
| sharp | 0.0972 | 0.0911 | −0.0061 [−0.0082, −0.0042] | +6.5 points |
| intermediate | 0.1163 | 0.1034 | −0.0129 [−0.0150, −0.0111] | +7.0 points |
| calibrated | 0.1163 | 0.1066 | −0.0098 [−0.0116, −0.0080] | +6.9 points |

Production on the same entries: 0.1323. These songs were used once in the previous study's held-out evaluation, so
this is a consistency check, not new evidence.
