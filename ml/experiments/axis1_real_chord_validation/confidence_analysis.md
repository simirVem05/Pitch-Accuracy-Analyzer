# Confidence and evidence (generated)

**Reference = Hooktheory crowd-sourced human annotations**: independent of this project, aligned by vocal melody only, **not expert-verified**. Every accuracy below is agreement with those labels.

1271 labelled beats with in-vocabulary sets; method A exact-set accuracy 0.344. Posterior = softmax(r/0.02) weight of the top chord (relative, not verified confidence).

## Gate thresholds (accepted = c_best ≥ γ; duration-weighted)

| γ | coverage | exact | accepted | exact | rejected | Jaccard ≥ .5 | accepted | Jaccard ≥ .5 | rejected | beats acc./rej. |
|---|---|---|---|---|---|---|
| 0.05 | 0.657 | 0.477 | 0.090 | 0.930 | 0.674 | 849/422 |
| 0.075 | 0.589 | 0.501 | 0.120 | 0.949 | 0.689 | 766/505 |
| 0.1 | 0.494 | 0.541 | 0.152 | 0.957 | 0.729 | 642/629 |
| 0.125 | 0.380 | 0.617 | 0.177 | 0.969 | 0.764 | 497/774 |
| 0.15 | 0.284 | 0.670 | 0.215 | 0.976 | 0.788 | 374/897 |
| 0.2 | 0.032 | 0.623 | 0.335 | 1.000 | 0.837 | 42/1229 |

## Which quantity ranks correct predictions above incorrect ones (AUROC; song-cluster bootstrap 95% CI)

| feature | AUROC exact | 95% CI | AUROC Jaccard ≥ .5 |
|---|---|---|---|
| c_best | 0.792 | [0.716, 0.844] | 0.775 |
| margin | 0.599 | [0.553, 0.654] | 0.633 |
| post_top | 0.608 | [0.560, 0.662] | 0.652 |
| r_best | 0.787 | [0.716, 0.841] | 0.788 |
| Ic | 0.719 | [0.635, 0.767] | 0.718 |

## Reliability by excess fit

| c_best bin | beats | s | accuracy |
|---|---|---|---|
| [-inf, 0.0) | 276 | 138 | 0.063 |
| [0.0, 0.05) | 146 | 74 | 0.140 |
| [0.05, 0.1) | 207 | 100 | 0.283 |
| [0.1, 0.15) | 268 | 129 | 0.365 |
| [0.15, 0.2) | 332 | 156 | 0.676 |
| [0.2, inf) | 42 | 20 | 0.623 |

## Coverage–accuracy (ordered by c_best)

| coverage | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| accuracy | 0.721 | 0.709 | 0.664 | 0.607 | 0.535 | 0.495 | 0.454 | 0.416 | 0.380 | 0.344 |
| c_best at cut | 0.186 | 0.168 | 0.146 | 0.121 | 0.098 | 0.072 | 0.029 | -0.030 | -0.130 | -0.427 |

## Overconfidence

Time with posterior ≥ 0.9: 0.603; accuracy there 0.407; share of all errors made with posterior ≥ 0.9: 0.545.

| status | s | accuracy | median posterior |
|---|---|---|---|
| CHORD | 305 | 0.541 | 0.982 |
| LOW_EVIDENCE | 302 | 0.157 | 0.875 |
| INSUFFICIENT | 10 | 0.000 | 0.927 |

## Leave-one-song-out calibration of P(correct | c_best, margin)

**calibrated on these development annotations (leave-one-song-out); not independently validated.** Brier 0.175 vs 0.226 for a constant base rate.

| predicted bin | beats | mean predicted | observed |
|---|---|---|---|
| [0, 0.2) | 391 | 0.072 | 0.089 |
| [0.2, 0.4) | 316 | 0.307 | 0.258 |
| [0.4, 0.6) | 365 | 0.508 | 0.537 |
| [0.6, 0.8) | 199 | 0.650 | 0.661 |
| [0.8, 1.01) | 0 | — | — |

