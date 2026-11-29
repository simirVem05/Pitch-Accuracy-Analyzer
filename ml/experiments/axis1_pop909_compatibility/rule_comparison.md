# Rule comparison (generated)

Composer melody notes are **observations, not compatibility labels**: frequency is never read as compatibility. Structural indices (textbook class, SR) describe how notes are used. POP909 durations are sounding durations in POP909 beats.

## Static tables on known chords

**dev** (Spearman over 45 cells with ≥ 50 occurrences)

| method | explained NCTs ≥ 2/3 | unexplained alternatives ≥ 2/3 | breadth (pcs ≥ 2/3) | Spearman(tier, SR) | sustained unexplained NCTs: T2 / T3 / T4 |
|---|---|---|---|---|---|
| CTO | 0.000 | 0.000 | 3.08 | — | — |
| A | 0.777 | 0.308 | 6.05 | 0.113 | 0.619 / 0.167 / 0.020 |
| B | 0.780 | 0.309 | 6.06 | 0.117 | 0.623 / 0.170 / 0.014 |

**holdout** (Spearman over 33 cells with ≥ 50 occurrences)

| method | explained NCTs ≥ 2/3 | unexplained alternatives ≥ 2/3 | breadth (pcs ≥ 2/3) | Spearman(tier, SR) | sustained unexplained NCTs: T2 / T3 / T4 |
|---|---|---|---|---|---|
| CTO | 0.000 | 0.000 | 3.07 | — | — |
| A | 0.787 | 0.308 | 6.04 | 0.213 | 0.613 / 0.146 / 0.018 |
| B | 0.789 | 0.309 | 6.05 | 0.162 | 0.616 / 0.148 / 0.013 |

## SR by B tier (post hoc validity check of the pre-registered index)

| split | tier | cells | median SR | IQR |
|---|---|---|---|---|
| dev | T2 | 24 | 0.329 | 0.27–0.42 |
| dev | T3 | 15 | 0.301 | 0.24–0.51 |
| dev | T4 | 6 | 0.117 | 0.07–0.23 |
| holdout | T2 | 19 | 0.290 | 0.25–0.49 |
| holdout | T3 | 11 | 0.291 | 0.23–0.57 |
| holdout | T4 | 3 | 0.224 | 0.11–0.24 |

## C bands vs observed variation across chord functions (dev)

| cell | band | band width (tiers) | SR range across functions | functions |
|---|---|---|---|---|
| maj|10 (b7) | T3..T2 | 1 | 0.19–0.63 | 8 |
| maj|11 (maj7) | T4..T2 | 2 | 0.16–0.59 | 5 |
| maj|6 (#11/b5) | T3..T2 | 1 | 0.12–0.14 | 3 |
| maj|5 (4/11) | T4..T3 | 1 | 0.00–0.46 | 12 |
| maj|2 (9) | T4..T2 | 2 | 0.00–0.60 | 11 |
| maj|9 (6/13) | T4..T2 | 2 | 0.11–0.51 | 9 |
| maj|3 (b3/#9) | T3..T3 | 0 | 0.21–1.00 | 6 |
| maj|1 (b9) | T4..T3 | 1 | 0.00–0.00 | 1 |
| maj|8 (#5/b13) | T4..T3 | 1 | 0.00–0.65 | 3 |
| min|2 (9) | T4..T2 | 2 | 0.00–0.36 | 6 |
| min|5 (4/11) | T2..T2 | 0 | 0.06–1.07 | 7 |
| min|9 (6/13) | T4..T2 | 2 | 0.14–1.21 | 3 |
| min|8 (#5/b13) | T4..T3 | 1 | 0.00–0.35 | 4 |
| min|1 (b9) | T4..T3 | 1 | 0.00–0.07 | 2 |
| min|11 (maj7) | T4..T2 | 2 | 0.11–0.11 | 1 |
| min|10 (b7) | T4..T2 | 2 | 0.00–0.58 | 10 |
| dom7|2 (9) | T4..T2 | 2 | 0.00–0.70 | 3 |
| dom7|9 (6/13) | T4..T2 | 2 | 0.46–0.64 | 2 |
| dom7|1 (b9) | T4..T3 | 1 | — | 0 |
| dom7|5 (4/11) | T4..T3 | 1 | 0.00–0.38 | 3 |
| sus4|4 (3) | T4..T3 | 1 | 0.16–0.16 | 1 |
| power|3 (b3/#9) | T3..T2 | 1 | — | 0 |
| power|4 (3) | T4..T2 | 2 | — | 0 |

## Pre-registered tier-change scan

Tier medians of SR — dev {'T2': 0.3291192197929028, 'T3': 0.3013287290743938, 'T4': 0.1165480230867672}; holdout {'T2': 0.29002079002079006, 'T3': 0.29063676542805694, 'T4': 0.22428495481127061}.

| cell | from→to | dev SR | dev thr | holdout SR | holdout thr | (i) dev | (ii) holdout | (iii) CST | (iv) pieces | pieces ≥5 | n dev |
|---|---|---|---|---|---|---|---|---|---|---|---|
| maj|2 9 | T2→T3 | 0.188 | 0.301 | 0.182 | 0.291 | yes | yes | yes | yes | 586 | 12558 |
| maj|3 b3/#9 | T3→T2 | 0.495 | 0.329 | 0.507 | 0.290 | yes | yes | no | no | 33 | 506 |
| maj|6 #11/b5 | T3→T4 | 0.096 | 0.117 | 0.063 | 0.224 | yes | yes | no | yes | 109 | 1369 |
| maj|10 b7 | T3→T2 | 0.344 | 0.329 | 0.370 | 0.290 | yes | yes | yes | no | 180 | 2337 |
| min|2 9 | T2→T3 | 0.111 | 0.301 | 0.163 | 0.291 | yes | yes | yes | yes | 412 | 5983 |
| min|5 4/11 | T2→T3 | 0.147 | 0.301 | 0.156 | 0.291 | yes | yes | no | yes | 431 | 6311 |
| min|9 6/13 | T3→T2 | 0.553 | 0.329 | 0.280 | 0.290 | yes | no | yes | no | 39 | 591 |
| min|10 b7 | T2→T3 | 0.292 | 0.301 | 0.280 | 0.291 | yes | yes | yes | yes | 515 | 9757 |
| sus2|3 b3/#9 | T3→T2 | 0.662 | 0.329 | 0.641 | 0.290 | yes | yes | no | no | 10 | 192 |
| sus2|11 maj7 | T3→T2 | 0.637 | 0.329 | 0.977 | 0.290 | yes | yes | yes | yes | 1 | 81 |
| sus4|3 b3/#9 | T3→T2 | 0.528 | 0.329 | 0.816 | 0.290 | yes | yes | yes | no | 4 | 116 |
| sus4|8 #5/b13 | T4→T3 | 0.381 | 0.301 | 1.192 | 0.291 | yes | yes | yes | no | 2 | 73 |
| dom7|2 9 | T2→T3 | 0.276 | 0.301 | 0.489 | 0.291 | yes | no | yes | yes | 11 | 231 |
| maj7|5 4/11 | T3→T4 | 0.000 | 0.117 | 0.000 | 0.224 | yes | yes | yes | yes | 3 | 56 |
| maj7|6 #11/b5 | T2→T3 | 0.274 | 0.301 | 0.563 | 0.291 | yes | no | yes | yes | 3 | 81 |
| min7|2 9 | T2→T3 | 0.263 | 0.301 | 0.268 | 0.291 | yes | yes | yes | yes | 50 | 726 |
| min7|5 4/11 | T2→T3 | 0.268 | 0.301 | 0.258 | 0.291 | yes | yes | no | yes | 71 | 923 |
| min7|8 #5/b13 | T3→T2 | 0.417 | 0.329 | 0.291 | 0.290 | yes | yes | no | no | 20 | 364 |
| min7|9 6/13 | T2→T3 | 0.000 | 0.301 | 0.122 | 0.291 | yes | yes | yes | yes | 3 | 58 |

Cells passing (i)–(iv): ['maj|2', 'min|2', 'min|10', 'sus2|11', 'maj7|5', 'min7|2', 'min7|9']. Joint scenario check (v): {'new_failures': ['EX1', 'EX3', 'EX11'], 'fixed': [], 'breadth': [{'id': 'BR1', 'count': 5, 'ok': True}, {'id': 'BR2', 'count': 6, 'ok': True}, {'id': 'BR3', 'count': 5, 'ok': False}, {'id': 'BR4', 'count': 7, 'ok': True}, {'id': 'BR5', 'count': 7, 'ok': True}]}.

