# Melodic-context rules (generated)

**Synthetic phrases:** 300 seeded phrases (diatonic progressions, 2 beats/chord, 70–130 BPM, textbook non-chord tones inserted). 29172 (note, pitch-class) candidates with H < 0.5 under B — the sung pitch and every substitution. Each is classified by an independent textbook classifier (exact pitches; chord tones only as support): APP 2164, ESC 1549, NT 1424, PT 1270, RET 60, SUS 91, ANT 301, UNEXPLAINED 22313.

Generator label → textbook label (sanity): ANT->ANT 116, APP->APP 280, CT->CT 3574, ESC->ESC 244, NT->NT 409, PT->PT 171, PT->UNEXPLAINED 1, SUS->SUS 67

Retention criterion (pre-registered): precision vs textbook ≥ 0.90 and false-positive rate on unexplained dissonances ≤ 2%.

| rule | fired | precision | FP rate on unexplained | fires on unexplained | retained? |
|---|---|---|---|---|---|
| old:PASSING | 778 | 0.720 | 0.0098 | 218 | — |
| old:NEIGHBOR | 940 | 0.837 | 0.0069 | 153 | — |
| old:SUSPENSION | 360 | 0.658 | 0.0055 | 123 | — |
| old:STEP_RESOLUTION | 7042 | 0.486 | 0.1621 | 3617 | — |
| old:ANTICIPATION | 1154 | 0.289 | 0.0367 | 820 | — |
| old:ANY | 10274 | 0.520 | 0.2210 | — | — |
| new:PASSING | 778 | 0.720 | 0.0098 | 218 | no |
| new:NEIGHBOR | 940 | 0.837 | 0.0069 | 153 | no |
| new:SUSPENSION | 98 | 0.929 | 0.0003 | 7 | yes |
| new:APPOGGIATURA | 3293 | 0.657 | 0.0506 | 1129 | no |
| new:ANTICIPATION | 208 | 0.976 | 0.0002 | 5 | yes |
| new:ANY | 5317 | 0.716 | 0.0678 | — | — |
| old:CROSSES_CHANGE | 0 | — | 0.0000 | 0 | — |

Recall by textbook type (any rule): PT: old 1.00, new 0.44 (n=1270); NT: old 1.00, new 0.55 (n=1424); SUS: old 1.00, new 1.00 (n=91); RET: old 1.00, new 0.00 (n=60); APP: old 1.00, new 1.00 (n=2164); ESC: old 0.08, new 0.00 (n=1549); ANT: old 0.67, new 0.67 (n=301)

Unexplained dissonances by duration (lift rate): unexplained_short(<=0.5 beat): old 0.203, new 0.079 (n=11687); unexplained_long(>=1 beat): old 0.240, new 0.056 (n=10626)

**Post hoc** (`posthoc_checks.py`): PASSING's and NEIGHBOR's textbook-'unexplained' firings are all valid when a neighbour may be a stable extension (T2): PASSING 218/218; NEIGHBOR 153/153. Final D (PASSING, NEIGHBOR, revised SUSPENSION, revised ANTICIPATION): precision vs strict textbook 0.811, FP on unexplained 0.0172, recall 0.239. All PASSING/NEIGHBOR misses of textbook PT/NT were notes longer than the 0.35 s limit.

## Real excerpts (experiment 5 Hooktheory chords held fixed): lift rate of sung notes vs counterfactual pitch classes (candidates with H < 0.5)

A weak specificity proxy: the singer is not assumed correct, but a rule that lifts arbitrary substitutions as often as sung notes is forgiveness, not detection.

| rule | sung lift | alternative lift | ratio | share of its firings textbook-unexplained |
|---|---|---|---|---|
| old:ANTICIPATION | 0.0256 | 0.0164 | 1.56 | 0.871 |
| old:CROSSES_CHANGE | 0.0128 | 0.0339 | 0.38 | 0.962 |
| old:NEIGHBOR | 0.1374 | 0.0430 | 3.19 | 0.344 |
| old:PASSING | 0.1821 | 0.0143 | 12.78 | 0.570 |
| old:STEP_RESOLUTION | 0.3323 | 0.1662 | 2.00 | 0.698 |
| old:SUSPENSION | 0.0032 | 0.0018 | 1.73 | 0.667 |
| new:ANTICIPATION | 0.0032 | 0.0020 | 1.61 | 0.125 |
| new:APPOGGIATURA | 0.1438 | 0.0957 | 1.50 | 0.548 |
| new:NEIGHBOR | 0.1374 | 0.0430 | 3.19 | 0.344 |
| new:PASSING | 0.1821 | 0.0143 | 12.78 | 0.570 |
| new:SUSPENSION | 0.0000 | 0.0003 | 0.00 | 0.500 |

Final D on excerpts (post hoc): sung 0.323, alternatives 0.060, ratio 5.42.

## All 63 songs (predicted chords): lift of sung low-tier notes vs alternatives

| rule set | sung | alternatives | ratio |
|---|---|---|---|
| old | 0.525 | 0.223 | 2.36 |
| new | 0.320 | 0.118 | 2.70 |
| oldPN | 0.220 | 0.046 | 4.79 |
| final D (post hoc) | 0.221 | 0.047 | 4.67 |

`old` = all six experiment-2 rules; `oldPN` = PASSING + NEIGHBOR only (experiment 3's usage); `new` = all five revised rules incl. APPOGGIATURA.

