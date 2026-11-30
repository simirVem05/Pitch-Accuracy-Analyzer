# Short chords, boundaries and interiors

Subsets are derived from the reference labels on beat segments (`exp.masks`):
- **one-beat chord**: a run of one segment with the same label;
- **≤ 2 beats**: a run of at most two segments;
- **boundary**: the label differs from the previous or next segment, or the segment purity is < 0.9;
- **interior**: everything else.

BS eval contains `rapid_changes` (ii–V–I–vii°, one chord per beat) and walking/chromatic conditions. P2 eval
contains the short chords of real POP909 arrangements.

## Compatibility MAE on Demucs stems

| subset | baseline | A | B | C | D | E | F | F_pyin |
|---|---|---|---|---|---|---|---|---|
| **P2 eval, sharp (MAE) operating point** | | | | | | | | |
| all (4,689 segments) | 0.085 | 0.084 | 0.076 | 0.072 | 0.062 | 0.063 | **0.048** | 0.050 |
| one-beat chords (219) | 0.112 | 0.110 | **0.097** | 0.131 | 0.114 | 0.114 | 0.099 | 0.104 |
| ≤ 2-beat chords (1,885) | 0.085 | 0.085 | 0.077 | 0.083 | 0.069 | 0.072 | **0.056** | 0.060 |
| boundary (3,106) | 0.088 | 0.087 | 0.080 | 0.079 | 0.068 | 0.069 | **0.053** | 0.056 |
| interior (1,583) | 0.081 | 0.077 | 0.070 | 0.057 | 0.050 | 0.051 | **0.037** | 0.039 |
| **BS eval, sharp operating point** | | | | | | | | |
| all (658) | 0.017 | 0.013 | 0.014 | 0.007 | **0.003** | 0.008 | 0.005 | 0.005 |
| one-beat chords (59) | 0.018 | 0.015 | 0.019 | 0.021 | **0.002** | 0.031 | 0.016 | 0.014 |
| boundary (357) | 0.023 | 0.020 | 0.021 | 0.008 | **0.004** | 0.010 | 0.008 | 0.007 |
| **BS eval, intermediate (MSE) operating point** | | | | | | | | |
| one-beat chords | — | — | — | — | 0.022 | — | 0.022 | 0.022 |

Findings:
1. **Temporal smoothing is what costs short chords.**
   - On P2, the uniform HMM (C) is worse than no HMM (A) on one-beat chords: 0.131 vs 0.110.
   - Learned transitions (D) recover most of that loss: 0.114, because ii–V and passing-chord changes are frequent
     in the training labels.
   - Bass recovers more: F 0.099 and B 0.097, because a new bass note on the beat is direct evidence of a change.
2. **The BS-eval one-beat regression is the self-transition probability, not the bass.** At the sharp operating point
   F was selected with p_stay = 0.95 against D's 0.90. In `rapid_changes_v2` the Demucs bass stem is empty (pYIN q = 0
   on every beat), so the bass term is exactly neutral there. Even so, F's MAE on that recording is 0.029 against
   D's 0.008. At the intermediate operating point, where F_pyin was selected with D's τ and p_stay (0.05, 0.5), the
   one-beat MAE of D and F is identical (0.022).
3. **Bass-informed transitions** (lower self-transition when the bass changes) were selected only at the calibrated
   operating point (κ = 0.5 for F_pyin). At the sharp and intermediate points κ = 0 won on dev. So the hypothesized
   short-chord mechanism did not show a measurable dev gain over bass in the emissions alone.
4. **Boundaries and interiors both improve with bass on P2.** The relative gain over D is similar: boundary −21%,
   interior −25%. Bass does not specifically fix boundaries.

## Recommendation

Choose p_stay jointly with the short-chord subset in view. The criterion "do not reduce one-beat-chord accuracy" is:
- met on P2 eval (F 0.099 vs D 0.114);
- **not met on BS eval at the sharp operating point** (0.016 vs 0.002);
- met at the intermediate point.

This is one reason the recommended operating point is the intermediate one (`weighting_and_uncertainty.md`).
