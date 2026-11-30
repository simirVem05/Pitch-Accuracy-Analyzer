# CASD — expert disagreement and what it means for chord weighting

Data: 50 songs × 4 expert annotators on a shared Chordify beat grid (24,008 beats, 199 min); A1/A2 guitarists,
A3/A4 pianists. One annotation excluded as an error found here: song 99, A1, transposed by a semitone against all
three others (root agreement 0.00 as written, 0.79–0.84 one semitone down).
Scripts: `casd_ambiguity.py` (A–C, E), `casd_align.py`, `casd_weights.py` (D). Results: `results/casd_ambiguity.json`,
`casd_alignment.json`, `casd_weights_beats.json`.

## A. How much do experts agree? (pairwise, duration-weighted, beats where both annotate a chord)

| level | agreement |
|---|---|
| exact label | 47.0% |
| pitch-class set | 55.9% |
| reduced to a frozen quality (C:maj7 → maj7, C:maj(9) → maj, …) | 58.1% |
| root and family (maj/min/sus/power/dim/aug) | 72.5% |
| root | 76.5% |
| mean pitch-class Jaccard | 0.770 |
| bass, given the same chord | 89.6% |
| chord vs no-chord | 96.5% |
| chord-change positions (F1 at the exact beat) | 0.765 |

Only 35.0% of beats have all experts on the same pitch-class set; 38.3% have two distinct sets, 21.9% three,
4.8% four. 5.8% of beats have no majority at all.

## C. What kind of disagreement? (share of disagreeing beat-pairs; compatibility effect from E)

| kind | share of disagreements | mean |ΔH| over 12 pcs | max |ΔH| |
|---|---|---|---|
| same root + family, one adds tones (C vs Cmaj7, Am vs Am7) | 28.4% | 0.123 | 0.49 |
| different root, weak overlap (Jaccard < 0.5) | 22.3% | 0.260 | 0.69 |
| inversion only | 10.2% | 0.000 | 0.00 |
| different root, strong overlap (Jaccard ≥ 0.5) | 7.9% | 0.139 | 0.44 |
| unrelated (no common pitch class) | 6.7% | 0.397 | 0.75 |
| chord vs N/X | 6.5% | — | — |
| notation only (same set, same root) | 5.4% | 0.000 | 0.00 |
| different root, one contains the other (Am vs C6, pedal) | 4.5% | 0.098 | 0.42 |
| same root, sus vs triad | 4.0% | 0.156 | 0.51 |
| same root, major vs minor | 2.3% | 0.276 | **1.00** |
| same root, power vs full chord | 0.4% | 0.180 | 0.33 |

Most common quality pairs (seconds): maj vs maj with different labels (inversion/notation) 5,082; maj vs a maj on
another root 4,381; **dom7 vs maj 3,828; min vs min7 3,503**; maj vs min on another root ≈ 3,430; maj vs maj7 829.

- Ambiguity is concentrated **within a chord family** (added sevenths, extensions) and in **root reinterpretation**
  of overlapping sets (relative major/minor, C vs Am7, pedal bass). Major-vs-minor conflicts at the same root are
  rare (2.3%) but are the most consequential per beat.
- Only 15.8% of pitch-set disagreements disappear with a ±1-beat shift (26.7% of the "different root, weak overlap"
  class), so most disagreement is interpretive, not timing.
- **Annotator detail differs systematically:** mean pitch classes per chord 3.19–3.41; sevenths/extensions 15.8% (A2)
  to 32.6% (A3) of chord time; inversions 3.7% (A2) to 16.7% (A4); changes per minute 27.9–35.3. A1 and A3 annotate
  more detail than A2 and A4. Detail level is an annotator property, so an "expert-supported" chord set should be
  read as a set of defensible readings at different levels of specificity.

## E. Does disagreement matter for harmonic fit?

On the 19,610 beats where all experts' chords have a frozen quality:
- one expert vs the 4-expert mixture: mean |ΔH| **0.057**; leave-one-out expert vs the other three: **0.078**
  (on the 40 aligned songs) — the **expert floor** for compatibility-vector error against a single annotation;
- 20.4% of disagreeing pairs are practically irrelevant (|ΔH| < 0.05: inversions, notation), 33.2% differ by ≥ 0.2;
- per (beat, pitch class), experts span ≥ ⅓ tier on 32.8% and ≥ ⅔ on 9.1%, a full tier range on 1.1%.

So exact-label accuracy against one annotator overstates harm from added-seventh disagreements (≈ 0.12 mean |ΔH|)
and understates harm from root and major/minor disagreements (0.26–0.40). This is why the compatibility-vector
error, not exact accuracy, is the primary metric of this research.

## D. Recognizer weights vs expert distributions (40 aligned songs; Billboard NNLS chroma; evaluation only)

Expert distribution p = the empirical share of experts per frozen-quality chord set (beats where any expert's chord
is unsupported or N are excluded: share reported in the JSON). With four annotators, p takes only values in
{0, ¼, ½, ¾, 1}: JSD and cross-entropy are coarse, an omitted chord is not necessarily invalid, and p is an
empirical distribution of *annotations*, not of harmony.

| method (frozen on Billboard dev) | weight on expert-chosen sets | top-1 = majority | JSD | cross-entropy | ΔH vs mixture | ΔH vs one expert | max weight | ρ(entropy, expert entropy) |
|---|---|---|---|---|---|---|---|---|
| production | 0.427 | 0.342 | 0.416 | 7.47 | 0.128 | 0.140 | 0.82 | 0.05 |
| calibrated τ, acoustic only | 0.185 | 0.344 | 0.467 | 2.85 | 0.137 | 0.165 | 0.20 | 0.14 |
| cosine sharp | 0.420 | 0.339 | 0.405 | 5.33 | 0.123 | 0.136 | 0.77 | 0.03 |
| + key prior (sharp) | 0.678 | 0.563 | 0.275 | 4.29 | 0.100 | 0.108 | 0.89 | 0.21 |
| + HMM learned (calibrated) | 0.619 | 0.601 | 0.240 | 1.93 | 0.088 | 0.110 | 0.67 | 0.21 |
| combined (sharp) | 0.736 | 0.604 | 0.261 | 5.34 | 0.087 | **0.092** | 0.97 | 0.17 |
| combined (calibrated) | 0.647 | 0.591 | **0.238** | 2.14 | **0.085** | 0.105 | 0.73 | 0.18 |
| combined, placebo priors (sharp) | 0.769 | 0.631 | 0.245 | 5.18 | 0.088 | 0.092 | 0.97 | 0.20 |
| expert floor (one expert vs the other three) | | | | | | 0.078 | | |


- **The production weights put 57% of their mass on chords no expert chose**, with a mean top weight of 0.82.
- The best candidates halve the gap to the expert floor: 0.092 against one expert vs the floor 0.078 (production
  0.140). Against the mixture, calibrated and sharp combined methods are equal (0.085 vs 0.087); the calibrated one is
  much closer in distribution (cross-entropy 2.14 vs 5.34).
- **Model uncertainty tracks expert disagreement only weakly** (ρ ≤ 0.21 for every method, 0.05 for production): a
  confident estimate is no guarantee that experts agree. An explicit ambiguity estimate cannot be read off the chord
  weights alone; the chord-identity spread and the rule band remain the right places to report it.

## Implications

1. Treat weights as relative plausibility over *defensible readings*; do not expect them to match expert
   proportions (ρ ≈ 0.2).
2. Errors that matter are root reinterpretations and major/minor flips, not missing sevenths.
3. 0.078 is the realistic floor for compatibility error against one annotation; the best methods are at 0.085–0.092.
