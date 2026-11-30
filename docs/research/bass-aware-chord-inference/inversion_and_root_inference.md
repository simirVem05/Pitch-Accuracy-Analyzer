# Inversions, root ambiguity, and sets vs root-and-quality interpretations

## 1. States: 112 pitch-class sets or 132 interpretations?

The production vocabulary merges interpretations that share a pitch-class set:
- sus2/sus4: Csus2 = Gsus4;
- augmented: C+ = E+ = G♯+.

That gives 112 sets from 11 qualities × 12 roots. Production scores a set with the *mean* Table B row of its
interpretations. The bass-aware model uses the **132 root-and-quality interpretations** as states. Each
interpretation's compatibility row is **its own Table B row** (`bassinf.ROWS`), so no compatibility value is
invented. The acoustic score is identical for set-mates, because they have the same template. Only the bass term
(and the transitions) can separate them.

`F_sets` is the same configuration as F with set-level states: set-mates share a log-mean-exp score and
compatibility is the production mean row.

| | BS eval Demucs | P2 eval Demucs |
|---|---|---|
| F_sets − F, compatibility MAE (sharp) | +0.0005 [−0.0001, +0.0018] | **+0.0005 [+0.0000, +0.0011]** |

Interpretation states are marginally better on P2: 15 of 24 pieces improve, 9 worsen. The effect is small because
only the sus and aug sets have more than one interpretation. **Recommendation:** keep the 132 interpretations. They
cost nothing and preserve root ambiguity honestly. A sus2/sus4 set with no bass evidence keeps both readings at
half weight each, and its H is the weighted mix of the two real rows: the production average whenever the
interpretations are equally weighted.

## 2. Does bass resolve root ambiguity?

**Root accuracy** is the share of time where the top interpretation has the reference root. Demucs stems, sharp
operating point:

| | baseline | A cosine | B +bass | D +learned HMM | F +bass+HMM | F_pyin |
|---|---|---|---|---|---|---|
| P2 eval, all | 0.831 | 0.824 | 0.882 | 0.848 | **0.927** | 0.924 |
| P2 eval, root-position segments | 0.838 | 0.832 | 0.896 | 0.854 | **0.947** | 0.944 |
| P2 eval, inverted segments (n = 237) | 0.687 | 0.691 | 0.616 | **0.738** | 0.552 | 0.560 |
| P2 eval, bass ≠ root | 0.616 | 0.617 | 0.556 | **0.693** | 0.660 | 0.661 |
| BS eval, inverted (n = 130) | 0.988 | 0.986 | 0.951 | **1.000** | 0.970 | 0.976 |

The root-marginal ECE in P2 eval improves from 0.101 (D) to 0.058 (F); see `weighting_and_uncertainty.md`.

Findings:
1. **Bass resolves the root in root-position harmony**, where the third or root is weak in `other` and the chroma
   alone confuses I with vi, iii, or the relative minor 7th. P2 root accuracy rises from 0.85 to 0.93–0.95 and
   exact accuracy from 0.61 to 0.70. This is most of the bass gain.
2. **Bass hurts genuine inversions.** On inverted segments the root accuracy falls from 0.74 to 0.55–0.56 (P2) and
   from 1.00 to 0.97 (BS). The learned and theory tables put 0.6–0.9 of the mass on the root, so a bass on the third
   pulls toward a chord rooted on that third. Example: C/E with a thin upper voicing reads as Em(♭6)-like E-rooted
   candidates, or as a relative-minor 7th. In pop (inversions are 5–7.5% of chord time in POP909 and Billboard)
   the root-position gain dominates. In styles with frequent inversions (GuitarSet comping 27%, classical
   voice-leading) it would not.
3. **Compatibility suffers less than root accuracy.** A wrong root that shares most pitch classes (C/E vs Em7) often
   still yields a similar H. P2 inverted compatibility MAE: D 0.083 → F 0.113 (+0.03), against +0.19 in root
   accuracy.
4. **The relative-minor ambiguity is real in the labels.** The P2-learned empirical table puts 0.16 of the min7
   bass mass on the ♭3: an "Am7" over a C bass is functionally C6. The bass prefers the C reading. Table B rows
   for Am7 and a C-major reading differ for D, F and B, so this matters for compatibility, and no audio-side signal
   can settle what the annotator meant.

## 3. Which bass table?

The sharp-point selections were:
- **Demucs domain:** `inversion` (root 0.6, other chord tones share 0.4 minus a floor) for pYIN, and the P2-learned
  `empirical` table for CREPE.
- **Billboard NNLS:** `root` and `empirical`.

The pure root table (`root9`, ρ = 0.9) and uniform-over-tones were never chosen. This is consistent with the
annotation statistics (root 0.58–0.84 depending on quality, the rest mostly on the fifth and third).

## 4. Inversion-aware design that would be needed (not tested here)

To stop hurting inversions, the model would need to know when a non-root bass is an inversion and when it is a
different chord. Within one beat the audio does not say this; the evidence is in voice leading (stepwise bass
under a sustained upper structure) and duration. The obvious next experiment is a bass-motion feature: lower the
root preference when the bass moves by step under an unchanged upper chroma. It is **not** in the recommended
algorithm, and nothing here shows that it would work.
