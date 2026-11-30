# Proposed final algorithm: bass-aware chord inference over interpretations with temporal marginals

**Status: research recommendation for review, not implemented.** The configuration is `F_pyin` at the
intermediate (MSE) operating point, frozen in `results/frozen_audio.json` → `frozen.compat_mse.F_pyin`. Evidence:
`ablation_results.md`.

## 1. Inputs

From the canonical pipeline, all unchanged:
- **Accompaniment chroma.** Demucs `other` → tuning estimate (semitones, also the shared bass tuning) →
  tuning-corrected CENS.
- **Beat segments.** Production beats from the drums stem → segments t = 1…n with edges e_t (`beat_segments`) and
  segment-mean chroma v_t ∈ ℝ¹² (`segment_mean_chroma`).
- **Chroma informativeness** Ic_t = 1 − H(v_t / Σv_t) / log 12, and **κ** = 0.0139 (production).
- **Bass stem.** The Demucs `bass` stem, separated today but unused.

**The vocal stem is never an input.** It is read only by the accompaniment guard, as today.

## 2. States

The states are the 132 root-and-quality **interpretations** i = (quality q_i, root r_i): the 11 frozen qualities ×
12 roots.
- k(i) is the interpretation's pitch-class set in the 112-set vocabulary.
- row_i ∈ [0,1]¹² is its **own** Table B row, `_rotate(TIER_VALUES[TABLE_B[q_i]], r_i)`.

No compatibility value is invented. Set-mates (sus2/sus4, augmented) share the acoustic score.

## 3. Acoustic score (cosine)

```
A_t(i) = (v_t · T_k(i)) / (‖v_t‖ ‖T_k(i)‖)        T_k = binary template of set k
```

There is no mean-centering: Pearson's centering is what made two-note templates (F5) win when a third is present but
weaker.

## 4. Bass evidence per segment

**Extraction.** pYIN on the Demucs bass stem:
- resampled to 22.05 kHz, 30–400 Hz, frame 4096, hop 220 (10 ms), **no high-pass**;
- per frame: f0, voiced probability c ∈ [0, 1], and pitch class
  p = round(69 + 12·log₂(f0/440) − tuning) mod 12, using the accompaniment tuning.

**Aggregation (`longest`).** Within segment t, keep frames with c ≥ 0.1 and find the longest contiguous run of a
single pitch class (p*, length ℓ). Then

```
b_t = onehot(p*)            q_t = ℓ / (frames in segment t)          (b_t uniform, q_t = 0 if no voiced run)
```

**Reliability mixture.** Absent or unreliable bass becomes uniform, hence neutral:

```
b̃_t = q_t · b_t + (1 − q_t) · 𝟙/12
```

## 5. Bass likelihood (not a vocal score)

```
B_t(i) = log( 12 · Σ_iv  b̃_t[(r_i + iv) mod 12] · P(iv | q_i) )
```

The `inversion` table P(iv | q):
- 0.6 on the root (iv = 0);
- the other chord tones of q share 1 − 0.6 − 0.02 · (12 − |q|) equally;
- 0.02 on each non-chord interval.

B_t(i) = 0 for every i when q_t = 0: the bass is exactly neutral. **The bass only re-weights chord hypotheses.** It
never touches a sung note's tier.

## 6. Emission logits

```
g_t(i) = A_t(i) / τ + β · B_t(i)          τ = 0.05, β = 2
```

Uninformative segments (Ic_t < κ) get g_t(i) = 0 (flat). They neither inform nor are informed by the chain, and are
abstained in step 8.

## 7. Temporal model: forward–backward marginals

The transition is a self-transition plus a learned, rotation-invariant switch distribution:

```
P(s_t = j | s_{t−1} = i) = p · [i = j] + (1 − p) · S(i → j)
S(i → j) ∝ N(q_i, (r_j − r_i) mod 12, q_j) + 1   for j ≠ i,   S(i → i) = 0
```

- p = 0.5.
- N are counts of reference interpretation changes in **Billboard dev**: 504 songs, real harmony, never the
  evaluation songs. They ship as an 11 × 12 × 11 tracked artifact.
- Emissions L_t(i) = exp(g_t(i) − max_i g_t(i)).
- **Forward–backward** marginals w_t(i) = P(s_t = i | all segments), not Viterbi. Viterbi gives no weights.

## 8. Outputs per segment

```
w_t(i)      interpretation weights (NaN if Ic_t < κ)
W_t(k)      = Σ_{i: k(i) = k} w_t(i)          set weights (for the production identity spread / rule band)
H_t         = Σ_i w_t(i) · row_i ∈ [0,1]¹²     compatibility vector consumed by the unchanged note aggregation
root_t(r)   = Σ_{i: r_i = r} w_t(i)            root marginal (reportable as "root confidence"; see calibration)
```

Unchanged downstream:
- note → segment overlap weighting, the local-reference mask, the context rules (PASSING / NEIGHBOR / SUSPENSION /
  ANTICIPATION), the rule band (from W) and the identity spread (from W);
- the song index and the context-adjusted index.

## 9. Pseudocode

```python
def chord_weights_v2(V, Ic, bass_track, edges, A_switch):
    A  = cosine(V, BINARY_TEMPLATES)[:, SET_OF]            # (n, 132)
    b, q = aggregate_longest(bass_track, edges, thr=0.1)    # (n, 12), (n,)
    bt = q[:, None] * b + (1 - q[:, None]) / 12
    M  = P_TABLE[QIDX[None, :], (arange(12)[:, None] - ROOT[None, :]) % 12]   # (12, 132)
    g  = A / 0.05 + 2.0 * log(12 * bt @ M)
    abst = Ic < KAPPA
    g[abst] = 0.0
    L  = exp(g - g.max(1, keepdims=True))
    w  = forward_backward(L, p_stay=0.5, switch=A_switch)   # (n, 132) marginals
    w[abst] = nan
    H  = w @ ROWS                                           # (n, 12)
    W  = sum_by_set(w)                                      # (n, 112)
    return w, W, H
```

## 10. What is kept as diagnostics only

- **Excess fit** (Pearson minus the 200-permutation null median) and the γ = 0.10 status. They are a real confidence
  signal (AUROC 0.79 in experiment 5), and are still used by the accompaniment guard.
- The bass reliability q_t, the bass pitch class, and whether it is the top interpretation's root, another chord
  tone, or neither.
- **Never** surface w_t(i) as a probability. The top-interpretation ECE is still 0.11–0.17. The root marginal is
  close to calibrated (ECE 0.02–0.05 on P2 eval) and may be shown as root confidence, labelled as an estimate.

## 11. Failure modes (measured)

| situation | behaviour |
|---|---|
| Demucs loses the bass (upright or synth basses, quiet bass, sparse lines) | q → 0, neutral: weights equal the no-bass configuration (BS eval: no significant change against D) |
| genuine inversions | bass pulls toward the wrong root (P2 inverted root accuracy 0.74 → 0.56); compatibility cost is smaller (+0.03 MAE on those segments) |
| pedal under changing harmony | bass pulls toward chords on the pedal (Paradise B♭-family share 35% → 23%) |
| bass-only passage (no informative `other`) | abstained (κ test), never assigned a chord from the bass |
| vocal leakage, including a low, doubled vocal | no top-chord change and no bias toward the sung pitch classes in any tested variant |
| real articulated bass lines | pYIN's run-share q is lower than on synthetic sustained notes (Paradise median 0.31), so the bass acts weakly |

## 12. Calibrated variant (alternative)

Same structure, with:
- τ = 0.08, β = 1;
- q replaced by √q;
- bass-informed self-transition p_t = 0.5 · (1 − 0.5 · d_t), where d_t is the total-variation change of b̃
  between t−1 and t.

It has lower NLL (P2 eval 1.19 vs 1.54), similar MAE on P2 (0.048), and +0.004 MAE on BS eval.
