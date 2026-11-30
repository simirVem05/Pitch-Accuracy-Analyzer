# Proposed revised chord-inference architecture

Scope: chord candidates and weights only. The compatibility function (Table B, rule band, context rules), the
note aggregation and Axis 2 are unchanged. The vocal never enters. Every element below is ranked by evidence; none
is implemented in production.

## Mathematical form

Per beat segment t (production beat grid, κ abstention unchanged):

1. **Observation.** v_t = mean tuning-corrected CENS of `other` over the segment (unchanged).
2. **Acoustic score.** s_t(k) = cos(v_t, b_k) for the 112 binary set templates b_k (replaces Pearson + permutation
   null + γ gate).
3. **Optional chord-type prior.** g_t(k) = s_t(k)/τ + λ_q · log π(q(k)), with π a song-independent chord-quality
   frequency (rotation-invariant; learned from labelled pop corpora). See ranking: promising but carries a
   major-mode bias.
4. **Temporal marginals.** Emissions e_t(k) = exp(g_t(k)); transitions A(k→k') = p_stay if k = k', else
   (1 − p_stay) · T(q(k), root interval, q(k')) / Σ (rotation-invariant root-motion/quality table learned from labels).
   Weights w_t = forward–backward posterior marginals P(c_t = k | v_1..v_n). Marginals, not a decoded path, so every
   beat keeps a distribution.
5. **Expected compatibility** (unchanged): H(n) = Σ_t overlap(n, t) Σ_k w_t(k) · tiers_k(pc(n)).
6. **Reported uncertainty.** Chord-identity spread and rule band as now; top weight as the evidence measure
   (AUROC 0.74–0.79 for correctness when calibrated, vs 0.68–0.70 for excess fit); keep excess fit and
   informativeness as diagnostics only; κ abstention unchanged.

The temperature τ and p_stay define the operating point:
- **calibrated** (τ, p_stay fit by NLL on labelled data in our own domain): weights are relative plausibility close
  to probabilities; lowest squared compatibility error and far better calibration; ≈ 0.01–0.015 higher absolute
  error than the sharp point.
- **sharp** (τ ≈ 0.02 for cosine, sticky p_stay): lowest absolute compatibility error, overconfident weights.
This is a project decision about what H should mean (`chord_weighting_analysis.md`). Values from this research
cannot be copied to production directly: the CENS-domain calibration evidence comes from GuitarSet, where the
calibrated HMM did not transfer.

## Ranked improvements

| rank | change | expected benefit (held-out compatibility MAE) | strength of evidence | cost / complexity |
|---|---|---|---|---|
| 1 | **Pearson → cosine template score**, one softmax for all segments (drop the γ excess-fit shares and the τ = 0.02 low-evidence branch) | −0.003 to −0.005 vs Pearson at equal sharpness (all dev sets); held-out vs production Billboard −0.005, GuitarSet −0.004 (n.s.); removes the F5 artifact | small but consistent; Paradise mechanism explained | trivial; numpy; removes the 200-permutation null (faster) |
| 2 | **HMM forward–backward marginals with learned rotation-invariant transitions** | −0.018 to −0.038 alone | 6/6 conditions significant; transfers Billboard labels → GuitarSet audio; robust to vocal leakage | small: one K×K matrix (112²), O(n·K²) per song (milliseconds); transitions learned offline from Billboard labels |
| 3 | **Choose and fit the operating point on in-domain labels** (calibrated vs sharp) | calibration ECE 0.45 → 0.10–0.16; NLL 6.6 → 0.9–1.8 | strong on Billboard/POP909; failed to transfer to GuitarSet | needs labelled Demucs-CENS data (listener-verified chords for ~10 songs, as experiment 5 recommended) |
| 4 | chord-type prior (λ_q) | −0.025 to −0.040 alone; most of a key prior's gain | 6/6 significant, **but** biased toward major in minor/modal songs (Paradise) | trivial; needs a mode-aware version and a minor/modal evaluation before use |
| 5 | soft key prior (tonic from accompaniment) | ≈ −0.004 to −0.007 beyond the chord-type prior; helps major/minor choice on weak thirds | real but small; most leakage-sensitive context | small; estimate the key from vocal-free frames; needs mode |
| 6 | repetition (similar contexts elsewhere in the song) | −0.026 to −0.035 alone on whole songs, overlaps the HMM | whole songs only | moderate (n² similarity) |
| 7 | bass root prior (from a bass feature, never summed into the chroma) | −0.002 to −0.008; root accuracy +5 pts | Billboard NNLS bass only; Demucs bass untested | moderate (bass chroma or CREPE on the bass stem) |
| — | rejected: calibrated temperature without context; context fill; learned templates across domains; HPSS / STFT chroma; frame-level observations; hard diatonic filters | worse or no gain | measured | — |
| — | not recommended now: vocabulary expansion (maj6, min6, add9, dim7, sus7…) | coverage only: 88% of Billboard chord time is already a frozen quality, 9.9% reduces to one | annotation statistics; recognition not tested | requires new compatibility rows — a Table B extension, not a recognizer change |

## Minimal first integration (if approved)

Rank 1 + rank 2 with the sharp operating point (no corpus key/quality prior), because it is the combination with
the strongest and most transferable evidence that introduces no major-mode bias: on held-out data,
the learned-transition HMM on the dev-selected acoustic score gave −0.032 (Billboard, cosine), −0.037 (POP909 audio,
learned templates), −0.019 (GuitarSet, cosine); on Paradise it
removes the F5 artifact and the beat-to-beat flicker. Then collect in-domain labels to decide the operating point
(rank 3) and to test a mode-aware chord-type/key prior (ranks 4–5).

## Deterministic vs learned recognition

A learned front end is not justified yet: the deterministic template + HMM system reaches 0.085–0.092 compatibility
error against CASD experts where the inter-expert floor is 0.078, and its remaining errors are dominated by
genuinely ambiguous evidence (absent thirds, root reinterpretation) that a full-mix-trained model would not see in a
Demucs `other` stem either. Available pretrained models (madmom maj/min, crema 170-class, BTC) are trained on full
mixes, have vocabularies that must be mapped to our 11 qualities, and add heavy dependencies; none was evaluated.
