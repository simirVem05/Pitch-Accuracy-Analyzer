# Chroma representation — cross-dataset summary

| evidence | finding |
|---|---|
| GuitarSet, real audio vs sounding notes | CENS (production) represents 86.8% of sounding pitch classes, 11.7% of played chord tones weak; log raw CQT keeps more weak tones (93.5% / 5.8%) but adds spurious mass; STFT (76.7% / 22.6%) and HPSS-harmonic CQT (74.4% / 23.9%) lose tones. ~47% of CENS mass sits on non-sounding pitch classes; harmonic partials explain only a small excess (0.060 vs 0.048 per pc). |
| GuitarSet, recognition (dev) | at beat level CENS is best (log raw CQT +0.003 to +0.005 MAE, CQT +0.017, HPSS +0.026, STFT +0.04 to +0.05); at bar level log raw CQT is slightly better (0.094 vs 0.099). |
| POP909 rendered piano | production CENS on audio ≈ exact note durations (MAE 0.087 vs 0.091): extraction is not the bottleneck on clean piano. |
| Billboard | NNLS only (precomputed). Production recognizer on NNLS: MAE 0.132, exact 37%, comparable to experiment 5's 34% exact on our own CENS against crowd labels; no CENS-vs-NNLS comparison on the same audio is possible (no audio). |
| learned (data-derived) templates | improve exact accuracy on GuitarSet (+2 pts) and POP909, but worsen compatibility error on GuitarSet (+0.017) and Billboard (+0.004 at sharp τ); they are fitted to a feature domain and spread weight onto overlapping sets. |
| harmonic-weighted templates | no gain on Billboard (MAE equal to Pearson at sharp τ). |
| cosine vs Pearson | at equal sharpness cosine beats Pearson on every dev set (Billboard −0.004, POP909 audio −0.004, POP909 symbolic −0.003); vs production held-out: Billboard −0.005, GuitarSet −0.004 (n.s.; instructed −0.006 significant). It removes Pearson's structural preference for two-note templates (Paradise: F5 26.7% → 2.2% of beats). |

**Recommendation:** keep the production tuning-corrected CENS of `other`. Change the template score from Pearson to
cosine. A second representation (log raw CQT) is not justified by the evidence (+0.005 at beat level). NNLS chroma
could not be evaluated on our domain and remains untested.

**Why cosine.** Pearson correlation mean-centres both vectors. For a binary template with m ones out of 12, the
centred template puts +(12−m)/12 on chord tones and −m/12 on the rest, so a 2-tone template (power chord) rewards
its two tones most strongly and penalises everything else least. When F and C dominate and A♭ is present but
weaker (Paradise 2.90 s: F 1.00, C 0.61, A♭ 0.46, A 0.19), the third *lowers* the Fm correlation below F5's
(0.654 vs 0.704). Cosine similarity of the raw chroma has no such centring and credits a present third.
