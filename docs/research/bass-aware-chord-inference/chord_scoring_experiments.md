# Bass-aware chord scoring: which bass model?

Code: `bassinf.py` (`p_table`, `bass_scores`), `chord_scoring_dev.py` → `results/chord_scoring_dev.json`. **Dev only,
descriptive.** The frozen selection is in `audio_select.py` / `bb_select.py`.

**Setup.**
- Temporal settings are fixed: no HMM (τ = 0.02), or the learned HMM at D's intermediate settings (τ 0.05, p 0.5).
- Each row is the best β ∈ {0.5, 1, 2, 3}.
- **Demucs domain:** mean of BS dev and P2 dev compatibility MAE.
- **Billboard:** a deterministic 150-song subset of Billboard dev, NNLS bass chroma.

**Bass models compared.** All are P(observed bass interval | quality), entering as the log-likelihood ratio against
a uniform bass, B = log(12 · Σ b̃ · P), or its linear form 12 · Σ b̃ · P − 1:

| table | P(interval \| quality) |
|---|---|
| `root` | 0.7 on the root, the rest uniform over all 11 intervals |
| `root9` | 0.9 on the root |
| `tones` | uniform over chord tones (constituent-only) |
| `inversion` | 0.6 on the root, the other chord tones share the rest, 0.02 floor elsewhere |
| `empirical` | learned on P2 dev (Demucs domain) or Billboard dev (NNLS), shrunk to the pooled table with 10 s of pseudo-evidence |

## Results (best MAE per option; lower is better)

| option | Demucs, no HMM | Demucs, learned HMM | Billboard 150, no HMM | Billboard 150, learned HMM |
|---|---|---|---|---|
| **no bass** | 0.0470 | 0.0328 | 0.1337 | 0.0999 |
| root | 0.0443 | 0.0265 | 0.1281 | **0.0918** |
| root9 | 0.0444 | 0.0270 | **0.1280** | **0.0918** |
| tones (constituent only) | 0.0438 | 0.0281 | 0.1333 | 0.0996 |
| inversion | 0.0434 | 0.0257 | 0.1285 | 0.0924 |
| empirical | **0.0430** | **0.0247** | 0.1285 | 0.0923 |
| log form (best) | 0.0433 | 0.0255 | 0.1280 | 0.0919 |
| linear form (best) | 0.0430 | 0.0247 | 0.1281 | 0.0918 |
| q as aggregated | 0.0431 | 0.0247 | — | — |
| q = 1 when any bass | 0.0430 | 0.0247 | 0.1281 | 0.0920 |
| best pYIN · longest | 0.0433 | 0.0257 | — | — |
| best pYIN + chroma | 0.0433 | 0.0256 | — | — |
| best CREPE tiny · dur | 0.0430 | 0.0247 | — | — |
| best low-band chroma | 0.0439 | 0.0259 | — | — |

Root accuracy, P2 dev:

| | no HMM | learned HMM |
|---|---|---|
| no bass | 0.815 | 0.855 |
| best bass | 0.875–0.885 | 0.92 |

Billboard 150:

| | no HMM | learned HMM |
|---|---|---|
| no bass | 0.655 | 0.732 |
| best bass | 0.734 | 0.806 |

## Findings

1. **The root preference carries the gain.**
   - Constituent-only scoring (`tones`, any chord tone in the bass equally good) gives almost nothing on Billboard:
     0.0996 vs 0.0999 with the HMM.
   - It is the weakest bass option in the Demucs domain with the HMM.
   - What the bass contributes is mostly "**which** pitch class is the root", not "the bass is in the chord".
2. **Root-only and root-preferring-with-tone-mass tables are within about 0.001 of each other.** The extremes are
   root ρ = 0.9 and `inversion` ρ = 0.6. The learned table is best in the Demucs domain by 0.001. The theory-based
   `inversion` table was frozen for the recommendation because it does not depend on the P2 dev bass
   distribution, which is constructed. It costs at most 0.001 MAE on dev.
3. **Log vs linear evidence:** a difference of 0.0000–0.0008. Not a decision driver. The log form is the proper
   likelihood ratio and is exactly neutral at q = 0.
4. **The reliability mode makes no difference on dev**, because dev bass stems are rarely empty. It matters on
   failure cases: Paradise, where q differs by extractor, and BS eval. That is why q is kept.
5. **Extractors differ by ≤ 0.0012 MAE in chord inference**, much less than at frame level. Per-beat aggregation
   removes most extractor differences. The choice should be made on robustness (behaviour on silence) and cost.
6. **Bass helps the frame-independent model too**, but less: no-HMM gains are 0.004 and 0.006 against 0.008 and
   0.008 with the HMM.

## Interpretations vs sets

See `inversion_and_root_inference.md`. Interpretation states and set states give the same MAE within ±0.0006 on
every eval set.
