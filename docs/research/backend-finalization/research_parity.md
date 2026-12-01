# Research-to-production parity (Axis 1)

The reference is the frozen research configuration **F_pyin at the intermediate (MSE) operating point**
(`ml/experiments/axis1_bass_aware_inference/results/frozen_audio.json` → `frozen.compat_mse.F_pyin`):
τ 0.05, p_stay 0.5, learned transitions, β 2, `inversion` table, pYIN · longest · 0.1, q as aggregated,
bass-informed transitions κ_b = 0.

## Method

The research code imports the retired production Axis 1 module, so the references were produced from the
**pre-migration revision** `dcdc67e8` in a separate worktree:

```
git worktree add /tmp/pam_premigration dcdc67e8
ln -s "$PWD/data" /tmp/pam_premigration/data
python ml/experiments/backend_finalization/research_reference.py --premigration /tmp/pam_premigration
python ml/experiments/backend_finalization/build_axis1_transitions.py     # writes + verifies the artifact
python ml/experiments/backend_finalization/axis1_parity.py                # production vs references
```

Bulky references are in the Git-ignored `data/experiment_archives/backend_finalization/research_reference/`.
Results are in `ml/experiments/backend_finalization/results/axis1_parity.json`.

These recordings were all used in the research, as dev, eval or diagnostic material. **This is an implementation
check, not new evidence of accuracy.**

## Results

| stage | fixtures | max \|production − research\| |
|---|---|---|
| transition switch matrix (132 × 132) | Billboard dev artifact | **0.0 (bitwise)** |
| fresh pYIN f0, voiced probability (float64) | 88 stems (80 BS, 8 P2) | **0.0** |
| pYIN pitch classes | 88 stems | **0 mismatching frames** |
| per-beat bass b, q (fresh tracks) | 88 stems | **0.0** |
| per-beat bass b, q (cached research tracks) | 176 recordings | **0.0** |
| cosine scores A | 176 recordings | **0.0** |
| bass log-likelihood B | 176 | 5.6e-16 |
| logits g | 176 | 1.8e-15 |
| forward–backward weights W | 176 | 1.5e-15 |
| set weights | 176 | 1.5e-15 |
| compatibility vectors H | 176 | 1.4e-15 |
| Paradise per-beat weights (saved stems) | 362 beats | 8.9e-16 |
| Paradise per-note harmonic fit | 269 scored notes | 7.8e-16 |

The 176 recordings are BS dev and eval plus P2 dev and eval, each clean and Demucs.

Paradise song-level, controlled (saved stems and saved notes):

| | research | production |
|---|---|---|
| harmonic-fit index | 0.754958 | 0.754958 |
| context-adjusted index | 0.770841 | 0.770841 |
| notes scored | 269 | 269 |
| F5 share | 0 | 0 |
| F-rooted share | 0.739 | 0.739 |
| B♭-rooted share | 0.230 | 0.230 |

The expected references were ≈ 0.755 / 0.771 / F5 ≈ 0 / F ≈ 74% / B♭ ≈ 23%, and all are reproduced.

## Discrepancies, all explained

Three integration corrections were made after parity was established. Each is documented in
`implementation_summary.md`.

1. **All-zero chroma is uninformative.**
   - The research and chord_v1 `informativeness` returned 1.0 (maximally informative) for an all-zero vector.
   - Production returns 0, so the segment abstains.
   - Effect: 1 of 22,384 fixture segments (P2 piece 448, clean), with no bass on that beat. Every other segment's
     values stay within 1.5e-15.
2. **Exactly neutral bass at q = 0.**
   - The research log-likelihood left ±4.4e-16 at q = 0, and this differed between interpretations.
   - Production sets it to exactly 0, which accounts for the 1e-15-level differences above.
3. **Silent-accompaniment segments abstain.**
   - Segments whose `other` band amplitude is below 1% of the song median abstain.
   - The research fixtures carry no band energies, so this is measured separately.
   - On Paradise, 8 of 362 beats are affected; the index moves from 0.75495776 to 0.75495779 and the scored notes
     stay at 269.
