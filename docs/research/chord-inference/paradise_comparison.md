# Paradise (Sade) — diagnostic comparison after the research

Diagnostic only; nothing was selected on it. Script `paradise_diagnostic.py`; results
`results/paradise_comparison.json` (numbers), per-beat timelines in the Git-ignored archive. Inputs: the saved
consolidated-run stems (`paradise_consolidated/stems/`) and the same 278 canonical notes. Only the chord weights
change; note aggregation, local-reference masking, κ abstention, Table B and the context rules are the production
functions. **Validation:** with production weights the script reproduces the stored harmonic-fit index 0.7483 and
context-adjusted index 0.7606 exactly. Candidates use the configurations selected on GuitarSet (closest domain:
real instrumental audio, CENS, beats) and Billboard-dev chord statistics.

| candidate | harmonic-fit | context-adj. | rule band | identity spread | F5 share | Fm/Fm7 share | top-chord changes | one-beat flips | mean max weight | notes changed ≥ ⅓ |
|---|---|---|---|---|---|---|---|---|---|---|
| production | 0.748 | 0.761 | 0.618–0.786 | 0.084 | **26.7%** | 13.4% | 246 | 19 | 0.82 | — |
| cosine sharp | 0.749 | 0.759 | 0.645–0.768 | 0.189 | 2.2% | 26.9% | 258 | 26 | 0.55 | 10 |
| + quality prior | 0.748 | 0.760 | 0.620–0.788 | 0.136 | 0.0% | 23.5% | 219 | 19 | 0.69 | 11 |
| + key prior | 0.750 | 0.765 | 0.636–0.794 | 0.103 | 0.3% | 27.7% | 193 | 22 | 0.74 | 13 |
| + HMM uniform | 0.755 | 0.771 | 0.650–0.779 | 0.051 | 2.2% | 41.0% | 81 | 3 | 0.87 | 23 |
| + HMM learned | 0.765 | 0.780 | 0.657–0.791 | 0.087 | 0.0% | 37.0% | 102 | 4 | 0.81 | 29 |
| combined sharp (HMM learned + key) | 0.743 | 0.765 | 0.632–0.790 | 0.046 | 0.0% | 32.8% | 97 | 3 | 0.87 | 25 |
| combined calibrated (key + fill) | 0.737 | 0.749 | 0.607–0.778 | 0.149 | 13.7% | 21.3% | 190 | 15 | 0.41 | 10 |
| calibrated acoustic only | 0.721 | 0.728 | 0.593–0.759 | 0.188 | 26.7% | 13.4% | 246 | 19 | 0.30 | 2 |

## What changed and why

- **F5 almost disappears** under any cosine-based candidate — the Pearson preference for two-note templates was the
  main cause, not missing harmony. At 2.90–3.51 s (production F5 0.92, excess fit −0.069) the chroma is F 1.00,
  C 0.61, **A♭ 0.46**, E♭ 0.32, A 0.19: the minor third is present at 2.4× the major third, and the candidates read
  Fm7 (cosine 0.41 weight; HMM 1.00).
- **Chord identities stabilise**: HMM candidates reduce top-chord changes from 246 to 81–102 and one-beat flips
  from 19 to 3–4. At 5.29 s production's Ddim (D 0.69, F 1.00, A♭ 0.48, with B♭ 0.47 in a B♭-dominated passage)
  becomes B♭7 — the same notes read as a rooted dominant in context.
- **B♭ vs B♭7 becomes a real, visible ambiguity.** Where A♭ (♭7 of B♭) is present at ~0.45 next to strong B♭/D,
  the learned HMM chooses B♭7 with 0.92–0.98 weight. The audio supports both; the near-certain weight is itself an
  overconfidence the sharp operating point does not fix.
- **Corpus priors bias toward major.** The quality and key priors make F *major* a frequent top chord (65–77
  beats), because the Billboard tables are major-dominated and mode-agnostic. Paradise's chroma (song mean A♭ 0.45,
  A 0.42, D 0.57, E♭ 0.51; Fm7–B♭ vamp) is consistent with F dorian, so this is the predicted failure mode, not an
  improvement. HMM-only candidates do not show it (F major rare; Fm7 dominant).
- **Harmonic-fit moves little at song level** (0.737–0.765 vs 0.748) because the gains and losses cancel; per note,
  10–29 notes move by ≥ ⅓ tier. By sung pitch class under the learned HMM: E♭ +0.23 (now the seventh of Fm7), G♯/A♭
  +0.10, E −0.19 (a clash over Fm7 instead of a tension over F5), **A −0.36** (the few sung A naturals: ⅔ over F5,
  0 over Fm7), F♯ −0.04.
- **The F♯ notes stay low** (they were not caused by chord weighting): ΔH for F♯ is −0.04 to −0.10 under the
  context candidates and +0.13 only under the diffuse cosine-sharp weights.
- **Calibrated weights lower the index** (0.721 acoustic-only, 0.737 with context) because diffuse weights give
  every pitch class partial credit and remove full credit from chord tones.

A lower or higher Paradise index is not evidence either way. What the diagnostic supports is narrower: the cosine
score removes an artificial F5 preference that the chroma does not support; temporal marginals remove beat-to-beat
flicker; and corpus key/quality priors carry a major-mode bias that needs a mode-aware design before they are used.
