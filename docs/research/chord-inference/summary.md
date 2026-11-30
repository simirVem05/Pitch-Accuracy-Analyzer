# Summary — chord inference and hypothesis weighting for Axis 1

Research only (2026-11-29). Production code, Table B, context rules, Axis 2 and the feature store are unchanged.
Distinguish: **[published]** literature; **[measured]** our experiments (held-out unless marked dev); **[hypothesis]**
untested.

## What was found

1. **The production weights are the biggest problem, not the chroma.** [measured] ECE 0.45–0.48; 57% of weight on
   chords no CASD expert chose; in low-evidence beats (34% of Billboard time, 76% of GuitarSet, 77% of Paradise) the
   τ = 0.02 softmax is ≥ 0.9 confident 37–54% of the time while right 24–37%.
2. **F5 is mostly a Pearson artifact, partly real.** [measured] Mean-centring makes two-note templates win whenever
   a third is present but weaker; cosine similarity removes this (Paradise F5 26.7% → 2.2% of beats; at 2.90 s A♭
   0.46 vs A 0.19 supports Fm7). But thirds are also genuinely absent: 19.8% of POP909 beats, 16.9% of GuitarSet
   instructed-triad beats, 20.9% weak in Billboard chroma; annotators still write the triad.
3. **Chroma itself is adequate.** [measured] Production CENS is the best normalised chroma at beat level on real guitar
   audio (86.8% of sounding pitch classes represented); STFT and HPSS are worse; extraction is not the bottleneck
   on clean piano (symbolic ≈ audio). Chroma does carry little bass (max = lowest string 50%).
4. **Temporal context is the most robust improvement.** [measured] Forward–backward marginals with learned
   root-motion/quality transitions: −0.018 to −0.038 compatibility MAE on all six held-out conditions, transferred
   from Billboard labels to GuitarSet audio, insensitive to vocal leakage, and remove beat-to-beat flicker.
5. **Most "key prior" gain is chord-type frequency.** [measured] A song-independent chord-quality prior reproduces
   85–93% of the key prior's gain; a tritone-wrong key hurts. The genuinely tonal part is small but helps choose
   major vs minor on weak thirds. Corpus priors bias toward major (Paradise: F major appears on 65–77 beats).
6. **Calibration and compatibility error conflict, unless context is good.** [measured] Calibrated weights alone
   raise MAE on every dataset (+0.005 to +0.029) while lowering squared error and severe errors; with context the
   gap is 0.003 (POP909) to 0.014 (Billboard). What H should mean is a project decision.
7. **Expert ambiguity is mostly within a family and in root reinterpretation.** [measured] CASD: exact label agreement
   47%, pitch-class set 56%, root 77%; added-tone disagreements cost 0.12 |ΔH|, root/major-minor disagreements
   0.26–0.40; the inter-expert compatibility floor is 0.078. Model uncertainty barely tracks expert disagreement
   (ρ ≤ 0.21).
8. **Best systems approach the expert floor.** [measured] Combined (sharp): Billboard 0.132 → 0.084, POP909 audio
   0.087 → 0.036, GuitarSet 0.113 → 0.073; CASD vs one expert 0.140 → 0.092 (floor 0.078).
9. **Bass helps roots, not compatibility.** [measured] Billboard root accuracy +5.6 pts, compatibility −0.008.

## Recommendation (see `proposed_algorithm.md`)

Minimal first change: **cosine template score + HMM forward–backward marginals with learned transitions**, one
weighting rule for all beats (γ gate and the τ = 0.02 branch removed as weighting mechanisms; excess fit and κ kept
as diagnostics/abstention). Then label ~10 songs in our own domain to choose and fit the operating point, and only
then consider a **mode-aware** chord-type/key prior. Not recommended now: vocabulary expansion, learned templates,
alternative chroma, a learned recognizer.

## Reports

`README.md` lists every report, script and result file.
