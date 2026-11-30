# Limitations

**Domain.** None of the labelled data is our production domain (Demucs `other` stem → tuning-corrected CENS of a
commercial mix). Billboard is NNLS chroma of full mixes; GuitarSet is solo guitar; POP909 audio is a clean
synthetic piano; CASD has no audio of its own (Billboard features, 40 aligned songs). Parameter *values* (τ, p_stay,
λ) therefore do not transfer; directions do. The calibrated HMM did not transfer to GuitarSet.

**References are not ground truth.** Single annotations (Billboard, GuitarSet, POP909) embody one annotator's level
of detail; CASD shows pairwise exact agreement of 47% and a compatibility floor of 0.078. POP909 chords were
annotated with the melody available, so ~20% of beats are accompaniment-ambiguous by construction. Compatibility
vectors measure agreement with Table B, not listener judgements of harmonic fit.

**Timing.** Billboard's beat grid comes from the annotation's own bar lines (94% of chord changes on a beat), i.e.
better than a beat tracker; the 0.5 s-grid replication mitigates but does not remove this. GuitarSet beats are
annotated. Paradise and production use librosa beat tracking with known failure modes (drumless sections, tempo
octave).

**Vocabulary.** Only references whose quality is one of the 11 frozen qualities were scored (88% Billboard, 72.5%
GuitarSet performed); POP909 set-identical readings were merged (C6 = Am7). Vocabulary expansion was assessed by
coverage only.

**Selection.** Several dev optima sat at grid edges and were extended once (p_stay, λ, α); greedy combination can
overfit dev; the combined configurations differ per dataset. Each held-out split was evaluated once, but many
configurations were evaluated on it (≈ 30 per dataset) — read the single-factor rows as the primary evidence and the
combined rows as an upper envelope. CIs are song-cluster bootstrap; POP909 audio has only 36 held-out pieces;
GuitarSet held-out has 5 progressions × 6 players (progressions are the grouping unit, players repeat).

**Not tested:** NNLS chroma on our domain; Demucs bass-stem features; mode-aware key priors; abstention policies
other than κ; one-beat chords under sticky HMMs (11% of Billboard chords last ≤ 1 beat); refitting τ jointly with
the HMM on CENS; any pretrained or learned chord recognizer; vocal independence of the calibrated HMM; real vocals
(the vocal-independence test used a synthetic voice on two progressions).

**Prior research reused, not repeated.** Experiment 4's priors were re-tested only in the placebo-controlled form
(chord-quality frequency vs key vs wrong key); its repetition prior was replaced by a simpler nearest-context
average. Experiment 3's "chroma blend" rejection concerned blending chroma into the *compatibility* score and was
not re-tested; the "context fill" here blends chroma into the *observation*, a different operation.

**Data handling.** Two external additions outside the repo and outside `Research-PAL`: the GuitarSet download and
the extracted Billboard archives. CASD is CC BY-NC-SA 4.0 (non-commercial); POP909 songs are copyrighted;
per-note detail of Paradise and all bulky caches live in Git-ignored `data/experiment_archives/`.
