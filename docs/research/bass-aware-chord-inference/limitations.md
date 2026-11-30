# Limitations

1. **No real-recording bass ground truth.**
   - **BS:** original synthetic timbres (electric, upright, bright, sub).
   - **P2:** the bass line is *constructed* from the lowest POP909 piano notes. It is not a recorded bass part, and
     it plays the lowest accompaniment note by construction, which favours root-position readings when the
     accompaniment does.
   - **GuitarSet:** a guitar's lowest string, not a bass instrument.
   - **Billboard:** NNLS bass chroma from full mixes. It is a different observation from a separated bass stem, and
     its argmax is a non-chord tone 26% of the time.
   - No real multitrack bass stem with a transcribed line was available.
2. **Chord labels.**
   - P2 uses POP909 `CHORDS`-track labels (human, symbolic). BS uses exact synthetic chords. Billboard (BB-CO) uses McGill
     Billboard expert annotations.
   - Inversions are annotated inconsistently (CASD annotators 3.7–16.7%), so an inversion-level target cannot be
     measured, and the compatibility reference ignores inversions by design.
3. **The Demucs bass stem fails silently on some material.** Upright and sparse lines, pedals, modal progressions
   with an upright tone, and quiet bass are partly or entirely moved into `other`. The model then behaves like the
   no-bass configuration, which is safe but gives no gain. Real jazz and acoustic recordings, outside Demucs's
   training distribution, are the likely victims.
4. **Inversions and pedals are hurt.** Every bass table prefers the root (0.6–0.9), so true inversions lose root
   accuracy (P2 0.74 → 0.56) and pedals pull toward chords on the pedal (Paradise). The overall gain holds only
   because inversions are rare in the evaluated pop material (about 5%). Repertoire with frequent inversions or
   pedals would see less benefit, or harm.
5. **The reliability q is domain-dependent.** pYIN's run-share q was characterised on sustained synthetic notes. On
   Paradise's articulated real bass it is low (median 0.31), so the bass is used only weakly. A calibrated
   reliability needs real stems with labels.
6. **The weights are not probabilities.** The top-interpretation ECE is 0.11–0.30 depending on the operating point.
   Only the root marginal is close to calibrated, and only on P2.
7. **Grid edge and staging.**
   - β = 3 (the grid maximum) was chosen at some sharp operating points.
   - The search was staged rather than joint.
   - The extractor for F was CREPE tiny at two operating points, and F_pyin was added after seeing dev results
     (protocol deviation 9).
8. **The sealed sets are now used.** BS eval and P2 eval have each been opened once. BB-CO was already examined
   (follow-up). Further iteration needs new held-out material.
9. **Short chords.** The sharp operating point's higher self-transition (0.95) costs one-beat chords on BS eval. The
   recommended intermediate point avoids this, but the beat tracker's own limits (drumless sections, tempo octave)
   are untouched.
10. **Cost.** pYIN is about 8 s/min alone and 13–21 s/min under load. CREPE tiny is cheaper but needs an energy gate
    before it can be trusted on silence.
11. **No listener data.** Compatibility remains a theory-derived expected tier. Nothing here shows that the
    bass-aware H agrees better with what listeners hear.
