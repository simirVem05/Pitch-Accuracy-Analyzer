# Failure analysis

Failures are attributed per stage, using the rule in `protocol.md`. **Which notes:** generated notes whose Table B oracle value is ≥ ⅔ and that came out poorly (unmatched, wrong pitch class, unscored, or H < expected − 0.25).

**The comparisons used:**
- clean vs full isolates separation
- pitch-track frames isolate pitch tracking from segmentation
- the oracle on detected spans isolates segmentation timing
- re-scoring with the true beats isolates beat tracking

## Note-level attribution

| cause | clean stems | full pipeline |
|---|---|---|
| 1. stem separation (vocal) | — | **67** |
| 1. stem separation (accompaniment) | — | 3 (09 +40 ×2, 08-180 ×1) |
| 2. vocal pitch tracking (CREPE confidence gate / wrong frames) | 13 | 8 |
| 3. note segmentation (merge, fragment, boundary over another chord) | 1 | 16 |
| 4. beat tracking | 0 | 0 |
| 5. chord recognition | 0 | 3 (all in 10b, −30 dB accompaniment) |
| 6. compatibility-rule behaviour | 0 | 0 |
| guard abstention (intended; 10b clean) | 21 | — |

**Separation (vocal) dominates the full-pipeline note losses.** It is concentrated in the cases where Demucs left 30–46% of the vocal in `other`: 08-180 (14), 08-120 (12), 09 −40 (11), 09 +40 (7), 07 (7). **No poor outcome for a chord tone or extension was attributable to the compatibility rules.**

## Systemic findings (beyond single notes)

### F1. The a cappella guard fails on Demucs output; legacy, chord_v1 and Axis 2 are all affected
- **Stage:** separation, then the harmonic-context guard.
- **Reproduction:** case 10a, full mode. Demucs' `other` residue is 9.3% of vocal RMS, above `MIN_HARMONY_TO_VOCAL_RMS = 0.04`, so `has_accompaniment = True`.
- **Effect:**
  - legacy `key_compliance` 0.794
  - chord_v1 index 0.717, `SCORED`, while 74% of note time is `INSUFFICIENT`
  - the tuning estimated from the residue is −44 c, so Axis 2 intonation goes from 0.983 to 0.736
- **Contrast:** with clean stems the guard trips correctly, but it also rejects a real −30 dB accompaniment (10b, ratio 0.0245).
- **Status:** **unresolved.** It needs a guard that does not depend on the residue level. Candidates: chroma informativeness or `INSUFFICIENT` share, or a stem-correlation test. Any candidate must be validated on real a cappella recordings. Not changed here (legacy and Axis 2 are frozen).

### F2. Production CENS applies only ⅓ of the tuning correction (a units bug)
- **Stage:** DSP, in `harmony.build_harmonic_context`.
- **Mechanism:** `estimate_tuning` returns semitone fractions. `chroma_cens` forwards them to a 36-bin CQT that reads them as ⅓-semitone bins. The vocal side (`hz_to_midi_float`) applies the full offset, so **chroma and vocal sit on grids that differ by ⅔ of the offset.**
- **Minimal reproduction:** `repro_tuning_units.py` (output in `repro_tuning_units_output.txt`). A C-major triad at ±40 c puts 0.65–0.73 normalized mass on non-chord tones, against 0.02 at 0 c and 0.02 with the tuning in CQT-bin units.
- **Effect here:**
  - 09 −40 c: exact chords 25% (clean) and 47% (full), with C read as Cmaj7. **Corrected units (diagnostic only): 100% / 97%.**
  - 09 +40 c: survived recognition with clean stems, but in full mode it combined with separation: 47% `LOW_EVIDENCE`, exact 78%, compatibility MAE 0.056. Corrected units: 86%.
- **On the 63 saved songs:** the residual (⅔ of the offset) has a median of 1.3 c. It is under 10 c on 59 songs and 10–15 c on 3, and **Billie Jean (+42 c) carries 28 c.**
- **Status:** documented with a reproduction; **not fixed.** The fix (`tuning=tuning * 3`, or `bins_per_octave=12`) is one line, but it changes legacy Axis 1 outputs and makes the stored CENS stale, and legacy is frozen in this task. It should be the first DSP change, made deliberately with `evaluate.py`-style re-validation.
- **Docs corrected:** the claim in the integration audit that "chroma and vocal share one grid" was wrong. `axis1_backend_integration/reliability_audit.md`, the `tuning_diagnostics` docstring and `CLAUDE.md` now say so.

### F3. Tempo octave at 180 BPM
- **Stage:** beat tracking (librosa's 120 BPM prior).
- **Effect:** tracked at 89.1 BPM. Two-beat segments straddle chord changes (F → Fmaj7, Am → Am7). Exact chords are 69% with tracked beats vs 97% with the true beats (clean).
- **Compatibility impact:** small here (MAE 0.028 / 0.005), because the melody is chord tones.
- **Status:** known since the integration audit; still unresolved.

### F4. Drumless intro and outro
- **Stage:** beat tracking. `trim=True` on the drums stem.
- **Effect:** tracked only 10.0–21.4 s (clean) and 8.8–21.4 s (full) of 32.8 s. The extrapolated median-IBI grid hits 80–81% of true beats within 70 ms. Chords stayed exact because the synthetic tempo is constant; real rubato intros were not tested.
- **Status:** as documented before. The synthetic case confirms the mechanism on fresh audio.

### F5. v1 segmentation merges re-articulated same-pitch notes, so SUSPENSION and ANTICIPATION never fire
- **Stage:** note segmentation (v1, production).
- **Effect:** the prepared suspension (F→F→E) and the anticipation (C→C) each became one long note, scored duration-weighted over both chords (0.78 / 0.80). The context rules require two notes of the same pitch, so on v1 notes they are unreachable.
- **Status:** a design interaction to resolve before relying on those rules. v2 segmentation splits at gaps over 0.5 s only, so it would not fix a 60 ms re-articulation either.

### F6. Synthetic voice v1 was not separated by Demucs
- **Stage:** the test signal.
- **Effect:** the melody leaked into `other`, so clash notes scored 0.53, because the chroma then "contained" the sung note.
- **Status:** fixed in the test signal (voice v2). It is recorded because it demonstrates how **vocal leakage into the accompaniment inflates compatibility.** That is a real risk on real songs with poor separation, and the guard does not catch it.

### F7. CREPE confidence on the synthetic vowel
- **Stage:** pitch tracking. On some held notes, confidence fluctuates around the 0.60 gate, so less than 50% of the note survives.
- **Status:** test-signal specific; production gate unchanged.

## What did not fail

- **Compatibility scoring given the recognized chord.**
  - With clean stems, chord_v1 matches the oracle within MAE 0.007; with Demucs, 0.014.
  - Category means land on the Table B values: chord tones 0.99 / 0.95, extensions 0.67 / 0.70, tensions 0.41 / 0.42, clashes 0.05 / 0.00.
  - Every A/B conflict pair that was detected in both passes scored lower in the conflicting pass.
- **The context rules.** PASSING and NEIGHBOR lifted 4 / 4 (clean) and 3 / 4 (full) intended embellishments, and 0 chromatic leaps. The instantaneous score never changed.
- **Legacy and Axis 2 invariance across modes.** In 28 / 28 runs, the legacy fields and the graph were identical between legacy and chord_v1 mode on the same stems.
