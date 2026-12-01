# Limitations of the final backend

## Measured in research and carried into production unchanged

1. **A reliable bass is not necessarily the chord root.**
   - Genuine inversions lose root accuracy: POP909 eval 0.74 → 0.56 on inverted segments.
   - In the production bass-suite regression, first- and second-inversion compatibility MAE rises from 0.003–0.006
     to 0.013–0.022 on Demucs stems.
2. **A sustained pedal bass biases chord inference toward its pitch class.**
   - Paradise: 26% of scored beat time changes root when the bass is used, mostly B♭7 or Gm7 readings becoming
     F-rooted readings over the F bass.
   - A reliable non-chord pedal can outweigh a clear chroma (C pedal under G major reads Csus2). This is
     characterized in `test_bass.py`.
   - Listening timestamps are in `ml/experiments/backend_finalization/results/paradise_review.json`.
3. **Demucs can lose quiet, upright, sparse or modal bass lines,** moving them into `other`.
   - Then q → 0 and the bass is neutral: safe, but there is no gain.
   - pYIN's run-share reliability is low on articulated real bass (Paradise median q 0.31; only 16% of beats ≥ 0.5),
     so the bass acts weakly on that recording.
4. **The chord weights are relative plausibilities, not probabilities.** Top-interpretation ECE is 0.11–0.17. Only
   the root marginal is close to calibrated, and only measured on POP909 renders.
5. **Short chord changes** depend on the beat grid and on temporal smoothing:
   - drumless sections are extrapolated;
   - 180 BPM is tracked at half time;
   - a one-beat chord shorter than a beat segment cannot be resolved.

   At the implemented operating point (p_stay 0.5) one-beat chords are not worse than without bass on any research
   evaluation set.
6. **CREPE can detect false vocal notes** from separation artefacts and layered vocals. Coverage is reported
   (Paradise 40.6%).
7. **The compatibility rules (Table B, context rules) are theory-derived.** They are not validated by listener
   judgements, and the 0.35 s context limit is tempo-blind.
8. **Axis 2 estimates deviation relative to a learned natural-performance reference,** not a known intended pitch.
   - Floor: about 10 ¢.
   - Slope: 0.6–0.7.
   - It has never seen real off-pitch singing.
   - The provisional index is uncalibrated.

## Introduced or exposed by this integration

9. **The silent-accompaniment rule is a new threshold** (1% of the median `other` band amplitude). It was chosen to
   match the guard's existing −40 dB ratio and checked on synthetic gaps and Paradise (8 beats). It has not been
   validated on real recordings with long quiet passages; a very quiet, sparse real accompaniment section could be
   left unscored.
10. **The evaluation sets are consumed.** BS eval, P2 eval and the Axis 2 test split have each been opened once.
    Every production check here (parity, BS regression, synthetic suite, Paradise) reuses research material and is
    **implementation validation, not new evidence of accuracy**.
11. **One real recording.** Paradise is the only real song available on this machine (`data/song_mp3s/` is empty),
    so no additional real-audio smoke tests were possible.
12. **Duration limits** (2 s – 20 min) are processing limits, not musical ones. A recording longer than 20 minutes is
    rejected rather than truncated.
13. **Formats libsndfile cannot read** (M4A/AAC) are not probed before Demucs. They are checked after separation,
    so an over-long M4A pays for separation before being rejected.

## Not done (deliberately)

Pedal detection, inversion correction, additional chord priors, bass-informed transitions and the sharp operating
point were not added; none has evidence behind it. No parameter was retuned on Paradise or on any consumed split.
