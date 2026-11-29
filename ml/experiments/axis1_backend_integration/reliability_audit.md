# Beat-tracking and tuning reliability audit

**Scripts:**
- `reliability_audit.py`: the 63 saved songs, stored features only, `reliability_results.json`
- `beat_synthetic_check.py`: fresh analysis of synthetic audio through the unmodified production `harmony.build_harmonic_context`, `beat_synthetic_results.json`

No real audio was available, so fresh-analysis behaviour on real songs could not be re-run. The saved beats *are* production output, from the same `_track_beats` code at extraction time.

**No DSP was changed.** Production beat tracking, tuning and Axis 2 targets are untouched. The diagnostics below are reported in `chord_v1`'s `diagnostics` block. Extrapolated beats are never labelled as tracked.

## A. Beat tracking

### How it works

`harmony._track_beats` runs `librosa.beat.beat_track(y=drums_stem, sr=22050, units="time")` with librosa 0.11 defaults (`trim=True`, `start_bpm=120`, `tightness=100`):
- **One global tempo** is estimated from the onset autocorrelation, which is quantized to whole 512-sample lags.
- **Dynamic programming** then places beats at that period.
- **`trim=True`** then **removes leading and trailing beats** whose local onset strength is ≤ ½ × RMS of the beat envelope (`__trim_beats`).

Production's harmony fallback (`percussive if percussive.size else harmony`) never runs, because Demucs always returns a drums stem of nonzero length, even when it is silent.

### Why coverage is incomplete (63 songs)

| measure | value |
|---|---|
| tracked span / song duration | median 0.91, min 0.10. 29 songs < 0.9, 12 < 0.75, 3 < 0.5 |
| untracked lead | median 9.8 s, p90 54 s, max 196 s. 30 songs > 10 s |
| untracked tail | median 12.7 s, p90 30 s, max 61 s. 37 songs > 10 s |
| lead share of all untracked time | 60% |
| **internal gaps** (IBI > 1.8 × median) | **0 songs** |
| IBI CV | median 0.029, max 0.082 |
| extrapolated share of note time | mean 12%, median 5.8%, max 90%. 14 songs > 20% |

Worst songs, by first tracked beat and song length:

| song | first beat (s) | length (s) |
|---|---|---|
| Christina Aguilera "Hurt" | 162.7 | 240.9 |
| "You Raise Me Up" | 196.4 | 290.3 |
| Sam Smith | 105.3 | 254.3 |
| Lady Gaga "Million Reasons" | 74.4 | 201.5 |

**Mechanism.** Every gap is at the start or end of a song, never inside it. That is exactly what `trim=True` on a drums stem produces when a song has a drumless intro or outro (ballad openings, a cappella codas). Synthetic fresh analysis reproduces it:

| synthetic case (24 s, chords throughout) | result |
|---|---|
| drums throughout, 120 BPM | beats 0.51–23.5 s |
| **drums enter at 12 s** | **beats start at 12.5 s** |
| **drums stop at 12 s** | **beats end at 11.5 s** |
| silent drums stem | **0 beats**, tempo 0 (chord_v1 falls back to the 0.5 s grid) |
| **drums stem = faint noise (separation residue)** | **43 regular "beats" at a spurious 112 BPM** |

The last case is the dangerous one. A near-silent drums stem gives a confident, regular beat track that IBI statistics cannot tell from a real one. On real songs this would look like a fully "tracked" song whose beats are noise.

**Not covered:** quiet interior sections. A breakdown inside the song keeps DP-placed beats at the global tempo, because trimming only removes beats at the ends. This is consistent with zero internal gaps, but there is no evidence either way that those beats are right.

### Tempo quantization and tempo octave

- **Quantization.** On all 63 songs, every IBI is a whole number of 23.2 ms frames and the reported tempo equals 60 / median IBI exactly. The stored tempi take only 26 distinct values, on the lag grid (… 112.35, 117.45, 123.05, 129.2 …). On synthetic 120 BPM clicks the tracker reports 117.45 BPM, while the mean IBI over the tracked span gives 119.94.
- **Octave.** Synthetic clicks at 60 / 90 / 120 BPM are reported at 60.09 / 89.1 / 117.45. **180 BPM is reported as 89.1, a half-time error on clean input** (librosa's 120 BPM prior). 12 of 63 songs fall outside 70–170 BPM (heuristic flag):
  - At Last 172
  - Hallelujah 185
  - Tum Hi Ho 185
  - Dangerously in Love 50
  - You Raise Me Up 59
  - Celine Dion 60
  - Usher 60
  - Luis Miguel 60
  - Don't 65
  - Love of My Life 66
  - Jessie J 68
  - Kelly Clarkson 70

  Some of these are plausibly correct (slow ballads); 50 BPM and the two 185 BPM values are suspicious. Without labels they cannot be confirmed.
- **Effect on chord_v1.** A half-time track doubles segment length, so chords are averaged over two beats. A double-time track splits beats. The 0.35 s context limit is in seconds, so it is unaffected. A beat-relative limit would not be.

### Extrapolation: a validated weakness, and a candidate fix (not applied)

`beat_segments` extrapolates outside the tracked span with the **median** IBI, which is a whole number of frames. **Self-consistency test on saved beats:**
- hide the first or last H tracked beats
- extrapolate from the rest exactly as `beat_segments` does
- measure the distance from each hidden beat to the nearest grid point, in IBIs

The tracked beats are not ground truth. This measures agreement with the tracker under the steady-tempo assumption extrapolation already makes.

| hidden beats | within 0.1 IBI, median-IBI step (current) | within 0.1 IBI, mean-IBI step (candidate) | songs better / worse with mean |
|---|---|---|---|
| lead 16 | 64% | 79% | 33 / 9 |
| lead 32 | 48% | 70% | 33 / 15 |
| lead 64 | 37% | 65% | 45 / 13 |
| tail 16 | 66% | 80% | 30 / 9 |
| tail 32 | 48% | 72% | 37 / 12 |
| tail 64 | 35% | 65% | 44 / 9 |

The median-IBI grid's phase drifts by up to ½ frame per beat, so the error grows with distance. That fits experiment 5's finding that extrapolated beats agree worse with chord labels (27% vs 36% exact).

**Effect of the candidate on chord_v1** (change only; no ground truth says which is better):
- 5.1% of extrapolated note time moves by more than 0.1
- tracked note time does not move at all
- the song index moves by at most 0.006, mean 0.0005

**Decision: not applied.** The frozen algorithm, and its bit-for-bit parity with experiments 4–7, is kept. The candidate is low-risk and well supported by self-consistency, but it is unvalidated against independent beats or chords. It should be the first change in a `chord_v1.1`, adopted together with any beat-relative duration limit. The diagnostics now report `tempo_bpm_from_mean_ibi`, which is not quantized, alongside the median.

**Notes in extrapolated vs tracked time** (v2): mean H 0.770 vs 0.748; `INSUFFICIENT` 0.3% vs 1.7%. These are not worse, but the extrapolated regions are mostly intros and outros with sparser arrangements, so the comparison says nothing about accuracy.

### Is a fallback needed?

Yes, but not one that can be validated here.
- **Untracked intros and outros** need beats from a source that exists there, e.g. an onset envelope of `other` (or the full accompaniment), used when the drums stem is quiet, with `trim` handled explicitly.
- **The noise-tracking case** needs a percussive-energy gate before trusting drum beats.

Both change `HarmonicContext.beat_times`, so they would also change legacy Axis 1's slack (`slack_s = 60 / tempo`). They need real audio, plus independent beat annotations, to validate. **Unresolved.**

## B. Tuning near ±50 cents

**How it works.**
- `estimate_tuning_semitones` runs `librosa.estimate_tuning` on the `other` stem, returning a value in [−0.5, 0.5) semitone.
- The same offset feeds CENS (`chroma_cens(tuning=...)`) and note segmentation (`hz_to_midi_float(..., tuning)`).
- ~~So the chroma bins and the vocal pitch classes share one grid.~~ **Correction (2026-11-29, synthetic-audio validation):** this was wrong. `chroma_cens` forwards `tuning` to a 36-bin CQT, which reads it in ⅓-semitone units. So **the chroma receives only ⅓ of the correction, while segmentation receives all of it.** Chroma and vocal therefore differ by ⅔ of the offset: 28 c for Billie Jean, and under 10 c for 59 of 63 songs. Reproduction: `ml/experiments/axis1_synthetic_audio_validation/repro_tuning_units.py`. The grid-consistency result below still holds empirically: the residual is below 50 c, so the unshifted grid still wins.

**The risk** is a vocal that is not on the instrumental's grid, or notes sung near the half-semitone boundary of that grid.

| measure (63 songs) | value |
|---|---|
| tuning offset | median +2 c, range −23 … **+42 c**. Only Billie Jean has abs ≥ 30 c |
| median signed vocal core deviation per song | −8.4 … +6.6 c (median −1.3). Vocals sit on the instrumental's grid |
| note-time share with abs core deviation > 40 c | median 3.7%, max 13.4% (Billie Jean) |
| **grid consistency:** index with the vocal pitch class shifted ±1 semitone against the chroma | **the unshifted grid scores highest on 63 / 63**; margin min 0.14, median 0.31 |
| correlation (tuning offset, median vocal deviation) | −0.45 |

**Billie Jean (+42 c):**
- unshifted index 0.742
- −1 semitone 0.420, +1 semitone 0.446
- median vocal deviation −5.4 c

The shared grid is consistent. The cost is that 13% of its note time sits more than 40 c from the grid, where a note's pitch class is fragile.

**The −0.45 correlation** says that songs whose instrumental is estimated sharp have vocals slightly flat of it. That could be estimate bias or real tuning practice; it does not threaten pitch-class assignment at these magnitudes.

**Added diagnostics:**
- `tuning.near_quarter_tone` (abs offset ≥ 40 c)
- `tuning.note_core_cents_median`
- `tuning.note_time_share_near_half_semitone`

**No clamping or re-estimation was added.** Nothing here shows the estimate is wrong, and Axis 2 targets depend on it.

## Summary of unresolved reliability items

1. Untracked intros and outros: 12% of note time is on an extrapolated grid on average, up to 90% on one song. A fallback beat source is needed.
2. Noise-driven beat tracks from a near-silent drums stem are possible and undetectable from beats alone.
3. Tempo-octave errors: a demonstrated half-time error at 180 BPM; 12 songs flagged heuristically.
4. Median-IBI extrapolation drifts; the mean-IBI candidate is documented, not applied.
5. Notes within about 10 c of a half-semitone boundary have a fragile pitch class: 3.7% median, 13% worst. This affects both Axis 1 methods equally.
6. **(Added 2026-11-29.)** The tuning correction reaches CENS at only ⅓ strength (a units bug in `harmony.build_harmonic_context`). It is documented and reproduced, but not fixed, because fixing it changes legacy Axis 1 and makes the stored CENS stale.
