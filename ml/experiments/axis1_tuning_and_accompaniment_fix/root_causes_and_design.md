# Root causes and design of the fixes

## Defect 1 — chroma tuning units

**Installed library:** librosa 0.11.0. Verified from the installed source and docstrings:

| function | `tuning` unit |
|---|---|
| `librosa.estimate_tuning(y, sr)` (default `bins_per_octave=12`) | "fractions of a bin" of a 12-per-octave grid, i.e. **semitones**, in [−0.5, 0.5) |
| `librosa.feature.chroma_cens(..., tuning, bins_per_octave=36)` → `chroma_cqt` → `cqt`/`vqt` | "Deviation (in fractions of a CQT bin) from A440"; applied as `fmin * 2**(tuning / bins_per_octave)` |

**Root cause.**
- `harmony.build_harmonic_context` passed the semitone estimate straight to `chroma_cens`.
- With 36 bins per octave, a +0.40 semitone estimate shifted the CQT by 0.40/36 octave = **13.3 c, one third of the intended 40 c**.
- `note_segmentation.hz_to_midi_float` subtracts the full offset in semitones (correct).
- So since the tuning correction was introduced, **the chroma and the vocal pitch classes have sat on grids that differ by ⅔ of the tuning offset.**

**Fix.**
- `tuning_bins = tuning_semitones × bins_per_octave / 12`, implemented as `harmony.tuning_semitones_to_cqt_bins`.
- `bins_per_octave=36` (`CHROMA_BINS_PER_OCTAVE`) is now passed explicitly, so the conversion and the CQT cannot drift apart.
- The tuning *estimate* is unchanged, and so is its use by segmentation and Axis 2 (both were already in semitones). The vocal side and Axis 2 are therefore untouched, and **chroma and vocal now share one grid.**

## Defect 2 — accompaniment-presence guard

**Root cause.** The guard was `rms(other) / rms(vocals) ≥ 0.04` on the full-band waveforms.
- **Demucs residue on an a cappella** is dominated by fricative, breath and reverb energy above 4 kHz: 0.093 full band, but **0.0049 in 60–4000 Hz**. It passed the guard.
- **A genuine −30 dB accompaniment on clean stems** measured 0.0245, and was rejected.
- A level threshold cannot separate these, because CENS is normalized per frame. Any residue, however faint, becomes a full-scale chromagram that chord estimation reads as harmony.

**Features investigated** (on clean stems, Demucs stems, and the archived voice-v1 Demucs stems where the whole voice landed in `other`):

| feature | residue (10a) | genuine (normal / −30 dB) | verdict |
|---|---|---|---|
| full-band RMS ratio (old guard) | 0.093 | 0.68–1.47 / 0.025–0.034 | **fails both ways** |
| spectral share not explained by a per-frame scaled copy of the vocal | 0.82 | 0.86–0.98 | overlaps |
| frame-wise chroma cosine, `other` vs vocal | 0.76 | 0.45–0.75 | overlaps |
| vocal-following excess (chroma vs vocal pitch track minus time-shifted null) | 0.06 | synthetic 0.15–0.30; real songs −0.02…0.13 | inverted; synthetic melodies follow the harmony |
| accompaniment sustain in vocal gaps | 0.01 | 0.001–2.2 | unstable on short gaps |
| **band-limited (60–4000 Hz) level** | **0.0049** | **0.68–1.47 / 0.0245** | separates residue from −30 dB by 5× |
| **chord-evidence share** (frozen chord_v1 gate, 0.5 s grid, vocal-active time) | **0.13** | **0.77–0.96** | separates on synthetic audio; **real songs at normal level range 0.08–0.84** |

**Fix (`backend/accompaniment.py`, profile v2).** Decision, first match:

| status | condition | trusted |
|---|---|---|
| NOT_ASSESSED | no vocal stem supplied (previous behaviour) | yes |
| ABSENT | band level < **0.01** (about 2× the highest residue measured) | **no** |
| PRESENT | band level ≥ 0.10 | yes |
| PRESENT_QUIET | 0.01 ≤ level < 0.10 and chord share ≥ 0.5 | yes |
| RESIDUE_ONLY | 0.01 ≤ level < 0.10 and chord share < 0.5 | **no** |

**The floor was raised from 0.002 to 0.01 after the first full run (post hoc, labelled as such).**
- Measured residue levels on 5 Demucs a cappellas: 0.0043–0.0052.
- With the floor at 0.002, the −45 dB accompaniment (0.0045) sat inside the residue range. It was admitted with a −20 c contaminated tuning and 23% exact chords.
- At 0.01, the accompaniment must exceed the residue ceiling by about 6 dB to be trusted.
- −30 dB (0.025) and −20 dB (0.08) remain scorable.

**The chord criterion applies only in the quiet zone.** On the 63-song store, 29 songs have a chord share below 0.5 (minimum 0.08), so applying it at normal levels would reject real music. The thresholds are margins around a small synthetic set; they are not a validated classifier for arbitrary recordings.

**Per-note local reference (v2).** A song-level decision cannot see an unaccompanied passage inside an accompanied song, such as an a cappella intro or a break.
- `harmony.apply_local_reference` computes the band level over each note ±0.5 s from the same stems, and withdraws the note's score when it is below the same floor (0.01).
  - Legacy: `key_compliance = None` (unmeasured). `score_key_compliance` itself is unchanged.
  - chord_v1: the note is unscored (`ABSTAIN_NO_LOCAL_HARMONIC_REFERENCE`) and cannot support a neighbour's context. The chord-evidence gate is untouched.
- This is a reference-availability check computed from the stems, not a change to chord recognition.

When the song-level result is not trusted:
- both Axis 1 methods are unscored, as before, with the explicit `accompaniment_reason`
- `metrics.harmonic_reference` records the status, the features, the thresholds, the tuning source and the number of notes without a local reference

## Defect 2b — tuning from residue

**Root cause.** `estimate_tuning` (piptrack peaks) on a residue-only `other` stem measures noise: −44 c on the a cappella, true 0. In the old pipeline that estimate:
1. fed note segmentation and Axis 2 unconditionally, so intonation fell from 0.983 to 0.736
2. was reported as the song's tuning offset

This happened even on clean stems: the synthetic integration test's noise-only accompaniment gave −37 c and intonation 0.75.

**Fix.** When the accompaniment is not trusted, the tuning is **A440 (0 c)**, reported as `tuning_source = "fallback_a440_no_trusted_accompaniment"`. The raw estimate is still reported (`tuning_estimate_cents`).
- **Why A440, not a vocal-derived estimate:** estimating the offset from the voice would define the singer's own average pitch as "in tune" and hide a global sharpness or flatness. Without an instrument there is no external grid, and standard pitch is the only non-circular reference.
- **Consequence, documented and tested:** an a cappella sung 40 c sharp is measured as 40 c sharp of A440.
- **Axis 2's scoring formula is unchanged;** only its reference tuning changes, and only when there is no trusted accompaniment.
- The report prompt says the deviation was measured against standard A440.

## Versioning and reproducibility

| | `v2` (default) | `v1_historical` |
|---|---|---|
| chroma | `cens_v2_tuning_in_cqt_bins` | `cens_v1_tuning_in_semitones_bug` (byte-identical to before) |
| guard | `accompaniment.assess_accompaniment` | RMS ratio ≥ 0.04 |
| tuning when untrusted | A440 fallback | residue estimate |
| metrics | legacy 9 keys + `harmonic_reference` | legacy 9 keys exactly |
| selected by | `run_backend(..., harmonic_profile=...)`, CLI `--harmonic-profile`, `build_harmonic_context(..., profile=...)` | same |

- **Stored features are not reinterpreted.** `data/main_data` was extracted with `v1_historical` and is unchanged. `scripts/build_main_dataset.py` now defaults to `--harmonic-profile v1_historical`, so appending to that store stays homogeneous, and it records `harmonic_profile` and `chroma_version` in new metadata.
- **chord_v1 echoes `chroma_version`** in its `config`. Stored-feature analyses (parity, experiments 4–7) remain historical-chroma results.
- **The legacy algorithm (`score_key_compliance`) is unchanged.** Its *input* chroma changes under v2, so `key_compliance` can change for detuned recordings. `RANK_LOW` / `RANK_HIGH` were not re-fitted.
- **Frozen and unchanged:** Table B, context D, the vocabulary and the evidence gating. The guard *reuses* the frozen gate as a measurement and does not alter it.
