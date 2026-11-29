# Axis 1 — tuning alignment and a cappella detection: summary

**Result.** Both defects are fixed in a new default harmonic profile, `v2`. The pre-fix pipeline remains available, byte-for-byte, as `v1_historical`. Validated on 27 synthetic recordings (108 runs, including the real Demucs + CREPE pipeline), a controlled tuning sweep, 58 unit/integration tests, legacy byte-identity and the 63-song parity check.

**Unchanged:** Table B, context D, the chord vocabulary, the evidence gating and Axis 2's formula. **Nothing here is evidence about arbitrary real recordings**; no real song has been run.

| file | contents |
|---|---|
| `root_causes_and_design.md` | root causes, features investigated, decision rule, versioning |
| `before_after_results.md` | all before/after numbers and regression checks |
| `results_summary.json` | per case × {clean, full} × {v2, v1_historical} (full detail in the Git-ignored archive) |
| `tuning_sweep.py` / `.json` | controlled −49…+49 c sweep |
| `store_impact.py` / `.json` | what the stored 63-song features can and cannot say |
| `legacy_verification.json` | HEAD vs historical vs v2 |
| `ground_truth_validation.json` | all 27 recordings pass |

## 1. Root causes

- **Tuning units.**
  - `librosa.estimate_tuning` (0.11.0) returns semitones (fractions of a 12-per-octave bin).
  - `chroma_cens` reads `tuning` in fractions of its CQT bin (36 per octave), so passing the semitone value applied **⅓ of the correction** to the chroma.
  - Segmentation and Axis 2 applied all of it, so chroma and vocal sat ⅔ × offset apart.
- **Accompaniment guard.** A full-band RMS ratio cannot separate Demucs residue from quiet music.
  - Residue is mostly fricative and reverb energy above 4 kHz: 9.3% full band, 0.5% in 60–4000 Hz.
  - CENS is level-normalized, so any residue becomes a full-scale chromagram.
- **Tuning from residue.** `estimate_tuning` on residue is noise (−44 c, +10 c, −15 c, …), and it fed segmentation and Axis 2 unconditionally. Even the old integration test's noise-only accompaniment gave −37 c.

## 2. What changed

| file | change |
|---|---|
| `backend/harmony.py` | `harmonic_profile` (`v2` default, `v1_historical`); `tuning_semitones_to_cqt_bins` (× `bins_per_octave` / 12, with `bins_per_octave=36` passed explicitly); v2 builder; A440 fallback when the accompaniment is untrusted; new optional `HarmonicContext` fields (profile, chroma version, tuning source and raw estimate, assessment, band energies); `apply_local_reference` |
| `backend/accompaniment.py` | **new.** Band-limited level plus chord-evidence share (the frozen chord_v1 gate, used as a measurement), statuses ABSENT / PRESENT / PRESENT_QUIET / RESIDUE_ONLY / NOT_ASSESSED; per-note local level |
| `backend/main.py` | `run_backend(..., harmonic_profile="v2")`; additive `metrics["harmonic_reference"]`; local-reference withdrawal of per-note scores; CLI `--harmonic-profile`; the report prompt says when tuning fell back to A440 or the instrumental was too faint |
| `backend/axis1_chord.py` | reporting only: `reference_reason`, `chroma_version`, an optional `note_reference_mask` (masked notes are unscored with `ABSTAIN_NO_LOCAL_HARMONIC_REFERENCE`). Scoring is unchanged, and parity is bit-for-bit |
| `scripts/build_main_dataset.py` | `--harmonic-profile`, default `v1_historical` (matches the existing store); records `harmonic_profile` / `chroma_version` |
| `scripts/analyze_real_audio_chord_v1.py` | prints the harmonic-reference block; `--harmonic-profile` |
| `backend/tests/` | 14 new tests; key-set contracts updated (v2 = 9 legacy keys + `harmonic_reference`; historical = exactly 9) |
| validation harness | `--profile`, `--out`, 13 new cases, reference / tuning / partial / pitch-class-shift evaluation |

## 3. Before / after (headline; details in `before_after_results.md`)

| | before | after |
|---|---|---|
| accompaniment decisions contradicting case intent (clean / full) | 1 / **6** | **0 / 0** |
| notes scored with no sounded harmony, legacy (full) | **173** | 21 (melody-doubling case only) |
| a cappella Axis 2 intonation, full pipeline (5 cases) | 0.727–0.951 | 0.822–0.983 (= clean-stem values) |
| exact chords, −40 / −45 / −49 c, full | 0.47 / 0.05 / 0.08 | **0.97 / 0.89 / 0.91** |
| exact chords, all cases (clean / full) | 0.80 / 0.75 | **0.94 / 0.87** |
| compatibility MAE vs oracle (full) | 0.029 | **0.021** |

## Answers

**1. Root causes.** See §1: a unit mismatch (semitones vs 36-bin CQT bins); a level-only guard on full-band energy; and an unconditional tuning estimate from residue.

**2. Files and behaviour changed.** See §2. **Default behaviour changes in exactly three ways:**
- chroma is tuning-corrected correctly
- untrusted accompaniment is unscored, with a reason, and tuning falls back to A440
- notes in unaccompanied passages are unscored

`v1_historical` restores the old behaviour exactly.

**3. Before / after.** See §3 and `before_after_results.md`.

**4. Does a cappella audio now abstain correctly?** **Yes, on all 5 synthetic a cappellas, through real Demucs.** The band level is 0.0043–0.0052 (floor 0.01), so the status is ABSENT. Legacy and chord_v1 are unscored, with the reason given, and tuning uses A440 (0 c instead of −44…+10 c). **Before, all 5 were scored** (legacy 0.74–0.96, chord_v1 0.72–0.99). The −45 dB near-silent case also abstains.

**The floor was raised from 0.002 to 0.01 after the first full run, post hoc.** At 0.002 the −45 dB case (level 0.0045) was admitted with a −20 c contaminated tuning. The final floor is about 2× the highest residue measured.

**5. Does quiet genuine accompaniment remain scorable?** **Yes, down to −30 dB on these signals:** −12 dB is PRESENT; −20 and −30 dB are PRESENT_QUIET (chord share 0.83–0.95), with chords 100% correct in root. The −30 dB case was *rejected* before on clean stems.

**Below about −40 dB it is deliberately unscored**, because it cannot be shown to dominate the residue. **Caveat for real music:** 29 of the 63 stored songs have a chord-evidence share below 0.5. A real song whose accompaniment is genuinely quiet (band level 0.01–0.10) and sparse would be left unscored (RESIDUE_ONLY) rather than scored. At normal level (≥ 0.10) the chord criterion is not applied.

**6. Does tuning correction improve chord agreement?** **Yes, strongly at large offsets, and it is neutral near 0:**
- **Controlled sweep:** exact agreement at −40 to −49 c goes from 0.03–0.31 to 1.00, and non-chord chroma mass is flat (0.03) at every offset instead of rising to 0.17.
- **End to end:** −40 / −45 / −49 c go from 0.47 / 0.05 / 0.08 to 0.97 / 0.89 / 0.91. +40 / +49 go from 0.78 / 0.69 to 0.86 / 0.86, and +45 from 0.33 to 0.47, where separation is also poor.
- **Compatibility moves less** than chord identity (full MAE 0.029 → 0.021): many confusions, such as C vs Cmaj7, leave melody tiers unchanged.
- **Near ±50 c** the estimate can wrap (13c clean: −50 c for +49 c). Vocal and chroma then shift together by a semitone, so compatibility is unaffected and only absolute chord names are off by one.

**7. Is historical reproducibility preserved?** Yes:
- `run_backend(..., harmonic_profile="v1_historical")` is byte-identical to HEAD on the synthetic integration stems.
- The 63-song parity check is unchanged bit for bit.
- Historical runs reproduce exactly.

The stored features (`data/main_data`) were extracted with `v1_historical` and are **not** reinterpreted; corrected chroma for them would need the source audio, which is gone. `build_main_dataset.py` defaults to the historical profile and records the profile. On those songs, the stored-chroma residual is under 10 c for 59 / 63, 10–15 c for 3, and 28 c for Billie Jean (`store_impact.json`).

**8. Is Axis 2 still correct?** Yes:
- **The formula is unchanged.** With a trusted accompaniment the tuning, and so Axis 2, is identical between profiles.
- **Without one, Axis 2 is measured against A440** instead of a residue estimate. That restores the clean-stem intonation values (10a: 0.736 → 0.980).
- **A voice sung +40 c a cappella is reported as 40 c sharp of standard pitch** (0.822, against 0.797 on clean stems). That is the documented consequence of having no instrumental reference, and `harmonic_reference.tuning_source` says so.

**9. Remaining failures.**
1. **Melody doubling (11e):** an accompaniment that only doubles the vocal line passes (level 0.72, chord share 0.62, because CENS smoothing turns the arpeggiated melody into triad-like chroma). 21 notes score about 0.98 against the voice's own line. **Unresolved:** detecting "accompaniment = melody" needs a different feature.
2. **Separator misassigning the whole voice to `other`** (seen with an unrealistic test voice) would look like a normal mix.
3. **Quiet sparse real accompaniments** may be left unscored (see 5).
4. **Thresholds** are margins around 27 synthetic recordings, not a validated classifier.
5. **Beat-tracking limitations** are unchanged: half-time at 180 BPM, drumless sections, noise beats.
6. **SUSPENSION / ANTICIPATION** remain unreachable under v1 segmentation.
7. **Default `key_compliance` changes** on detuned mixes, upward in most cases. Legacy's `RANK_LOW` / `RANK_HIGH` were not re-validated with `evaluate.py`, which cannot run without audio.

**10. Ready for a first real-song diagnostic run?** **Yes, as a diagnostic**, which is what the run is for. The two defects that would have made its output misleading are fixed, and the run reports exactly what to check:
- `harmonic_reference.accompaniment_status`, band level and chord share
- `tuning_source`
- `notes_without_local_reference`
- the per-beat chord timeline

Not ready as evidence of accuracy: no listener data, a single song, and the limitations in 9. Command:

```bash
source venv/bin/activate
python scripts/analyze_real_audio_chord_v1.py data/real_audio_validation/<your file> --save-stems
```

Nothing was committed or pushed.
