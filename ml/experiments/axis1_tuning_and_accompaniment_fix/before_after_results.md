# Before / after results

**Before** = `harmonic_profile="v1_historical"` (byte-identical to the pre-fix backend). **After** = `v2` (default).

27 synthetic recordings were used: the 14 of the earlier validation, plus 13 added for this fix (accompaniment levels, partial and doubling accompaniment, 4 more a cappellas, tuning ±45 / ±49 c). Each was run in clean-stem mode (separation bypassed) and through the **full production pipeline with real Demucs `htdemucs` + CREPE**, under both profiles: 108 runs. All executed; none was blocked.

`results_summary.json` holds per-case and aggregate results (full per-note detail: `data/experiment_archives/axis1_tuning_and_accompaniment_fix/results.json`, Git-ignored); per-run data is under `data/synthetic_axis1_validation/<case>/runs/{clean,full}{,_v1_historical}/`.

**Commands:**
```bash
python scripts/run_synthetic_axis1_validation.py generate
python scripts/run_synthetic_axis1_validation.py validate --out ml/experiments/axis1_tuning_and_accompaniment_fix
python scripts/run_synthetic_axis1_validation.py clean --force                  # v2
python scripts/run_synthetic_axis1_validation.py full  --force                  # v2
python scripts/run_synthetic_axis1_validation.py clean --profile v1_historical --cases 11 12 13
python scripts/run_synthetic_axis1_validation.py full  --profile v1_historical --cases 11 12 13
python scripts/run_synthetic_axis1_validation.py compare --out ml/experiments/axis1_tuning_and_accompaniment_fix   # then moved to data/experiment_archives/
python ml/experiments/axis1_tuning_and_accompaniment_fix/tuning_sweep.py
python ml/experiments/axis1_tuning_and_accompaniment_fix/store_impact.py
```
The historical runs of the 14 original cases are the earlier validation's runs, renamed `*_v1_historical`. The recordings are content-identical: rendering is deterministic, and a historical re-run of case 01 reproduced its metrics, notes and graph exactly. The only difference was the new `chroma_version` echo in chord_v1's `config`. WAV file hashes differ only because libsndfile writes a timestamped PEAK chunk.

## 1. Accompaniment decision

| case | intent | full **before** | full **after**: status (band level, chord share) | clean **after** |
|---|---|---|---|---|
| 01–09, 13a–d (16 normal mixes) | present | trusted | PRESENT (0.59–1.47, 0.76–0.96) | PRESENT |
| 11a −12 dB | present | trusted | PRESENT (0.195, 0.86) | PRESENT |
| 11b −20 dB | quiet | trusted | **PRESENT_QUIET** (0.088, 0.88) | PRESENT_QUIET |
| 10b −30 dB | quiet | trusted | **PRESENT_QUIET** (0.025, 0.83) | **PRESENT_QUIET** (before: *rejected*) |
| 11c −45 dB | near-silent | **trusted** | **ABSENT** (0.0045) | ABSENT |
| 10a, 12a, 12b, 12c, 12d a cappella | absent | **trusted** (all 5) | **ABSENT** (0.0043–0.0052) | ABSENT |
| 11d partial (a cappella bars 1–4) | partial | trusted | PRESENT (0.61), **12 notes without local reference** | PRESENT |
| 11e melody doubling | ambiguous | trusted | PRESENT (0.72, 0.62) | PRESENT |

| | before (clean / full) | after (clean / full) |
|---|---|---|
| decisions contradicting the case intent | 1 / **6** | **0 / 0** |
| notes scored with **no sounded harmony**, chord_v1 | 31 / 72 | 21 / 21 (all in 11e) |
| notes scored with no sounded harmony, legacy | 31 / **173** | 21 / 21 (all in 11e) |

## 2. Tuning used, and Axis 2

| case (full pipeline) | true offset | tuning used before → after | intonation accuracy before → after | clean-stem intonation |
|---|---|---|---|---|
| 10a a cappella | 0 | **−44 → 0** (A440 fallback) | **0.736 → 0.980** | 0.983 |
| 12a a cappella | 0 | +10 → 0 | 0.947 → 0.974 | 0.975 |
| 12b a cappella | 0 | +10 → 0 | 0.951 → 0.983 | 0.984 |
| 12c a cappella | 0 | +10 → 0 | 0.942 → 0.972 | 0.977 |
| 12d a cappella, voice +40 c | +40 (voice) | −15 → 0 | 0.727 → **0.822** | 0.797 |
| 11c −45 dB | 0 | −20 → 0 | 0.929 → 0.982 | 0.981 |
| every case with a trusted accompaniment | | unchanged | **identical** | |

- **Where the accompaniment is trusted,** Axis 2 is identical between profiles: the estimate is the same, and only its use in the chroma changed.
- **Where it is not,** the residue estimate (error 10–44 c) is replaced by A440, and intonation returns to the clean-stem value.
- **12d is the designed behaviour:** a voice sung 40 c sharp with no instrument is measured as 40 c sharp of standard pitch, and the metric says the reference was A440.

## 3. Tuning correction: chord recognition and compatibility

**Controlled sweep** (`tuning_sweep.json`; clean stems, generated notes, production chroma). Exact chord-set agreement, before → after:

| offset (c) | −49 | −45 | −40 | −30 | −20 | 0 | +20 | +30 | +40 | +45 | +49 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| triads (01) | 0.05 → **1.00** | 0.03 → **1.00** | 0.31 → **1.00** | 0.89 → 1.00 | 1.00 → 1.00 | 1.00 → 1.00 | 1.00 → 1.00 | 1.00 → 1.00 | 0.97 → 1.00 | 1.00 → 1.00 | 0.95 → 0.97 |
| sevenths (03) | 0.89 → 1.00 | 0.92 → 1.00 | 1.00 → 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 → 1.00 |

- **Non-chord chroma mass** is flat at 0.026–0.038 after the fix, at every offset. Before, it was 0.15–0.17 near ±49 c and equal to v2 only near 0.
- **No tuning estimate wrapped** in the sweep.
- **Compatibility MAE vs the oracle** is ≤ 0.016 in both profiles. Here the confused chords (C vs Cmaj7) give the melody notes the same tier.

**End-to-end** (exact chord agreement and compatibility MAE, before → after):

| case | clean exact | full exact | full MAE | full legacy `key_compliance` |
|---|---|---|---|---|
| 09 −40 c | 0.25 → **1.00** | 0.47 → **0.97** | 0.000 → 0.004 | 0.981 → 0.987 |
| 09 +40 c | 1.00 → 1.00 | 0.78 → 0.86 | 0.056 → **0.034** | 0.727 → **0.856** |
| 13b −45 c | 0.03 → **1.00** | 0.05 → **0.89** | 0.020 → 0.018 | 0.836 → 0.904 |
| 13a +45 c | 0.95 → 1.00 | 0.33 → 0.47 | 0.098 → **0.078** | 0.652 → **0.910** |
| 13d −49 c | 0.00 → **1.00** | 0.08 → **0.91** | 0.025 → 0.020 | 0.921 → 0.874 |
| 13c +49 c | (wrap, see below) | 0.69 → 0.86 | 0.061 → **0.032** | 0.747 → **0.915** |
| 01 / 03 (in tune) | unchanged | unchanged | unchanged | unchanged |

**13c, clean (+49 c).** The tuning estimate wrapped to −50 c. Vocal labels *and* chroma moved up by the same semitone, which is consistent. Shift-aware, v2 is 100% exact (historical 0%), with 95% pitch-class consistency, and compatibility is unaffected (MAE 0.001). Absolute chord *names* are a semitone off, so do not read root names near ±50 c as absolute.

**Aggregates over all cases** (exact chords, compatibility MAE vs oracle):

| | exact chords before → after | MAE before → after |
|---|---|---|
| clean | 0.804 → **0.936** | 0.005 → 0.006 |
| full | 0.749 → **0.871** | 0.029 → **0.021** |

Clean chord root accuracy averages 0.95 only because of the 13c relabel; shift-aware it is 1.00. Legacy `key_compliance` rises on most detuned mixes, so this is a user-visible change. It is not a re-fit: `RANK_LOW` and `RANK_HIGH` are unchanged.

**Pooled categories** (full, after): chord tone 0.955 (n 379), extension 0.698, tension 0.420, clash 0.006, notes spanning chords 0.702. These are essentially unchanged from before (0.949 / 0.698 / 0.420 / 0.000 / 0.702): the fixes change *which* notes are scored, not how a scored note is judged.

## 4. Regression checks

| check | result |
|---|---|
| `python -m unittest discover -s backend/tests` | **58 / 58 OK** (44 earlier + 14 new: tuning units, guard states, A440 fallback, local reference, profile contracts) |
| `verify_legacy_unchanged.py` | `run_backend` under `v1_historical` **byte-identical to HEAD**. v2 vs HEAD: adds `harmonic_reference`. On the a cappella stub it moves tuning −37 → 0 c, so intonation goes 0.75 → 1.00. API legacy values are identical for the accompanied case (`legacy_verification.json`) |
| `parity_check.py` (63 stored songs) | bit-for-bit unchanged (only the pre-existing 2.7e-8 float32 rank rebuild is nonzero) |
| `build_main_dataset.py --validate-only` | store valid (31,803 notes); the store is unchanged |
| strict JSON (`allow_nan=False`) | all 108 runs, and the tests |
| legacy fields and graph identical between legacy and chord_v1 mode on the same stems | all 108 runs |
| API | the default response gains `metrics.harmonic_reference`; every existing field keeps its type; the frontend reads none of the new fields |
