# Full production pipeline results (real Demucs, real CREPE)

**Mode `full`:** `run_backend(full_mix.wav, with_report=False, axis1_method="chord_v1", axis1_debug=True)`, unmodified. The path is Demucs `htdemucs` (official weights, MPS) → CENS → librosa beats → CREPE `full` → v1 segmentation → legacy Axis 1, chord_v1 and Axis 2. Nothing is mocked; functions are only wrapped to record their outputs.

**All 14 cases were executed in full; none was blocked.** Runtime was 10–15 s per case. Legacy mode was then run on the recorded Demucs stems. The report was disabled, so no data was sent to Gemini.

## Voice model v1 was not separated: a test-signal limitation, recorded and then fixed

**First run (voice v1: formants, ±22 c vibrato).** Demucs assigned the synthetic voice to the **`other` stem**:
- median projection of the clean vocal onto the estimated `other`: **0.99**
- vocal-stem SDR ≈ 0 dB on 12 of 14 cases

**Consequences** (archived in `results_voice_v1.json` and `data/synthetic_axis1_validation/_archive_voice_v1/`):
- **notes:** recall 57%, pitch-class accuracy 81%
- **contamination:** the melody leaked into the chroma, so **clash notes scored 0.53 and tensions 0.67** (expected 0 and ⅓), and extensions 0.90 (expected ⅔)
- This is the "vocal compared against its own leakage" failure the a cappella guard exists for, here produced by separation.

**Voice v2.** A separation-only probe on case 01 showed vibrato depth to be the dominant cue for Demucs:

| vibrato | vocal SDR |
|---|---|
| ±22 c | 0.3 dB |
| ±40 c | 5 dB |
| ±55 c | 11 dB |

Consonant onsets, jitter, shimmer, reverb and slightly raised formants added a little; a singer's-formant peak slightly *hurt*. **Voice v2 uses ±55 c vibrato at 5–6 Hz** (within real singing practice) plus those cues. **Only the test signal changed; no backend code or threshold was touched.** Everything below uses voice v2.

## Separation quality (Demucs stems vs the clean stems that were summed)

| case | vocal SDR (dB) | clean vocal in Demucs `other` | `other` SDR (dB) | CENS cosine, clean vs Demucs `other` |
|---|---|---|---|---|
| 01 | 10.5 | 0.06 | 7.4 | 0.971 |
| 02 | **3.8** | **0.44** | 0.9 | 0.966 |
| 03 | 9.6 | 0.09 | 6.6 | 0.982 |
| 04 | 5.0 | 0.33 | 2.3 | 0.972 |
| 05 | 10.0 | 0.08 | 7.4 | 0.982 |
| 06 | 11.9 | 0.03 | 8.9 | 0.980 |
| 07 | 10.4 | 0.09 | 7.2 | 0.987 |
| 08-70 | 10.2 | 0.08 | 5.4 | 0.977 |
| 08-120 | **3.5** | **0.46** | 0.9 | 0.963 |
| 08-180 | 5.1 | 0.29 | 3.1 | 0.982 |
| 09 +40 | 7.4 | 0.11 | 4.7 | 0.952 |
| 09 −40 | 5.0 | 0.33 | 2.6 | 0.970 |
| 10a a cappella | 14.7 | 0.01 | — | — |
| 10b weak | 15.7 | 0.01 | −9.3 | 0.943 |

Medians: vocal SDR 9.8 dB; vocal fraction left in `other` 0.09; CENS cosine 0.972. **Separation is case-dependent.** In 02, 04, 08-120 and 09 −40, 30–46% of the vocal stays in `other`.

## Per case

| case | beat F | tempo | notes R/P | pc | root | exact (true beats) | `CHORD` / `LOW` | MAE | index | oracle | intended | context | legacy | Axis 2 intonation (clean → full) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 01 | 0.99 | correct | 0.91/0.92 | 1.00 | 1.000 | 1.000 (1.000) | 1.00/0.00 | 0.008 | 0.989 | 0.997 | 1.000 | 0.989 | 0.998 | 0.980 → 0.971 |
| 02 | 1.00 | correct | 0.92/0.88 | 0.87 | 1.000 | 0.945 (0.944) | 1.00/0.00 | 0.009 | 0.896 | 0.893 | 0.908 | 0.896 | 0.898 | 0.974 → 0.968 |
| 03 | 1.00 | correct | 0.90/0.92 | 0.95 | 1.000 | 1.000 (1.000) | 1.00/0.00 | 0.004 | 0.746 | 0.757 | 0.780 | 0.746 | 0.632 | 0.981 → 0.970 |
| 04 | 1.00 | correct | 0.88/0.96 | 1.00 | 1.000 | **0.803** (0.806) | 1.00/0.00 | 0.013 | 0.789 | 0.786 | 0.810 | 0.789 | 0.753 | 0.978 → 0.964 |
| 05 | 0.99 | correct | 0.83/0.95 | 0.97 | 1.000 | 0.999 (1.000) | 1.00/0.00 | 0.007 | 0.901 | 0.903 | 0.918 | 0.912 | 0.923 | 0.983 → 0.981 |
| 06 | 1.00 | correct | 1.00/0.75 | 1.00 | 1.000 | 0.971 (0.972) | 1.00/0.00 | 0.015 | 0.841 | 0.855 | 0.886 | 0.841 | 0.971 | 0.969 → 0.965 |
| 07 | **0.59** | correct | 0.79/1.00 | 0.90 | 1.000 | 1.000 (1.000) | 1.00/0.00 | 0.006 | 0.978 | 0.976 | 1.000 | 0.978 | 0.998 | 0.977 → 0.976 |
| 08-70 | 0.96 | correct | 1.00/0.95 | 1.00 | 1.000 | 0.998 (1.000) | 1.00/0.00 | 0.000 | 0.994 | 0.999 | 1.000 | 0.994 | 0.993 | 0.975 → 0.975 |
| 08-120 | 0.99 | correct | **0.75**/0.96 | **0.78** | 1.000 | **0.811** (0.771) | 1.00/0.00 | 0.003 | 0.945 | 0.951 | 1.000 | 0.945 | 0.982 | 0.984 → 0.974 |
| 08-180 | **0.64** | **half time** | 0.83/0.74 | 0.78 | 1.000 | 0.971 (0.861) | 0.97/0.03 | 0.005 | 0.937 | 0.945 | 1.000 | 0.937 | 0.997 | 0.983 → 0.965 |
| 09 +40 | 1.00 | correct | **0.68**/0.72 | 0.87 | 0.973 | **0.777** (0.778) | **0.53/0.47** | **0.056** | 0.892 | 0.998 | 1.000 | 0.892 | 0.727 | 0.961 → 0.975 |
| 09 −40 | 0.99 | correct | **0.55**/0.81 | **0.75** | 1.000 | **0.471** (0.472) | 0.94/0.06 | 0.000 | 0.997 | 0.997 | 1.000 | 0.997 | 0.981 | 0.981 → 0.985 |
| **10a a cappella** | 0.93 | correct | 0.86/0.84 | 1.00 | — | — | 0.18/0.07, 0.74 `INSUFFICIENT` | — | **0.717 (SCORED)** | — | — | 0.735 | **0.794** | **0.983 → 0.736** |
| **10b weak** | 0.96 | correct | 0.95/0.88 | 1.00 | 1.000 | 0.745 (0.750) | 0.94/0.06 | 0.054 | **0.953 (SCORED)** | 0.999 | 1.000 | 0.953 | 0.975 | 0.979 → 0.974 |

## Aggregate (full)

| metric | value |
|---|---|
| vocal notes matched | **318 / 380 (83.7%)**; precision 87.8%; pitch-class accuracy 91.9% |
| beat F (±70 ms), 13 cases with drums | mean 0.93, median 0.99. 180 BPM is half-time; 07 covers only the drummed span |
| chord root accuracy | **99.8%** |
| exact chord-set agreement | 88.4% (tracked beats), 87.3% (true beats) |
| chord-set Jaccard | 0.966 |
| compatibility error vs oracle | MAE **0.014**; 3.6% of notes off by more than 0.1 |
| **legacy fields identical between modes; graph identical** | **14 / 14; 14 / 14** |

**Pooled by intended category** (matched notes):

| category | n | chord_v1 H | expected | context | legacy |
|---|---|---|---|---|---|
| chord tone | 270 | **0.950** | 1.000 | 0.950 | 0.961 |
| extension | 12 | **0.698** | 0.667 | 0.698 | 0.436 |
| tension | 11 | **0.420** | 0.333 | 0.511 | 0.353 |
| clash | 5 | **0.000** | 0.000 | 0.000 | 0.053 |
| spans chords | 6 | 0.702 | 0.756 | 0.702 | 0.956 |

**Paired A/B tests (full):**
- **02:** pass A 0.979 vs pass B 0.111; 3 / 3 pairs lower.
- **04:** 0.971 vs 0.177; 3 / 4 pairs lower. The 4th pair was not matched in both passes.
- **05:** instantaneous ⅓ vs 0.167, context 0.583 vs 0.167; context 2 / 4 lower. Two pass-B notes were not detected.

**Context (05, full):**
- 3 of 4 intended embellishments were lifted. **The C over G passing tone was not**, because its supporting neighbours were not both segmented as ≥ ⅔.
- 0 of 2 detected chromatic leaps were lifted.
- SUSPENSION and ANTICIPATION cannot fire, because the repeated notes merged (as in clean).

## Clean vs full (same generated notes, both matched)

Mean abs H difference per case: 0.000–0.069, except **09 +40 c: 0.122**. More than 10% of notes differ by over 0.1 in 02, 07, 08-120, 08-180 and 09 +40.

## The two cases that must not produce confident scores

**10a: a cappella (no accompaniment exists).**
- **Clean stems:** `other` is silent. The guard trips; legacy and chord_v1 are unscored. Correct.
- **Full pipeline: the guard fails.** Demucs' `other` estimate holds residue at **9.3% of the vocal RMS**, above the 4% threshold, so:
  - legacy returns `key_compliance` **0.794**
  - chord_v1 returns **index 0.717, status `SCORED`**. 74% of note time is `INSUFFICIENT`, but the remaining 26% (`CHORD` 18%, `LOW_EVIDENCE` 7%) is scored against chords "recognized" in separation residue.
  - the tuning offset is estimated from the residue at **−44 c** (true 0). Production applies it to Axis 2, so **intonation accuracy drops from 0.983 (clean) to 0.736** and the median deviation rises from 3.9 to 38 c.
  - Beats were even "tracked" (F 0.93), from vocal onsets leaking into the drums estimate.
- **Neither method distinguishes this from a real song.** chord_v1 reports a large `INSUFFICIENT` share, which is a signal, but nothing acts on it.

**10b: accompaniment at −30 dB.**
- **Clean stems:** the ratio is 0.0245 < 0.04, so the case is unscored. That is conservative: the accompaniment is real.
- **Full pipeline:** the ratio rises to 0.075 (vocal residue in `other`), so it is **scored at 0.953** with 94% `CHORD` evidence. Roots are 100% correct, exact chords 75%, MAE vs oracle 0.054.

So the guard's outcome depends on separation residue, not on the accompaniment level. It rejected a real (weak) accompaniment with clean stems, and accepted residue without any accompaniment through Demucs. **The 0.04 threshold was never validated on a real a cappella, and on Demucs output it does not hold.**
