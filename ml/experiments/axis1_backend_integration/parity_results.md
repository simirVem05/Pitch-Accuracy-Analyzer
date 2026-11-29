# Parity and end-to-end results (63 saved songs)

Script: `parity_check.py` (≈ 10 s). Raw results are in `parity_results.json`, with per-song and per-note detail in `data/experiment_archives/axis1_backend_integration/`.

**Inputs are identical on both sides:** the saved `other_chroma_cens` (float32, cast to float64), `chroma_frame_times_s`, `beat_times_s`, and the notes of `notes.npz` (v2) or `notes_v1.npz` (v1). **These are stored features, not audio.** Nothing here is an end-to-end audio test.

## 1. Numerical parity with the frozen experiment code

**The reference is the original functions, imported read-only:**
- experiment 2 `beat_segments` / `segment_mean_chroma`
- experiment 4 `local_state` / `chord_weights` (β = 0, i.e. M1)
- experiment 6 `vocab_matrices(B_IDX)` / `vocab_bands`
- experiment 3 `note_weights` / `aggregate` / `dominant_segment`
- experiment 7 `rules.context(include_app=False)`, with experiment 7's `audio_63` wiring for neighbours and H_after

**Static tables:**
- vocabulary names and members are identical
- binary templates, Table B values, and band lo/hi all have max |Δ| **0**
- the B index and band tables are equal to `compat_rules`
- B differs from A in exactly 6 cells
- the 200 permutations are identical
- γ, κ, τ and every context constant are equal

**Maximum absolute difference over all 63 songs:**

| quantity | max abs diff |
|---|---|
| segment edges, segment chroma | 0 |
| Pearson fit r, excess fit c, informativeness, fit margin | 0 |
| segment status (mismatching segments), eligibility (mismatching cells) | 0, 0 |
| chord weights (CHORD and LOW_EVIDENCE) | 0 |
| segment H, band lo, band hi, identity spread | 0 |
| note H, sung pitch class and all 12 classes | 0 |
| note band lo / hi, note identity spread | 0 |
| context rule (mismatching notes), context-adjusted note value | 0, 0 |
| dominant segment (mismatching notes) | 0 |
| song index | 0 |

**The backend reproduces the frozen M1 + B + C + D bit for bit.** The port uses the same operation order (including the 400-row evidence chunks), so not even floating-point rounding differs.

**Architectural discrepancies:**
1. **Out-of-range notes.** `note_overlaps` clamps the start segment for a note beyond the last chroma edge, where experiment 3 would raise IndexError. No saved note reaches this path.
2. **The identity spread has no frozen real-song implementation.** Experiment 6 applied the w ≥ 0.1 rule only to hand-built scenarios, so the reference here is an independent re-implementation using `compat_rules.tier_vec`, expanded to merged-set interpretations. Both agree exactly. The diffuse fallback (no hypothesis ≥ 0.1, so the top 5 are used) never triggers on these songs.
3. **Float32 input in parity vs float64 live.** Live production passes float64 CENS; the store holds float32. Parity feeds the same float32 values to both sides, so it is exact. A fresh analysis would differ from these stored-feature numbers by float32 rounding of the chroma.

**Legacy rebuild check.** `harmony._to_rank` on the saved CENS reproduces the saved `other_chroma_rank` to 2.7e-8, which is float32 storage of k/11.

## 2. End-to-end comparison on saved features

Song-level indices, mean / median [min, max] over 63 songs. The legacy value is `key_compliance` as a 0–1 number; it is a different scale and not comparable in level.

| run | notes | mean | median | range |
|---|---|---|---|---|
| experimental M1 + B, v2 notes | 31,803 | 0.7498 | 0.7541 | [0.644, 0.886] |
| **backend chord_v1, v2 notes** | 31,803 | **0.7498** | **0.7541** | [0.644, 0.886] |
| backend chord_v1, v2, context-adjusted | | 0.7586 | 0.7623 | [0.645, 0.887] |
| **backend chord_v1, v1 notes** (production segmentation) | 27,554 | 0.7460 | 0.7480 | [0.640, 0.890] |
| backend chord_v1, v1, context-adjusted | | 0.7526 | 0.7573 | [0.646, 0.891] |
| legacy production `score_key_compliance`, v2 notes | | 0.7310 | 0.7356 | [0.551, 0.930] |
| legacy production `score_key_compliance`, v1 notes | | 0.7187 | 0.7302 | [0.547, 0.934] |

Legacy was run on a `HarmonicContext` rebuilt from `harmony.npz`, with `has_accompaniment = True`. The a cappella guard needs stem RMS, which is not stored; all 63 are full mixes.

**Other v2 statistics (backend):**
- **scored note time:** mean 98.3%, median 100%, min 66.7% (Uptown Funk, the most `INSUFFICIENT` chroma)
- **note time by status:** `CHORD` 49.6%, `LOW_EVIDENCE` 47.7%, `INSUFFICIENT` 2.7%
- **mean chord-identity spread:** 0.068
- **mean rule band of the index:** [0.565, 0.784] around the point value 0.750. The band is wide because many non-chord-tone cells are function-dependent.
- **context lifts:** 1,736 of 31,803 notes (5.5%), raising the index by +0.009 on average

**Song-level agreement:** Spearman 0.76 between chord_v1 and legacy on v2 notes, and 0.80 on v1. They are related but distinct measures, and neither has been validated against listeners.

## 3. V1 vs V2 segmentation through the backend

| | value |
|---|---|
| mean / max abs song-index difference | 0.012 / 0.066 |
| mean signed (v2 − v1) | +0.004 (v2 higher on 28 songs) |
| Spearman between v1 and v2 song indices | 0.91 |
| songs with abs difference ≥ 0.02 | 14 |
| scored note time | v1 98.7%, v2 98.3% |
| context lift of the index | v1 +0.007, v2 +0.009 |

The largest differences are on songs where v2 adds the most notes, by splitting v1 notes that bridge long unvoiced gaps:

| song | v1 index | v2 index | v1 notes | v2 notes |
|---|---|---|---|---|
| Tame Impala | 0.718 | 0.784 | 331 | 398 |
| You Make Me Feel | 0.696 | 0.757 | 302 | 368 |
| Ahora Quién | 0.728 | 0.767 | 469 | 531 |
| Black Beatles | 0.704 | 0.739 | 616 | 752 |

That is expected: a v1 note bridging a gap is scored over harmony it never sang over.

**The backend accepts both schemas unchanged:**
- `pitch_class == target_note % 12` is verified on every saved note, and enforced at runtime with a ValueError otherwise
- timing uses `start` and `end`
- duration weights use `end − start` (equal to `duration_s`)

Production stays on v1. Switching to v2 changes both Axis 1 methods' inputs and is a separate decision.

## 4. JSON safety

`json.dumps(output, allow_nan=False)` succeeded for every song in both segmentations.
