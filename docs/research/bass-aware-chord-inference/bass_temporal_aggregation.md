# Bass aggregation over time (per beat segment)

Code: `bassagg.py`, `bass_aggregation.py` → `results/bass_aggregation_dev.json`. **Dev only** (BS dev, P2 dev; clean
and Demucs).

Chord inference runs on production beat segments, so each segment needs:
- a 12-bin bass pitch-class distribution `b_t`;
- a reliability `q_t ∈ [0, 1]`, where 0 means no bass evidence.

The reference is the rendered bass note with the largest overlap in the segment.

| aggregation | b_t | q_t |
|---|---|---|
| `conf` | confidence-weighted sum of frame evidence | mean confidence |
| `dur` | duration histogram of voiced frames (conf ≥ thr) | voiced share |
| `onset` | as `conf`, first half weighted 1, second half 0.35 | weighted mean confidence |
| `longest` | one-hot on the longest contiguous same-pitch-class run | run length / segment length |
| `persist` | as `conf`, runs < 50 ms removed | mean confidence of kept frames |
| `dominant` | one-hot argmax of the confidence histogram | dominant share × mean confidence |

## Results (Demucs stems; thr 0.1 where applicable)

**Column definitions:**
- **acc**: per-beat bass pitch-class accuracy on segments with any evidence.
- **AUROC**: how well q separates right from wrong.
- **acc | q ≥ 0.5 (share)**: accuracy on the segments with q ≥ 0.5, and the share of segments that clear it.
- **q where no bass**: mean q on segments with no bass note in the ground truth. Lower is better.

| extractor · aggregation | BS dev acc | BS AUROC | BS acc \| q ≥ 0.5 (share) | P2 dev acc | P2 AUROC | q where no bass |
|---|---|---|---|---|---|---|
| **pyin · longest** | **0.975** | **0.95** | 0.989 (0.94) | **0.964** | 0.89 | **0.06** |
| pyin · dur | 0.975 | 0.85 | 0.986 (0.95) | 0.965 | 0.85 | 0.06 |
| pyin · dominant | 0.975 | 0.94 | 0.982 (0.93) | 0.951 | 0.92 | 0.15 |
| pyin · persist | 0.975 | 0.84 | 0.977 (0.95) | 0.951 | 0.76 | 0.14 |
| pyin · conf | 0.942 | 0.92 | 0.989 (0.88) | 0.949 | 0.84 | 0.04 |
| pyin · onset | 0.935 | 0.95 | 0.987 (0.88) | 0.912 | 0.86 | 0.06 |
| combined pyin+chroma · dominant | 0.955 | 0.95 | 0.989 (0.89) | 0.965 | 0.93 | 0.17 |
| crepe_tiny · dur (thr 0.3) | 0.92–0.94 | 0.75–0.85 | — | 0.95 | 0.73 | **0.54–0.98** |
| cqt_chroma · conf | 0.948 | 0.60 | 0.949 (0.51) | 0.932 | 0.57 | 0.01 |

Clean stems, pyin · longest: BS dev 0.979, P2 dev 0.966.

By bass role (BS dev Demucs, pyin · longest):

| root | third | fifth | seventh | passing | pedal | anticipation |
|---|---|---|---|---|---|---|
| 0.97 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Passing and anticipation notes rarely dominate a beat, so the per-beat reference is almost never the passing note
itself.

## Findings

1. **Per beat, the bass pitch class is recovered about 96–98% of the time on dev Demucs stems** when the
   separation works. Most of the frame-level error (onsets, offsets, unvoiced gaps) disappears in aggregation.
2. **The choice of aggregation matters more for the reliability than for the pitch class.** Accuracies of
   `longest`, `dur`, `dominant` and `persist` are within 0.01 of each other, but their reliability differs:
   - `longest` (q = longest run share) has AUROC 0.89–0.95;
   - `dur` has 0.85;
   - `persist` has 0.76–0.84.

   **`longest` was selected** (rule: best pYIN aggregation with dev AUROC ≥ 0.9, ranked by mean dev accuracy).
3. **Onset weighting did not help.** The annotation statistics say the first bass note of a chord is the root 95% of
   the time, but beat segments are already short. Down-weighting the second half throws away evidence: accuracy
   0.91–0.94 against 0.96–0.98.
4. **CREPE tiny invents bass on silence.** Its mean q on segments with no bass is 0.54–0.98, against 0.06 for pYIN.
   With CREPE, an empty Demucs stem looks like a confident bass line, which breaks the "absent bass is neutral"
   requirement. **CREPE tiny is not suitable without an additional energy gate.**
5. **The low-band chroma's q is uninformative** (AUROC 0.57–0.60). Used alone it would need q to be constant,
   which removes the protection against unreliable bass.

## Carried into chord inference

The four bass configurations given to the dev grid (`audio_select.py`) were fixed by the rule above before any
chord-inference result:
- `pyin · longest · 0.1`
- `pyin+chroma · dominant · 0.1`
- `crepe_tiny · dur · 0.3`
- `cqt_chroma · conf`

The grid also chooses how q enters: as aggregated, √q, or q = 1 whenever any evidence is present.
