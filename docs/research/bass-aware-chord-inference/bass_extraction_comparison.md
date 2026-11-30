# Bass-extraction comparison

Code: `bass_extract.py` (extractors), `extraction_eval.py` (frame metrics), `extraction_summary.py` → `results/extraction_summary.json`.
Each extractor's voicing-confidence threshold was selected once, on BS dev Demucs stems by maximum frame voicing F1,
and then applied unchanged to every other set. Pitch classes use the shared tuning offset estimated from `other`, as
production does.

**Metric definitions:**
- **Frame accuracy** ("overall", MIREX-style) counts a frame as right if the voicing decision is right and, when
  voiced, the pitch class is right.
- **pc|voiced** is the pitch-class accuracy on frames where the reference has a bass note.
- **Cost** is CPU seconds per minute of audio. It was measured while up to nine jobs shared ten cores, so it is
  inflated by roughly 1.5–3×. Uncontended smoke test: pYIN about 8 s/min, CREPE tiny about 2.5 s/min.

## Candidates

| id | method |
|---|---|
| `cqt_chroma` | low-band CQT B0–B3 (36 bins/octave, tuning-corrected), folded to 12 pitch classes, energy confidence; `_narrow` = 2 octaves |
| `crepe_full`, `crepe_tiny` | CREPE on the bass stem at 16 kHz, 10 ms, Viterbi, **no 85 Hz high-pass** (production's vocal high-pass would cut E1–E2) |
| `pyin` | librosa pYIN 30–400 Hz, 4096-sample frames, voiced probability as confidence |
| `yin` | librosa YIN with RMS confidence |
| `hsum` | harmonic summation over 6 harmonics on a 27.5 Hz–1.76 kHz CQT |
| `combined_*` | tracker pitch class where its confidence ≥ 0.5, low-band chroma elsewhere |

## Results

### Controlled suite (BS), dev variant: electric bass, 20 conditions

| extractor | clean | Demucs | pc\|voiced (Demucs) | onset F1 ±50 ms (Demucs) | octave errors (Demucs) | confidence AUROC (Demucs) | cost |
|---|---|---|---|---|---|---|---|
| **pyin** | **0.94** | **0.88** | 0.92 | **0.86** | 0.050 | **0.91** | 14 |
| crepe_tiny | 0.92 | 0.79 | 0.93 | 0.69 | 0.030 | 0.91 | 4 |
| crepe_full | 0.90 | 0.76 | 0.91 | 0.61 | 0.028 | 0.85 | 68 |
| cqt_chroma | 0.88 | 0.83 | 0.94 | 0.09 | — | 0.58 | 0.1 |
| hsum | 0.86 | 0.81 | 0.87 | 0.16 | 0.021 | 0.80 | 0.3 |
| yin | 0.87 | 0.82 | 0.87 | 0.15 | 0.023 | 0.59 | 0.7 |
| combined_pyin_chroma | 0.90 | 0.85 | 0.95 | 0.12 | 0.050 | 0.81 | 14 |
| combined_tinycrepe_chroma | 0.90 | 0.81 | 0.95 | 0.47 | 0.030 | 0.82 | 4 |

### Other sets (frame accuracy, Demucs stem unless noted)

| extractor | BS eval (upright) | P2 dev | P2 eval | synth27 (follow-up) | GuitarSet lowest string (guitar mic, not a bass) |
|---|---|---|---|---|---|
| pyin | 0.64 | 0.85 | 0.83 | 0.85 | 0.34–0.37 (octave errors 42–46%) |
| crepe_tiny | 0.63 | 0.85 | 0.83 | 0.77 | 0.40–0.44 |
| cqt_chroma | 0.65 | 0.83 | 0.81 | 0.81 | 0.44 |
| hsum | 0.64 | 0.83 | 0.80 | 0.82 | **0.55–0.57** |
| combined_pyin_chroma | 0.68 | 0.85 | 0.83 | 0.83 | 0.45–0.49 |

Separated-stem bass extraction on P2 clean stems: pyin 0.87, crepe_tiny 0.91.

## Findings

1. **On a separated bass stem, a monophonic tracker is the right tool.** pYIN is the most accurate (0.88 frame /
   0.86 onset F1 on BS dev Demucs) and has the most useful confidence (AUROC 0.91–0.95 for "pitch class correct").
   CREPE `tiny` is close on P2 (0.85 vs 0.85) at a third of the cost, with similar confidence quality.
2. **CREPE `full` is not better than `tiny` on Demucs bass stems** (0.76 vs 0.79), at about 17× the cost. The
   larger model is no advantage in the bass range.
3. **The low-band chroma has good pitch-class content (0.94 on voiced frames) but no usable reliability signal.**
   Its confidence AUROC is 0.48–0.60, and its onsets are poor because energy decays slowly. It is the right
   zero-cost fallback, but its confidence cannot be trusted to gate the bass.
4. **No extractor fixes a failed separation.** BS eval (upright) falls to 0.63–0.68 for every method. The cause is
   Demucs (`bass_ground_truth_validation.md`), not the trackers: clean-stem accuracy stays at 0.94–0.97.
5. **Bass from a polyphonic signal is unreliable.** On GuitarSet (lowest string of a solo guitar), every tracker
   scores 0.34–0.57. pYIN locks onto higher strings (about 45% octave errors), and harmonic summation is least bad.
   This is why the bass evidence must come from the Demucs bass stem and not from the low band of `other` or the
   mix.
6. **Octave errors on Demucs stems are 3–6%.** They do not matter for chord inference, which uses pitch classes only.
7. **Cost.** pYIN slightly exceeds the protocol's ~10 s/min limit under load. It meets it when run alone (about
   8 s/min) and needs no new dependency (librosa). CREPE tiny is the cheap alternative and is already a dependency.

The per-beat aggregation, which is what chord inference consumes, is in `bass_temporal_aggregation.md`.
