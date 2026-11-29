# Protocol — synthetic-audio end-to-end validation of Axis 1 `chord_v1`

**Purpose.** This is a testing task. It runs the provisional `chord_v1` scorer through real audio processing, on original recordings whose musical content is known exactly, and measures every stage against that symbolic ground truth. **The algorithm was not changed or tuned.**

## Materials

- **14 original recordings**, synthesized in Python. The generator is `scripts/synthetic_axis1_audio.py`; the scores, harness and cases are in `scripts/run_synthetic_axis1_validation.py`. No downloaded or copyrighted audio is used.
- **Stems:** 44.1 kHz mono 32-bit-float WAV. `full_mix.wav` is the exact float sum of `vocals`, `other`, `bass` and `drums` (checked: max abs difference 0).
- **Ground truth** (`ground_truth.json`) is written from the same score objects that drive the synthesis. Expected relations are the frozen Table B tier of each sung pitch class under the *generated* chord, duration-weighted when a note spans chords. Nothing is derived from algorithm output.

**Voice model.** The first full run used voice v1 and showed that Demucs did not separate it (documented in `full_pipeline_results.md`). The test voice was then revised to v2, with deeper vibrato and consonant onsets among other cues. That revision used a separation-only probe on case 01, and changed **only the test signal; no backend code, threshold or rule**. All reported results are voice v2 unless labelled v1.

## Modes

| mode | separation | everything else |
|---|---|---|
| **clean** | none. The generated stems are passed to `run_backend` in place of Demucs (`main.separate` replaced by a loader) | production: tuning, CENS (`other`), beats (`drums`), CREPE (`vocals`), v1 segmentation, legacy Axis 1, chord_v1, Axis 2 |
| **full** | **real Demucs `htdemucs`** (official weights, downloaded through demucs' own loader from the Hugging Face hub), on `full_mix.wav` | the same production path, unmodified |

In both modes, production functions are only *wrapped* to record their outputs: stems, `HarmonicContext`, `PitchTrack` and segments. Python, numpy and torch RNGs are seeded to 0 before each run, so Demucs' random time-shift is reproducible.

The **legacy** method then runs on the *same* separated stems, by replaying the recorded Demucs output. This lets legacy fields be compared exactly between modes.

The report is off (`with_report=False`), so nothing is sent to an external service. Production code is unchanged.

## Measurements (per case and mode)

| metric | definition |
|---|---|
| beat tracking | F-measure at ±70 ms (precision = tracked beats within 70 ms of a true beat; recall = true beats within 70 ms of a tracked beat); median error; tempo ratio (reported and mean-IBI) and class (correct / half / double / 2⁄3 / 3⁄2); share of true beats inside the tracked span; accuracy of the extrapolated `beat_segments` grid outside the tracked span |
| vocal notes | GT note matched if a detected segment covers ≥ 50% of it; recall; precision (detected segments ≥ 50% inside some GT note); pitch-class and MIDI accuracy on matched notes; onset error; GT notes merged into one segment |
| chord recognition | top chord per beat segment vs the generated chord with the largest overlap, weighted by segment time over the music span: root accuracy (GT root among the top set's interpretations), exact pitch-set agreement, Jaccard; status time shares; exact agreement within `CHORD` and within `LOW_EVIDENCE` segments; the same with the **true beats** substituted (isolates beat tracking) |
| compatibility vs oracle | per detected note: backend H − oracle H, where oracle H applies the same Table B to the *generated* chords over the detected note's span and pitch class. This isolates chord-recognition error from scoring. MAE, signed mean, share with abs error > 0.1 or ≥ ⅓. Song index vs oracle index (detected notes) vs intended index (generated notes and chords) |
| context | per-note rule fired and adjusted value; the oracle context (the same rules applied to oracle H); intended structures (passing / neighbour / suspension / anticipation / chromatic leap) |
| paired A/B | cases 02, 04 and 05: the notes changed between pass A and pass B (same rhythm and accompaniment); mean H, context H and legacy per pass; number of pairs where B < A |
| legacy, Axis 2 | `key_compliance`; legacy fields and graph identical between legacy and chord_v1 modes; `intonation_accuracy` and `median_cents_deviation` |
| separation (full) | per-stem SDR against the clean stems; the projection gain of the clean vocal in the estimated `other` (leakage) and of the clean `other` in the estimated vocal; frame-wise cosine between the clean-stem and Demucs-stem CENS |

## Failure attribution

**Which notes:** each generated note whose oracle value is ≥ ⅔ (chord tones, stable extensions, and chord-change notes whose weighted value is ≥ ⅔) and that is poorly handled. Poorly handled means unmatched, wrong pitch class, unscored, or H < expected − 0.25.

**Causes, assigned in this order:**
1. **Unmatched or wrong pitch class.** The pitch track is checked over the note's middle 60%. If it is mostly voiced with the right pitch class, the cause is **note segmentation**; otherwise it is **vocal pitch tracking**. In full mode, if the clean run handled the note correctly, the cause becomes **stem separation (vocal)** when the full-run frames are wrong, and stays **note segmentation** when they are right.
2. **Matched, but oracle H on the detected span is itself low.** **Note segmentation**: the boundaries moved the note over another chord.
3. **Otherwise, chord recognition.** In full mode, if the clean run scored the note correctly, the cause becomes **stem separation (accompaniment)**. If re-scoring with the true beats brings it within 0.25 of expected, it becomes **beat tracking**.

Low-tier notes that are *intended* embellishments (passing, neighbour) are not counted as failures. They are reported under context behaviour, as **compatibility-rule behaviour**.

## Commands

```bash
source venv/bin/activate
python scripts/run_synthetic_axis1_validation.py generate      # skips cases whose spec hash and WAVs are current
python scripts/run_synthetic_axis1_validation.py validate
python scripts/run_synthetic_axis1_validation.py clean         # cached per case unless --force
python scripts/run_synthetic_axis1_validation.py full
python scripts/run_synthetic_axis1_validation.py compare       # writes results.json
python scripts/run_synthetic_axis1_validation.py all           # everything above
python -m unittest discover -s backend/tests                   # regression
python ml/experiments/axis1_backend_integration/parity_check.py
python ml/experiments/axis1_backend_integration/verify_legacy_unchanged.py
```

## Limits stated in advance

- **The audio is synthetic.** The formant voice has no consonants, no breathiness model beyond noise, and no room acoustics. The accompaniment is cleaner than real production. **Nothing here is evidence of perceptual accuracy or real-song accuracy.**
- **Small sample.** 14 recordings and 380 notes. Results describe these signals, and nothing was tuned on them.
- **v1 segmentation, as in production.** It merges adjacent same-pitch notes, which matters for SUSPENSION and ANTICIPATION (case 05).
