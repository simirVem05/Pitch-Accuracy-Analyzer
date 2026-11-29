# Ground-truth and audio validation

**Command:** `python scripts/run_synthetic_axis1_validation.py validate`. The machine-readable output is `ground_truth_validation.json`.

All 14 cases pass every boolean check. The checks re-read the WAV files from disk:

| check | result |
|---|---|
| spec hash in `ground_truth.json` equals the generator's current spec | 14 / 14 |
| all five WAVs have identical length; 44.1 kHz | 14 / 14 |
| `full_mix` = vocals + other + bass + drums | max abs difference **0.0** in all 14 (float32) |
| no clipping | peak 0.835–0.89 (cases 10a and 10b: 0.45 and 0.46) |
| vocal present over the middle half of every note | 14 / 14 |
| accompaniment RMS over every chord span | 0.046–0.064; 10b 0.0022 (−30 dB, as intended); 10a 0.0 (a cappella) |
| drums only inside the intended span | 14 / 14 (07: 10.0–22.0 s only; 10a: silent) |
| beats exactly 60/tempo apart | 14 / 14 |
| chords contiguous, with pitch classes consistent with root and quality | 14 / 14 |
| notes non-overlapping and inside the file | 14 / 14 |
| note frequency = 440·2^((MIDI + detune + tuning − 69)/12) | 14 / 14 |
| Table B relations recomputed from the score equal the stored ones | 14 / 14 |
| adjacent repeated pitches | **only the two intended ones** (case 05: the re-articulated suspension and the anticipation) |

**The repeated-pitch check caught a real defect in the first draft of the scores.** Six unintended same-pitch neighbours, in cases 02, 03, 05 and 06, were fixed before any analysis run. Production v1 segmentation merges consecutive same-pitch notes, so those would have corrupted note matching.

**Provenance of the annotations.**
- Chords, notes, beats and tuning are the parameters passed to the synthesizer.
- `table_B_relation` / `expected_H_table_B` apply the frozen Table B (imported from `backend/axis1_chord.py`) to the *generated* chord and the *intended* pitch class.
- `design_labels` record compositional intent: `passing`, `neighbor`, `chromatic_leap`, `suspension`, `anticipation`, `pass_A` / `pass_B`, `wrong_third_*`, `clash_semitone_b9`, `extension_*`, `begins_just_before_change`, and so on.

None of these is derived from any algorithm output. None is a judgement of how pleasant a note sounds.
