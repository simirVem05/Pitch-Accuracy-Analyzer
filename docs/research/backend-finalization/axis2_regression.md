# Axis 2 regression

Axis 2 was not changed:
- `git diff` on `backend/axis2_features.py`, `axis2_model.py`, `axis2_model_config.json`, `note_segmentation.py`
  and `preprocess.py` is empty;
- the model files are the frozen V3 artifacts;
- nothing was retrained, re-selected or re-normalized;
- the sealed test split was not opened.

| check | command | result |
|---|---|---|
| artifact integrity | `python ml/artifact_paths.py verify` | **28/28 verified** (SHA-256) |
| loader integrity | `test_axis2.py` (hashes, tampering, missing files, env override, sklearn version) | pass |
| feature and prediction parity on the validation split | `ml/experiments/backend_finalization/rerun_axis2_parity.py` (verbatim copy of the 2026-11-29 script; only the output path differs) | **output identical to the historical `backend_consolidation/axis2_parity.json`** |
| — features | 18,700 examples | RF 24 and natural 71 bitwise identical; gate inputs max diff 0.0 |
| — validation MAE | | **12.970283420292777** (stored 12.970283420292777, diff 0.0) |
| — live path (stored CREPE → `segment_notes` → features) | 12 non-test songs | bitwise identical |
| — test songs opened | | **0** |
| segmentation parity | `rerun_segmentation_parity.py` | 63 songs, 31,803 notes, bitwise identical, output identical to the historical record |
| end-to-end Paradise | full pipeline from the mp3 vs the 2026-11-29 consolidated run | same 278 notes (starts, targets); per-note predicted deviation max diff **0.0**; mean / median \|pred\| 12.129 / 10.424 ¢; provisional index 0.7574 — all identical |
| independence | `test_integration.py` | changing the bass or the chords leaves every Axis 2 field bit-identical (tuning held fixed) |

**Runtime inputs to the model** are exactly the training inputs:
- per-frame cents from the tuning-corrected target;
- CREPE confidence;
- note-span duration;
- rounded core-median target MIDI;
- the neighbours' targets and timing from the same recording's segmentation.

No Axis 1 output, bass value, clean reference or corruption metadata reaches it.

**Output interpretation is unchanged.**
- `predicted_deviation_cents` estimates how far a note's pitch centre sits from where a reference-quality
  rendition would put it, learned from symbolic shifts of released vocals. It is not a known deviation from the
  singer's intended pitch, and the model's floor is about 10 ¢.
- The provisional index `1 − min(|pred|, 50)/50` is `PROVISIONAL_UNCALIBRATED`, not a percentage. Its mapping was
  not modified.
