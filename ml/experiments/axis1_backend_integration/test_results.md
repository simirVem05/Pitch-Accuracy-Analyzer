# Test results

**Run with:** `python -m unittest discover -s backend/tests` from the repo root (pytest is not installed). **44 tests, all pass, about 2 s.**

The tests use no copyrighted audio and no Git-ignored data. The integration tests replace only Demucs (`separate`) and CREPE (`detect_pitch`) with synthetic stems and a pitch track (`backend/tests/synthetic.py`), and stub `generate_report`, so no network call is made. Tuning estimation, CENS, beat tracking, v1 segmentation, both axes, metrics and the API run as production code.

## Unit tests — `test_axis1_chord.py` (32)

| group | tests | what they pin |
|---|---|---|
| tables | vocabulary; Table B six corrections; merged-set mean / band / spread | 112 sets; the six B cells; **none of experiment 7's four rejected changes**; merged-set point = mean of interpretations, inside its band |
| known chords | C-major tiers; minor and seventh; vocal never decides chord | over clean C: E = 1, D = 2/3, F = 1/3, F# = 1/3 (B), C# = 0, with matching reason codes, band brackets the point, spread 0. Cm, C7 chord tones = 1. Different sung notes give identical 12-class vectors and hypotheses |
| evidence states | flat chroma abstains; LOW_EVIDENCE weights = softmax(r/0.02) and labelled "NOT a probability"; CHORD weights = excess-fit shares, all eligible c ≥ γ; no accompaniment; non-finite or empty chroma; no notes | abstention, no-reference status, JSON-safe outputs |
| timing | crossing a chord change (exact overlap weighting, (1 + 2/3)/2); boundary note; no beats → 0.5 s grid, flagged; partial beats → extrapolated shares; zero-length and 20 ms notes; note beyond the chroma; unsorted input and no mutation; pitch_class ≠ target_note % 12 raises | |
| context | PASSING; NEIGHBOR requires return (E F E yes, E F D no); 0.35 s limit (0.35 lifted, 0.36 not); 0.31 s gap breaks neighbours; unsupported neighbours block the lift (F# F D# no, G F E yes); SUSPENSION prepared and switchable off; ANTICIPATION same pitch and switchable off; context disabled → `None`; context never changes the instantaneous index | |
| old rules no longer forgive | a sustained unprepared F → E (old STEP_RESOLUTION); E F C (ESCAPE); C F E (APPOGGIATURA): none lifted | |
| diagnostics | tuning flags (42 c → near-quarter-tone, note share > 40 c); tempo flag at 50 BPM, no internal gaps | |

## Integration and API — `test_integration.py` (12)

| test | result |
|---|---|
| legacy metrics contract | exactly the 9 legacy keys |
| chord_v1 adds only `axis1_method` + `axis1_chord_v1`; every legacy value equal to legacy mode | pass |
| Axis 2 unchanged: graph points, `intonation_accuracy`, `median_cents_deviation` identical between modes | pass |
| chord_v1 valid: status SCORED, index > 0.9 for a chord-tone melody, scored share ≥ 0.99, strict JSON, no debug by default, 120 BPM clicks → `tempo_bpm_from_mean_ibi` within 1 BPM of 120 | pass. Synthetic run: index 1.000, 12/12 notes, all `CHORD`, legacy `key_compliance` 1.0; tracker tempo 117.45, mean-IBI tempo 119.93 |
| debug flag adds `debug` per note; strict JSON | pass |
| unknown method → ValueError **before** separation runs | pass |
| report prompt: legacy prompt == `build_gemini_prompt` exactly; chord_v1 inserts the experimental section ("NOT a percentage"), no NaN, no filename, legacy text preserved | pass |
| no accompaniment: `key_compliance` None in both modes; chord_v1 `NO_HARMONIC_REFERENCE`, no notes scored, prompt says NOT MEASURED | pass |
| API default is legacy: body keys {metrics, graph_points, report}; metrics = 9 legacy keys; `axis1_method=legacy` gives an identical body | pass |
| API chord_v1 is backward compatible: legacy metric values and graph identical; extra block present; strict JSON | pass |
| API validation: bogus method 400; `.txt` 415; empty file 400 | pass |
| `/health` | pass |

## Legacy byte-identity against HEAD — `verify_legacy_unchanged.py`

The script exports `HEAD:backend/*.py` to a temporary directory and runs it and the working tree in separate subprocesses on the same synthetic stems, with and without accompaniment. Each run covers `run_backend` (report stubbed), the serialized metrics and graph, the report string, `build_gemini_prompt`, and a legacy `POST /analyze` body.

**Result: byte-identical** (SHA-256 `1cb47c05…99c1` on both sides, 7,049 bytes).

## Other checks

- **`parity_check.py`:** bit-for-bit parity on 63 songs, and strict JSON for every song with v1 and v2 notes (`parity_results.md`).
- **CLI:** `python main.py --help` shows `--axis1-method {legacy,chord_v1}` and `--axis1-debug`; an invalid choice exits 2. The legacy invocation `python main.py <audio> [--no-report]` is unchanged.

## Not tested

- **No real audio.** `data/song_mp3s/` is empty and no exact source recordings exist.
- **No real Demucs or CREPE run.** Demucs weights are not cached, and none were downloaded.

So the end-to-end production path has been exercised only on synthetic stems (separation and pitch tracking replaced), and on stored features for the 63 songs. **No end-to-end audio test has passed, because none was run.** There are also no frontend tests (out of scope; the frontend was not changed).
