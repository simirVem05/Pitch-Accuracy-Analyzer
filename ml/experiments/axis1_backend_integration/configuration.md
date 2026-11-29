# chord_v1 — frozen configuration and output contract

Method id `chord_v1`, version `1.0.0-provisional`. Every constant lives at the top of `backend/axis1_chord.py`, and each is echoed in the output's `config` block.

## How to enable

| Entry point | Legacy (default) | Experimental |
|---|---|---|
| Python | `run_backend(path)` | `run_backend(path, axis1_method="chord_v1", axis1_debug=False)` |
| CLI | `python main.py song.mp3` | `python main.py song.mp3 --axis1-method chord_v1 [--axis1-debug]` |
| API | `POST /analyze` with `file` | add multipart form field `axis1_method=chord_v1` (an unknown value gives 400) |

Debug hypotheses are available through Python and the CLI only, not the API.

## Algorithm (frozen)

1. **Segments.** Tracked beats inside the chroma span. Outside the tracked span, the grid is extrapolated at the **median** IBI. With fewer than 2 beats, a fixed 0.5 s grid is used. Each segment's chroma is the mean CENS of the frames inside it; an empty segment takes its nearest frame. (Experiment 2 `beat_segments` / `segment_mean_chroma`.)
2. **Vocabulary.** 11 qualities × 12 roots, merged by pitch set into 112 sets. Binary unit-norm templates.
3. **Evidence** (experiment 4 M1 = experiment 3 `Dchord_Bfb`, with no context prior):
   - r = Pearson(segment chroma, template)
   - m = median, over 200 fixed permutations (`default_rng(20261128 + i)`), of the best r over all templates
   - excess fit c = r − m
   - informativeness Ic = 1 − H(chroma / Σ) / log 12
4. **Status and weights:**

   | status | when | weights |
   |---|---|---|
   | `CHORD` | any c ≥ **γ = 0.10** | c over the eligible chords, normalized |
   | `LOW_EVIDENCE` | no c ≥ γ, Ic ≥ **κ = 0.013909029140657012** | softmax(r / **0.02**) over all 112 sets. **Not a probability**, never shown as one |
   | `INSUFFICIENT` | otherwise | none: the segment abstains |

5. **Tiers.** Table B (experiment 6): T1 = 1, T2 = 2/3, T3 = 1/3, T4 = 0. A merged set takes the mean of its interpretations' values. Segment H = weights @ tiers.
6. **Notes.** Overlap-weighted mean over the overlapped segments that do not abstain. If every overlapped segment abstains, the note is unscored.
7. **Song index.** Duration-weighted mean of the sung pitch class's H over scored notes.

### Table B vs experiment 2's table A (the six corrections)

| cell | A | B |
|---|---|---|
| ♭5/♯11 over maj, sus2, sus4, power | T4 | T3 |
| 11 over dim | T3 | T2 |
| ♭13 over dim | T3 | T2 |

None of experiment 7's four mechanically-passing scan changes is applied (♭7/min, 9/min7, maj7/sus2, 11/maj7). Unit tests check this.

### Explicitly excluded

- the repetition prior (M3r), the key prior, D_key
- a direct chroma blend
- experiment 2 posterior scoring
- STEP_RESOLUTION, CROSSES_CHANGE, the old SUSPENSION / ANTICIPATION, ESCAPE, APPOGGIATURA

## Uncertainty (model C), reported separately

| field | meaning |
|---|---|
| `harmonic_compatibility` | instantaneous point value H of the sung pitch class |
| `rule_band` [lo, hi] | weights @ (harshest, most generous) chord-scale-theory tier per interval. For a merged set: lo = min and hi = max over its interpretations. Wide = function-, mode- or style-dependent cell |
| `chord_identity_spread` | max − min of the sung pitch class's point value over every interpretation of every set with weight ≥ 0.1 (experiment 6's `weighted()` rule, expanded to merged-set interpretations). Overlap-averaged over the note's segments |
| `evidence_status` | `CHORD` / `LOW_EVIDENCE` (whichever covers more of the note's scored time) / `INSUFFICIENT` (unscored) / `NO_HARMONIC_REFERENCE` |
| `evidence_time_share` | share of the note's time in each segment status |

There is no combined confidence percentage.

**Backend-only decision (untested on real data):** if no hypothesis reaches weight 0.1, the spread is taken over the top 5 and the segment is counted in `identity_diffuse_segments`. On the 63 songs this never happens (0 of 29,199 segments).

## Context (rules D), a separate output

- **Candidates:** sung H < 0.5.
- **Neighbours:** adjacent notes with a gap ≤ 0.30 s. A neighbour supports when its own H ≥ 2/3.
- **Lift:** a matching rule lifts the note to max(H, 2/3). First match wins, in this order:

| rule | default | condition |
|---|---|---|
| PASSING | on | duration ≤ **0.35 s**; both neighbours supported; steps of 1–2 semitones in the same direction |
| NEIGHBOR | on | duration ≤ 0.35 s; both supported; steps; **next pitch = previous pitch** |
| SUSPENSION | on (configurable) | duration ≤ 1.0 s; the previous note is the same pitch; both supported; resolves down by step |
| ANTICIPATION | on (configurable) | duration ≤ 0.6 s; the next note is the same pitch and supported; harmony over [end, end + 0.5 s] gives the pitch H ≥ 2/3 |

Every threshold is compared with a 1e-9 tolerance.

**Why SUSPENSION and ANTICIPATION default to on.** The frozen reference (experiment 6/7 final D) includes them, and experiment 7 found them the most specific rules (false positives ≈ 0.01%). `ContextConfig(suspension=False, anticipation=False)` gives PASSING + NEIGHBOR only. `ContextConfig(enabled=False)` turns context off.

**The instantaneous index never includes context.** `context_adjusted_index` is a separate, labelled aggregate. `context_enabled` and `context_rules` state exactly what it contains.

## Output contract (`metrics["axis1_chord_v1"]`)

- **`summary`:**
  - `status` (`SCORED` / `INSUFFICIENT` / `NO_HARMONIC_REFERENCE`)
  - `harmonic_compatibility_index`, `rule_band_index`, `mean_chord_identity_spread`, `note_time_share_identity_spread_ge_1_3`
  - `context_enabled`, `context_rules`, `context_adjusted_index`, `notes_context_lifted`
  - `notes_total`, `notes_scored`, `scored_note_time_share`
  - `note_time_share_by_status`, `song_time_share_by_status`
  - `score_distribution`: note-time share by nearest tier, plus unweighted percentiles
  - `interpretation` (plain-text caveat)
- **`notes[]`:** `index` (position in the caller's segment list), `start_s`, `end_s`, `duration_s`, `pitch_class`, `pitch_name`, `scored`, `evidence_status`, `evidence_time_share`, `harmonic_compatibility`, `reason_code` (`T1_CHORD_TONE` … `T4_CLASH` by nearest tier, `ABSTAIN_UNINFORMATIVE_CHROMA`, `UNSCORED_NO_HARMONIC_REFERENCE`), `rule_band`, `chord_identity_spread`, `context` {`rule`, `adjusted`}, `beat_extrapolated_share`. With debug on, a separate `debug` object adds the dominant segment, top-3 hypotheses (weight, Pearson fit, excess fit, eligibility), the weight kind, fit margin and all 12 H values.
- **`diagnostics`:**
  - `beats`: tracked span and share, untracked lead and tail, extrapolated share of song and note time, median and mean IBI, IBI CV, internal gaps, tempo from the mean IBI, and a heuristic 70–170 BPM flag
  - `tuning`: offset, a near-quarter-tone flag (|offset| ≥ 40 c), median vocal core deviation, and the note-time share with |core| > 40 c
  - `segments`
- **`config`:** every constant above.

Every float is finite or `null` (checked with `json.dumps(..., allow_nan=False)` on all 63 songs and in the tests). The index is **not a validated percentage**: never render it as "%", and never combine it with Axis 2.
