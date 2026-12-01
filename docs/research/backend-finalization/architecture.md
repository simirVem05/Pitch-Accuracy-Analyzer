# Final backend architecture (2026-12-01)

One canonical pipeline serves the CLI (`backend/main.py`), the API (`backend/api.py`) and every validation script.
There are no mode switches: one Axis 1 algorithm (`chord_v2`), one Axis 2 model (frozen V3), one segmentation.
The pre-migration revision is `dcdc67e8`; the retired chord_v1 implementation can be recovered from it.

## Pipeline

| # | stage | module / function | runs | output |
|---|---|---|---|---|
| 0 | frozen artifacts | `main.load_frozen_models`: `axis2_model.load_model` (SHA-256, sklearn 1.7.1), `chord_hmm.load_transitions` (SHA-256, version) | once per process, **before** Demucs | Axis 2 experts and gate; 132 × 132 switch matrix |
| 1 | ingestion | `audio_input.probe_audio` (header: duration, rate, channels; 2 s – 20 min), `audio_input.check_stems` (decoded length, digital silence) | once | `audio_diagnostics.input` |
| 2 | separation | `separation.separate` (Demucs `htdemucs`) | **once** | vocals / other / bass / drums, mono, 44.1 kHz |
| 3 | shared reference | `harmony.build_harmonic_context` | once | tuning from `other` (A440 fallback when untrusted), tuning-corrected CENS of `other`, accompaniment guard, beats on drums, per-frame band energies |
| 4a | vocal pitch | `preprocess.detect_pitch` (CREPE full, 85 Hz high-pass, conf ≥ 0.60) | **once** | f0, confidence, voicing |
| 4b | notes | `note_segmentation.segment_notes` (canonical v2) on the shared tuning | once | note dicts shared by both axes (`note_id`) |
| 4c | local reference | `harmony.local_reference_mask` | once | per-note accompaniment presence |
| 4d | bass pitch | `bass.extract_bass_track` (pYIN 30–400 Hz, 22.05 kHz, 4096 / 220, no high-pass) on the shared tuning | **once**, only with a trusted accompaniment | bass f0, voiced probability, pitch class |
| 5 | Axis 1 | `axis1_chord.score_harmonic_fit` → `bass.aggregate_longest`, `chord_hmm.infer` | once per song; chord inference once per beat segment | per-beat chord weights and H; per-note harmonic fit; context-adjusted fit; uncertainty |
| 6 | Axis 2 | `axis2_model.score_notes` → `axis2_features` | once per note | predicted signed / absolute deviation, provisional index |
| 7 | response | `main.analyze_stems` → `json_safe` | | separate Axis 1 / Axis 2 blocks, notes, timelines, diagnostics |

## Axis 1 — harmonic fit (method `chord_v2`)

The vocal never enters stages 5a–5c.

**5a. Beat segments** t = 1…n. Tracked beats, with median-IBI extrapolation outside the tracked span, or a 0.5 s
grid when fewer than two beats are tracked (`chord_evidence.beat_segments`). v_t is the mean CENS of `other` over
the segment.

**5b. Evidence.**

The acoustic score, over 132 interpretations i = (quality, root), 11 qualities × 12 roots:

```
A_t(i) = cos(v_t, T_k(i))                                   T = binary pitch-class template (set-mates share it)
```

The bass evidence, from the longest run of one voiced pitch class (pYIN prob ≥ 0.1) in segment t:

```
b_t = one-hot(run pitch class),  q_t = run frames / segment frames  (0 if none)
b~_t = q_t b_t + (1 - q_t)/12
B_t(i) = log(12 · Σ_iv b~_t[(r_i + iv) mod 12] · P(iv | q_i))       P: root 0.60, non-chord 0.02 each, rest on chord tones
                                                                     B ≡ 0 exactly where q_t = 0
```

The emission logits:

```
g_t(i) = A_t(i)/0.05 + 2.0 · B_t(i)
```

**Abstention.** A segment abstains if any of these holds:
- chroma informativeness < κ = 0.013909…;
- the chroma is all zero;
- the `other` band amplitude is < 1% of the song median (silent accompaniment).

An abstaining segment gets g_t = 0 (flat) and is masked after inference.

**5c. Temporal model.**

```
P(s_t = j | s_{t-1} = i) = 0.5·[i = j] + 0.5·S(i→j),
S(i→j) ∝ N[q_i, (r_j − r_i) mod 12, q_j] + 1   (j ≠ i), S(i→i) = 0
```

N are the frozen Billboard-dev change counts (`backend/axis1_transitions.json`). Forward–backward marginals give
w_t(i): finite, ≥ 0, summing to 1. They are relative harmonic plausibilities, **not calibrated probabilities**.

**5d. Per-segment reference** (no vocal note involved):

```
H_t(n) = Σ_i w_t(i)·row_i(n)                      row_i = interpretation i's own Table B row (T1 1, T2 ⅔, T3 ⅓, T4 0)
rule band [Σ_i w_t(i)·band_lo_i(n), Σ_i w_t(i)·band_hi_i(n)]   contains H_t(n) by construction
identity spread_t(n) = max − min of row_i(n) over interpretations with w_t(i) ≥ 0.1 (top 5 if none)
```

Also reported, for diagnostics only:
- the root marginal and the set weights (sums over interpretations);
- the excess fit: Pearson minus the 200-permutation null, which is also the accompaniment guard's chord criterion.

**5e. Notes.**
- **Harmonic fit:** the overlap-weighted mean of H over the segments a note spans, read at its pitch class. NaN
  when every overlapped segment abstains, or when the note has no local harmonic reference.
- **Context-adjusted fit:** experiment 6/7 rules (PASSING, NEIGHBOR, SUSPENSION, ANTICIPATION, 0.35 s) lift a
  candidate below 0.5 to ⅔. Reported separately.
- **Song index:** the note-span-weighted mean over scored notes. The context-adjusted index is reported separately.

## Axis 2 — intonation (unchanged frozen V3)

Per note, from the shared segmentation on the shared tuning:
- the 24 RF contour features, 71 natural-offset features (61 contour + 10 neighbour context) and 20 gate inputs
  (`axis2_features`, an exact port of the research code);
- RF (50 trees) and natural-offset HGB experts, combined by the dynamic gate:
  `final = w·rf + (1 − w)·(core median − HGB)`.

Outputs:
- predicted signed and absolute deviation;
- the raw core deviation from the 12-TET target (a different measurement);
- applicability flags;
- the provisional index `1 − min(|pred|, 50)/50`, status `PROVISIONAL_UNCALIBRATED`.

## Shared inputs vs scoring independence

**Shared upstream:**
- the Demucs stems;
- the tuning reference (estimated from `other`; sets the chroma bins, the bass pitch classes and the vocal note
  targets, hence Axis 2's cents);
- the note segmentation and note ids.

**Never crosses:**
- Axis 1 never reads cents, Axis 2 features or predictions.
- Axis 2 never reads chroma, chords, bass or Axis 1 scores.
- The chord weights never read the vocal.

These are tested in `test_integration.py`:
- a vocal shift leaves the chord distributions bit-identical;
- the bass or the chords change Axis 1 and leave Axis 2 bit-identical when the tuning is held fixed;
- the note ids and timestamps are identical across axes.

## Response (schema 3.0)

**Top-level fields:** `schema_version`, `axis1`, `axis2`, `audio_diagnostics`, `notes`, `visualizations`, `report`,
and `diagnostics` (only on request).

**`axis1`:**
- method `chord_v2`, status, `harmonic_fit_index`, `context_adjusted_index`, `rule_uncertainty_band`;
- `chord_identity_uncertainty`;
- `harmonic_reference_coverage` (song time with scored segments, scored note time);
- `mean_dominant_root_weight` (not a probability);
- `bass_evidence` (voiced share, reliable-beat share, median q, relation of a reliable bass to the top chord);
- tier distribution, note counts, context rules and `weighting_check`.

**Per note:**
- id, start / end, durations, `target_midi`, `sung_pitch_midi`, `crepe_confidence_mean`, raw deviations;
- `axis1`: `harmonic_fit`, `context_adjusted`, `context_rule`, `reference_status`
  (SCORED / INSUFFICIENT / NO_HARMONIC_REFERENCE), `reason_code`, `rule_band`, `chord_identity_spread`,
  `dominant_chord` (chord, root, quality, weight, root_weight, bass pitch class, bass reliability), local
  reference;
- `axis2`: the frozen model's per-note record.

**`visualizations`:**
- `vocal_pitch_timeline`, `intonation_timeline`, `harmonic_fit_timeline`, `context_adjusted_harmonic_fit_timeline`:
  each is `[t, value]` with `[t, null]` across rests and `null` where unscored;
- `chord_timeline`: per beat segment, with `scored`, the top interpretation and its root weight, and the bass
  pitch class and reliability.

**`audio_diagnostics`:** voiced coverage, tuning and source, accompaniment guard, beats, a `bass` block, `input`,
`processing_seconds` per stage.

**`diagnostics`** (on request):
- the Axis 1 configuration;
- the per-note top-3 interpretations with cosine and bass log-likelihood;
- `chord_distributions` (all 132 weights per beat);
- the detailed chord timeline (top 5, cosine, bass log-likelihood, informativeness, excess-fit evidence);
- Axis 2 expert outputs and features.

## Errors

| condition | API status |
|---|---|
| missing filename, empty upload | 400 |
| extension not in the 9-item allowlist | 415 |
| larger than 60 MB (enforced while streaming) | 413 |
| `ValueError`: undecodable audio, too short (< 2 s) or too long (> 20 min), silent audio, no sung notes | 422 |
| `Axis2ModelUnavailable` or `Axis1ModelUnavailable` (missing or tampered artifact) | 503 |
| anything else | generic 500, detail kept in the server log |

`/health` reports both artifacts.

## Module map

| module | responsibility |
|---|---|
| `audio_input.py` | header probe, duration limits, silence check |
| `separation.py` | Demucs → `Stems` |
| `harmony.py` | tuning, CENS, beats, guard decision, local reference |
| `accompaniment.py` | accompaniment guard (level + excess-fit chord share) |
| `chord_vocabulary.py` | qualities, Table B, rule band, 132 interpretations, 112 sets, rows |
| `chord_evidence.py` | beat segments, segment chroma, informativeness / κ, excess-fit diagnostic, guard chord share |
| `bass.py` | pYIN bass track, longest-run aggregation |
| `chord_hmm.py` | transition artifact, cosine, bass log-likelihood, forward–backward, `ChordInference` |
| `axis1_transitions.json` | frozen switch counts (Billboard dev) with hash and provenance |
| `axis1_chord.py` | note aggregation, context rules, uncertainty, chord timeline, Axis 1 output |
| `preprocess.py`, `note_segmentation.py` | CREPE and canonical segmentation (unchanged) |
| `axis2_features.py`, `axis2_model.py`, `axis2_model_config.json` | frozen Axis 2 (unchanged) |
| `reporting.py` | numeric-only report prompt |
| `main.py`, `api.py` | pipeline, schema, CLI; HTTP |
