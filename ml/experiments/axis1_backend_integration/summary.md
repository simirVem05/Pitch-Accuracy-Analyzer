# Axis 1 — provisional backend integration: summary

**Status.** The chord-based Axis 1 (`chord_v1`) runs inside the production backend as an **experimental, opt-in** method. Legacy remains the default, and its output is byte-identical to `HEAD`.

**Evidence base:**
- 44 passing tests
- bit-for-bit parity with the frozen experiment code on 63 songs
- end-to-end runs on **stored features** only

**No real audio was analysed.** Nothing has been listener-validated.

Read in this order:
1. `integration_plan.md`
2. `configuration.md` (exact algorithm and output contract)
3. `parity_results.md`
4. `test_results.md`
5. `reliability_audit.md`

## Answers

**1. Files changed.**
- **New:**
  - `backend/axis1_chord.py`
  - `backend/tests/` (`synthetic.py`, `test_axis1_chord.py`, `test_integration.py`)
  - this directory: `parity_check.py`, `verify_legacy_unchanged.py`, `reliability_audit.py`, `beat_synthetic_check.py`, result JSON and docs
  - Git-ignored per-note and per-song outputs in `data/experiment_archives/axis1_backend_integration/`
- **Modified:**
  - `backend/main.py` (opt-in kwarg, CLI flags, report-prompt insertion)
  - `backend/api.py` (an optional form field)
  - `CLAUDE.md`
- **Unchanged:** harmony, segmentation, scoring, preprocess, separation, evaluate, frontend, feature store, earlier experiments.

**2. How it is enabled.**
- `run_backend(path, axis1_method="chord_v1")`
- CLI `--axis1-method chord_v1` (plus `--axis1-debug` for per-note hypotheses)
- API multipart field `axis1_method=chord_v1`

An unknown value raises ValueError before separation, or returns 400 from the API. The output goes under `metrics["axis1_chord_v1"]`, with `metrics["axis1_method"] = "chord_v1"`.

**3. Legacy is preserved.**
- **Default is legacy everywhere:** the frontend sends no field and gets the legacy response.
- **chord_v1 only adds keys.** Every legacy value is computed by the same code and is identical between modes (tested).
- **Byte-identical to `HEAD`:** `verify_legacy_unchanged.py` runs HEAD's backend and the working tree on the same synthetic stems. Legacy metrics, graph, report, prompt and API body match.
- **`key_compliance` is untouched.**

**4. Exact algorithm and configuration.**
- Dchord_Bfb / experiment 4 M1, with no context prior: γ = 0.10, κ = 0.013909029140657012, LOW_EVIDENCE = softmax(r / 0.02), INSUFFICIENT abstains, 200 permutations seeded at 20261128 + i
- excess-fit weights over eligible chords
- Table B (experiment 6's six corrections only), tiers 1 / ⅔ / ⅓ / 0, expected tier under the weighted distribution
- C bands and chord-identity spread
- context D: PASSING, return-NEIGHBOR, prepared SUSPENSION, same-pitch ANTICIPATION; the last two configurable; 0.35 s limit

**Not used:** the repetition prior, the key prior, D_key, a chroma blend, experiment 2 posterior scoring, or the dropped context rules. Full detail is in `configuration.md`.

**5. Parity.** All 63 songs match the frozen code **exactly**, with max abs difference 0 for everything compared:
- edges and segment chroma
- r, excess fit, informativeness, margin
- status, eligibility, weights
- segment and note H (all 12 classes)
- bands, identity spread
- context rules and adjusted values
- dominant segment, song index

Two architectural notes:
- an out-of-range-note crash in experiment 3's overlap routine is fixed in the port (no saved note reaches it)
- the identity spread's real-song reference is an independent re-implementation, because no frozen real-song version existed

**6. Low evidence.** Each segment is `CHORD`, `LOW_EVIDENCE` or `INSUFFICIENT`:
- `LOW_EVIDENCE` weights are softmax fit weights. They are labelled "NOT a probability" in debug output and never surfaced as confidence.
- `INSUFFICIENT` segments abstain. A note is unscored only if all of its segments abstain; otherwise it is scored from the rest, and its `evidence_time_share` shows the mix.
- With no accompaniment (the a cappella guard) or no or non-finite chroma, every note is `NO_HARMONIC_REFERENCE` and the index is `null`.

On the 63 songs, note time is 49.6% `CHORD`, 47.7% `LOW_EVIDENCE` and 2.7% `INSUFFICIENT`. Scored note time is 98.3% on average, and 66.7% at minimum (Uptown Funk).

**7. Uncertainty.** These are separate fields:
- instantaneous `harmonic_compatibility`
- `rule_band` [lo, hi]
- `chord_identity_spread`
- `evidence_status` and `evidence_time_share`

The song summary has `rule_band_index` and `mean_chord_identity_spread`. **There is no combined confidence number.**

**8. Context is kept separate.**
- `context` per note carries `rule` and `adjusted`.
- `context_adjusted_index` is its own aggregate, with `context_enabled` and `context_rules` listed.
- The instantaneous index never includes context (tested).

On 63 songs, context lifts 5.5% of notes, raising the index by +0.009 on average.

**9. Beat and tuning changes.** **No DSP change.**
- **Beat diagnostics added:** tracked span, untracked lead and tail, extrapolated share of song and note time (per note too), IBI statistics, internal gaps, mean-IBI tempo, tempo-range flag, no-beats grid flag.
- **Tuning diagnostics added:** near-quarter-tone flag, median vocal deviation, share near the half-semitone boundary.
- **Findings:**
  - Coverage gaps are always at the start or end of a song: `trim=True` on the drums stem with drumless intros and outros, reproduced on synthetic audio.
  - A near-silent drums stem yields spurious regular beats.
  - 180 BPM is tracked at half time.
  - Tempi are frame-quantized.
  - Median-IBI extrapolation drifts: 35–37% of hidden beats are within 0.1 IBI at 64 beats, against 65% for a mean-IBI step. **The mean-IBI fix is documented, not applied.**
  - The tuning grid is consistent: the unshifted grid beats ±1 semitone on 63 / 63 songs.

**10. V1 / V2.**
- **The backend accepts the production schema** and was run on both note sets. pc = target % 12 is verified and enforced.
- **Song indices:** v1 mean 0.746, v2 mean 0.750, mean abs difference 0.012, max 0.066, Spearman 0.91.
- **The largest differences** are where v2 splits v1 notes that bridged long gaps.
- **Production stays on v1.**

**11. Axis 2 is identical.** The segments are not mutated. Graph points, `intonation_accuracy` and `median_cents_deviation` are identical between modes (tested), and are byte-identical to HEAD in legacy mode.

**12. Tests.** All 44 pass: 32 unit, 12 integration and API. Also passing:
- bit-for-bit parity on 63 songs
- legacy byte-identity against HEAD
- strict-JSON checks on 126 song runs (63 songs × v1 and v2)

**13. Real audio analysed.** **None.** `data/song_mp3s/` is empty, and the Demucs weights are not cached; none were downloaded.
- The integration tests run production code on synthetic stems, with Demucs and CREPE replaced.
- The 63-song results come from stored features.
- **No end-to-end audio test has passed, because none was run.**

**14. Unresolved before chord_v1 could become the default.**
1. **No listener validation.** The index is a theory-derived ordinal, not a percentage. Tier spacing, γ, κ and the bands have never been calibrated against human judgements, and Hooktheory labels are unverified (experiment 5).
2. **No real-audio end-to-end run**, including the a cappella guard (which also remains unre-verified for legacy).
3. **Beat tracking.** It needs a fallback beat source for drumless sections, a percussive-energy gate against noise beats, tempo-octave handling, and the mean-IBI extrapolation fix. All of these need real audio and independent beats.
4. **Chord accuracy is modest:** 34% exact and 80% root against crowd labels (experiment 5). Power-chord-for-triad errors are 20% of time.
5. **Harmonic function is not modelled:** ♭7 over secondary dominants, maj7 over IV, the 11 over V (experiment 7).
6. **v1 vs v2 segmentation** in production, which affects both Axis 1 methods.
7. **The product question.** How the frontend would present a second Axis 1 reading, the bands and the spread without implying a percentage. The frontend is deliberately unchanged.
8. **Response size.** chord_v1 adds about 0.5 kB per note (measured: 240 kB for 468 v1 notes, 322 kB for 616), so a typical song adds 0.2–0.35 MB to the API response. A summary-only API variant may be needed before any UI use.
