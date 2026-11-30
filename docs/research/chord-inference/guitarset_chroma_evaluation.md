# GuitarSet — how reliable is chroma on real instrumental audio?

Data: 180 `comp` (accompaniment) takes, real mono-mic audio, 6 players, 15 progressions, 91 min. Beats from the
`beat_position` annotation (a beat-tracker stand-in). Two references kept separate: **performed** (what was played;
primary) and **instructed** (lead sheet). Split by progression: `*3` progressions held out (60 excerpts), `*1/*2` dev
(120). Scripts: `guitarset_prep.py`, `guitarset_experiments.py` (`fidelity`, `select`, `heldout`),
`guitarset_context.py`. Results: `results/guitarset_fidelity.json`, `guitarset_select.json`, `guitarset_heldout.json`.

## Instructed vs performed are different references

On 10,404 beats with both: in **16.9%** the lead sheet's triad third is *not played* (performed as `(1,5)` etc.);
the performance adds tones on 44.7% and omits tones on 31.8% of beats. Instructed labels use only maj/min/7/hdim7
(100% frozen-quality coverage); performed labels need power, maj6, 7(*5), 9(*5), maj(#11)… (72.5% coverage).
Every result below is reported against performed chords; instructed results are in the JSON and agree in
direction.

## A. What chroma preserves and loses (beat level, all excerpts; sounding = per-string notes)

| | CENS (prod.) | CQT | STFT | HPSS-harmonic CQT | log raw CQT |
|---|---|---|---|---|---|
| Pearson(chroma, sounding pitch-class durations) | 0.649 | 0.666 | 0.550 | 0.663 | 0.676 |
| sounding pitch classes represented (≥ 0.3 × max) | 86.8% | 84.2% | 76.7% | 74.4% | **93.5%** |
| played chord tones weak in chroma (< 0.3 × max) | 11.7% | 14.6% | 22.6% | 23.9% | **5.8%** |
| chroma mass on pitch classes not sounding | 46.6% | 50.8% | 55.5% | **44.4%** | 55.8% |
| per-pc mass on non-sounding 5th/3rd-above pcs vs other non-sounding pcs | 0.060 vs 0.048 | 0.062 vs 0.055 | 0.067 vs 0.061 | 0.056 vs 0.047 | 0.068 vs 0.060 |
| chroma maximum = lowest sounding string | 50.4% | 51.1% | 41.8% | 51.8% | 51.4% |
| (for comparison: largest sounding duration = lowest string) | 68.5% | | | | |

- Played tones are mostly present; **missing thirds in guitar chroma are mostly *not played*, not lost** (16.9% of
  instructed-triad beats omit the third in performance vs 11.7% of played tones weak in CENS).
- Nearly half of the chroma mass lies on pitch classes nobody is playing; harmonic partials explain only part of it
  (≈ 1.25× the per-pc mass on harmonically related pcs). This is why template *correlation* with sparse binary
  templates is fragile.
- Chroma does not represent the bass well (maximum = lowest string 50%, vs 68.5% in the note durations): a separate
  bass feature is needed if bass is to matter.
- Normalisation trades off: the unnormalised log CQT keeps weak tones (5.8% weak) but adds spurious mass; HPSS
  removes spurious mass but also suppresses sustained tones (23.9% weak).

## B/C. Representation × window (dev, performed; compatibility-vector MAE)

| | half-beat | beat | two beats | bar | fixed 0.1 s |
|---|---|---|---|---|---|
| CENS, production recognizer | 0.131 | 0.127 | 0.118 | 0.110 | 0.133 |
| CENS, cosine sharp | 0.126 | 0.121 | 0.109 | 0.099 | 0.127 |
| CQT, cosine | 0.154 | 0.138 | 0.119 | 0.107 | 0.164 |
| STFT, production | 0.187 | 0.168 | 0.145 | 0.134 | 0.203 |
| HPSS CQT, cosine | 0.158 | 0.147 | 0.132 | 0.120 | 0.165 |
| log raw CQT, cosine | 0.145 | 0.125 | 0.106 | **0.094** | 0.158 |

- **CENS (production) is the best normalised chroma**; log raw CQT is equal or slightly better at long windows;
  STFT chroma is clearly worst; HPSS hurts. Frame-level (0.1 s) observations are the worst everywhere.
- Longer windows help monotonically here — but GuitarSet chords last ≥ 2 beats by design (lead-sheet changes
  per bar or half bar), so a fixed bar window is dataset-favourable. Temporal context that does not assume the
  harmonic rhythm (HMM marginals, below) is the transferable form of this result.
- Learned templates raise exact accuracy (CENS beat 0.395 vs 0.371) but *worsen* compatibility error (0.138 vs
  0.121): they spread weight onto set-overlapping chords.

## E. The current recognizer (baseline) and where its error comes from

Held-out (performed, CENS beat): production **MAE 0.113**, exact 38.6%, root 81.4%, NLL 5.15, ECE 0.48;
76% of time is LOW_EVIDENCE (as on Paradise, 77%), and in 54% of that time the top weight is ≥ 0.9 while
exact accuracy is 37%.

Approximate attribution of error (dev, CENS beat; each row states its reference):

| source | change in compatibility MAE | reference and evidence |
|---|---|---|
| chroma representation | none better at beat level | vs CENS: log raw CQT +0.003 (production recognizer) / +0.005 (cosine); CQT, STFT, HPSS worse |
| template matching + weighting form (Pearson-gate → cosine softmax, sharp) | −0.006 | production 0.1266 → 0.1208 |
| refitting the low-evidence temperature inside the gate | not run on GuitarSet | Billboard held-out: −0.0005 [−0.0009, −0.0002] |
| calibrated (diffuse) weights | +0.015 | production 0.1266 → Pearson τ = 0.1, 0.1413 |
| temporal aggregation (beat → bar window, production recognizer) | −0.016 | 0.1266 → 0.1103; dataset-favourable |
| temporal context (HMM learned transitions) | −0.018 | vs cosine sharp 0.1208 |
| chord-type prior / key prior | −0.016 / −0.018 | vs cosine sharp; most of the key gain is reproduced by the quality placebo |
| vocabulary | not measurable as an error here | 27.5% of performed time has an unsupported quality and is excluded |

## Held-out (frozen on dev; 60 excerpts; CENS beat unless stated)

| method | MAE | paired Δ vs production [95% CI] | exact | NLL |
|---|---|---|---|---|
| production | 0.1131 | — | 0.386 | 5.15 |
| cosine sharp | 0.1091 | −0.004 [−0.008, +0.000] | 0.380 | 3.14 |
| calibrated τ | 0.1333 | +0.020 [+0.016, +0.025] | 0.385 | 2.09 |
| + HMM learned (sharp) | 0.0940 | −0.019 [−0.026, −0.011] | 0.446 | 4.80 |
| + quality placebo | 0.0825 | −0.031 [−0.039, −0.021] | 0.593 | 1.95 |
| + key prior | 0.0793 | −0.034 [−0.043, −0.023] | 0.567 | 2.14 |
| combined (sharp: HMM learned + key) | **0.0727** | **−0.040 [−0.049, −0.031]** | 0.570 | 3.50 |
| log raw CQT, bar window, cosine | 0.0894 | (different segments; not paired) | 0.375 | |

The context components (transitions, key table, quality prior) came from Billboard dev labels — a cross-dataset
transfer. On this dataset, calibration of the HMM does **not** transfer: at the NLL operating point the HMM
worsened dev NLL, and the calibrated combination is not significantly better than production (−0.004).
