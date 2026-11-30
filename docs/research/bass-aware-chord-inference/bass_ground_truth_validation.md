# Bass ground truth: how reliable is the Demucs bass stem?

Data: the controlled bass suite (`bass_suite.py`; 20 conditions × 2 variants, original synthetic recordings with exact
bass note events), separated with real Demucs `htdemucs` (seeded). Each recording also has its clean bass stem,
so separation errors and extraction errors can be told apart. Frame metrics are on a 10 ms grid against the lowest
sounding rendered bass note (`extraction_eval.py`; `results/extraction_suite_rows.json`).

**The variants differ in timbre.**
- Variant 1 (dev) uses the project's electric-bass tone.
- Variant 2 (eval) uses a plucked upright tone: fast-decaying harmonics and a noise attack.
- Bright and sub bass are their own conditions in both variants.

## 1. The clean stem is not the bottleneck

pYIN on the **clean** bass stem reaches pitch-class accuracy 0.96–0.98 (voicing and pitch class both right) in
every condition and variant. That includes inversions, pedals, modal music, quiet bass and a ±30–35 ¢ tuning offset.
The exception is rapid changes, at 0.87–0.88: onset smearing of one-beat notes. **Errors on Demucs stems are
therefore separation errors.**

## 2. Demucs: frame pitch-class accuracy (pYIN), clean → Demucs

| condition | dev (electric) | eval (upright) |
|---|---|---|
| root-position triads | 0.97 → 0.97 | 0.98 → 0.98 |
| first inversions (bass on the 3rd) | 0.97 → 0.97 | 0.97 → **0.38** |
| second inversions (bass on the 5th) | 0.97 → 0.98 | 0.97 → **0.46** |
| seventh-chord inversions | 0.97 → 0.71 | 0.97 → 0.55 |
| pedal | 0.97 → 0.97 | 0.96 → **0.09** |
| modal (♭VII–♭VI–♭III / ii–V) | 0.98 → 0.97 | 0.97 → **0.15** |
| rapid changes (one chord per beat) | 0.88 → 0.88 | 0.87 → **0.16** |
| bass on every other chord ("absent") | 0.96 → 0.83 | 0.96 → 0.56 |
| quiet bass (−18 dB) | 0.97 → **0.17** | 0.98 → **0.15** |

Measured separately on stem energy:

| case | Demucs bass RMS vs clean | waveform correlation | `other` energy < 200 Hz relative to the clean bass |
|---|---|---|---|
| sparse upright line ("absent", variant 2) | 0.0007 vs 0.0153 | 0.19 | 1.64 |
| upright, third in the bass | — | 0.67 | 0.76 |
| upright, root position | — | 0.94 | — |

In the sparse upright line the bass was almost entirely assigned to `other`. Findings:

- **Demucs separation of the bass depends on the musical content, not only on timbre.** The same upright tone
  separates cleanly when it plays roots, and poorly or not at all on a pedal, a modal progression, one-beat
  changes or a sparse line. **When it fails, the bass mostly moves into `other`.** It doesn't come out as wrong
  pitches in the bass stem.
- **The electric bass is robust** except on seventh-chord inversions (0.71) and the sparse line (0.83).
- **A quiet bass (−18 dB below the reference mix level) is lost** in both variants.
- **Bright and sub bass separate well:** pYIN 0.92 and 0.95 on Demucs.
- **A low, loud vocal plus a piano that doubles the bass** ("contamination") costs little: 0.90.

## 3. Consequences for chord inference

1. **Bass evidence is missing far more often than it is wrong.** When the stem is empty, pYIN reports unvoiced and
   the per-beat reliability `q` drops. A design in which unreliable or absent bass is *neutral* (a mixture with a
   uniform distribution) is required, and is what is tested.
2. **When the bass moves into `other`, it enters the chroma.** The CENS folds octaves, so this only adds weight to
   one pitch class. For a root-position bass that is the chord root, which is harmless. For an inversion it
   strengthens a chord tone. It never adds a foreign pitch class unless the bass plays a non-chord tone.
3. **BS eval is in large part a "bass missing" test.** Measured chord-inference effects on it must be read that way.
   It tests whether bass-aware inference degrades gracefully when the stem is empty or partial.
4. **Upright and synth basses outside Demucs's training distribution are a real-world risk.** This includes jazz
   and acoustic recordings. The reliability `q` has to come from the extracted signal itself, never from a
   per-song assumption.

## 4. Limits

- **Synthetic timbres.** No real bass guitar or upright recording with a ground-truth bass line was available.
  GuitarSet's lowest string is a guitar and is reported separately in `bass_extraction_comparison.md`.
- **One seed per case.** Demucs is deterministic given the seed; other seeds were not run.
- **P2 uses a constructed bass.** Its bass is derived from the lowest piano notes, so its "ground truth" is the
  rendered bass line, not an annotation.
