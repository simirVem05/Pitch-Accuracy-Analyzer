# Bass information and incomplete chord observations

## Incomplete chords are common, and mostly *not played* rather than lost

| evidence | measurement |
|---|---|
| POP909 (symbolic) | the annotated third is absent from the entire accompaniment on **19.8%** of beats; some chord tone absent on 28.9%; the melody supplies a missing tone in only 24.8% of those |
| GuitarSet (performed vs instructed) | the lead sheet's triad third is not played on **16.9%** of beats |
| GuitarSet (played vs chroma) | 11.7% of *played* chord tones are weak (< 0.3 × max) in CENS |
| Billboard (annotation vs NNLS chroma) | the annotated third is weak in the treble chroma on **20.9%** of major/minor time |
| CASD | major-vs-power disagreements are rare (0.4% of disagreements); experts write the triad |

So "F5" observations have two causes that look the same in chroma: the third is not played (arrangement), or it is
present but weak (extraction). Experts and annotators still label a triad in both cases, inferring the quality from
context. The production recognizer picks power/sus on 68% of weak-third Billboard segments (family correct 14%,
MAE 0.235 vs 0.107 when the third is clear).

### What helps on weak-third segments (Billboard dev)

| | family correct | MAE |
|---|---|---|
| production | 0.143 | 0.235 |
| Pearson → cosine | 0.192 | 0.234 |
| context fill (borrow pitch classes from ±4–16 beats) | 0.218 | 0.217 |
| chord-type prior (placebo) | 0.588 | 0.214 |
| key prior | 0.646 | 0.198 |
| combined (HMM + key + repetition + bass) | 0.649 | **0.164** |

- Missing-note-aware templates (learned profiles) were tested; they helped exact accuracy, not compatibility.
- Borrowing the third from nearby beats (context fill) helps little: in these segments the third is usually absent
  nearby too.
- What resolves the quality is context about *which chords occur* (type frequency, key, transitions).
- **Do not automatically fill in a third.** A power chord in our compatibility table gives both thirds ⅔ — a
  genuine hedge. Forcing a triad is only better when the major/minor decision is reliable; with context it is right
  ~65% of the time on weak-third segments, which is why the gains exist but are partial (0.235 → 0.164). A
  calibrated model can keep weight on both triads (and on the power reading) when the quality is unresolved.

## Bass

| evidence | measurement |
|---|---|
| POP909 symbolic | lowest accompaniment pitch class = root 85.1%, = annotated bass 88.0% |
| Billboard NNLS bass chroma | maximum = annotated bass 74–75% (root position and inversions alike) |
| GuitarSet | the chroma maximum is the lowest string only 50% of the time (68.5% in note durations): mixed chroma does not carry the bass well |
| bass as a separate root prior, held-out Δ MAE | Billboard **−0.008** [−0.009, −0.007] on top of the acoustic score (root accuracy 68.5% → 74.1%); POP909 audio −0.002 beyond acoustic; dev gain beyond the full context ≈ 0.001–0.003 |
| CASD | bass agreement given the same chord 89.6%; inversion-only disagreements are compatibility-irrelevant (Table B ignores bass) |

- Bass improves **root** accuracy (+5–6 points on Billboard) but barely moves the compatibility error, because our
  compatibility table is inversion-blind and most root errors are already fixed by temporal context.
- It was used only as a separate log-prior on the set's root (or any chord tone, for inversions), never summed into
  the treble chroma (bass-in-chroma remains measured-harmful; experiment record).
- Our pipeline already separates a bass stem. A bass prior from the Demucs bass stem (chroma or a pitch track) is
  untested; the evidence suggests a small, mostly root-level benefit. Not a priority.
