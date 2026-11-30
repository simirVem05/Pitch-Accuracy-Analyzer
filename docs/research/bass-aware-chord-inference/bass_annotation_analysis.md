# How the bass relates to the annotated chord

Script: `ml/experiments/axis1_bass_aware_inference/bass_annotation_analysis.py` → `results/bass_annotation_analysis.json`.
These are descriptive statistics on annotations and symbolic data. No audio is involved, so nothing here measures
extraction.

**Observed** bass (the lowest sounding note) and **annotated** bass (the inversion written in the label) are
different things, and are reported separately:

| source | observed bass | annotated bass |
|---|---|---|
| POP909 | lowest note of the `PIANO`+`BRIDGE` accompaniment (300-piece deterministic sample, ⅛-beat steps) | `CHORDS`-track bass |
| GuitarSet | lowest sounding string (a guitar, not a bass instrument) | performed-chord inversions |
| Billboard (740 de-duplicated songs) | NNLS bass-chroma argmax (Chordino) | Harte inversions |
| CASD | — | inversions, per annotator |

## 1. How often is the bass the root?

| | root | 5th | 3rd | 7th | other chord tone | non-chord | none/silent |
|---|---|---|---|---|---|---|---|
| POP909 observed (time share) | **77.3%** | 8.1% | 5.9% | 0.7% | 0.3% | 2.8% | 5.1% |
| GuitarSet observed, lowest string | 65.4% | 14.5% | 6.2% | 4.1% | 2.2% | 5.2% | 2.4% |
| Billboard NNLS bass argmax | 52.5% | 13.0% | 6.0% | 1.7% | 0.7% | 25.8% | 0.2% |

**Annotated inversion share:**

| source | share |
|---|---|
| POP909 | 4.9% |
| Billboard | 7.5% |
| GuitarSet (performed) | 26.8% |
| CASD, by annotator | 3.7% / 8.0% / 15.6% / 16.7% |

Observations:
- **The root dominates, but there is a large observed–annotated gap.** In POP909, 22.7% of chord time has a non-root
  lowest note, yet only 4.9% is labelled inverted. Annotators write root position over moving bass lines: fifths and
  thirds on later beats, passing notes, pedals. A bass model that treats every non-root bass note as an inversion
  would disagree with the labels most of the time.
- **Inversion labelling is itself annotator-dependent.** CASD annotators differ by more than 4× (3.7% vs 16.7%). An
  inversion-level target therefore cannot be measured reliably. Here the compatibility reference ignores inversion,
  as Table B does: a chord's row depends on root and quality only.
- **NNLS bass chroma is noisy.** Its argmax is a non-chord tone 25.8% of the time, against 2.8% observed in POP909.
  Billboard's bass observation is therefore a weak stand-in for a separated bass stem (see `ablation_results.md`).

## 2. Where in the chord the bass is the root

POP909 observed:

| condition | root share |
|---|---|
| first bass note of a chord | **94.8%** |
| later bass notes | 53.9% (fifth 22.8%, third 12.9%, non-chord 8.2%) |
| notes ≤ ½ beat | 42.7% (fifth 27.6%, third 16.9%, non-chord 10.4%) |
| notes > ½ beat | 91.2% |
| chord onset on a downbeat | 94.0% |
| chord onset off the downbeat | 88.5% |

- **Pedals** cover 6.6% of chord time: 2,806 blocks where the same bass pitch class is held across two or more
  different chords.
- **Non-chord bass runs:** 9,366. Of those, 52.0% are passing notes (≤ ½ beat, between chord tones).

Billboard NNLS:

| part of the chord | root | non-chord |
|---|---|---|
| first quarter | 69.9% | 16.6% |
| later | 47.2% | 28.8% |

Implications, tested in `bass_temporal_aggregation.md`:
- Onset-weighted, long-note and duration aggregation should beat a plain frame vote.
- Short bass notes are weak root evidence.

## 3. Style

GuitarSet lowest string, root share by style:

| style | root share |
|---|---|
| Rock | 77% |
| Singer-songwriter | 77% |
| Bossa nova | 71% |
| Jazz | 60% |
| Funk | **46%** (5th 20%, 3rd 13%, 7th 10%) |

**Root-only bass models will be most wrong on funk and jazz comping.**

## 4. P(bass interval | quality)

Full 12-interval tables are in the JSON (POP909 observed and annotated, GuitarSet observed, Billboard annotated and
NNLS). Patterns:
- **Root share falls as the chord gets bigger.** POP909 observed root share: sus4 0.84, maj 0.82, dom7 0.66,
  hdim7 0.58.
- **Sevenths put more mass on the seventh in the bass:** dom7 0.118, min7 0.080, maj7 0.070.
- **Dim and hdim7 have the most annotated inversions** (Billboard 21% and 28%). This matches their common use as
  passing chords over a moving bass, e.g. vii°6.
- **Sus2 shares mass with its fifth.** The fifth of a sus2 chord is the root of the sus4 chord with the same notes,
  so the same pitch-class set gets two readings (Billboard annotated sus2 bass on 2: 16%; GuitarSet sus2 bass on 7:
  32%).

## Consequences for the design

1. A bass likelihood should prefer the root (about 0.6–0.85 depending on quality), keep real mass on the fifth and
   third, and a floor elsewhere. Root-only (0.9) and uniform-over-tones are both mis-specified. Tested as the
   `root9`, `tones`, `inversion` and `empirical` tables.
2. Bass evidence is most informative at the start of a chord and for long notes. Short, late notes are
   weakly informative.
3. Because annotators rarely write inversions, the evaluation reference stays root-and-quality, and "inversion
   accuracy" is not a primary metric.
