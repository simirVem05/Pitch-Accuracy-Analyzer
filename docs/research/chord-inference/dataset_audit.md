# Dataset audit

All datasets were used read-only. Originals stay in `~/Desktop/personal-projects/Research-PAL/` (untouched).
Two additions were needed and are kept **outside** both the repo and `Research-PAL`:

- `Research-PAL-downloads/GuitarSet/` — `Research-PAL/GuitarSet` is only the code repository (no audio, no
  annotations), so `annotation.zip` (39 MB) and `audio_mono-mic.zip` (657 MB) were downloaded from the official
  Zenodo record 3371780 (CC BY 4.0). The hexaphonic audio (3.2–3.6 GB each) was not needed and not downloaded.
- `Research-PAL-work/billboard/` — the three Billboard `.tar.gz` archives extracted (744 MB).

Derived research caches (Git-ignored): `data/experiment_archives/axis1_chord_inference_research/`.
The original POP909-CL path `~/Desktop/personal-projects/POP909-CL-Dataset` no longer exists; the dataset is
`Research-PAL/POP909-CL-Dataset`. Experiment 7's loader was reused with its path patched at runtime (file unchanged).

## Summary

| | CASD | McGill Billboard 2.0 | GuitarSet | POP909-CL |
|---|---|---|---|---|
| items | 50 songs × 4 experts | 890 annotated entries (1,300 index rows); 740 distinct (title, artist) | 360 excerpts (180 `comp` used); 6 players × 5 styles × 3 progressions × 2 tempi | 909 files, 906 released, 905 used (518 excluded: algorithmic chords) |
| duration | 198.8 min | 44.6 h (deduplicated) | 91.4 min (`comp`) | ~0.6 s × 296k beats |
| chord annotations | 4 independent expert annotations per song, per beat (Chordify grid) | 1 expert annotation (Harte, full vocabulary `full.lab`; `salami_chords.txt` with bars and sections) | **instructed** (lead sheet) and **performed** (semi-automatic transcription of what was played, manually verified) | human-reviewed `CHORDS` track (exact pitch sets + bass) |
| annotation type | independently interpreted by ear, "as if to play it in a band" | interpreted by ear | instructed vs performed — not interchangeable | composed / reviewed harmony of the whole arrangement (melody included) |
| audio | **no** (YouTube references only) | **no** | yes, mono mic (44.1 kHz) | **no** (symbolic); rendered by us |
| isolated instrumental | — | — | yes (guitar only) | yes, symbolically (`PIANO`, `BRIDGE`) |
| precomputed features | none | Chordino NNLS **bass + treble** chroma (`bothchroma.csv`, 46.4 ms hop, bins start at A — verified), `tuning.csv` | none | none |
| beats / meter / key / bass | shared beat grid; no key | bar lines + meter + tonic (no mode) in `salami_chords.txt`; sections | beat positions, tempo, key/mode, per-string notes | 480-tick beats (0.6 s nominal), meter, key + mode, bass from the chord track |
| vocabulary | Harte; 290 distinct labels | Harte; 976 distinct labels | instructed: maj, min, 7, hdim7 only; performed: 30+ shapes incl. (1,5), maj6, 9(*5) | pitch sets; mapped by us to frozen qualities |
| timestamp resolution | beat | 46.4 ms frames; chord changes on bar/beat positions | sample-level notes; beat grid | tick-level, nominal 0.6 s beat |
| licence | CC BY-NC-SA 4.0 | research distribution (McGill DDMAL) | CC BY 4.0 | MIT repository; songs are copyrighted |
| known errors | **found here:** song 99, annotator A1 transposed by one semitone against all three others (excluded) | 131 groups have duplicate entries (281 ids) | repository issues #4/#5 (one duplicated MIDI note, timing in two files) | README flags (5 pieces); 518 algorithmic chords |

## Overlaps

- **CASD ⊂ Billboard**: all 50 CASD `bbid`s are Billboard ids (the 72 entries of their groups form a separate
  "CASD-overlap" set, never used for Billboard dev). Recording identity was *verified*, not assumed: CASD timing
  (YouTube) was aligned to Billboard's independent annotation by searching offsets; 40 songs have a sharp
  agreement peak (offsets up to 10.5 s; `results/casd_alignment.json`), 10 were rejected (mostly repetitive vamps
  with no unique peak). The strict variant (≥ 0.6 agreement) keeps 30 and biases toward easy songs; the sharp-peak
  rule was adopted post hoc (protocol deviation 2).
- **Our 63-song store**: no overlap with Billboard or CASD (three title substrings, e.g. "Sunflower", are
  different songs by different artists); POP909 is Chinese pop; GuitarSet is original material.
- POP909-CL holdout: used once by experiment 7 for a different question (melody vs chords).

## Frozen-quality coverage (which references can be scored without inventing tiers)

| dataset | share of chord time whose quality is one of the 11 frozen qualities |
|---|---|
| Billboard | 88.2% (+ 9.9% reducible to one, e.g. maj6 → maj, min9 → min7; 2.0% not reducible) |
| CASD | 90.6–97.9% per annotator (A3, a pianist, uses the most unsupported shapes) |
| GuitarSet instructed | 100% |
| GuitarSet performed | 72.5% (power `(1,5)`, maj6, 7(*5), 9(*5), maj(#11), …) |
| POP909 | 99.7% by pitch set — note that set-identical readings are merged (C6 = Am7/C), so this overstates quality coverage |

## What each dataset can and cannot answer

| question | CASD | Billboard | GuitarSet | POP909 |
|---|---|---|---|---|
| expert disagreement, empirical chord distributions | **yes** | no (1 annotator) | no | no |
| recognition on real commercial mixes | via Billboard chroma (40 aligned songs) | **yes**, but on NNLS from the full mix, not Demucs `other` CENS | no | no |
| what chroma preserves vs sounding notes | no | no | **yes** (real audio + per-string notes) | symbolic only; rendered audio is synthetic |
| feature representation comparison | no | NNLS only (precomputed) | **yes** (CENS/CQT/STFT/HPSS/log) | CENS on synthetic renders |
| incomplete chords (third absent) | as disagreement | weak third in chroma (acoustic) | **performed vs instructed** (played or not) | **symbolic**: tone absent from the accompaniment |
| bass | annotated inversions | **NNLS bass chroma** | lowest string (oracle) | lowest accompaniment note (symbolic) |
| temporal / tonal / repetition context | — | **yes** (whole songs, sections) | short excerpts (weak) | **yes** (whole songs, keys with mode) |
| accompaniment-only ambiguity | — | — | — | **yes** (melody available as a diagnostic) |

Missing or inaccessible: CASD and Billboard audio; NNLS chroma for anything but Billboard (Chordino is not
available in Python here); GuitarSet hexaphonic audio (not needed).
