# Real-audio validation: Paradise (Sade)

Paradise is the only real recording on this machine (`data/song_mp3s/` is empty), so no additional real-audio smoke
tests were possible. **Nothing was tuned on it.** These numbers show what the pipeline does to a real song. They do
not show real-world accuracy: there are no chord labels and no listener ratings.

## 1. Controlled comparison (saved stems and saved notes)

`ml/experiments/backend_finalization/axis1_parity.py`, part D. This uses the 2026-11-29 stems and the 278 canonical
notes, and only the chord inference changes.

| | research F_pyin @ intermediate | production chord_v2 | production + silent-segment correction |
|---|---|---|---|
| harmonic-fit index | 0.754958 | 0.754958 | 0.754958 (+3e-8) |
| context-adjusted index | 0.770841 | 0.770841 | 0.770842 |
| notes scored | 269 | 269 | 269 |
| F5 share | 0 | 0 | 0 |
| F-rooted share of beat time | 0.739 | 0.739 | 0.746 (8 silent beats no longer in the denominator) |
| B♭-rooted share | 0.230 | 0.230 | 0.231 |
| per-note H max \|diff\| | — | 7.8e-16 | — |

The expected references (≈ 0.755 / 0.771 / F5 ≈ 0 / F ≈ 74% / B♭ ≈ 23%) are reproduced.

## 2. Full end-to-end run from the mp3

```
python scripts/analyze_real_audio.py "data/real_audio_validation/Sade - Paradise - Official - 1988.mp3" --save-stems
```

Output: `data/real_audio_validation/Sade - Paradise - Official - 1988_final/`. A second run on the saved stems
(`paradise_final_saved_stems/`) gives per-note harmonic fit identical to the full run (max diff 0.0).

| | 2026-11-29 (chord_v1) | 2026-12-01 (chord_v2) | cause of difference |
|---|---|---|---|
| Demucs stems, CREPE notes | 278 notes | 278 notes, identical starts and targets | none: seeded Demucs and CREPE reproduce |
| voiced coverage | 0.406 | 0.406 | — |
| tuning | +12.0 ¢ (accompaniment) | +12.0 ¢ | — |
| accompaniment | PRESENT, band 0.65 | PRESENT, band 0.65 | — |
| beats | 334 tracked, 99.7 BPM | same | — |
| **Axis 1 harmonic-fit index** | 0.748 | **0.755** | chord inference only |
| **context-adjusted index** | 0.761 | **0.771** | chord inference only |
| rule-uncertainty band | — | [0.640, 0.778] | interpretation-level band |
| notes scored, Axis 1 | 269 | 269 (9 without a local reference) | — |
| harmonic-reference coverage | — | 97.6% of song time, 98.8% of note time | |
| mean dominant root weight | — | 0.90 (relative, not a probability) | |
| bass | not used | voiced 88% of frames; reliable (q ≥ 0.5) on 16% of scored beats; median q 0.31; reliable bass is the top chord's root 68.5%, another chord tone 31.5%, non-chord 0% | |
| Axis 2 mean / median \|predicted\| | 12.13 / 10.42 ¢ | 12.13 / 10.42 ¢ | **identical** (per-note max diff 0.0) |
| provisional intonation index | 0.757 | 0.757 | identical |

**Chord timeline.**
- Top interpretations by beat time: Fm7 41%, F7 25%, B♭7 15%, B♭ 6.5%, Fmaj7 6%, Gm7 2%.
- By root: F 75%, B♭ 23%.
- The F5 artefact of chord_v1 (27% of beats) is gone.
- The opening alternates Fm7 (3 s) and B♭7 (1.8 s), the vamp the chroma reads throughout.

**Processing time,** measured with other jobs running and therefore inflated: separation 19.7 s, harmonic context
1.9 s, CREPE 96.6 s, pYIN 36.6 s, Axis 1 0.08 s, Axis 2 0.39 s, total 155 s. The idle-machine profile is in
`performance.md` (105 s total).

## 3. The pedal-bass concern: timestamps for listening review

`ml/experiments/backend_finalization/paradise_review.py` → `results/paradise_review.json`.
- The bass changes the root of the top interpretation on 93 of 353 scored beats (26% of scored time). This was
  measured with the same chroma and the bass reliability forced to 0.
- Almost all are an F bass turning a B♭7, Gm7, Dm7 or B♭maj7 reading into an F-rooted one.

| time (s) | without bass | with bass | bass |
|---|---|---|---|
| 5.3, 10.1, 14.9, 19.7, 24.6, 29.4, 34.2 (one beat each) | B♭7 | Fm7 | F (q ≈ 0.3) |
| 39.0 | B♭7 | F7 | F |
| 42.0–42.6 | Gm7 | F7 | F (q 0.5) |
| 43.2–44.4, 46.2–48.7 | Gm7 | Fmaj7 | F |
| 55.3–59.5 | Gm7 / Dm7 | F7 / Fmaj7 | F |
| 63.1 | B♭maj7 | F7 | F |

Whether these are B♭/F (a pedal) or genuinely F-rooted harmony cannot be decided without listening. The first beat
of each B♭7 bar (5.3 s, 10.1 s, …) is the clearest test: if the band plays B♭7 there over an F bass, the
bass-aware reading is a pedal error.

**Largest per-note changes from chord_v1,** 112 of 269 notes moved by more than 0.1 and 31 by a full tier:

| note | time (s) | chord_v1 → chord_v2 | dominant chord v1 → v2 |
|---|---|---|---|
| F♯3 | 169.3 | 1.00 → 0.04 | D → Fmaj7 |
| F♯3 | 73.1 | 1.00 → 0.04 | Gmaj7 → Fsus2 |
| G♯3 | 173.0–173.4 | 0.00 → 0.91–0.94 | B♭maj7 → B♭7 / Fm7 |
| A3 | 173.1–173.6 | 1.00 → 0.08–0.10 | B♭maj7 → B♭7 / Fm7 |
| G♯4 | 85.5 | 0.01 → 0.83 | Gm7 → B♭7 |
| D♯4 | 140.9, 155.4 | 0.33 → 1.00 | Dm7♭5 → F7 / Fm7 |

**The F♯ notes,** previously flagged for review, now read as clashes. Under chord_v1 they fitted spurious D and
Gmaj7 readings. **G♯ versus A at 173 s** is exactly the F-minor versus F-major (Fm7 versus F7 / B♭maj7) question:
the chroma and the sung pitches disagree, and a listen will settle it.
