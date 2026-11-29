# Rule variants on known chords (generated)

Scenarios (`scenarios.py`) state acceptable tiers from music theory, with context, **before** scoring. They are reasoned expectations, not listener judgements. Ambiguous cases (theories disagree) are not pass/fail for point tables; C 'flags' one if its band spans ≥ 2 acceptable tiers.

Definitive cases (48): A 38, B 42, D_key 47 pass. Ambiguous cases (12): point in acceptable set — A 12, B 12, D_key 11; C flags the ambiguity in 7.

| category | n (definitive) | A | B | D_key |
|---|---|---|---|---|
| altered | 5 | 4 | 4 | 5 |
| ambiguous_third | 5 | 5 | 5 | 5 |
| blues | 4 | 2 | 4 | 4 |
| chord_tone | 6 | 6 | 6 | 6 |
| clash | 8 | 7 | 7 | 8 |
| extension | 13 | 12 | 13 | 13 |
| function | 7 | 2 | 3 | 6 |

| id | chord | key | sung | interval | acceptable | amb. | A | B | C band | D_key | why |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CT1 | Cmaj | C major | E | 3 | T1 |  | T1 | T1 | T1..T1 | T1 | major third of the sounding triad |
| CT2 | Amin | C major | C | b3/#9 | T1 |  | T1 | T1 | T1..T1 | T1 | minor third of vi |
| CT3 | Gdom7 | C major | F | b7 | T1 |  | T1 | T1 | T1..T1 | T1 | seventh of V7 |
| CT4 | Fmaj7 | C major | E | maj7 | T1 |  | T1 | T1 | T1..T1 | T1 | major seventh of IVmaj7 |
| CT5 | Bhdim7 | C major | A | b7 | T1 |  | T1 | T1 | T1..T1 | T1 | seventh of viiø7 |
| CT6 | Bbaug | — | F# | #5/b13 | T1 |  | T1 | T1 | T1..T1 | T1 | raised fifth of B♭+ (enharmonic G♭) |
| EX1 | Cmaj | C major | D | 9 | T2 |  | T2 | T2 | T4..T2 | T2 | add9 colour on I; whole step from both root and third, diatonic |
| EX2 | Cmaj | C major | A | 6/13 | T2 |  | T2 | T2 | T4..T2 | T2 | 6th on I (major pentatonic); consonant with all chord tones |
| EX3 | Dmin | C major | E | 9 | T2 |  | T2 | T2 | T4..T2 | T2 | 9th over ii (dorian); m9 colour |
| EX4 | Dmin | C major | G | 4/11 | T2 |  | T2 | T2 | T2..T2 | T2 | 11th over minor (m11, minor pentatonic) — not an avoid note on minor |
| EX5 | Amin7 | C major | D | 4/11 | T2 |  | T2 | T2 | T2..T2 | T2 | 11th over vi7 (minor pentatonic) |
| EX6 | Gdom7 | C major | A | 9 | T2 |  | T2 | T2 | T4..T2 | T2 | 9th over V7 — natural tension |
| EX7 | Gdom7 | C major | E | 6/13 | T2 |  | T2 | T2 | T4..T2 | T2 | 13th over V7 — natural tension |
| EX8 | Fmaj7 | C major | B | #11/b5 | T2 |  | T2 | T2 | T3..T2 | T2 | #11 over IVmaj7 — lydian, diatonic |
| EX9 | Cmaj7 | C major | D | 9 | T2 |  | T2 | T2 | T2..T2 | T2 | 9th over Imaj7 |
| EX10 | Cmaj | C major | B | maj7 | T2/T3 | yes | T2 | T2 | T4..T2 (flags) | T2 | maj7 over a plain I triad: lush colour in pop/R&B, but sustained it rubs against the root; traditions differ |
| EX11 | Dmin7 | C major | B | 6/13 | T2 |  | T2 | T2 | T4..T2 | T2 | 13th over ii7 (dorian) — standard |
| EX12 | Bbaug | — | C | 9 | T2 |  | T2 | T2 | T4..T2 | T2 | 9th over augmented (whole-tone) |
| EX13 | Bdim | C major | G | #5/b13 | T2 |  | T3 ✗ | T2 | T2..T2 | T2 | b13 above vii° = root of the implied G7; diatonic, consonant |
| EX14 | Bdim | C major | E | 4/11 | T2/T3 |  | T3 | T2 | T2..T2 | T2 | 11 above vii° = 13 of the implied G7; diatonic |
| AL1 | Gdom7 | C minor | Ab | b9 | T3 |  | T3 | T3 | T4..T3 | T3 | b9 over V7 in minor — standard altered tension, resolves |
| AL2 | Gdom7 | C minor | Eb | #5/b13 | T3 |  | T3 | T3 | T4..T3 | T3 | b13 over V7 in minor — altered tension |
| AL3 | Gdom7 | — | A# | b3/#9 | T2/T3 | yes | T3 | T3 | T3..T3 | T3 | #9 over a dominant: idiomatic in blues/funk ('Hendrix chord'), a tension elsewhere |
| AL4 | Cdom7 | — | F# | #11/b5 | T2/T3 | yes | T3 | T3 | T3..T2 (flags) | T3 | #11 over a dominant: lydian-dominant colour (jazz) or blue fifth (blues) |
| AL5 | Gdom7 | C major | F# | maj7 | T4 |  | T4 | T4 | T4..T4 | T4 | major 7th over a dominant 7th — contradicts the sounding b7 by a semitone |
| AL6 | Emaj | A minor | F | b9 | T3 |  | T4 ✗ | T4 ✗ | T4..T3 | T3 | b9 over V (major triad) in minor — the key's b6, Andalusian idiom; tension, not error |
| AL7 | Gdom7 | C major | C | 4/11 | T3 |  | T3 | T3 | T4..T3 | T3 | 11 over V7 — the sus4 note; avoid when sustained, common as suspension |
| BL1 | Cmaj | — | Eb | b3/#9 | T2/T3 | yes | T3 | T3 | T3..T3 | T3 | blue third over major in blues/R&B: idiomatic; a tension in other styles |
| BL2 | Cmaj | — | Bb | b7 | T2/T3 | yes | T3 | T3 | T3..T2 (flags) | T3 | b7 over a major triad: mixolydian / blues colour; strong over V, blue over I/IV |
| BL3 | Cmaj | — | F# | #11/b5 | T3 |  | T4 ✗ | T3 | T3..T2 | T3 | blue fifth over a major chord: a tension with stylistic licence, not a no-licence clash |
| BL4 | Amin | — | Eb | #11/b5 | T3 |  | T3 | T3 | T3..T3 | T3 | blue fifth over minor |
| BL5 | Cdom7 | — | Eb | b3/#9 | T2/T3 | yes | T3 | T3 | T3..T3 | T3 | blue third over I7 (#9) |
| BL6 | Epower | — | G | b3/#9 | T1/T2 |  | T2 | T2 | T3..T2 | T2 | minor third over an open fifth: rock/blues melody; no sounding note contradicts it |
| BL7 | Epower | — | Bb | #11/b5 | T3 |  | T4 ✗ | T3 | T3..T2 | T3 | blue fifth over a power chord: rock/blues idiom |
| BL8 | Cmaj | C major | F# | #11/b5 | T3/T4 | yes | T4 | T3 | T3..T2 | T3 | #11 over I in plain diatonic pop (no blues inflection): non-diatonic, rubs against the 5th |
| FN1 | Gmaj | C major | F | b7 | T2 |  | T3 ✗ | T3 ✗ | T3..T2 | T2 | b7 over V triad implies V7 — the most natural added tone |
| FN2 | Gmaj | C major | F# | maj7 | T3/T4 |  | T2 ✗ | T2 ✗ | T4..T2 | T4 | maj7 over V: non-diatonic leading tone of G, contradicts dominant function |
| FN3 | Fmaj | C major | B | #11/b5 | T2/T3 |  | T4 ✗ | T3 | T3..T2 | T2 | #11 over IV: diatonic (lydian) colour |
| FN4 | Emin | C major | F | b9 | T3 |  | T4 ✗ | T4 ✗ | T4..T3 | T3 | b9 over iii: the key's 4th degree; diatonic avoid tone, not a no-licence clash |
| FN5 | Amin | C major | F# | 6/13 | T3/T4 |  | T3 | T3 | T4..T2 | T4 | natural 6 over vi (aeolian): non-diatonic |
| FN6 | Dmin | C major | B | 6/13 | T2 |  | T3 ✗ | T3 ✗ | T4..T2 | T2 | natural 6 over ii (dorian): diatonic, m6 colour |
| FN7 | Cmin | C minor | B | maj7 | T3 |  | T3 | T3 | T4..T2 | T4 ✗ | leading tone over tonic minor: minor-major 7 / line cliché tension |
| UD1 | Cmaj | C major | C# | b9 | T4 |  | T4 | T4 | T4..T3 | T4 | b9 over I: semitone above the root, no licence in a major key |
| UD2 | Cmaj | C major | G# | #5/b13 | T4 |  | T4 | T4 | T4..T3 | T4 | #5 over I: semitone above the fifth |
| UD3 | Amin | C major | C# | 3 | T4 |  | T4 | T4 | T4..T4 | T4 | major third over a minor chord — cross-relation with the sounding minor third |
| UD4 | Cmaj7 | C major | Bb | b7 | T4 |  | T4 | T4 | T4..T4 | T4 | b7 over maj7 — semitone against the sounding major seventh |
| UD5 | Dmin7 | C major | F# | 3 | T4 |  | T4 | T4 | T4..T4 | T4 | major third over min7 |
| UD6 | Cmaj | C major | F | 4/11 | T3 |  | T3 | T3 | T4..T3 | T3 | 11 over I: the classic avoid note — tension, usable as suspension/passing |
| UD7 | Bdim | C major | C | b9 | T3 |  | T4 ✗ | T4 ✗ | T4..T3 | T3 | b9 above vii° = the tonic; diatonic avoid tone |
| UD8 | Bhdim7 | A minor | C | b9 | T3 |  | T3 | T3 | T4..T3 | T3 | b9 over iiø7 in minor: diatonic avoid tone (locrian) |
| UD9 | Bhdim7 | A minor | C# | 9 | T2/T3 | yes | T2 | T2 | T4..T2 (flags) | T4 ✗ | natural 9 over half-diminished: locrian ♮2 (jazz) vs non-diatonic in minor |
| UD10 | Caug | — | A | 6/13 | T3/T4 | yes | T4 | T4 | T4..T3 (flags) | T4 | 6th over augmented: semitone above #5; works only as anticipation of vi in I–I+–vi |
| AM1 | Csus4 | — | E | 3 | T3 |  | T3 | T3 | T4..T3 | T3 | 3rd over sus4: the resolution tone; rubs while the 4th sounds |
| AM2 | Csus2 | — | E | 3 | T2 |  | T2 | T2 | T4..T2 | T2 | 3rd over sus2 = add9 sonority; consonant |
| AM3 | Csus2 | — | Eb | b3/#9 | T2/T3 | yes | T3 | T3 | T3..T3 | T3 | minor third over sus2 = m(add9); common in ballads, semitone rub with the 2 |
| AM4 | Cpower | — | E | 3 | T1/T2 |  | T2 | T2 | T4..T2 | T2 | major third over an open fifth |
| AM5 | Cpower | — | Eb | b3/#9 | T1/T2 |  | T2 | T2 | T3..T2 | T2 | minor third over an open fifth |
| AM6 | Cpower | — | C# | b9 | T3/T4 | yes | T4 | T4 | T4..T3 (flags) | T4 | b9 over a power chord: phrygian metal idiom vs clash |
| AM7 | Cpower | — | A | 6/13 | T2/T3 | yes | T3 | T3 | T4..T2 (flags) | T3 | 6th over a power chord: major-pentatonic colour if the implied key is major, foreign if minor |
| AM8 | Csus4 | — | Bb | b7 | T2 |  | T2 | T2 | T3..T2 | T2 | b7 over sus4 = 7sus4 |

## Breadth (number of pcs at T1/T2)

| id | variant | count | expected | pass | pcs |
|---|---|---|---|---|---|
| BR1 | A | 6 | 5–6 | ✓ | C D E G A B |
| BR1 | B | 6 | 5–6 | ✓ | C D E G A B |
| BR1 | D_key | 6 | 5–6 | ✓ | C D E G A B |
| BR2 | A | 6 | 6–6 | ✓ | D E F G A B |
| BR2 | B | 6 | 6–6 | ✓ | D E F G A B |
| BR2 | D_key | 6 | 6–6 | ✓ | D E F G A B |
| BR3 | A | 7 | 6–7 | ✓ | C D E F# G A B |
| BR3 | B | 7 | 6–7 | ✓ | C D E F# G A B |
| BR3 | D_key | 6 | 6–7 | ✓ | C D E G A B |
| BR4 | A | 7 | 6–9 | ✓ | C D D# E F G A# |
| BR4 | B | 7 | 6–9 | ✓ | C D D# E F G A# |
| BR5 | A | 5 | 5–7 | ✓ | D F G# A B |
| BR5 | B | 7 | 5–7 | ✓ | D E F G G# A B |
| BR5 | D_key | 6 | 5–7 | ✓ | D E F G A B |

## Merged pitch sets (cells where interpretations disagree)

60 (set, pc) cells disagree across interpretations (all 12 transpositions of sus2/sus4 and 4 augmented sets); the C-rooted ones:

| set | pc | interpretations (A tier) | A mean | B mean | B spread |
|---|---|---|---|---|---|
| C+/E+/G#+ | D# | C+: T4 (b3/#9); E+: T3 (maj7); G#+: T4 (5) | 0.111 | 0.111 | 0.333 |
| C+/E+/G#+ | G | C+: T4 (5); E+: T4 (b3/#9); G#+: T3 (maj7) | 0.111 | 0.111 | 0.333 |
| C+/E+/G#+ | B | C+: T3 (maj7); E+: T4 (5); G#+: T4 (b3/#9) | 0.111 | 0.111 | 0.333 |
| Csus2/Gsus4 | C# | Csus2: T4 (b9); Gsus4: T4 (#11/b5) | 0.000 | 0.167 | 0.333 |
| Csus2/Gsus4 | D# | Csus2: T3 (b3/#9); Gsus4: T4 (#5/b13) | 0.167 | 0.167 | 0.333 |
| Csus2/Gsus4 | F# | Csus2: T4 (#11/b5); Gsus4: T3 (maj7) | 0.167 | 0.333 | 0.000 |
| Csus2/Gsus4 | A# | Csus2: T2 (b7); Gsus4: T3 (b3/#9) | 0.500 | 0.500 | 0.333 |

Unmodelled equivalents (the set is stored only under one quality): C6 = Am7: A# is T4 as modelled, CST T3..T3 as a 6 chord; Cm6 = Am7b5: F# is T4 as modelled, CST T3..T3 as a 6 chord

## Weighted chord hypotheses (variant B; rule band and identity spread reported separately)

**agreement: C (0.6) + Cmaj7 (0.4)**

|  | C | C# | D | D# | E | F | F# | G | G# | A | A# | B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H (expected tier) | 1.00 | 0.00 | 0.67 | 0.33 | 1.00 | 0.33 | 0.47 | 1.00 | 0.00 | 0.67 | 0.20 | 0.80 |
| rule band | 1.00–1.00 | 0.00–0.20 | 0.27–0.67 | 0.33–0.33 | 1.00–1.00 | 0.00–0.33 | 0.33–0.67 | 1.00–1.00 | 0.00–0.20 | 0.27–0.67 | 0.20–0.40 | 0.40–0.80 |
| identity spread | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.33 | 0.00 | 0.00 | 0.00 | 0.33 | 0.33 |

**major/minor conflict: C (0.5) + Cm (0.5)**

|  | C | C# | D | D# | E | F | F# | G | G# | A | A# | B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H (expected tier) | 1.00 | 0.00 | 0.67 | 0.67 | 0.50 | 0.50 | 0.33 | 1.00 | 0.17 | 0.50 | 0.50 | 0.50 |
| rule band | 1.00–1.00 | 0.00–0.33 | 0.00–0.67 | 0.67–0.67 | 0.50–0.50 | 0.33–0.50 | 0.33–0.50 | 1.00–1.00 | 0.00–0.33 | 0.00–0.67 | 0.17–0.67 | 0.00–0.67 |
| identity spread | 0.00 | 0.00 | 0.00 | 0.67 | 1.00 | 0.33 | 0.00 | 0.00 | 0.33 | 0.33 | 0.33 | 0.33 |

**power ambiguity: C5 (1.0)**

|  | C | C# | D | D# | E | F | F# | G | G# | A | A# | B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H (expected tier) | 1.00 | 0.00 | 0.67 | 0.67 | 0.67 | 0.67 | 0.33 | 1.00 | 0.33 | 0.33 | 0.67 | 0.33 |
| rule band | 1.00–1.00 | 0.00–0.33 | 0.00–0.67 | 0.33–0.67 | 0.00–0.67 | 0.00–0.67 | 0.33–0.67 | 1.00–1.00 | 0.00–0.33 | 0.00–0.67 | 0.33–0.67 | 0.00–0.67 |
| identity spread | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

**power vs triads: C5 (0.5) + C (0.25) + Cm (0.25)**

|  | C | C# | D | D# | E | F | F# | G | G# | A | A# | B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H (expected tier) | 1.00 | 0.00 | 0.67 | 0.67 | 0.58 | 0.58 | 0.33 | 1.00 | 0.25 | 0.42 | 0.58 | 0.42 |
| rule band | 1.00–1.00 | 0.00–0.33 | 0.00–0.67 | 0.50–0.67 | 0.25–0.58 | 0.17–0.58 | 0.33–0.58 | 1.00–1.00 | 0.00–0.33 | 0.00–0.67 | 0.25–0.67 | 0.00–0.67 |
| identity spread | 0.00 | 0.00 | 0.00 | 0.67 | 1.00 | 0.33 | 0.00 | 0.00 | 0.33 | 0.33 | 0.33 | 0.33 |

**same set, two readings: Am7 (1.0) vs C6 reading (not modelled)**

|  | C | C# | D | D# | E | F | F# | G | G# | A | A# | B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H (expected tier) | 1.00 | 0.00 | 0.67 | 0.33 | 1.00 | 0.33 | 0.67 | 1.00 | 0.00 | 1.00 | 0.00 | 0.67 |
| rule band | 1.00–1.00 | 0.00–0.00 | 0.67–0.67 | 0.33–0.33 | 1.00–1.00 | 0.00–0.33 | 0.00–0.67 | 1.00–1.00 | 0.00–0.00 | 1.00–1.00 | 0.00–0.33 | 0.00–0.67 |
| identity spread | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

**correct chord low weight: F#m (0.8, wrong) + D (0.2, true)**

|  | C | C# | D | D# | E | F | F# | G | G# | A | A# | B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H (expected tier) | 0.33 | 0.93 | 0.47 | 0.27 | 0.67 | 0.33 | 1.00 | 0.07 | 0.60 | 1.00 | 0.00 | 0.67 |
| rule band | 0.33–0.40 | 0.80–0.93 | 0.20–0.47 | 0.00–0.60 | 0.00–0.67 | 0.07–0.60 | 1.00–1.00 | 0.00–0.33 | 0.07–0.67 | 1.00–1.00 | 0.00–0.07 | 0.53–0.67 |
| identity spread | 0.00 | 0.33 | 0.67 | 0.33 | 0.00 | 0.00 | 0.00 | 0.33 | 0.33 | 0.00 | 0.00 | 0.00 |

**wrong chord high weight: G#maj7 (0.9) + F#m (0.1, true)**

|  | C | C# | D | D# | E | F | F# | G | G# | A | A# | B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H (expected tier) | 0.93 | 0.40 | 0.63 | 0.93 | 0.07 | 0.63 | 0.10 | 0.90 | 0.97 | 0.10 | 0.60 | 0.37 |
| rule band | 0.93–0.93 | 0.10–0.40 | 0.30–0.63 | 0.90–0.97 | 0.00–0.07 | 0.60–0.67 | 0.10–0.10 | 0.90–0.93 | 0.90–0.97 | 0.10–0.10 | 0.60–0.60 | 0.37–0.37 |
| identity spread | 0.67 | 0.67 | 0.33 | 0.67 | 0.67 | 0.33 | 1.00 | 1.00 | 0.33 | 1.00 | 0.67 | 0.33 |

**relative pair: C (0.5) + Am (0.5)**

|  | C | C# | D | D# | E | F | F# | G | G# | A | A# | B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H (expected tier) | 1.00 | 0.00 | 0.67 | 0.33 | 1.00 | 0.33 | 0.33 | 0.83 | 0.17 | 0.83 | 0.17 | 0.67 |
| rule band | 1.00–1.00 | 0.00–0.17 | 0.33–0.67 | 0.33–0.33 | 1.00–1.00 | 0.00–0.33 | 0.17–0.67 | 0.50–0.83 | 0.00–0.50 | 0.50–0.83 | 0.17–0.50 | 0.00–0.67 |
| identity spread | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.33 | 0.33 | 0.33 | 0.33 | 0.00 |

