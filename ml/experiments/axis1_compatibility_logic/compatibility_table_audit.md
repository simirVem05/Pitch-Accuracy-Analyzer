# Compatibility-table audit (generated)

Every (quality, interval) cell of `chord_model.TIERS` (A) against the chord-scale-theory (CST) range derived in `compat_rules.py`: all scales that contain the chord (church modes, harmonic/melodic-minor modes, whole-tone, whole–half), tier per reading = chord tone T1, scale tone T2 unless a semitone above a chord tone (avoid, T3), non-scale tone T4 unless blues licence (T3). Range = harshest..most generous reading. This is one theory tradition's consensus, not perception data.

Class counts: strongly defensible (chord tone): 36, style-dependent (minor-key, symmetric-scale or blues reading): 27, strongly defensible: 27, context-dependent (chord function / mode): 36, questionable: harsher than every reading: 6

## B revisions (cells outside their CST range, moved to the nearest bound)

| quality | interval | A | B | why (readings) |
|---|---|---|---|---|
| maj | #11/b5 | T4 | T3 | ionian T3, lydian T2, mixolydian T3, phrygian_dominant T3, lydian_dominant T2 |
| dim | 4/11 | T3 | T2 | locrian T2, locrian_nat2 T2, whole_half_dim T2 |
| dim | #5/b13 | T3 | T2 | locrian T2, locrian_nat2 T2, whole_half_dim T2 |
| sus2 | #11/b5 | T4 | T3 | ionian T3, dorian T3, lydian T2, mixolydian T3, aeolian T3, harmonic_minor T3, melodic_minor T3, lydian_dominant T2 |
| sus4 | #11/b5 | T4 | T3 | ionian T3, dorian T3, phrygian T3, mixolydian T3, aeolian T3, harmonic_minor T3, phrygian_dominant T3, melodic_minor T3 |
| power | #11/b5 | T4 | T3 | ionian T3, dorian T3, phrygian T3, lydian T2, mixolydian T3, aeolian T3, harmonic_minor T3, phrygian_dominant T3, melodic_minor T3, lydian_dominant T2 |

## Readings per quality

| quality | readings |
|---|---|
| maj | ionian, lydian, mixolydian, phrygian_dominant, lydian_dominant |
| min | dorian, phrygian, aeolian, harmonic_minor, melodic_minor |
| dim | locrian, locrian_nat2, whole_half_dim |
| aug | ionian_aug(HM3), lydian_aug(MM3), altered, whole_tone |
| sus2 | ionian, dorian, lydian, mixolydian, aeolian, harmonic_minor, melodic_minor, lydian_dominant |
| sus4 | ionian, dorian, phrygian, mixolydian, aeolian, harmonic_minor, phrygian_dominant, melodic_minor |
| power | ionian, dorian, phrygian, lydian, mixolydian, aeolian, harmonic_minor, phrygian_dominant, melodic_minor, lydian_dominant |
| dom7 | mixolydian, phrygian_dominant, lydian_dominant |
| maj7 | ionian, lydian |
| min7 | dorian, phrygian, aeolian |
| hdim7 | locrian, locrian_nat2 |

## Full matrix

| quality | iv | name | A | B | CST range | class | in scale of | blues | avoid (½-step above CT) |
|---|---|---|---|---|---|---|---|---|---|
| maj | 0 | 1 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, lydian, mixolydian, phrygian_dominant, lydian_dominant | ✗ | ✗ |
| maj | 1 | b9 | T4 | T4 | T4..T3 | style-dependent (minor-key, symmetric-scale or blues reading) | phrygian_dominant | ✗ | ✓ |
| maj | 2 | 9 | T2 | T2 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | ionian, lydian, mixolydian, lydian_dominant | ✗ | ✗ |
| maj | 3 | b3/#9 | T3 | T3 | T3..T3 | strongly defensible | — | ✓ | ✗ |
| maj | 4 | 3 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, lydian, mixolydian, phrygian_dominant, lydian_dominant | ✗ | ✗ |
| maj | 5 | 4/11 | T3 | T3 | T4..T3 | context-dependent (chord function / mode) | ionian, mixolydian, phrygian_dominant | ✗ | ✓ |
| maj | 6 | #11/b5 | T4 | **T3** | T3..T2 | questionable: harsher than every reading | lydian, lydian_dominant | ✓ | ✗ |
| maj | 7 | 5 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, lydian, mixolydian, phrygian_dominant, lydian_dominant | ✗ | ✗ |
| maj | 8 | #5/b13 | T4 | T4 | T4..T3 | style-dependent (minor-key, symmetric-scale or blues reading) | phrygian_dominant | ✗ | ✓ |
| maj | 9 | 6/13 | T2 | T2 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | ionian, lydian, mixolydian, lydian_dominant | ✗ | ✗ |
| maj | 10 | b7 | T3 | T3 | T3..T2 | context-dependent (chord function / mode) | mixolydian, phrygian_dominant, lydian_dominant | ✓ | ✗ |
| maj | 11 | maj7 | T2 | T2 | T4..T2 | context-dependent (chord function / mode) | ionian, lydian | ✗ | ✗ |
| min | 0 | 1 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | dorian, phrygian, aeolian, harmonic_minor, melodic_minor | ✗ | ✗ |
| min | 1 | b9 | T4 | T4 | T4..T3 | context-dependent (chord function / mode) | phrygian | ✗ | ✓ |
| min | 2 | 9 | T2 | T2 | T4..T2 | context-dependent (chord function / mode) | dorian, aeolian, harmonic_minor, melodic_minor | ✗ | ✗ |
| min | 3 | b3/#9 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | dorian, phrygian, aeolian, harmonic_minor, melodic_minor | ✗ | ✗ |
| min | 4 | 3 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✓ |
| min | 5 | 4/11 | T2 | T2 | T2..T2 | strongly defensible | dorian, phrygian, aeolian, harmonic_minor, melodic_minor | ✗ | ✗ |
| min | 6 | #11/b5 | T3 | T3 | T3..T3 | strongly defensible | — | ✓ | ✗ |
| min | 7 | 5 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | dorian, phrygian, aeolian, harmonic_minor, melodic_minor | ✗ | ✗ |
| min | 8 | #5/b13 | T3 | T3 | T4..T3 | context-dependent (chord function / mode) | phrygian, aeolian, harmonic_minor | ✗ | ✓ |
| min | 9 | 6/13 | T3 | T3 | T4..T2 | context-dependent (chord function / mode) | dorian, melodic_minor | ✗ | ✗ |
| min | 10 | b7 | T2 | T2 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | dorian, phrygian, aeolian | ✗ | ✗ |
| min | 11 | maj7 | T3 | T3 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | harmonic_minor, melodic_minor | ✗ | ✗ |
| dim | 0 | 1 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | locrian, locrian_nat2, whole_half_dim | ✗ | ✗ |
| dim | 1 | b9 | T4 | T4 | T4..T3 | style-dependent (minor-key, symmetric-scale or blues reading) | locrian | ✗ | ✓ |
| dim | 2 | 9 | T3 | T3 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | locrian_nat2, whole_half_dim | ✗ | ✗ |
| dim | 3 | b3/#9 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | locrian, locrian_nat2, whole_half_dim | ✗ | ✗ |
| dim | 4 | 3 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✓ |
| dim | 5 | 4/11 | T3 | **T2** | T2..T2 | questionable: harsher than every reading | locrian, locrian_nat2, whole_half_dim | ✗ | ✗ |
| dim | 6 | #11/b5 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | locrian, locrian_nat2, whole_half_dim | ✗ | ✗ |
| dim | 7 | 5 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✓ |
| dim | 8 | #5/b13 | T3 | **T2** | T2..T2 | questionable: harsher than every reading | locrian, locrian_nat2, whole_half_dim | ✗ | ✗ |
| dim | 9 | 6/13 | T2 | T2 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | whole_half_dim | ✗ | ✗ |
| dim | 10 | b7 | T2 | T2 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | locrian, locrian_nat2 | ✗ | ✗ |
| dim | 11 | maj7 | T4 | T4 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | whole_half_dim | ✗ | ✗ |
| aug | 0 | 1 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian_aug(HM3), lydian_aug(MM3), altered, whole_tone | ✗ | ✗ |
| aug | 1 | b9 | T4 | T4 | T4..T3 | style-dependent (minor-key, symmetric-scale or blues reading) | altered | ✗ | ✓ |
| aug | 2 | 9 | T2 | T2 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | ionian_aug(HM3), lydian_aug(MM3), whole_tone | ✗ | ✗ |
| aug | 3 | b3/#9 | T4 | T4 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | altered | ✗ | ✗ |
| aug | 4 | 3 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian_aug(HM3), lydian_aug(MM3), altered, whole_tone | ✗ | ✗ |
| aug | 5 | 4/11 | T4 | T4 | T4..T3 | style-dependent (minor-key, symmetric-scale or blues reading) | ionian_aug(HM3) | ✗ | ✓ |
| aug | 6 | #11/b5 | T2 | T2 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | lydian_aug(MM3), altered, whole_tone | ✗ | ✗ |
| aug | 7 | 5 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✗ |
| aug | 8 | #5/b13 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian_aug(HM3), lydian_aug(MM3), altered, whole_tone | ✗ | ✗ |
| aug | 9 | 6/13 | T4 | T4 | T4..T3 | style-dependent (minor-key, symmetric-scale or blues reading) | ionian_aug(HM3), lydian_aug(MM3) | ✗ | ✓ |
| aug | 10 | b7 | T2 | T2 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | altered, whole_tone | ✗ | ✗ |
| aug | 11 | maj7 | T3 | T3 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | ionian_aug(HM3), lydian_aug(MM3) | ✗ | ✗ |
| sus2 | 0 | 1 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, dorian, lydian, mixolydian, aeolian, harmonic_minor, melodic_minor, lydian_dominant | ✗ | ✗ |
| sus2 | 1 | b9 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✓ |
| sus2 | 2 | 9 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, dorian, lydian, mixolydian, aeolian, harmonic_minor, melodic_minor, lydian_dominant | ✗ | ✗ |
| sus2 | 3 | b3/#9 | T3 | T3 | T3..T3 | strongly defensible | dorian, aeolian, harmonic_minor, melodic_minor | ✓ | ✓ |
| sus2 | 4 | 3 | T2 | T2 | T4..T2 | context-dependent (chord function / mode) | ionian, lydian, mixolydian, lydian_dominant | ✗ | ✗ |
| sus2 | 5 | 4/11 | T2 | T2 | T4..T2 | context-dependent (chord function / mode) | ionian, dorian, mixolydian, aeolian, harmonic_minor, melodic_minor | ✗ | ✗ |
| sus2 | 6 | #11/b5 | T4 | **T3** | T3..T2 | questionable: harsher than every reading | lydian, lydian_dominant | ✓ | ✗ |
| sus2 | 7 | 5 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, dorian, lydian, mixolydian, aeolian, harmonic_minor, melodic_minor, lydian_dominant | ✗ | ✗ |
| sus2 | 8 | #5/b13 | T4 | T4 | T4..T3 | context-dependent (chord function / mode) | aeolian, harmonic_minor | ✗ | ✓ |
| sus2 | 9 | 6/13 | T2 | T2 | T4..T2 | context-dependent (chord function / mode) | ionian, dorian, lydian, mixolydian, melodic_minor, lydian_dominant | ✗ | ✗ |
| sus2 | 10 | b7 | T2 | T2 | T3..T2 | context-dependent (chord function / mode) | dorian, mixolydian, aeolian, lydian_dominant | ✓ | ✗ |
| sus2 | 11 | maj7 | T3 | T3 | T4..T2 | context-dependent (chord function / mode) | ionian, lydian, harmonic_minor, melodic_minor | ✗ | ✗ |
| sus4 | 0 | 1 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, dorian, phrygian, mixolydian, aeolian, harmonic_minor, phrygian_dominant, melodic_minor | ✗ | ✗ |
| sus4 | 1 | b9 | T4 | T4 | T4..T3 | context-dependent (chord function / mode) | phrygian, phrygian_dominant | ✗ | ✓ |
| sus4 | 2 | 9 | T2 | T2 | T4..T2 | context-dependent (chord function / mode) | ionian, dorian, mixolydian, aeolian, harmonic_minor, melodic_minor | ✗ | ✗ |
| sus4 | 3 | b3/#9 | T3 | T3 | T3..T2 | context-dependent (chord function / mode) | dorian, phrygian, aeolian, harmonic_minor, melodic_minor | ✓ | ✗ |
| sus4 | 4 | 3 | T3 | T3 | T4..T3 | context-dependent (chord function / mode) | ionian, mixolydian, phrygian_dominant | ✗ | ✗ |
| sus4 | 5 | 4/11 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, dorian, phrygian, mixolydian, aeolian, harmonic_minor, phrygian_dominant, melodic_minor | ✗ | ✗ |
| sus4 | 6 | #11/b5 | T4 | **T3** | T3..T3 | questionable: harsher than every reading | — | ✓ | ✓ |
| sus4 | 7 | 5 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, dorian, phrygian, mixolydian, aeolian, harmonic_minor, phrygian_dominant, melodic_minor | ✗ | ✗ |
| sus4 | 8 | #5/b13 | T4 | T4 | T4..T3 | context-dependent (chord function / mode) | phrygian, aeolian, harmonic_minor, phrygian_dominant | ✗ | ✓ |
| sus4 | 9 | 6/13 | T2 | T2 | T4..T2 | context-dependent (chord function / mode) | ionian, dorian, mixolydian, melodic_minor | ✗ | ✗ |
| sus4 | 10 | b7 | T2 | T2 | T3..T2 | context-dependent (chord function / mode) | dorian, phrygian, mixolydian, aeolian, phrygian_dominant | ✓ | ✗ |
| sus4 | 11 | maj7 | T3 | T3 | T4..T2 | context-dependent (chord function / mode) | ionian, harmonic_minor, melodic_minor | ✗ | ✗ |
| power | 0 | 1 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, dorian, phrygian, lydian, mixolydian, aeolian, harmonic_minor, phrygian_dominant, melodic_minor, lydian_dominant | ✗ | ✗ |
| power | 1 | b9 | T4 | T4 | T4..T3 | context-dependent (chord function / mode) | phrygian, phrygian_dominant | ✗ | ✓ |
| power | 2 | 9 | T2 | T2 | T4..T2 | context-dependent (chord function / mode) | ionian, dorian, lydian, mixolydian, aeolian, harmonic_minor, melodic_minor, lydian_dominant | ✗ | ✗ |
| power | 3 | b3/#9 | T2 | T2 | T3..T2 | context-dependent (chord function / mode) | dorian, phrygian, aeolian, harmonic_minor, melodic_minor | ✓ | ✗ |
| power | 4 | 3 | T2 | T2 | T4..T2 | context-dependent (chord function / mode) | ionian, lydian, mixolydian, phrygian_dominant, lydian_dominant | ✗ | ✗ |
| power | 5 | 4/11 | T2 | T2 | T4..T2 | context-dependent (chord function / mode) | ionian, dorian, phrygian, mixolydian, aeolian, harmonic_minor, phrygian_dominant, melodic_minor | ✗ | ✗ |
| power | 6 | #11/b5 | T4 | **T3** | T3..T2 | questionable: harsher than every reading | lydian, lydian_dominant | ✓ | ✗ |
| power | 7 | 5 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, dorian, phrygian, lydian, mixolydian, aeolian, harmonic_minor, phrygian_dominant, melodic_minor, lydian_dominant | ✗ | ✗ |
| power | 8 | #5/b13 | T3 | T3 | T4..T3 | context-dependent (chord function / mode) | phrygian, aeolian, harmonic_minor, phrygian_dominant | ✗ | ✓ |
| power | 9 | 6/13 | T3 | T3 | T4..T2 | context-dependent (chord function / mode) | ionian, dorian, lydian, mixolydian, melodic_minor, lydian_dominant | ✗ | ✗ |
| power | 10 | b7 | T2 | T2 | T3..T2 | context-dependent (chord function / mode) | dorian, phrygian, mixolydian, aeolian, phrygian_dominant, lydian_dominant | ✓ | ✗ |
| power | 11 | maj7 | T3 | T3 | T4..T2 | context-dependent (chord function / mode) | ionian, lydian, harmonic_minor, melodic_minor | ✗ | ✗ |
| dom7 | 0 | 1 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | mixolydian, phrygian_dominant, lydian_dominant | ✗ | ✗ |
| dom7 | 1 | b9 | T3 | T3 | T4..T3 | style-dependent (minor-key, symmetric-scale or blues reading) | phrygian_dominant | ✗ | ✓ |
| dom7 | 2 | 9 | T2 | T2 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | mixolydian, lydian_dominant | ✗ | ✗ |
| dom7 | 3 | b3/#9 | T3 | T3 | T3..T3 | strongly defensible | — | ✓ | ✗ |
| dom7 | 4 | 3 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | mixolydian, phrygian_dominant, lydian_dominant | ✗ | ✗ |
| dom7 | 5 | 4/11 | T3 | T3 | T4..T3 | style-dependent (minor-key, symmetric-scale or blues reading) | mixolydian, phrygian_dominant | ✗ | ✓ |
| dom7 | 6 | #11/b5 | T3 | T3 | T3..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | lydian_dominant | ✓ | ✗ |
| dom7 | 7 | 5 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | mixolydian, phrygian_dominant, lydian_dominant | ✗ | ✗ |
| dom7 | 8 | #5/b13 | T3 | T3 | T4..T3 | style-dependent (minor-key, symmetric-scale or blues reading) | phrygian_dominant | ✗ | ✓ |
| dom7 | 9 | 6/13 | T2 | T2 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | mixolydian, lydian_dominant | ✗ | ✗ |
| dom7 | 10 | b7 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | mixolydian, phrygian_dominant, lydian_dominant | ✓ | ✗ |
| dom7 | 11 | maj7 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✓ |
| maj7 | 0 | 1 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, lydian | ✗ | ✗ |
| maj7 | 1 | b9 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✓ |
| maj7 | 2 | 9 | T2 | T2 | T2..T2 | strongly defensible | ionian, lydian | ✗ | ✗ |
| maj7 | 3 | b3/#9 | T3 | T3 | T3..T3 | strongly defensible | — | ✓ | ✗ |
| maj7 | 4 | 3 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, lydian | ✗ | ✗ |
| maj7 | 5 | 4/11 | T3 | T3 | T4..T3 | context-dependent (chord function / mode) | ionian | ✗ | ✓ |
| maj7 | 6 | #11/b5 | T2 | T2 | T3..T2 | context-dependent (chord function / mode) | lydian | ✓ | ✗ |
| maj7 | 7 | 5 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, lydian | ✗ | ✗ |
| maj7 | 8 | #5/b13 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✓ |
| maj7 | 9 | 6/13 | T2 | T2 | T2..T2 | strongly defensible | ionian, lydian | ✗ | ✗ |
| maj7 | 10 | b7 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✗ |
| maj7 | 11 | maj7 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | ionian, lydian | ✗ | ✗ |
| min7 | 0 | 1 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | dorian, phrygian, aeolian | ✗ | ✗ |
| min7 | 1 | b9 | T4 | T4 | T4..T3 | context-dependent (chord function / mode) | phrygian | ✗ | ✓ |
| min7 | 2 | 9 | T2 | T2 | T4..T2 | context-dependent (chord function / mode) | dorian, aeolian | ✗ | ✗ |
| min7 | 3 | b3/#9 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | dorian, phrygian, aeolian | ✗ | ✗ |
| min7 | 4 | 3 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✓ |
| min7 | 5 | 4/11 | T2 | T2 | T2..T2 | strongly defensible | dorian, phrygian, aeolian | ✗ | ✗ |
| min7 | 6 | #11/b5 | T3 | T3 | T3..T3 | strongly defensible | — | ✓ | ✗ |
| min7 | 7 | 5 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | dorian, phrygian, aeolian | ✗ | ✗ |
| min7 | 8 | #5/b13 | T3 | T3 | T4..T3 | context-dependent (chord function / mode) | phrygian, aeolian | ✗ | ✓ |
| min7 | 9 | 6/13 | T2 | T2 | T4..T2 | context-dependent (chord function / mode) | dorian | ✗ | ✗ |
| min7 | 10 | b7 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | dorian, phrygian, aeolian | ✗ | ✗ |
| min7 | 11 | maj7 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✓ |
| hdim7 | 0 | 1 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | locrian, locrian_nat2 | ✗ | ✗ |
| hdim7 | 1 | b9 | T3 | T3 | T4..T3 | style-dependent (minor-key, symmetric-scale or blues reading) | locrian | ✗ | ✓ |
| hdim7 | 2 | 9 | T2 | T2 | T4..T2 | style-dependent (minor-key, symmetric-scale or blues reading) | locrian_nat2 | ✗ | ✗ |
| hdim7 | 3 | b3/#9 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | locrian, locrian_nat2 | ✗ | ✗ |
| hdim7 | 4 | 3 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✓ |
| hdim7 | 5 | 4/11 | T2 | T2 | T2..T2 | strongly defensible | locrian, locrian_nat2 | ✗ | ✗ |
| hdim7 | 6 | #11/b5 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | locrian, locrian_nat2 | ✗ | ✗ |
| hdim7 | 7 | 5 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✓ |
| hdim7 | 8 | #5/b13 | T2 | T2 | T2..T2 | strongly defensible | locrian, locrian_nat2 | ✗ | ✗ |
| hdim7 | 9 | 6/13 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✗ |
| hdim7 | 10 | b7 | T1 | T1 | T1..T1 | strongly defensible (chord tone) | locrian, locrian_nat2 | ✗ | ✗ |
| hdim7 | 11 | maj7 | T4 | T4 | T4..T4 | strongly defensible | — | ✗ | ✓ |

