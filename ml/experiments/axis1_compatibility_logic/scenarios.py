"""
Known-chord scenarios for note-chord compatibility, with expectations written from music theory and
stated BEFORE any variant was scored on them (protocol.md).

Each scenario names a chord, a musical context (key / function / style), a sung pitch class, and the set
of tiers a theory-literate musician would accept for "how compatible is this note with this harmony right
now" (T1 chord tone, T2 stable colour, T3 usable tension, T4 clash). `ambiguous=True` marks cases where
respected theory traditions disagree; those are not scored as pass/fail for point tables, only for whether
a representation flags the uncertainty.

Caveat recorded here and in summary.md: the author had read the existing tier table before writing these.
They are reasoned expectations, not listener judgements.
"""

from __future__ import annotations

PC = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}

# (id, category, root, quality, key (tonic, mode) or None, sung, acceptable tiers, ambiguous, justification)
S = [
    # ---- chord tones
    ("CT1", "chord_tone", "C", "maj", ("C", "major"), "E", {"T1"}, False, "major third of the sounding triad"),
    ("CT2", "chord_tone", "A", "min", ("C", "major"), "C", {"T1"}, False, "minor third of vi"),
    ("CT3", "chord_tone", "G", "dom7", ("C", "major"), "F", {"T1"}, False, "seventh of V7"),
    ("CT4", "chord_tone", "F", "maj7", ("C", "major"), "E", {"T1"}, False, "major seventh of IVmaj7"),
    ("CT5", "chord_tone", "B", "hdim7", ("C", "major"), "A", {"T1"}, False, "seventh of viiø7"),
    ("CT6", "chord_tone", "Bb", "aug", None, "F#", {"T1"}, False, "raised fifth of B♭+ (enharmonic G♭)"),
    # ---- stable extensions
    ("EX1", "extension", "C", "maj", ("C", "major"), "D", {"T2"}, False, "add9 colour on I; whole step from both root and third, diatonic"),
    ("EX2", "extension", "C", "maj", ("C", "major"), "A", {"T2"}, False, "6th on I (major pentatonic); consonant with all chord tones"),
    ("EX3", "extension", "D", "min", ("C", "major"), "E", {"T2"}, False, "9th over ii (dorian); m9 colour"),
    ("EX4", "extension", "D", "min", ("C", "major"), "G", {"T2"}, False, "11th over minor (m11, minor pentatonic) — not an avoid note on minor"),
    ("EX5", "extension", "A", "min7", ("C", "major"), "D", {"T2"}, False, "11th over vi7 (minor pentatonic)"),
    ("EX6", "extension", "G", "dom7", ("C", "major"), "A", {"T2"}, False, "9th over V7 — natural tension"),
    ("EX7", "extension", "G", "dom7", ("C", "major"), "E", {"T2"}, False, "13th over V7 — natural tension"),
    ("EX8", "extension", "F", "maj7", ("C", "major"), "B", {"T2"}, False, "#11 over IVmaj7 — lydian, diatonic"),
    ("EX9", "extension", "C", "maj7", ("C", "major"), "D", {"T2"}, False, "9th over Imaj7"),
    ("EX10", "extension", "C", "maj", ("C", "major"), "B", {"T2", "T3"}, True, "maj7 over a plain I triad: lush colour in pop/R&B, but sustained it rubs against the root; traditions differ"),
    ("EX11", "extension", "D", "min7", ("C", "major"), "B", {"T2"}, False, "13th over ii7 (dorian) — standard"),
    ("EX12", "extension", "Bb", "aug", None, "C", {"T2"}, False, "9th over augmented (whole-tone)"),
    ("EX13", "extension", "B", "dim", ("C", "major"), "G", {"T2"}, False, "b13 above vii° = root of the implied G7; diatonic, consonant"),
    ("EX14", "extension", "B", "dim", ("C", "major"), "E", {"T2", "T3"}, False, "11 above vii° = 13 of the implied G7; diatonic"),
    # ---- altered tensions (dominant function)
    ("AL1", "altered", "G", "dom7", ("C", "minor"), "Ab", {"T3"}, False, "b9 over V7 in minor — standard altered tension, resolves"),
    ("AL2", "altered", "G", "dom7", ("C", "minor"), "Eb", {"T3"}, False, "b13 over V7 in minor — altered tension"),
    ("AL3", "altered", "G", "dom7", None, "A#", {"T2", "T3"}, True, "#9 over a dominant: idiomatic in blues/funk ('Hendrix chord'), a tension elsewhere"),
    ("AL4", "altered", "C", "dom7", None, "F#", {"T2", "T3"}, True, "#11 over a dominant: lydian-dominant colour (jazz) or blue fifth (blues)"),
    ("AL5", "altered", "G", "dom7", ("C", "major"), "F#", {"T4"}, False, "major 7th over a dominant 7th — contradicts the sounding b7 by a semitone"),
    ("AL6", "altered", "E", "maj", ("A", "minor"), "F", {"T3"}, False, "b9 over V (major triad) in minor — the key's b6, Andalusian idiom; tension, not error"),
    ("AL7", "altered", "G", "dom7", ("C", "major"), "C", {"T3"}, False, "11 over V7 — the sus4 note; avoid when sustained, common as suspension"),
    # ---- blues / R&B
    ("BL1", "blues", "C", "maj", None, "Eb", {"T2", "T3"}, True, "blue third over major in blues/R&B: idiomatic; a tension in other styles"),
    ("BL2", "blues", "C", "maj", None, "Bb", {"T2", "T3"}, True, "b7 over a major triad: mixolydian / blues colour; strong over V, blue over I/IV"),
    ("BL3", "blues", "C", "maj", None, "F#", {"T3"}, False, "blue fifth over a major chord: a tension with stylistic licence, not a no-licence clash"),
    ("BL4", "blues", "A", "min", None, "Eb", {"T3"}, False, "blue fifth over minor"),
    ("BL5", "blues", "C", "dom7", None, "Eb", {"T2", "T3"}, True, "blue third over I7 (#9)"),
    ("BL6", "blues", "E", "power", None, "G", {"T1", "T2"}, False, "minor third over an open fifth: rock/blues melody; no sounding note contradicts it"),
    ("BL7", "blues", "E", "power", None, "Bb", {"T3"}, False, "blue fifth over a power chord: rock/blues idiom"),
    ("BL8", "blues", "C", "maj", ("C", "major"), "F#", {"T3", "T4"}, True, "#11 over I in plain diatonic pop (no blues inflection): non-diatonic, rubs against the 5th"),
    # ---- function-dependent (same chord quality, different role in the key)
    ("FN1", "function", "G", "maj", ("C", "major"), "F", {"T2"}, False, "b7 over V triad implies V7 — the most natural added tone"),
    ("FN2", "function", "G", "maj", ("C", "major"), "F#", {"T3", "T4"}, False, "maj7 over V: non-diatonic leading tone of G, contradicts dominant function"),
    ("FN3", "function", "F", "maj", ("C", "major"), "B", {"T2", "T3"}, False, "#11 over IV: diatonic (lydian) colour"),
    ("FN4", "function", "E", "min", ("C", "major"), "F", {"T3"}, False, "b9 over iii: the key's 4th degree; diatonic avoid tone, not a no-licence clash"),
    ("FN5", "function", "A", "min", ("C", "major"), "F#", {"T3", "T4"}, False, "natural 6 over vi (aeolian): non-diatonic"),
    ("FN6", "function", "D", "min", ("C", "major"), "B", {"T2"}, False, "natural 6 over ii (dorian): diatonic, m6 colour"),
    ("FN7", "function", "C", "min", ("C", "minor"), "B", {"T3"}, False, "leading tone over tonic minor: minor-major 7 / line cliché tension"),
    # ---- unresolved dissonances
    ("UD1", "clash", "C", "maj", ("C", "major"), "C#", {"T4"}, False, "b9 over I: semitone above the root, no licence in a major key"),
    ("UD2", "clash", "C", "maj", ("C", "major"), "G#", {"T4"}, False, "#5 over I: semitone above the fifth"),
    ("UD3", "clash", "A", "min", ("C", "major"), "C#", {"T4"}, False, "major third over a minor chord — cross-relation with the sounding minor third"),
    ("UD4", "clash", "C", "maj7", ("C", "major"), "Bb", {"T4"}, False, "b7 over maj7 — semitone against the sounding major seventh"),
    ("UD5", "clash", "D", "min7", ("C", "major"), "F#", {"T4"}, False, "major third over min7"),
    ("UD6", "clash", "C", "maj", ("C", "major"), "F", {"T3"}, False, "11 over I: the classic avoid note — tension, usable as suspension/passing"),
    ("UD7", "clash", "B", "dim", ("C", "major"), "C", {"T3"}, False, "b9 above vii° = the tonic; diatonic avoid tone"),
    ("UD8", "clash", "B", "hdim7", ("A", "minor"), "C", {"T3"}, False, "b9 over iiø7 in minor: diatonic avoid tone (locrian)"),
    ("UD9", "clash", "B", "hdim7", ("A", "minor"), "C#", {"T2", "T3"}, True, "natural 9 over half-diminished: locrian ♮2 (jazz) vs non-diatonic in minor"),
    ("UD10", "clash", "C", "aug", None, "A", {"T3", "T4"}, True, "6th over augmented: semitone above #5; works only as anticipation of vi in I–I+–vi"),
    # ---- ambiguous thirds / suspended / power
    ("AM1", "ambiguous_third", "C", "sus4", None, "E", {"T3"}, False, "3rd over sus4: the resolution tone; rubs while the 4th sounds"),
    ("AM2", "ambiguous_third", "C", "sus2", None, "E", {"T2"}, False, "3rd over sus2 = add9 sonority; consonant"),
    ("AM3", "ambiguous_third", "C", "sus2", None, "Eb", {"T2", "T3"}, True, "minor third over sus2 = m(add9); common in ballads, semitone rub with the 2"),
    ("AM4", "ambiguous_third", "C", "power", None, "E", {"T1", "T2"}, False, "major third over an open fifth"),
    ("AM5", "ambiguous_third", "C", "power", None, "Eb", {"T1", "T2"}, False, "minor third over an open fifth"),
    ("AM6", "ambiguous_third", "C", "power", None, "C#", {"T3", "T4"}, True, "b9 over a power chord: phrygian metal idiom vs clash"),
    ("AM7", "ambiguous_third", "C", "power", None, "A", {"T2", "T3"}, True, "6th over a power chord: major-pentatonic colour if the implied key is major, foreign if minor"),
    ("AM8", "ambiguous_third", "C", "sus4", None, "Bb", {"T2"}, False, "b7 over sus4 = 7sus4"),
]

# breadth: (id, root, quality, key, min_count, max_count) — how many pcs should be at T1 or T2
BREADTH = [
    ("BR1", "C", "maj", ("C", "major"), 5, 6, "C D E G A strongly compatible; B arguable; F avoid, Bb/Eb blue, C#/F#/G# not stable"),
    ("BR2", "G", "dom7", ("C", "major"), 6, 6, "G B D F + 9 (A) + 13 (E)"),
    ("BR3", "A", "min7", ("C", "major"), 6, 7, "A C E G + B D (+F# only in dorian, not vi7)"),
    ("BR4", "C", "power", None, 6, 9, "C G + both thirds + 9, 11, b7 (pentatonic union); never all 12"),
    ("BR5", "B", "dim", ("C", "major"), 5, 7, "B D F + E G A (rootless G7 tones)"),
]


def scenarios():
    out = []
    for sid, cat, root, q, key, sung, acc, amb, why in S:
        out.append({"id": sid, "category": cat, "root": PC[root], "root_name": root, "quality": q,
                    "key": None if key is None else (PC[key[0]], key[1]), "key_name": None if key is None else f"{key[0]} {key[1]}",
                    "sung": PC[sung], "sung_name": sung, "acceptable": sorted(acc), "ambiguous": amb, "why": why})
    return out


def breadth():
    return [{"id": b[0], "root": PC[b[1]], "root_name": b[1], "quality": b[2], "key": None if b[3] is None else (PC[b[3][0]], b[3][1]),
             "min": b[4], "max": b[5], "why": b[6]} for b in BREADTH]
