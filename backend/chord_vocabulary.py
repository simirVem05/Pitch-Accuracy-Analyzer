"""
The chord vocabulary and the note-chord compatibility rules shared by every Axis 1 module.

  11 frozen qualities x 12 roots = 132 root-and-quality INTERPRETATIONS (the states of the chord model).
  Their binary pitch-class templates collapse to 112 unique PITCH-CLASS SETS (sus2/sus4 and augmented
  chords share templates), which is the vocabulary of the excess-fit evidence diagnostic.

Each interpretation's compatibility row is its OWN Table B row: tier value of each of the 12 sung pitch
classes, rotated to the interpretation's root. No value is averaged over set-mates and none is invented.
The tables are the experiment-6 Table B and model-C rule band, unchanged since the 2026-11-29
consolidation (see docs/research/bass-aware-chord-inference/inversion_and_root_inference.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

PC_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Order matters: interpretation index = quality index * 12 + root, and the 112-set vocabulary is built by
# iterating quality in this order, then root 0..11, keeping the first occurrence of each pitch set. This
# reproduces the research vocabularies exactly.
QUALITIES: Dict[str, Tuple[int, ...]] = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "power": (0, 7),
    "dom7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10), "hdim7": (0, 3, 6, 10),
}
QUALITY_NAMES: List[str] = list(QUALITIES)
QUALITY_SUFFIX = {"maj": "", "min": "m", "dim": "dim", "aug": "+", "sus2": "sus2", "sus4": "sus4", "power": "5",
                  "dom7": "7", "maj7": "maj7", "min7": "m7", "hdim7": "m7b5"}

# Tier value per tier index: T1 chord tone, T2 stable extension, T3 tension usable with context,
# T4 clash without stylistic licence. Linear ordinal spacing; a modelling choice not calibrated
# against listeners.
TIER_VALUES = np.array([1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0])
TIER_NAMES = ("T1", "T2", "T3", "T4")

# Table B: tier index for each interval 0..11 above the root (experiment 6). It equals experiment 2's
# table A except six cells moved to the nearest bound of their chord-scale-theory range:
#   b5/#11 over maj, sus2, sus4, power  T4 -> T3
#   11 and b13 over dim                  T3 -> T2
TABLE_B: Dict[str, Tuple[int, ...]] = {
    "maj":   (0, 3, 1, 2, 0, 2, 2, 0, 3, 1, 2, 1),
    "min":   (0, 3, 1, 0, 3, 1, 2, 0, 2, 2, 1, 2),
    "dim":   (0, 3, 2, 0, 3, 1, 0, 3, 1, 1, 1, 3),
    "aug":   (0, 3, 1, 3, 0, 3, 1, 3, 0, 3, 1, 2),
    "sus2":  (0, 3, 0, 2, 1, 1, 2, 0, 3, 1, 1, 2),
    "sus4":  (0, 3, 1, 2, 2, 0, 2, 0, 3, 1, 1, 2),
    "power": (0, 3, 1, 1, 1, 1, 2, 0, 2, 2, 1, 2),
    "dom7":  (0, 2, 1, 2, 0, 2, 2, 0, 2, 1, 0, 3),
    "maj7":  (0, 3, 1, 2, 0, 2, 1, 0, 3, 1, 3, 0),
    "min7":  (0, 3, 1, 0, 3, 1, 2, 0, 2, 1, 0, 3),
    "hdim7": (0, 2, 1, 0, 3, 1, 0, 3, 1, 3, 0, 3),
}

# Model C rule band: (most generous, harshest) tier index per interval over every chord-scale reading of
# the quality (experiment 6). A wide band marks a cell whose tier depends on harmonic function, mode or
# style, which a static table cannot know.
RULE_BAND: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {
    "maj":   ((0, 2, 1, 2, 0, 2, 1, 0, 2, 1, 1, 1), (0, 3, 3, 2, 0, 3, 2, 0, 3, 3, 2, 3)),
    "min":   ((0, 2, 1, 0, 3, 1, 2, 0, 2, 1, 1, 1), (0, 3, 3, 0, 3, 1, 2, 0, 3, 3, 3, 3)),
    "dim":   ((0, 2, 1, 0, 3, 1, 0, 3, 1, 1, 1, 1), (0, 3, 3, 0, 3, 1, 0, 3, 1, 3, 3, 3)),
    "aug":   ((0, 2, 1, 1, 0, 2, 1, 3, 0, 2, 1, 1), (0, 3, 3, 3, 0, 3, 3, 3, 0, 3, 3, 3)),
    "sus2":  ((0, 3, 0, 2, 1, 1, 1, 0, 2, 1, 1, 1), (0, 3, 0, 2, 3, 3, 2, 0, 3, 3, 2, 3)),
    "sus4":  ((0, 2, 1, 1, 2, 0, 2, 0, 2, 1, 1, 1), (0, 3, 3, 2, 3, 0, 2, 0, 3, 3, 2, 3)),
    "power": ((0, 2, 1, 1, 1, 1, 1, 0, 2, 1, 1, 1), (0, 3, 3, 2, 3, 3, 2, 0, 3, 3, 2, 3)),
    "dom7":  ((0, 2, 1, 2, 0, 2, 1, 0, 2, 1, 0, 3), (0, 3, 3, 2, 0, 3, 2, 0, 3, 3, 0, 3)),
    "maj7":  ((0, 3, 1, 2, 0, 2, 1, 0, 3, 1, 3, 0), (0, 3, 1, 2, 0, 3, 2, 0, 3, 1, 3, 0)),
    "min7":  ((0, 2, 1, 0, 3, 1, 2, 0, 2, 1, 0, 3), (0, 3, 3, 0, 3, 1, 2, 0, 3, 3, 0, 3)),
    "hdim7": ((0, 2, 1, 0, 3, 1, 0, 3, 1, 3, 0, 3), (0, 3, 3, 0, 3, 1, 0, 3, 1, 3, 0, 3)),
}

for _q, _iv in QUALITIES.items():
    assert all(TABLE_B[_q][i] == 0 for i in _iv), f"chord tones of {_q} must be T1"
    assert sum(1 for t in TABLE_B[_q] if t == 0) == len(_iv), f"only chord tones of {_q} may be T1"
    _best, _worst = RULE_BAND[_q]
    assert all(b <= p <= w for b, p, w in zip(_best, TABLE_B[_q], _worst)), f"Table B outside its band for {_q}"


def rotate(values_by_interval: np.ndarray, root: int) -> np.ndarray:
    """Interval-indexed values (interval 0 = root) -> pitch-class-indexed values for this root."""
    v = np.zeros(12)
    v[(root + np.arange(12)) % 12] = values_by_interval
    return v


# ---------------------------------------------------------------- 112 pitch-class sets


@dataclass(frozen=True)
class SetVocabulary:
    names: List[str]                           # e.g. "Csus2/Gsus4"
    members: List[List[Tuple[str, int]]]       # (quality, root) interpretations of each set, in vocabulary order
    binary: np.ndarray                         # (K, 12) unit-norm binary templates

    @property
    def K(self) -> int:
        return len(self.names)


def _build_sets() -> SetVocabulary:
    by_set: Dict[frozenset, List[Tuple[str, int]]] = {}
    order: List[frozenset] = []
    for q, ivs in QUALITIES.items():
        for r in range(12):
            s = frozenset((r + i) % 12 for i in ivs)
            if s not in by_set:
                by_set[s] = []
                order.append(s)
            by_set[s].append((q, r))
    names, members, B = [], [], []
    for s in order:
        m = by_set[s]
        names.append("/".join(f"{PC_NAMES[r]}{QUALITY_SUFFIX[q]}" for q, r in m))
        members.append(m)
        b = np.zeros(12)
        b[list(s)] = 1.0
        B.append(b / np.linalg.norm(b))
    return SetVocabulary(names, members, np.array(B))


SETS = _build_sets()
K = SETS.K
assert K == 112, K

# ---------------------------------------------------------------- 132 interpretations

INTERPRETATIONS: List[Tuple[str, int]] = [(q, r) for q in QUALITY_NAMES for r in range(12)]
NI = len(INTERPRETATIONS)
assert NI == 132
INTERP_NAMES: List[str] = [f"{PC_NAMES[r]}{QUALITY_SUFFIX[q]}" for q, r in INTERPRETATIONS]
ROOT = np.array([r for _, r in INTERPRETATIONS])
QIDX = np.array([QUALITY_NAMES.index(q) for q, _ in INTERPRETATIONS])
_set_index = {frozenset((m[0][1] + i) % 12 for i in QUALITIES[m[0][0]]): k for k, m in enumerate(SETS.members)}
SET_OF = np.array([_set_index[frozenset((r + i) % 12 for i in QUALITIES[q])] for q, r in INTERPRETATIONS])
SET_TO_INTERPS: List[np.ndarray] = [np.flatnonzero(SET_OF == k) for k in range(K)]

# Compatibility rows, (132, 12): the interpretation's own Table B row and its rule band.
ROWS = np.array([rotate(TIER_VALUES[np.array(TABLE_B[q])], r) for q, r in INTERPRETATIONS])
BAND_HI = np.array([rotate(TIER_VALUES[np.array(RULE_BAND[q][0])], r) for q, r in INTERPRETATIONS])   # most generous
BAND_LO = np.array([rotate(TIER_VALUES[np.array(RULE_BAND[q][1])], r) for q, r in INTERPRETATIONS])   # harshest
assert np.all(BAND_LO <= ROWS + 1e-12) and np.all(ROWS <= BAND_HI + 1e-12)
