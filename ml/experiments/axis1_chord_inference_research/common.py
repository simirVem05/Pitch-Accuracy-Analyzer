"""
Shared research code for the Axis 1 chord-inference investigation (2026-11-29).

Research only. Imports the frozen production recognizer (backend/axis1_chord.py) read-only;
never modifies backend code, the compatibility table, or any dataset.

  harte       Harte et al. (2005) chord-label parser -> (root, pitch-class set, bass, quality)
  vocabulary  mapping of parsed chords onto the production 112-set vocabulary and the 11 frozen
              qualities; a reference compatibility vector exists ONLY for chords whose
              (quality, root) is one of the 11 frozen qualities (no invented tiers)
  paths       external datasets (read-only), working caches, Git-ignored output
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "backend"))
import axis1_chord as AX  # noqa: E402

RESEARCH = Path("/Users/simirvempali/Desktop/personal-projects/Research-PAL")          # read-only originals
DOWNLOADS = Path("/Users/simirvempali/Desktop/personal-projects/Research-PAL-downloads")  # official downloads (GuitarSet)
WORK = Path("/Users/simirvempali/Desktop/personal-projects/Research-PAL-work")        # extracted archives
CASD_JAMS = RESEARCH / "CASD" / "jams"
BILLBOARD = WORK / "billboard" / "McGill-Billboard"
BILLBOARD_INDEX = RESEARCH / "McGill-Billboard-Project" / "billboard-2.0-index.csv"
POP909 = RESEARCH / "POP909-CL-Dataset" / "POP909_processed"
GUITARSET = DOWNLOADS / "GuitarSet"
ARCHIVE = REPO / "data" / "experiment_archives" / "axis1_chord_inference_research"    # Git-ignored bulky output
RESULTS = HERE / "results"                                                          # small tracked JSON

PC = AX.PC_NAMES
NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# ---------------------------------------------------------------- Harte parser

DEGREE = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11, 8: 0, 9: 2, 10: 4, 11: 5, 12: 7, 13: 9}
SHORTHAND: Dict[str, Tuple[str, ...]] = {
    "maj": ("1", "3", "5"), "min": ("1", "b3", "5"), "dim": ("1", "b3", "b5"), "aug": ("1", "3", "#5"),
    "maj7": ("1", "3", "5", "7"), "min7": ("1", "b3", "5", "b7"), "7": ("1", "3", "5", "b7"),
    "dim7": ("1", "b3", "b5", "bb7"), "hdim7": ("1", "b3", "b5", "b7"), "minmaj7": ("1", "b3", "5", "7"),
    "maj6": ("1", "3", "5", "6"), "min6": ("1", "b3", "5", "6"), "9": ("1", "3", "5", "b7", "9"),
    "maj9": ("1", "3", "5", "7", "9"), "min9": ("1", "b3", "5", "b7", "9"), "sus2": ("1", "2", "5"),
    "sus4": ("1", "4", "5"), "11": ("1", "3", "5", "b7", "9", "11"), "min11": ("1", "b3", "5", "b7", "9", "11"),
    "maj11": ("1", "3", "5", "7", "9", "11"),
    "13": ("1", "3", "5", "b7", "9", "11", "13"), "maj13": ("1", "3", "5", "7", "9", "11", "13"),
    "min13": ("1", "b3", "5", "b7", "9", "11", "13"), "5": ("1", "5"), "1": ("1",), "": ("1", "3", "5"),
}


def degree_semitones(d: str) -> int:
    d = d.strip()
    m = re.fullmatch(r"([b#]*)(\d+)", d)
    if not m:
        raise ValueError(f"bad degree {d!r}")
    acc, num = m.groups()
    return (DEGREE[int(num)] + acc.count("#") - acc.count("b")) % 12


def note_pc(n: str) -> int:
    m = re.fullmatch(r"([A-G])([b#]*)", n.strip())
    if not m:
        raise ValueError(f"bad root {n!r}")
    return (NOTE_PC[m.group(1)] + m.group(2).count("#") - m.group(2).count("b")) % 12


@dataclass(frozen=True)
class Chord:
    label: str
    root: Optional[int]                 # None for N / X
    pcs: FrozenSet[int]                 # absolute pitch classes (empty for N / X)
    bass: Optional[int]                 # absolute bass pitch class
    intervals: FrozenSet[int]           # relative to root
    shorthand: str                      # as written ("" for bare root)
    kind: str                           # "chord" | "N" | "X"

    @property
    def is_chord(self) -> bool:
        return self.kind == "chord"


_CACHE: Dict[str, Chord] = {}


def parse(label: str) -> Chord:
    if label in _CACHE:
        return _CACHE[label]
    s = label.strip()
    if s in ("N", "N.C.", "silence", ""):
        c = Chord(label, None, frozenset(), None, frozenset(), "", "N")
    elif s in ("X", "*") or s.startswith("X"):
        c = Chord(label, None, frozenset(), None, frozenset(), "", "X")
    else:
        bass_deg = None
        if "/" in s:
            s, bass_deg = s.split("/", 1)
        if ":" in s:
            root_s, qual = s.split(":", 1)
        else:
            root_s, qual = s, ""
        ext = ""
        m = re.fullmatch(r"([^()]*)(\((.*)\))?", qual)
        short = m.group(1)
        ext = m.group(3) or ""
        if short not in SHORTHAND:
            raise ValueError(f"unknown shorthand {short!r} in {label!r}")
        ivs = {degree_semitones(d) for d in SHORTHAND[short]} if not (short == "" and qual.startswith("(")) else set()
        for d in [x for x in ext.split(",") if x.strip()]:
            d = d.strip()
            if d.startswith("*"):
                ivs.discard(degree_semitones(d[1:]))
            else:
                ivs.add(degree_semitones(d))
        if short == "" and qual.startswith("("):
            ivs.add(0) if "1" in [x.strip() for x in ext.split(",")] else None
        root = note_pc(root_s)
        bass = (root + degree_semitones(bass_deg)) % 12 if bass_deg else root
        ivs.add(0) if not ivs else None
        c = Chord(label, root, frozenset((root + i) % 12 for i in ivs), bass, frozenset(ivs), short, "chord")
    _CACHE[label] = c
    return c


# ---------------------------------------------------------------- families and reductions

def family(c: Chord) -> str:
    """Coarse harmonic family by third / fifth content (relative to the root)."""
    if not c.is_chord:
        return c.kind
    i = c.intervals
    if 4 in i and 3 not in i:
        return "aug" if (8 in i and 7 not in i) else "maj"
    if 3 in i and 4 not in i:
        return "dim" if (6 in i and 7 not in i) else "min"
    if 3 in i and 4 in i:
        return "other"
    if i <= {0, 7}:
        return "power" if 7 in i else "single"
    if 2 in i or 5 in i:
        return "sus"
    return "other"


def triad_reduction(c: Chord) -> Optional[Tuple[int, str]]:
    """(root, family) -- drops sevenths, extensions and inversions."""
    return None if not c.is_chord else (c.root, family(c))


# ---------------------------------------------------------------- production vocabulary mapping

VOCAB = AX.VOCAB
K = VOCAB.K
SET_INDEX: Dict[FrozenSet[int], int] = {}
for _k in range(K):
    _q, _r = VOCAB.members[_k][0]
    SET_INDEX[frozenset((_r + i) % 12 for i in AX.QUALITIES[_q])] = _k
QUALITY_OF_INTERVALS = {frozenset(v): q for q, v in AX.QUALITIES.items()}
ROOTS_OF_SET = [sorted({r for _q, r in VOCAB.members[k]}) for k in range(K)]
QUAL_OF_SET = [VOCAB.members[k][0][0] for k in range(K)]


def frozen_quality(c: Chord) -> Optional[str]:
    """One of the 11 frozen qualities if the chord (ignoring inversion) IS that quality, else None."""
    return QUALITY_OF_INTERVALS.get(c.intervals) if c.is_chord else None


def vocab_index(c: Chord) -> Optional[int]:
    """Index of the chord's pitch-class set in the 112-set vocabulary (any interpretation), else None."""
    return SET_INDEX.get(c.pcs) if c.is_chord else None


def reference_vector(c: Chord) -> Optional[np.ndarray]:
    """Frozen Table B tiers (12,) for a chord whose quality is one of the 11 frozen qualities.
    Uses the annotated interpretation (quality, root), not the merged-set average. None = unsupported."""
    q = frozen_quality(c)
    if q is None:
        return None
    return AX._rotate(AX.TIER_VALUES[np.array(AX.TABLE_B[q])], c.root)


def reference_tiers(c: Chord) -> Optional[np.ndarray]:
    """Tier index (0..3) per pitch class for a supported chord."""
    q = frozen_quality(c)
    if q is None:
        return None
    t = np.zeros(12, int)
    t[(c.root + np.arange(12)) % 12] = np.array(AX.TABLE_B[q])
    return t


# reductions are used ONLY for the clearly-labelled secondary analysis "reduced reference"


def reduced_chord(c: Chord) -> Optional[Chord]:
    """Largest frozen-quality sub-chord (assumption, labelled 'reduced'); None if none sensible."""
    if not c.is_chord:
        return None
    if frozen_quality(c) is not None:
        return c
    # 1) the label's own base quality, if its intervals are all present (C:sus4(b7) -> sus4, G:7(#9) -> dom7)
    base = {"maj": "maj", "": "maj", "min": "min", "7": "dom7", "maj7": "maj7", "min7": "min7", "hdim7": "hdim7",
            "dim": "dim", "aug": "aug", "sus2": "sus2", "sus4": "sus4", "5": "power"}.get(c.shorthand)
    base = base or {"9": "dom7", "11": "dom7", "13": "dom7", "maj9": "maj7", "maj11": "maj7", "maj13": "maj7",
                    "min9": "min7", "min11": "min7", "min13": "min7", "maj6": "maj", "min6": "min", "dim7": "dim",
                    "minmaj7": "min"}.get(c.shorthand)
    if base is not None and frozenset(AX.QUALITIES[base]) <= c.intervals:
        s = frozenset(AX.QUALITIES[base])
        return Chord(c.label + "~" + base, c.root, frozenset((c.root + i) % 12 for i in s), c.bass, s, base, "chord")
    # 2) otherwise the largest frozen quality contained in the chord; try removing added tones from a parenthesised extension: keep the triad/7th part of the intervals
    best = None
    for q, ivs in AX.QUALITIES.items():
        s = frozenset(ivs)
        if s <= c.intervals and (best is None or len(s) > len(best[1])):
            best = (q, s)
    if best is None:
        return None
    q, s = best
    return Chord(c.label + "~" + q, c.root, frozenset((c.root + i) % 12 for i in s), c.bass, s, q, "chord")


# ---------------------------------------------------------------- compatibility of a weight vector

def compat_from_weights(W: np.ndarray) -> np.ndarray:
    """(n, K) chord weights -> (n, 12) expected tier, exactly as production (VOCAB.tiers)."""
    return np.nan_to_num(W) @ VOCAB.tiers


# ---------------------------------------------------------------- misc

def stable_hash01(key: str) -> float:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def dump(name: str, obj) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o), allow_nan=False))
    return p
