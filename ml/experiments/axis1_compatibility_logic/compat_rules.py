"""
Compatibility-rule variants for Axis 1 (experimental; not production).

A  : experiment 2's tier table, read from chord_model.TIERS (unchanged).
CST: an independent chord-scale-theory reading of every (quality, interval) cell, used to AUDIT A:
       - readings = every scale (7 church modes; harmonic/melodic-minor modes; whole-tone; whole-half
         diminished) that CONTAINS the chord's tones
       - in a reading: chord tone -> T1; scale tone -> T2 ("available tension") unless it is a semitone
         above a chord tone -> T3 ("avoid note"); non-scale tone -> T4, except blues licence -> T3
       - blues licence: b3, b5, b7 over major-third / no-third chords (b7 not over maj7); b5 over
         minor-third chords with a perfect fifth
       - sus4 convention: the major 3rd over sus4 is capped at T3 (it defeats the suspension)
     The CST range of a cell is [harshest reading, most generous reading].
B  : A with every cell OUTSIDE its CST range moved to the nearest bound (minimal, rule-based revision).
C  : B's point value plus an uncertainty band = the CST range (and, for merged pitch sets, the union over
     interpretations). Point and band are reported separately; nothing is averaged into one number.
D_key (exploratory): use the single CST reading implied by a KNOWN key (chord's diatonic position);
     falls back to B when the chord is not diatonic to the key.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "axis1_chord_compatibility"))
import chord_model as M  # noqa: E402  (experiment 2, read-only)

QUALS = list(M.QUALITIES)
TV = np.array(M.TIER_VALUES_LINEAR)              # index 0..3 -> 1, 2/3, 1/3, 0
TNAME = ["T1", "T2", "T3", "T4"]
IV_NAME = {0: "1", 1: "b9", 2: "9", 3: "b3/#9", 4: "3", 5: "4/11", 6: "#11/b5", 7: "5", 8: "#5/b13", 9: "6/13", 10: "b7", 11: "maj7"}
PCN = M.PC_NAMES

SCALES = {
    # church modes (diatonic to major / natural minor keys)
    "ionian": (0, 2, 4, 5, 7, 9, 11), "dorian": (0, 2, 3, 5, 7, 9, 10), "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11), "mixolydian": (0, 2, 4, 5, 7, 9, 10), "aeolian": (0, 2, 3, 5, 7, 8, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
    # minor-key (harmonic / melodic minor) modes used in common practice and jazz
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11), "phrygian_dominant": (0, 1, 4, 5, 7, 8, 10), "ionian_aug(HM3)": (0, 2, 4, 5, 8, 9, 11),
    "melodic_minor": (0, 2, 3, 5, 7, 9, 11), "lydian_aug(MM3)": (0, 2, 4, 6, 8, 9, 11), "lydian_dominant": (0, 2, 4, 6, 7, 9, 10),
    "locrian_nat2": (0, 2, 3, 5, 6, 8, 10), "altered": (0, 1, 3, 4, 6, 8, 10),
    # symmetric scales
    "whole_tone": (0, 2, 4, 6, 8, 10), "whole_half_dim": (0, 2, 3, 5, 6, 8, 9, 11),
}
FAMILY = {k: ("church" if i < 7 else ("minor_key" if i < 15 else "symmetric")) for i, k in enumerate(SCALES)}


def table_index(table: Dict) -> Dict[str, np.ndarray]:
    out = {}
    for q, tiers in table.items():
        v = np.full(12, -1)
        for t, mem in enumerate(tiers):
            for iv in mem:
                v[iv] = t
        assert (v >= 0).all()
        out[q] = v
    return out


def index_table(idx: Dict[str, np.ndarray]) -> Dict:
    return {q: tuple(tuple(int(i) for i in np.flatnonzero(v == t)) for t in range(4)) for q, v in idx.items()}


A_TABLE = dict(M.TIERS)
A_IDX = table_index(A_TABLE)


def blues_ok(q: str, iv: int) -> bool:
    ct = set(M.QUALITIES[q])
    if 3 in ct and 7 in ct:                       # minor third + perfect fifth: blue fifth only
        return iv == 6
    if 3 in ct:                                   # dim, hdim7: no blues licence
        return False
    if 8 in ct:                                   # augmented: no blues licence
        return False
    if q == "maj7":
        return iv in (3, 6)
    return iv in (3, 6, 10)                       # maj, dom7, power, sus2, sus4


def reading_tier(q: str, iv: int, scale) -> int:
    ct = set(M.QUALITIES[q])
    if iv in ct:
        return 0
    if iv in scale:
        t = 2 if ((iv - 1) % 12) in ct else 1
    else:
        t = 2 if blues_ok(q, iv) else 3
    if q == "sus4" and iv == 4:
        t = max(t, 2)
    return t


def readings(q: str) -> List[str]:
    """Scales that contain the chord and do not contradict one of its degrees:
    an altered fifth (b5 / #5 without a natural 5) excludes scales containing the natural 5, and a minor
    third excludes scales containing the major third (e.g. phrygian-dominant is not a reading of C+,
    the altered scale is not a reading of Cdim)."""
    ct = set(M.QUALITIES[q])
    out = []
    for n, sc in SCALES.items():
        s = set(sc)
        if not ct <= s:
            continue
        if (6 in ct or 8 in ct) and 7 not in ct and 7 in s:
            continue
        if 3 in ct and 4 in s:
            continue
        out.append(n)
    return out


def cst_cell(q: str, iv: int) -> Dict:
    rd = readings(q)
    per = {n: reading_tier(q, iv, SCALES[n]) for n in rd}
    best, worst = min(per.values()), max(per.values())
    church = {n: t for n, t in per.items() if FAMILY[n] == "church"}
    return {"readings": per, "best": best, "worst": worst,
            "church_best": min(church.values()) if church else None, "church_worst": max(church.values()) if church else None,
            "in_scale_of": [n for n in rd if iv in SCALES[n]], "blues": blues_ok(q, iv),
            "avoid_semitone_above_chord_tone": ((iv - 1) % 12) in set(M.QUALITIES[q]) and iv not in set(M.QUALITIES[q])}


def audit_cell(q: str, iv: int, e: int) -> Dict:
    c = cst_cell(q, iv)
    b, w = c["best"], c["worst"]
    if iv in M.QUALITIES[q]:
        cls, prop = "strongly defensible (chord tone)", e
    elif e > w:
        cls, prop = "questionable: harsher than every reading", w
    elif e < b:
        cls, prop = "questionable: more generous than every reading", b
    elif b == w:
        cls, prop = "strongly defensible", e
    else:
        cb, cw = c["church_best"], c["church_worst"]
        church_only_range = cb is not None and cb <= e <= cw and cb != cw
        cls = "context-dependent (chord function / mode)" if church_only_range else "style-dependent (minor-key, symmetric-scale or blues reading)"
        prop = e
    return {**c, "existing": e, "class": cls, "proposed": prop}


def build_B() -> Tuple[Dict[str, np.ndarray], List[Dict]]:
    idx = {q: v.copy() for q, v in A_IDX.items()}
    changes = []
    for q in QUALS:
        for iv in range(12):
            a = audit_cell(q, iv, int(A_IDX[q][iv]))
            if a["proposed"] != a["existing"]:
                idx[q][iv] = a["proposed"]
                changes.append({"quality": q, "interval": iv, "name": IV_NAME[iv], "from": TNAME[a["existing"]], "to": TNAME[a["proposed"]],
                                "class": a["class"], "readings": a["readings"]})
    return idx, changes


B_IDX, B_CHANGES = build_B()


def band_idx(q: str) -> Tuple[np.ndarray, np.ndarray]:
    """(most generous tier index, harshest tier index) per interval, from CST readings."""
    best = np.array([cst_cell(q, iv)["best"] for iv in range(12)])
    worst = np.array([cst_cell(q, iv)["worst"] for iv in range(12)])
    return best, worst


BAND = {q: band_idx(q) for q in QUALS}


def tier_vec(idx: Dict[str, np.ndarray], q: str, root: int) -> np.ndarray:
    v = np.zeros(12)
    v[(root + np.arange(12)) % 12] = TV[idx[q]]
    return v


def band_vec(q: str, root: int) -> Tuple[np.ndarray, np.ndarray]:
    best, worst = BAND[q]
    lo, hi = np.zeros(12), np.zeros(12)
    lo[(root + np.arange(12)) % 12] = TV[worst]
    hi[(root + np.arange(12)) % 12] = TV[best]
    return lo, hi


def vocab_matrices(vocab, idx) -> np.ndarray:
    """(K, 12) tier values for every merged pitch set: mean over its interpretations (experiment 2's rule)."""
    return np.array([np.mean([tier_vec(idx, q, r) for q, r in m], axis=0) for m in vocab.members])


def vocab_bands(vocab, idx) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """C: band = union over interpretations of CST bands; spread = max - min of interpretations' point values."""
    lo, hi, spread = [], [], []
    for m in vocab.members:
        pts = np.array([tier_vec(idx, q, r) for q, r in m])
        bl = np.array([band_vec(q, r)[0] for q, r in m])
        bh = np.array([band_vec(q, r)[1] for q, r in m])
        lo.append(bl.min(0))
        hi.append(bh.max(0))
        spread.append(pts.max(0) - pts.min(0))
    return np.array(lo), np.array(hi), np.array(spread)


def cst_range_ct(ct: set, iv: int) -> Tuple[int, int]:
    """CST (best, worst) tier index for an arbitrary chord interval set (used for unmodelled qualities, e.g. 6 chords)."""
    if iv in ct:
        return 0, 0
    if 3 in ct and 7 in ct:
        bl = iv == 6
    elif 3 in ct or 8 in ct:
        bl = False
    else:
        bl = iv in (3, 6, 10) if 11 not in ct else iv in (3, 6)
    ts = []
    for n, sc in SCALES.items():
        s = set(sc)
        if not ct <= s or ((6 in ct or 8 in ct) and 7 not in ct and 7 in s) or (3 in ct and 4 in s):
            continue
        t = (2 if ((iv - 1) % 12) in ct else 1) if iv in s else (2 if bl else 3)
        ts.append(t)
    return (min(ts), max(ts)) if ts else (3, 3)


# ------------------------------------------------------------------ D_key (exploratory, needs a known key)

KEY_SCALES = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}


def key_reading_tier(q: str, root: int, iv: int, tonic: int, mode: str) -> Optional[int]:
    """Tier under the reading implied by the key (None if the chord is not diatonic to it)."""
    sc = set((tonic + i) % 12 for i in KEY_SCALES[mode])
    if mode == "minor" and (root - tonic) % 12 == 7 and q in ("maj", "dom7"):
        sc = set((tonic + i) % 12 for i in SCALES["harmonic_minor"])
    ct = {(root + i) % 12 for i in M.QUALITIES[q]}
    if not ct <= sc:
        return None
    rel = tuple(sorted((p - root) % 12 for p in sc))
    return reading_tier(q, iv, rel)


def D_key_tier(q: str, root: int, iv: int, key: Optional[Tuple[int, str]]) -> int:
    if key is None:
        return int(B_IDX[q][iv])
    t = key_reading_tier(q, root, iv, key[0], key[1])
    return int(B_IDX[q][iv]) if t is None else t
