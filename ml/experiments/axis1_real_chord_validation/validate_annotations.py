"""
Chord-annotation CSV format, Harte-style chord parser, and validator.

Format (one row per chord span; see annotation_template.csv and ANNOTATING.md):
    song_id, start_s, end_s, chord_label, uncertainty, source, annotator, segment_id,
    key, original_label, notes

  chord_label : Harte syntax, e.g. C, C:min, A:min7, G:7, F:maj7, D:sus4, E:5, Bb:hdim7, C:(3,5,9), C/E,
                plus convenience aliases add9, 7sus4, 6, min6, 9 ... ; N = no chord, X = unknown
  uncertainty : sure | unsure | unverified   (unverified = imported from a source nobody here has checked)
  key         : optional, e.g. G:major, A:minor, D:dorian (needed only for borrowed-chord analysis)

Usage:
    venv/bin/python -I ml/experiments/axis1_real_chord_validation/validate_annotations.py <file.csv> [...]
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[3]
MAIN = REPO / "data" / "main_data"
COLUMNS = ["song_id", "start_s", "end_s", "chord_label", "uncertainty", "source", "annotator", "segment_id", "key", "original_label", "notes"]
UNCERTAINTY = {"sure", "unsure", "unverified"}
NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
PC_NAME = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
DEG = {"1": 0, "2": 2, "3": 4, "4": 5, "5": 7, "6": 9, "7": 11, "9": 14, "11": 17, "13": 21}
SHORTHAND = {
    "maj": "1,3,5", "min": "1,b3,5", "dim": "1,b3,b5", "aug": "1,3,#5", "maj7": "1,3,5,7", "min7": "1,b3,5,b7", "7": "1,3,5,b7",
    "dim7": "1,b3,b5,bb7", "hdim7": "1,b3,b5,b7", "minmaj7": "1,b3,5,7", "maj6": "1,3,5,6", "min6": "1,b3,5,6", "9": "1,3,5,b7,9",
    "maj9": "1,3,5,7,9", "min9": "1,b3,5,b7,9", "11": "1,3,5,b7,9,11", "min11": "1,b3,5,b7,9,11", "13": "1,3,5,b7,9,11,13",
    "sus2": "1,2,5", "sus4": "1,4,5", "5": "1,5", "1": "1",
    # convenience aliases (not Harte shorthands)
    "6": "1,3,5,6", "add9": "1,3,5,9", "madd9": "1,b3,5,9", "7sus4": "1,4,5,b7", "m": "1,b3,5", "m7": "1,b3,5,b7", "": "1,3,5",
}
# our vocabulary's qualities as interval sets above the root (chord_model.QUALITIES)
VOCAB_QUALITY = {frozenset((0, 4, 7)): "maj", frozenset((0, 3, 7)): "min", frozenset((0, 3, 6)): "dim", frozenset((0, 4, 8)): "aug",
                 frozenset((0, 2, 7)): "sus2", frozenset((0, 5, 7)): "sus4", frozenset((0, 7)): "power", frozenset((0, 4, 7, 10)): "dom7",
                 frozenset((0, 4, 7, 11)): "maj7", frozenset((0, 3, 7, 10)): "min7", frozenset((0, 3, 6, 10)): "hdim7"}
MODES = {"major": (0, 2, 4, 5, 7, 9, 11), "ionian": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10), "aeolian": (0, 2, 3, 5, 7, 8, 10),
         "dorian": (0, 2, 3, 5, 7, 9, 10), "phrygian": (0, 1, 3, 5, 7, 8, 10), "lydian": (0, 2, 4, 6, 7, 9, 11), "mixolydian": (0, 2, 4, 5, 7, 9, 10),
         "locrian": (0, 1, 3, 5, 6, 8, 10), "harmonic_minor": (0, 2, 3, 5, 7, 8, 11)}


class ParsedChord(Tuple):
    pass


def parse_note(s: str) -> Tuple[int, str]:
    m = re.match(r"^([A-G])((?:#|b)*)", s)
    if not m:
        raise ValueError(f"bad root in {s!r}")
    pc = (NOTE_PC[m.group(1)] + m.group(2).count("#") - m.group(2).count("b")) % 12
    return pc, s[m.end():]


def parse_degree(d: str) -> int:
    m = re.match(r"^((?:#|b)*)(\d+)$", d.strip())
    if not m or m.group(2) not in DEG:
        raise ValueError(f"bad degree {d!r}")
    return (DEG[m.group(2)] + m.group(1).count("#") - m.group(1).count("b")) % 12


def parse_chord(label: str) -> Dict:
    """-> {kind: chord|N|X, root, pcs (frozenset), intervals (frozenset above root), quality (vocab name or None), name}"""
    lab = label.strip()
    if lab in ("N", "N.C.", "NC"):
        return {"kind": "N", "root": None, "pcs": frozenset(), "intervals": frozenset(), "quality": None, "name": "N"}
    if lab == "X":
        return {"kind": "X", "root": None, "pcs": frozenset(), "intervals": frozenset(), "quality": None, "name": "X"}
    root, rest = parse_note(lab)
    bass = None
    if "/" in rest:
        rest, b = rest.split("/", 1)
        bass = parse_degree(b)
    rest = rest[1:] if rest.startswith(":") else rest
    m = re.match(r"^([^()]*)(?:\(([^)]*)\))?$", rest)
    if not m:
        raise ValueError(f"bad chord {label!r}")
    sh, extra = m.group(1), m.group(2)
    if sh not in SHORTHAND:
        raise ValueError(f"unknown shorthand {sh!r} in {label!r}")
    iv = {parse_degree(d) for d in SHORTHAND[sh].split(",")} if (sh or extra is None) else {0}
    if sh == "" and extra is not None:
        iv = {0}
    if extra:
        for d in extra.split(","):
            d = d.strip()
            if d.startswith("*"):
                iv.discard(parse_degree(d[1:]))
            elif d:
                iv.add(parse_degree(d))
    if bass is not None:
        iv.add(bass)
    iv = frozenset(iv)
    q = VOCAB_QUALITY.get(iv)
    return {"kind": "chord", "root": root, "pcs": frozenset((root + i) % 12 for i in iv), "intervals": iv, "quality": q,
            "name": f"{PC_NAME[root]}:{q}" if q else f"{PC_NAME[root]}:({','.join(str(i) for i in sorted(iv))})"}


def parse_key(key: str) -> Optional[Tuple[int, str, FrozenSet[int]]]:
    if not key:
        return None
    root, rest = parse_note(key)
    mode = rest[1:] if rest.startswith(":") else (rest or "major")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    return root, mode, frozenset((root + i) % 12 for i in MODES[mode])


def song_duration(song: str) -> Optional[float]:
    p = MAIN / song / "metadata.json"
    if not p.exists():
        return None
    return float(json.loads(p.read_text())["duration_s"])


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        r = csv.DictReader(fh)
        missing = [c for c in COLUMNS if c not in (r.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        return [dict(x) for x in r]


def validate(path: Path) -> Tuple[List[Dict], List[str]]:
    """Returns (parsed rows, errors). Parsed rows carry float times and the parsed chord."""
    errors: List[str] = []
    rows = read_rows(path)
    out = []
    durs: Dict[str, Optional[float]] = {}
    for i, r in enumerate(rows, start=2):
        where = f"{path.name}:{i}"
        s = r["song_id"].strip()
        if s not in durs:
            durs[s] = song_duration(s)
        if durs[s] is None:
            errors.append(f"{where}: unknown song_id {s!r} (not in data/main_data)")
            continue
        try:
            a, b = float(r["start_s"]), float(r["end_s"])
        except ValueError:
            errors.append(f"{where}: non-numeric time")
            continue
        if not (0 <= a < b):
            errors.append(f"{where}: need 0 <= start < end (got {a}, {b})")
        if b > durs[s] + 1.0:
            errors.append(f"{where}: end {b:.2f} beyond song duration {durs[s]:.2f}")
        if r["uncertainty"].strip() not in UNCERTAINTY:
            errors.append(f"{where}: uncertainty must be one of {sorted(UNCERTAINTY)}")
        try:
            pc = parse_chord(r["chord_label"])
        except ValueError as e:
            errors.append(f"{where}: {e}")
            continue
        try:
            k = parse_key(r["key"].strip())
        except ValueError as e:
            errors.append(f"{where}: key: {e}")
            k = None
        out.append({**r, "song_id": s, "start": a, "end": b, "chord": pc, "key_parsed": k})
    groups: Dict[Tuple[str, str, str, str], List[Dict]] = {}
    for x in out:
        groups.setdefault((x["song_id"], x["source"], x["annotator"], x["segment_id"]), []).append(x)
    for g, xs in groups.items():
        xs.sort(key=lambda x: x["start"])
        for p, q in zip(xs, xs[1:]):
            if q["start"] < p["end"] - 1e-6:
                errors.append(f"overlap within {g}: {p['start']:.2f}-{p['end']:.2f} and {q['start']:.2f}-{q['end']:.2f}")
    return out, errors


def main(argv: List[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    bad = 0
    for a in argv:
        rows, errs = validate(Path(a))
        print(f"{a}: {len(rows)} rows parsed, {len(errs)} errors")
        for e in errs[:50]:
            print("  " + e)
        bad += len(errs)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
