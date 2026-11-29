"""
POP909-CL -> per-note melody/chord table (protocol.md, "Data handling"). Read-only on the dataset.

Units: POP909 beats (480 ticks). Chord identity from the human CHORDS track (pitch-class set + bass).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for p in (HERE, EXP / "axis1_compatibility_logic", EXP / "axis1_chord_compatibility", EXP / "axis1_global_context"):
    sys.path.insert(0, str(p))
import pop909_io as IO  # noqa: E402
import compat_rules as CR  # noqa: E402
import chord_model as M  # noqa: E402

DATA = Path("/Users/simirvempali/Desktop/personal-projects/POP909-CL-Dataset")
REL = DATA / "POP909_processed"
VOC = M.build_vocabulary()
SET_INDEX = {s: k for k, s in enumerate(VOC.pitch_sets)}
ADJ_GAP = 0.5            # beats (= experiment 6's 0.30 s at 100 BPM)
MAJOR_DEG = {0: "I", 2: "ii", 4: "iii", 5: "IV", 7: "V", 9: "vi", 11: "vii"}
MINOR_DEG = {0: "i", 2: "ii", 3: "III", 5: "iv", 7: "v/V", 8: "VI", 10: "VII"}
OOV_NAMES = {(0, 3, 6, 9): "dim7", (0, 4, 7, 9): "maj6", (0, 3, 7, 9): "min6", (0, 2, 4, 7): "add9", (0, 2, 3, 7): "madd9", (0, 4, 8, 10): "aug7",
             (0, 3, 7, 11): "minmaj7", (0, 3): "dyad_m3", (0, 4): "dyad_M3", (0,): "single", (0, 2, 4, 7, 10): "9", (0, 5, 7, 10): "7sus4"}


def oov_name(pcs: frozenset, bass: int) -> str:
    for r in sorted(pcs, key=lambda x: (x != bass, x)):
        iv = tuple(sorted((p - r) % 12 for p in pcs))
        if iv in OOV_NAMES:
            return OOV_NAMES[iv]
    return "other:" + "-".join(str((p - bass) % 12) for p in sorted(pcs, key=lambda p: (p - bass) % 12))


def interpretation(pcs: frozenset, bass: int):
    cands = [(q, r) for q, iv in M.QUALITIES.items() for r in range(12) if frozenset((r + i) % 12 for i in iv) == pcs]
    if not cands:
        return None, None, False
    for q, r in cands:
        if r == bass:
            return q, r, len({r for _, r in cands}) > 1
    return cands[0][0], cands[0][1], True


def load_piece(pid: str) -> Dict:
    m = IO.read_midi(REL / f"{pid}.mid")
    tr = {t.name: t for t in m.tracks}
    B = IO.POP909_BEAT_TICKS
    # chord blocks
    by: Dict[int, List] = {}
    for on, off, p, v in tr["CHORDS"].notes:
        by.setdefault(on, []).append((off, p))
    starts = sorted(by)
    blocks = []
    for i, s in enumerate(starts):
        e = max(o for o, _ in by[s])
        if i + 1 < len(starts):
            e = min(e, starts[i + 1])
        pcs = frozenset(p % 12 for _, p in by[s])
        bass = min(by[s], key=lambda x: x[1])[1] % 12
        q, r, amb = interpretation(pcs, bass)
        blocks.append({"start": s / B, "end": e / B, "pcs": pcs, "bass": bass, "vidx": SET_INDEX.get(pcs, -1) if len(pcs) >= 2 else -1,
                       "q": q, "root": r, "root_ambiguous": amb, "oov": None if q else oov_name(pcs, bass)})
    # melody (monophonic)
    raw = sorted(tr["MELODY"].notes, key=lambda x: (x[0], -x[2]))
    mel, n_simul, n_trunc = [], 0, 0
    for on, off, p, v in raw:
        if mel and mel[-1][0] == on:
            n_simul += 1
            continue
        if mel and mel[-1][1] > on:
            mel[-1] = (mel[-1][0], on, mel[-1][2])
            n_trunc += 1
        mel.append((on, off, p))
    keys = m.keys or [(0, 0, 0)]
    tsigs = m.time_sigs or [(0, 4, 4)]
    return {"pid": pid, "ppq": m.ppq, "blocks": blocks, "mel": mel, "keys": keys, "tsigs": tsigs, "n_simul": n_simul, "n_trunc": n_trunc,
            "n_raw_melody": len(raw)}


def metric_position(tick: int, tsigs, ppq: int):
    t0, num, den = [x for x in tsigs if x[0] <= tick][-1] if any(x[0] <= tick for x in tsigs) else tsigs[0]
    beat_t = ppq * 4 // den
    bar_t = num * beat_t
    pos = (tick - t0) % bar_t
    downbeat = pos == 0
    strong = downbeat or (num % 2 == 0 and num >= 4 and pos == bar_t // 2) or (num == 6 and pos == 3 * beat_t)
    on_beat = pos % beat_t == 0
    return downbeat, strong, on_beat


def piece_table(P: Dict) -> Dict[str, np.ndarray]:
    B = IO.POP909_BEAT_TICKS
    bl = P["blocks"]
    bs = np.array([b["start"] for b in bl]) if bl else np.zeros(0)
    be = np.array([b["end"] for b in bl]) if bl else np.zeros(0)
    edges = np.unique(np.concatenate([bs, be])) if bl else np.zeros(0)
    mel = P["mel"]
    n = len(mel)
    on = np.array([x[0] for x in mel]) / B
    off = np.array([x[1] for x in mel]) / B
    midi = np.array([x[2] for x in mel])
    out = {k: [] for k in ("on", "off", "dur", "ioi", "midi", "mid_block", "dom_block", "dom_share", "covered", "crosses", "dist_change",
                           "downbeat", "strong", "on_beat", "key_tonic", "key_mode", "prev", "next")}
    for i in range(n):
        a, b = on[i], off[i]
        ov = []
        if bl:
            j0 = max(int(np.searchsorted(be, a, side="right")), 0)
            j = j0
            while j < len(bl) and bs[j] < b:
                o = min(b, be[j]) - max(a, bs[j])
                if o > 0:
                    ov.append((j, o))
                j += 1
        d = b - a
        cov = sum(o for _, o in ov) / d if d > 0 else 0.0
        dom = max(ov, key=lambda x: x[1])[0] if ov else -1
        mid = 0.5 * (a + b)
        mb = int(np.searchsorted(bs, mid, side="right") - 1) if bl else -1
        if mb >= 0 and not (bs[mb] <= mid < be[mb]):
            mb = -1
        out["on"].append(a)
        out["off"].append(b)
        out["dur"].append(d)
        out["ioi"].append(on[i + 1] - a if i + 1 < n else d)
        out["midi"].append(midi[i])
        out["mid_block"].append(mb)
        out["dom_block"].append(dom)
        out["dom_share"].append(max((o for _, o in ov), default=0.0) / d if d > 0 else 0.0)
        out["covered"].append(cov)
        out["crosses"].append(sum(1 for _, o in ov if o >= 0.25 * d) >= 2)
        out["dist_change"].append(float(np.min(np.abs(edges - a))) if edges.size else np.inf)
        db, st, ob = metric_position(mel[i][0], P["tsigs"], P["ppq"])
        out["downbeat"].append(db)
        out["strong"].append(st)
        out["on_beat"].append(ob)
        kk = [k for k in P["keys"] if k[0] <= mel[i][0]]
        k = kk[-1] if kk else P["keys"][0]
        out["key_tonic"].append(k[1])
        out["key_mode"].append(k[2])
        out["prev"].append(i - 1 if i > 0 and a - off[i - 1] <= ADJ_GAP + 1e-9 else -1)
        out["next"].append(i + 1 if i + 1 < n and on[i + 1] - b <= ADJ_GAP + 1e-9 else -1)
    T = {k: np.array(v) for k, v in out.items()}
    # chord attributes at the midpoint block (textbook) and dominant block (tiers)
    def attr(idx, key, default):
        return np.array([bl[j][key] if j >= 0 else default for j in idx], dtype=object)
    for tag, idx in (("mid", T["mid_block"]), ("dom", T["dom_block"])):
        T[f"{tag}_q"] = attr(idx, "q", None)
        T[f"{tag}_root"] = np.array([bl[j]["root"] if j >= 0 and bl[j]["root"] is not None else -1 for j in idx])
        T[f"{tag}_vidx"] = np.array([bl[j]["vidx"] if j >= 0 else -1 for j in idx])
        T[f"{tag}_pcs"] = np.array([[p in bl[j]["pcs"] for p in range(12)] if j >= 0 else [False] * 12 for j in idx], dtype=bool)
        T[f"{tag}_oov"] = attr(idx, "oov", None)
        T[f"{tag}_ambig"] = np.array([bool(bl[j]["root_ambiguous"]) if j >= 0 else False for j in idx])
    return T


def blocks_arrays(P: Dict) -> Dict[str, np.ndarray]:
    bl = P["blocks"]
    return {"start": np.array([b["start"] for b in bl]), "end": np.array([b["end"] for b in bl]), "vidx": np.array([b["vidx"] for b in bl]),
            "q": np.array([b["q"] or "" for b in bl]), "root": np.array([b["root"] if b["root"] is not None else -1 for b in bl]),
            "pcs": np.array([[p in b["pcs"] for p in range(12)] for b in bl], dtype=bool) if bl else np.zeros((0, 12), bool)}


def metadata() -> Dict[str, Dict]:
    return {r["piece_id"]: r for r in csv.DictReader((REL / "metadata.csv").open(encoding="utf-8"))}


def split() -> Dict:
    return json.loads((HERE / "split.json").read_text())
