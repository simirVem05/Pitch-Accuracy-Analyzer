"""
Synthetic songs with known harmony for the global-context experiment.

Layer S: rendered audio -> exact production CENS (experiment 2's synthetic_audio, imported).
Layer T: idealized harmonic-partial chroma per frame (no CENS smoothing).
Every song is a beat-aligned chord sequence; truth is the intended chord even where an
instance was deliberately degraded (dyad, 0 dB noise, foreign tone, bleed of the previous chord).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "axis1_chord_compatibility"))
import chord_model as M  # noqa: E402
import synthetic_audio as SA  # noqa: E402
import global_context_model as G  # noqa: E402

SET_INDEX = {s: k for k, s in enumerate(G.VOCAB.pitch_sets)}
MAJOR_DEGS = [(0, "maj"), (2, "min"), (4, "min"), (5, "maj"), (7, "maj"), (9, "min")]
MINOR_DEGS = [(0, "min"), (3, "maj"), (5, "min"), (7, "maj"), (8, "maj"), (10, "maj")]
# diatonic 7th variants (kept inside the scale used by the key prior)
SEVENTH = {"major": {0: "maj7", 5: "maj7", 7: "dom7", 2: "min7", 4: "min7", 9: "min7"},
           "minor": {0: "min7", 3: "maj7", 5: "min7", 7: "dom7", 8: "maj7", 10: "dom7"}}
BORROWED = {"major": [(10, "maj"), (5, "min"), (8, "maj"), (2, "maj"), (2, "dom7"), (3, "maj")],
            "minor": [(5, "maj"), (1, "maj")]}
NAMED = [("pop_I_V_vi_IV", "major", [(0, "maj"), (7, "maj"), (9, "min"), (5, "maj")], 2),
         ("jazz_ii_V_I_vi", "major", [(2, "min7"), (7, "dom7"), (0, "maj7"), (9, "min7")], 2),
         ("blues_12bar", "major", [(0, "dom7")] * 4 + [(5, "dom7")] * 2 + [(0, "dom7")] * 2 + [(7, "dom7"), (5, "dom7"), (0, "dom7"), (7, "dom7")], 4),
         ("andalusian", "minor", [(0, "min"), (10, "maj"), (8, "maj"), (7, "maj")], 2),
         ("mixolydian_I_bVII_IV_I", "major", [(0, "maj"), (10, "maj"), (5, "maj"), (0, "maj")], 2),
         ("dorian_i_IV", "minor", [(0, "min"), (5, "maj"), (0, "min"), (5, "maj")], 2)]
DEGRADATIONS = ("dyad", "noise", "foreign", "bleed")


@dataclass
class Inst:
    start: float
    end: float
    root: int
    quality: str          # "" for a noise instance
    key: int              # 0-11 major tonic, 12-23 minor tonic (section key)
    borrowed: bool = False
    degr: str = ""        # "", dyad, noise, foreign, bleed, noisebeat, drop:<pc>
    extra_pc: int = -1    # foreign pitch class

    @property
    def pcs(self) -> frozenset:
        return frozenset((self.root + i) % 12 for i in M.QUALITIES[self.quality]) if self.quality else frozenset()

    @property
    def set_idx(self) -> int:
        return SET_INDEX[self.pcs] if self.quality else -1

    @property
    def diatonic(self) -> bool:
        return bool(self.quality) and G.is_diatonic(self.set_idx, self.key)


@dataclass
class Song:
    name: str
    family: str
    tempo: float
    timbre: str
    insts: List[Inst]
    snr_db: float = 40.0
    meta: Dict = field(default_factory=dict)


def _key(tonic: int, mode: str) -> int:
    return tonic % 12 + (12 if mode == "minor" else 0)


def _chord(tonic: int, mode: str, deg: Tuple[int, str]) -> Tuple[int, str]:
    return (tonic + deg[0]) % 12, deg[1]


def _loop(rng, mode: str, seventh_p: float = 0.3) -> List[Tuple[int, str]]:
    degs = MAJOR_DEGS if mode == "major" else MINOR_DEGS
    out, last = [], None
    for j in range(4):
        while True:
            d = degs[0] if j == 0 else degs[int(rng.integers(len(degs)))]
            if d != last:
                break
        last = d
        q = SEVENTH[mode][d[0]] if rng.random() < seventh_p else d[1]
        out.append((d[0], q))
    return out


def _sequence(loops: Sequence[Tuple[List[Tuple[int, str]], int, str, Optional[set]]], beat: float, beats_each: int = 2) -> List[Inst]:
    """loops: (degree loop, tonic, mode, borrowed slot indices)."""
    insts, t = [], 0.0
    for degs, tonic, mode, bset in loops:
        for j, d in enumerate(degs):
            r, q = _chord(tonic, mode, d)
            insts.append(Inst(t, t + beats_each * beat, r, q, _key(tonic, mode), borrowed=bool(bset and j in bset)))
            t += beats_each * beat
    return insts


def _inject(insts: List[Inst], rng, share: float = 0.25) -> None:
    cand = [i for i, x in enumerate(insts) if x.quality and not x.degr]
    n = int(round(share * len(cand)))
    pick = sorted(rng.choice(cand, size=n, replace=False)) if n else []
    for c, i in enumerate(pick):
        d = DEGRADATIONS[c % 4]
        x = insts[i]
        if d == "dyad" and x.quality == "power":
            d = "noise"
        if d == "bleed" and (i == 0 or not insts[i - 1].quality):
            d = "dyad" if x.quality != "power" else "noise"
        x.degr = d
        if d == "foreign":
            x.extra_pc = int(rng.choice([p for p in range(12) if p not in x.pcs]))


def _dyad_pcs(x: Inst) -> List[int]:
    iv = list(M.QUALITIES[x.quality])
    if x.degr.startswith("drop:"):
        drop = int(x.degr.split(":")[1])
        return sorted(p for p in x.pcs if p != drop)
    if x.quality in ("dom7", "maj7", "min7"):
        rm = 7
    elif 3 in iv or 4 in iv:
        rm = 3 if 3 in iv else 4
    else:
        rm = 7
    return sorted((x.root + i) % 12 for i in iv if i != rm)


def sounding(x: Inst, prev: Optional[Inst]) -> Tuple[Dict[int, float], Optional[Dict[int, float]]]:
    """(main pcs with amplitude, bleed pcs at 0.6 or None)."""
    if x.degr == "dyad" or x.degr.startswith("drop:"):
        main = {p: 1.0 for p in _dyad_pcs(x)}
    else:
        main = {p: 1.0 for p in x.pcs}
    if x.degr == "foreign":
        main[x.extra_pc] = 1.0
    bleed = {p: 0.6 for p in prev.pcs} if (x.degr == "bleed" and prev is not None and prev.quality) else None
    return main, bleed


# ------------------------------------------------------------------ families


def family_songs(family: str, n: int, seed: int) -> List[Song]:
    rng = np.random.default_rng(seed)
    songs = []
    for s in range(n):
        tempo = float(rng.uniform(90, 130))
        beat = 60.0 / tempo
        timbre = str(rng.choice(list(SA.TIMBRES)))
        tonic = int(rng.integers(12))
        mode = "major" if rng.random() < 0.6 else "minor"
        meta: Dict = {"tonic": tonic, "mode": mode}
        snr = 40.0
        if family in ("F1", "F2", "F2o", "F5"):
            A, B = _loop(rng, mode), _loop(rng, mode)
            bslot = None
            if family == "F2":
                bdeg = BORROWED[mode][int(rng.integers(len(BORROWED[mode])))]
                slot = int(rng.integers(1, 4))
                A = list(A)
                A[slot] = bdeg
                bslot = {slot}
                meta["borrowed"] = bdeg
            loops = [(A, tonic, mode, bslot)] * 4 + [(B, tonic, mode, None)] * 4 + [(A, tonic, mode, bslot)] * 2
            if family == "F2o":
                bdeg = BORROWED[mode][int(rng.integers(len(BORROWED[mode])))]
                slot = int(rng.integers(1, 4))
                last = list(A)
                last[slot] = bdeg
                loops[-1] = (last, tonic, mode, {slot})
                meta["borrowed_once"] = bdeg
            insts = _sequence(loops, beat)
            if family == "F5":
                snr = 10.0
                cand = list(range(len(insts)))
                for i in rng.choice(cand, size=int(round(0.1 * len(insts))), replace=False):
                    insts[i] = Inst(insts[i].start, insts[i].end, 0, "", insts[i].key, degr="noisebeat")
        elif family == "F3":
            A = _loop(rng, mode)
            shift = int(rng.choice([1, 2, 3, 5]))
            meta["shift"] = shift
            insts = _sequence([(A, tonic, mode, None)] * 4 + [(A, tonic + shift, mode, None)] * 4, beat)
        elif family == "F4":
            name, mode, prog, be = NAMED[s % len(NAMED)]
            meta.update({"progression": name, "mode": mode})
            reps = int(np.ceil(64 / (len(prog) * be)))
            if name == "blues_12bar":
                reps = 2
            insts = _sequence([(prog, tonic, mode, None)] * reps, beat, beats_each=be)
            scale = G.SCALES[_key(tonic, mode)]
            for x in insts:
                x.borrowed = not all(scale[p] for p in x.pcs)
        else:
            raise ValueError(family)
        _inject(insts, rng)
        songs.append(Song(f"{family}_{s:02d}", family, tempo, timbre, insts, snr, meta))
    return songs


def explicit_cases() -> List[Song]:
    out = []
    beat = 0.5                                     # 120 BPM
    C, Am, F, G_, Bb, Fm, Em = (0, "maj"), (9, "min"), (5, "maj"), (7, "maj"), (10, "maj"), (5, "min"), (4, "min")

    def seq(chords, key, beats_each=2, t0=0.0):
        insts, t = [], t0
        for r, q in chords:
            insts.append(Inst(t, t + beats_each * beat, r, q, key))
            t += beats_each * beat
        return insts

    loop = [C, Am, F, G_]
    # G1 recurring bVII
    out.append(Song("G1_recurring_bVII", "G", 120.0, "soft", seq([C, Am, Bb, F] * 8, 0)))
    for x in out[-1].insts:
        x.borrowed = x.root == 10
    # G2 single Fm
    ins = seq(loop * 8, 0)
    ins[4 * 7 + 2] = Inst(ins[30].start, ins[30].end, 5, "min", 0, borrowed=True)
    out.append(Song("G2_single_Fm", "G", 120.0, "soft", ins))
    # G3 F as {A, C} at loop 5
    ins = seq(loop * 8, 0)
    ins[4 * 4 + 2].degr = "drop:5"
    out.append(Song("G3_F_as_AC_dyad", "G", 120.0, "soft", ins, meta={"target": 4 * 4 + 2}))
    # G4 C as {C, G} at loop 5
    ins = seq(loop * 8, 0)
    ins[4 * 4].degr = "drop:4"
    out.append(Song("G4_C_as_CG_dyad", "G", 120.0, "soft", ins, meta={"target": 4 * 4}))
    # G5 C loop x4 then D loop x4; F#m in loop 7 as {A, C#}
    l1 = [C, Em, F, G_]
    l2 = [((r + 2) % 12, q) for r, q in l1]
    ins = seq(l1 * 4, 0) + seq(l2 * 4, 2, t0=16 * 2 * beat)
    tgt = 16 + 4 * 2 + 1
    ins[tgt].degr = "drop:6"
    out.append(Song("G5_modulation_Fsm_dyad", "G", 120.0, "soft", ins, meta={"target": tgt}))
    # G6 noise beat pair inside C major
    ins = seq(loop * 8, 0)
    ins[4 * 4 + 1] = Inst(ins[17].start, ins[17].end, 0, "", 0, degr="noisebeat")
    out.append(Song("G6_noise_beats", "G", 120.0, "soft", ins, meta={"target": 17}))
    # G7 12-bar blues in C, two choruses
    prog = [(0, "dom7")] * 4 + [(5, "dom7")] * 2 + [(0, "dom7")] * 2 + [(7, "dom7"), (5, "dom7"), (0, "dom7"), (7, "dom7")]
    ins = seq(prog * 2, 0, beats_each=4)
    for x in ins:
        x.borrowed = x.root in (0, 5)
    out.append(Song("G7_blues_C", "G", 120.0, "soft", ins))
    return out


# ------------------------------------------------------------------ rendering


def render(song: Song, layer: str, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (cens (12, nf), frame times, beat times)."""
    rng = np.random.default_rng(seed)
    beat = 60.0 / song.tempo
    total = song.insts[-1].end
    beats = np.arange(0.0, total + 1e-9, beat)
    if layer == "T":
        nf = int(np.ceil(total / M.HOP_S)) + 1
        t = SA.frame_times(nf)
        X = np.zeros((12, nf))
        for i, x in enumerate(song.insts):
            mk = (t >= x.start - 1e-9) & (t < x.end - 1e-9)
            m = int(mk.sum())
            if not m:
                continue
            if x.degr == "noisebeat":
                X[:, mk] = rng.random((12, m)) + 1.0
                continue
            main, bleed = sounding(x, song.insts[i - 1] if i else None)
            v = sum(a * M.harmonic_chroma([p]) for p, a in main.items())
            v = v / np.linalg.norm(v)
            if bleed:
                b = sum(a * M.harmonic_chroma([p]) for p, a in bleed.items())
                v = v + 0.6 * b / np.linalg.norm(b)
            cols = np.repeat(v[:, None], m, axis=1)
            if x.degr == "noise":
                u = rng.random((12, m))
                cols = cols + np.linalg.norm(cols, axis=0) * u / np.linalg.norm(u, axis=0)
            X[:, mk] = cols
        if song.snr_db < 30:
            u = rng.random(X.shape)
            X = X + 10 ** (-song.snr_db / 20) * np.linalg.norm(X, axis=0) * u / np.linalg.norm(u, axis=0)
        X /= np.clip(np.linalg.norm(X, axis=0, keepdims=True), 1e-12, None)
        return X, t, beats
    parts = []
    for i, x in enumerate(song.insts):
        d = x.end - x.start
        n = int(round(d * SA.SR))
        if x.degr == "noisebeat":
            parts.append(SA.white(n, rng) * 0.1)
            continue
        main, bleed = sounding(x, song.insts[i - 1] if i else None)
        y = SA.chord_audio(SA.voicing(sorted(main), rng), d, song.timbre, rng)
        if bleed:
            y = y + 0.6 * SA.chord_audio(SA.voicing(sorted(bleed), rng), d, song.timbre, rng)
        if x.degr == "noise":
            y = SA.add_noise(y, 0.0, rng)
        parts.append(y[:n] if len(y) >= n else np.pad(y, (0, n - len(y))))
    y = SA.add_noise(np.concatenate(parts), song.snr_db, rng)
    X = SA.production_cens(y)
    return X, SA.frame_times(X.shape[1]), beats


def segment_truth(song: Song, edges: np.ndarray) -> Dict[str, np.ndarray]:
    mid = 0.5 * (edges[:-1] + edges[1:])
    starts = np.array([x.start for x in song.insts])
    idx = np.clip(np.searchsorted(starts, mid, side="right") - 1, 0, len(song.insts) - 1)
    inside = mid < song.insts[-1].end
    X = [song.insts[i] for i in idx]
    return {"inst": np.where(inside, idx, -1),
            "set": np.array([x.set_idx if ok else -2 for x, ok in zip(X, inside)]),
            "degr": np.array([x.degr if ok else "pad" for x, ok in zip(X, inside)], dtype=object),
            "key": np.array([x.key for x in X]),
            "diatonic": np.array([x.diatonic for x in X]),
            "borrowed": np.array([x.borrowed for x in X])}
