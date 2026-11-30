#!/usr/bin/env python3
"""
POP909-CL -> per-beat research cache (Git-ignored). Reference = human CHORDS track (pitch set + bass, root by the
frozen-quality interpretation, preferring the bass). Inputs never include MELODY or CHORDS:
  sym_piano      per-beat pitch-class durations of PIANO notes (beats)
  sym_both       PIANO + BRIDGE
  sym_bass       per-beat duration of the lowest sounding pitch class (1/8-beat steps), PIANO + BRIDGE
  aud_cens       (audio subset) PIANO + BRIDGE rendered with the project's additive piano (scripts/synthetic_axis1_audio
                 .piano_tone), production tuning estimate + corrected CENS (harmony._cens), beat-segment means
Sustain pedal is not applied (note durations as written). One POP909 beat = 480 ticks = 0.6 s.
Audio subset: sha256('axis1cir:pop:'+pid) < 0.15 within dev and within holdout (deterministic).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
import common as C  # noqa: E402

sys.path.insert(0, str(C.REPO / "ml/experiments/axis1_pop909_compatibility"))
sys.path.insert(0, str(C.REPO / "scripts"))
import pop909_extract as X  # noqa: E402
import pop909_io as IO  # noqa: E402

X.REL = C.POP909                                          # dataset moved under Research-PAL; module file untouched
OUT = C.ARCHIVE / "pop909"
DEG = {0: "1", 1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4", 6: "b5", 7: "5", 8: "b6", 9: "6", 10: "b7", 11: "7"}
HARTE = {"maj": "maj", "min": "min", "dim": "dim", "aug": "aug", "sus2": "sus2", "sus4": "sus4", "power": "5",
         "dom7": "7", "maj7": "maj7", "min7": "min7", "hdim7": "hdim7"}


def block_label(b) -> str:
    if len(b["pcs"]) == 0:
        return "N"
    if b["q"]:
        r = b["root"]
        lab = f"{C.PC[r]}:{HARTE[b['q']]}"
    else:
        r = b["bass"]
        lab = f"{C.PC[r]}:(" + ",".join(DEG[(p - r) % 12] for p in sorted(b["pcs"], key=lambda p: (p - r) % 12)) + ")"
    if b["bass"] != r:
        lab += "/" + DEG[(b["bass"] - r) % 12]
    return lab


def pc_durations(notes, n_beats, B=IO.POP909_BEAT_TICKS):
    V = np.zeros((n_beats, 12))
    for on, off, p, v in notes:
        a, b = on / B, off / B
        for k in range(int(a), min(int(np.ceil(b)), n_beats)):
            o = min(b, k + 1) - max(a, k)
            if o > 0:
                V[k, p % 12] += o
    return V


def lowest_pc(notes, n_beats, B=IO.POP909_BEAT_TICKS, steps=8):
    Bv = np.zeros((n_beats, 12))
    grid = (np.arange(n_beats * steps) + 0.5) / steps
    lo = np.full(grid.size, 999)
    for on, off, p, v in notes:
        a, b = on / B, off / B
        i0, i1 = np.searchsorted(grid, a), np.searchsorted(grid, b)
        lo[i0:i1] = np.minimum(lo[i0:i1], p)
    for i, p in enumerate(lo):
        if p < 999:
            Bv[i // steps, p % 12] += 1.0 / steps
    return Bv


def render(notes, n_beats, rng):
    import synthetic_axis1_audio as S
    sr = S.SR
    y = np.zeros(int((n_beats * 0.6 + 2) * sr))
    for on, off, p, v in notes:
        t0, d = on / IO.POP909_BEAT_TICKS * 0.6, max(0.05, (off - on) / IO.POP909_BEAT_TICKS * 0.6)
        x = S.piano_tone(440 * 2 ** ((p - 69) / 12), d, rng) * (v / 127)
        i = int(t0 * sr)
        y[i:i + x.size] += x[: max(0, y.size - i)]
    return (y / max(1e-9, np.abs(y).max()) * 0.5).astype(np.float32), sr


def main():
    import harmony
    OUT.mkdir(parents=True, exist_ok=True)
    split = json.load(open(C.REPO / "ml/experiments/axis1_pop909_compatibility/split.json"))
    pids = [(p, "dev") for p in split["dev"]] + [(p, "holdout") for p in split["holdout"]] if isinstance(split["dev"], list) else None
    if pids is None:
        meta = X.metadata()
        sp = X.split()
        pids = [(p, "dev") for p in sp["dev"]] + [(p, "holdout") for p in sp["holdout"]]
    manifest = {}
    for i, (pid, sp) in enumerate(pids):
        P = X.load_piece(pid)
        m = IO.read_midi(C.POP909 / f"{pid}.mid")
        tr = {t.name: t for t in m.tracks}
        end = max(b["end"] for b in P["blocks"])
        n = int(np.ceil(end))
        labels = []
        for k in range(n):
            cover = {}
            for b in P["blocks"]:
                o = min(k + 1, b["end"]) - max(k, b["start"])
                if o > 0:
                    lab = block_label(b)
                    cover[lab] = cover.get(lab, 0) + o
            labels.append(max(cover, key=cover.get) if cover else "N")
            purity = None
        pur = np.array([max([min(k + 1, b["end"]) - max(k, b["start"]) for b in P["blocks"]] + [0]) for k in range(n)])
        piano, bridge = tr["PIANO"].notes, tr["BRIDGE"].notes
        rec = {"sym_piano": pc_durations(piano, n), "sym_both": pc_durations(piano + bridge, n),
               "sym_bass": lowest_pc(piano + bridge, n), "ref": np.array(labels), "purity": pur,
               "key_tonic": np.array([k[1] for k in P["keys"]][:1] or [-1])}
        audio = C.stable_hash01("axis1cir:pop:" + pid) < 0.15
        if audio:
            y, sr = render(piano + bridge, n, np.random.default_rng(int(pid)))
            y22 = harmony._resample(y, sr)
            tun = harmony.estimate_tuning_semitones(y22, harmony.CHROMA_SR)
            sal = harmony._cens(y22, tun)
            ft = np.arange(sal.shape[1]) * harmony.CHROMA_HOP / harmony.CHROMA_SR
            edges = np.arange(n + 1) * 0.6
            rec["aud_cens"] = C.AX.segment_mean_chroma(sal, ft, edges)
            rec["aud_tuning_cents"] = np.array(tun * 100)
        np.savez_compressed(OUT / f"{pid}.npz", **rec)
        manifest[pid] = {"split": sp, "n_beats": n, "audio": bool(audio)}
        if i % 50 == 0:
            print(i, pid, n, audio, flush=True)
    json.dump(manifest, open(OUT / "manifest.json", "w"), indent=1)
    print("pieces", len(manifest), "audio", sum(v["audio"] for v in manifest.values()))


if __name__ == "__main__":
    main()
