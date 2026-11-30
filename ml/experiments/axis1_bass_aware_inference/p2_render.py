#!/usr/bin/env python3
"""
P2: POP909 audio with a bass stem (new renders; pieces never rendered in the previous investigation).

Per piece (first 120 s): PIANO + BRIDGE with the project's additive piano; a SYNTHESIZED BASS LINE derived from the
lowest accompaniment pitch (runs of the lowest sounding note, moved into bass register) -- a constructed bass part, not a
real bass-guitar stem; drums on the 0.6 s POP909 beat; and the MELODY track sung by the project's synthetic voice (it is
in the mix only so that Demucs sees vocal leakage; it is never an input). Mixed and separated with real Demucs.
Ground truth: CHORDS-track labels (time), the rendered bass notes.
Split: 24 previous-dev pieces -> dev, 24 previous-holdout pieces -> eval (deterministic hash among non-rendered pieces).
"""
from __future__ import annotations

import json
import random
import sys

import numpy as np

import cb
from bass_suite import bass_synth

C = cb.C
sys.dont_write_bytecode = True
sys.path.insert(0, str(cb.REPO / "ml/experiments/axis1_pop909_compatibility"))
sys.path.insert(0, str(cb.PREV))
import synthetic_axis1_audio as S  # noqa: E402

OUT = cb.ARCHIVE / "p2"
LIMIT_S = 120.0
BEAT = 0.6


def choose():
    man = json.load(open(C.ARCHIVE / "pop909/manifest.json"))
    pick = {}
    for sp, new in (("dev", "dev"), ("holdout", "eval")):
        cand = sorted((p for p, m in man.items() if m["split"] == sp and not m["audio"]), key=lambda p: C.stable_hash01("p2:" + p))
        for p in cand[:24]:
            pick[p] = new
    return pick


def main():
    import soundfile as sf
    import torch
    import pop909_extract as X
    import pop909_io as IO
    import pop909_prep as PP
    from separation import separate
    X.REL = C.POP909
    OUT.mkdir(parents=True, exist_ok=True)
    SR = S.SR
    for pid, split in sorted(choose().items()):
        d = OUT / pid
        if (d / "ground_truth.json").exists():
            continue
        d.mkdir(exist_ok=True)
        rng = np.random.default_rng(int(pid))
        P = X.load_piece(pid)
        m = IO.read_midi(C.POP909 / f"{pid}.mid")
        tr = {t.name: t for t in m.tracks}
        B = IO.POP909_BEAT_TICKS
        n_beats = int(min(LIMIT_S / BEAT, max(b["end"] for b in P["blocks"])))
        n = int((n_beats * BEAT + 1.5) * SR)
        other, bass, drums, vocals = (np.zeros(n) for _ in range(4))
        acc = [x for x in tr["PIANO"].notes + tr["BRIDGE"].notes if x[0] / B < n_beats]
        for on, off, p, v in acc:
            S.add(other, S.piano_tone(S.midi_hz(p), max(0.05, (off - on) / B * BEAT), rng) * (v / 127), on / B * BEAT, 0.5)
        # bass line from runs of the lowest sounding accompaniment pitch (1/8-beat grid)
        steps = 8
        grid = (np.arange(n_beats * steps) + 0.5) / steps
        lo = np.full(grid.size, 999)
        for on, off, p, v in acc:
            lo[np.searchsorted(grid, on / B):np.searchsorted(grid, off / B)] = np.minimum(lo[np.searchsorted(grid, on / B):np.searchsorted(grid, off / B)], p)
        runs = []
        for i, p in enumerate(lo):
            if runs and runs[-1][0] == p and runs[-1][2] == i:
                runs[-1][2] = i + 1
            else:
                runs.append([p, i, i + 1])
        timbre = ["electric", "upright", "bright", "sub"][int(C.stable_hash01("tim:" + pid) * 4)]
        notes = []
        for p, a, b in runs:
            if p >= 999 or (b - a) < 2:
                continue
            mb = (24 if timbre == "sub" else 33) + (p % 12 - (24 if timbre == "sub" else 33)) % 12
            t0, dur = a / steps * BEAT, (b - a) / steps * BEAT
            S.add(bass, bass_synth(S.midi_hz(mb), dur * 0.95, timbre, rng), t0, 1.0)
            notes.append({"onset_s": float(t0), "offset_s": float(t0 + dur * 0.95), "midi": int(mb), "f0_hz": float(S.midi_hz(mb)), "pc": int(mb % 12), "role": "lowest_accompaniment"})
        for k in range(n_beats):
            pos = k % 4
            if pos in (0, 2):
                S.add(drums, S.kick(rng), k * BEAT, 1.0)
            if pos in (1, 3):
                S.add(drums, S.snare(rng), k * BEAT, 0.8)
            S.add(drums, S.hat(rng), k * BEAT, 1.0); S.add(drums, S.hat(rng), (k + 0.5) * BEAT, 0.7)
        for i, (on, off, p, v) in enumerate(sorted(tr["MELODY"].notes)):
            if on / B >= n_beats:
                continue
            dur = max(0.08, (off - on) / B * BEAT)
            y, _ = S.vocal_note(S.midi_hz(p), dur, "aeoiu"[i % 5], rng, vibrato=dur >= 0.45)
            S.add(vocals, y, on / B * BEAT, 1.0)
        rms = lambda x: float(np.sqrt(np.mean(x[np.abs(x) > 1e-9] ** 2))) if np.any(x) else 1.0  # noqa: E731
        vocals *= 0.10 / rms(vocals); other *= 0.07 / rms(other); bass *= 0.05 / rms(bass); drums *= 0.06 / rms(drums)
        stems = {k: (v * 0.45).astype(np.float32) for k, v in (("vocals", vocals), ("other", other), ("bass", bass), ("drums", drums))}
        mix = sum(stems.values()).astype(np.float32)
        for k, v in stems.items():
            sf.write(str(d / f"{k}.wav"), v, SR, subtype="FLOAT")
        sf.write(str(d / "full_mix.wav"), mix, SR, subtype="FLOAT")
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        st = separate(str(d / "full_mix.wav"))
        dd = d / "demucs"; dd.mkdir(exist_ok=True)
        for k, v in (("vocals", st.vocals), ("other", st.other), ("bass", st.bass), ("drums", st.percussive)):
            sf.write(str(dd / f"{k}.wav"), v, st.sample_rate, subtype="FLOAT")
        chords = [{"start_s": b["start"] * BEAT, "end_s": min(b["end"], n_beats) * BEAT, "label": PP.block_label(b)}
                  for b in P["blocks"] if b["start"] < n_beats]
        json.dump({"pid": pid, "split": split, "timbre": timbre, "duration_s": n / SR, "beat_s": BEAT, "chords": chords,
                   "bass_notes": notes}, open(d / "ground_truth.json", "w"), indent=1)
        print(pid, split, timbre, len(notes), flush=True)


if __name__ == "__main__":
    main()
