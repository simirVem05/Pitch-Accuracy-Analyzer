#!/usr/bin/env python3
"""
Controlled bass suite (original synthetic recordings): 20 conditions x 2 variants (1 = dev, 2 = eval).

Each recording: chords in `other` voiced WITHOUT a doubled low root (upper structure only, so inversions are
ambiguous from the chroma alone), an explicit bass line with labelled roles (root / third / fifth / seventh /
passing / pedal / anticipation), drums, and a chord-tone vocal melody (full mix only). Ground truth: chord segments
(root, quality, annotated bass), bass note events (onset, offset, MIDI, f0, role). Stems are saved clean; the full mix
is separated with real Demucs (htdemucs, seeded).

  python bass_suite.py render      # writes data/experiment_archives/axis1_bass_aware_inference/suite/<case>/
"""
from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

import cb

C = cb.C
import synthetic_axis1_audio as S  # noqa: E402

SR = S.SR
OUT = cb.ARCHIVE / "suite"
Q = cb.AX.QUALITIES


@dataclass
class Spec:
    cid: str
    condition: str
    variant: int
    tempo: float
    chords: List[Tuple[float, float, int, str]]                 # (start beat, dur beats, root, quality)
    bass: List[Tuple[float, float, int, str]] = field(default_factory=list)   # (start beat, dur, midi, role)
    bass_timbre: str = "electric"
    bass_gain_db: float = 0.0
    tuning_cents: float = 0.0
    vocal: str = "normal"               # normal | low_loud (contamination)
    piano_doubles_bass: bool = False
    seed: int = 0


def bass_synth(f, dur, timbre, rng):
    n = int((dur + 0.12) * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    if timbre == "sub":
        y = np.sin(2 * np.pi * f * t) + 0.08 * np.sin(4 * np.pi * f * t)
        env = np.exp(-t * 0.6)
    elif timbre == "bright":
        for k in range(1, 16):
            if k * f > 6000:
                break
            y += (k ** -0.6) * np.exp(-t * (0.8 + 0.25 * k)) * np.sin(2 * np.pi * k * f * t + rng.uniform(0, 2 * np.pi))
        env = np.ones(n)
    elif timbre == "upright":
        for k in range(1, 10):
            y += (k ** -1.2) * np.exp(-t * (2.5 + 1.2 * k)) * np.sin(2 * np.pi * k * f * t + rng.uniform(0, 2 * np.pi))
        y[: int(0.02 * SR)] += 0.3 * rng.standard_normal(int(0.02 * SR)) * np.linspace(1, 0, int(0.02 * SR))
        env = np.ones(n)
    else:  # electric: the project's existing bass tone
        return S.bass_tone(f, dur, rng)
    off = int(dur * SR)
    env = env.copy()
    env[off:] *= np.exp(-(t[off:] - dur) / 0.04)
    a = int(0.005 * SR)
    env[:a] *= np.linspace(0, 1, a)
    return y * env


def upper_voicing(root, q):
    return sorted(55 + (((root + iv) % 12 - 55) % 12) for iv in Q[q])


def bass_midi(pc, low=36):
    """bass register MIDI for a pitch class: E1(28)..D#2 for 'sub' style handled by caller; default C2..B2"""
    return low + (pc - low) % 12


def roles_for(chords, mode, tempo_beats=1.0):
    """Build bass lines. mode: root2 | root4 | third | fifth | seventh_inv | walking | chromatic | pedal | sync | antic | absent"""
    out = []
    for i, (b, d, r, q) in enumerate(chords):
        tones = [(r + iv) % 12 for iv in Q[q]]
        nxt = chords[(i + 1) % len(chords)][2]
        if mode in ("root2", "root4"):
            step = 2.0 if mode == "root2" else d
            x = b
            while x < b + d - 1e-9:
                out.append((x, min(step, b + d - x) * 0.92, bass_midi(r), "root")); x += step
        elif mode == "third":
            out.append((b, d * 0.95, bass_midi(tones[1]), "third"))
        elif mode == "fifth":
            out.append((b, d * 0.95, bass_midi(tones[2]), "fifth"))
        elif mode == "seventh_inv":
            role, pc = [("seventh", tones[3]), ("third", tones[1]), ("fifth", tones[2]), ("root", r)][i % 4]
            out.append((b, d * 0.95, bass_midi(pc), role))
        elif mode == "walking":
            seq = [(r, "root"), (tones[1], "third"), (tones[2], "fifth"), ((nxt - 1) % 12, "passing")]
            for k in range(int(d)):
                pc, role = seq[k % 4]
                out.append((b + k, 0.9, bass_midi(pc), role))
        elif mode == "chromatic":
            out.append((b, d - 1.0, bass_midi(r), "root"))
            up = (nxt - r) % 12 <= 6
            for k, x in enumerate((b + d - 1.0, b + d - 0.5)):
                pc = (nxt + ((-2 + k) if up else (2 - k))) % 12
                out.append((x, 0.45, bass_midi(pc), "passing"))
        elif mode == "pedal":
            out.append((b, d * 0.98, bass_midi(chords[0][2]), "pedal" if r != chords[0][2] else "root"))
        elif mode == "sync":
            for x in (b, b + 1.5, b + 2.5):
                if x < b + d:
                    out.append((x, 0.45 if x > b else 1.2, bass_midi(r), "root"))
        elif mode == "antic":
            out.append((b + (0.0 if i == 0 else 0.5), d - (0.5 if i == 0 else 0.0) - 0.05, bass_midi(r), "root"))
            if i + 1 < len(chords):
                out.append((b + d - 0.5, 0.5, bass_midi(nxt), "anticipation"))
        elif mode == "absent":
            if i % 2 == 0:
                out.append((b, d * 0.95, bass_midi(r), "root"))
    return out


PROGS = {
    1: {"maj": [(0, "maj"), (7, "maj"), (9, "min"), (5, "maj")], "sev": [(2, "min7"), (7, "dom7"), (0, "maj7"), (9, "min7")],
        "minor": [(9, "min"), (5, "maj"), (0, "maj"), (7, "maj")], "modal": [(2, "min7"), (7, "maj")],
        "rapid": [(2, "min7"), (7, "dom7"), (0, "maj7"), (1, "dim"), (2, "min7"), (7, "dom7"), (0, "maj"), (0, "maj")]},
    2: {"maj": [(7, "maj"), (2, "maj"), (4, "min"), (0, "maj")], "sev": [(4, "min7"), (9, "dom7"), (2, "maj7"), (11, "min7")],
        "minor": [(4, "min"), (0, "maj"), (7, "maj"), (2, "maj")], "modal": [(10, "maj"), (8, "maj"), (3, "maj")],
        "rapid": [(9, "min7"), (2, "dom7"), (7, "maj7"), (8, "dim"), (9, "min7"), (2, "dom7"), (7, "maj"), (7, "maj")]},
}


def chords_from(prog, beats=4.0, bars=8, one_per=None):
    out, b = [], 0.0
    per = one_per or beats
    while b < bars * 4 - 1e-9:
        for r, q in prog:
            if b >= bars * 4 - 1e-9:
                break
            out.append((b, per, r, q)); b += per
    return out


def specs() -> List[Spec]:
    L = []
    for v in (1, 2):
        P = PROGS[v]
        tim = ["electric", "upright"][v - 1]
        mk = lambda cond, chords, mode, **kw: Spec(f"{cond}_v{v}", cond, v, kw.pop("tempo", 100.0), chords,  # noqa: E731
                                                  roles_for(chords, mode), seed=100 * v + int(C.stable_hash01("seed:" + cond) * 97), bass_timbre=kw.pop("bass_timbre", tim), **kw)
        L += [
            mk("root_triads", chords_from(P["maj"]), "root2"),
            mk("root_sevenths", chords_from(P["sev"]), "root2"),
            mk("first_inversions", chords_from(P["maj"]), "third"),
            mk("second_inversions", chords_from(P["maj"]), "fifth"),
            mk("seventh_inversions", chords_from(P["sev"]), "seventh_inv"),
            mk("walking", chords_from(P["sev"]), "walking", tempo=120.0),
            mk("chromatic_passing", chords_from(P["maj"]), "chromatic"),
            mk("pedal", chords_from(P["maj"]), "pedal"),
            mk("syncopated", chords_from(P["maj"]), "sync"),
            mk("anticipation", chords_from(P["maj"]), "antic"),
            mk("absent_bass", chords_from(P["maj"]), "absent"),
            mk("quiet_bass", chords_from(P["maj"]), "root2", bass_gain_db=-18.0),
            mk("loud_bass", chords_from(P["maj"]), "root2", bass_gain_db=8.0),
            mk("bright_bass", chords_from(P["sev"]), "root2", bass_timbre="bright"),
            mk("sub_bass", chords_from(P["maj"]), "root2", bass_timbre="sub"),
            mk("rapid_changes", chords_from(P["rapid"], one_per=1.0), "root4", tempo=110.0),
            mk("minor_progression", chords_from(P["minor"]), "root2"),
            mk("modal", chords_from(P["modal"], one_per=4.0), "root2"),
            mk("shared_tuning", chords_from(P["maj"]), "root2", tuning_cents=30.0 if v == 1 else -35.0),
            mk("contamination", chords_from(P["maj"]), "root2", vocal="low_loud", piano_doubles_bass=True),
        ]
    for s in L:
        if s.condition == "sub_bass":
            s.bass = [(b, d, 24 + (m - 24) % 12, role) for b, d, m, role in s.bass]
    return L


def render(s: Spec):
    rng = np.random.default_rng(1000 + s.seed)
    spb = 60.0 / s.tempo
    lead = 0.4
    n_beats = max(b + d for b, d, _, _ in s.chords)
    n = int((lead + n_beats * spb + 1.2) * SR)
    other, bass, drums, vocals = (np.zeros(n) for _ in range(4))
    bt = lambda b: lead + b * spb  # noqa: E731
    tun = s.tuning_cents
    for b, d, r, q in s.chords:
        for m in upper_voicing(r, q):
            S.add(other, S.pad_tone(S.midi_hz(m, tun), d * spb, rng), bt(b), 0.35)
        x = b
        while x < b + d - 1e-9:
            for m in upper_voicing(r, q):
                S.add(other, S.piano_tone(S.midi_hz(m, tun), min(1.0, b + d - x) * spb * 0.9, rng), bt(x), 0.5)
            x += 1.0
    notes = []
    for b, d, m, role in s.bass:
        f = S.midi_hz(m, tun)
        S.add(bass, bass_synth(f, d * spb, s.bass_timbre, rng), bt(b), 1.0)
        notes.append({"onset_s": bt(b), "offset_s": bt(b + d), "midi": m, "f0_hz": f, "pc": m % 12, "role": role})
        if s.piano_doubles_bass:
            S.add(other, S.piano_tone(S.midi_hz(m + 12, tun), d * spb, rng), bt(b), 0.4)
    for k in range(int(n_beats)):
        pos = k % 4
        if pos in (0, 2):
            S.add(drums, S.kick(rng), bt(k), 1.0)
        if pos in (1, 3):
            S.add(drums, S.snare(rng), bt(k), 0.8)
        S.add(drums, S.hat(rng), bt(k), 1.0); S.add(drums, S.hat(rng), bt(k + 0.5), 0.7)
    for i, (b, d, r, q) in enumerate(s.chords):
        for k in range(int(max(1, d))):
            pc = (r + Q[q][k % len(Q[q])]) % 12
            m = (43 + (pc - 43) % 12) if s.vocal == "low_loud" else (60 + (pc - 60) % 12)
            y, _ = S.vocal_note(S.midi_hz(m, tun), spb * 0.92, "aeoiu"[k % 5], rng, vibrato=True)
            S.add(vocals, y, bt(b + k), 1.0)
    rms = lambda x: float(np.sqrt(np.mean(x[np.abs(x) > 0] ** 2))) if np.any(x) else 0.0  # noqa: E731
    vocals *= (0.16 if s.vocal == "low_loud" else 0.10) / max(rms(vocals), 1e-12)
    other *= 0.07 / max(rms(other), 1e-12)
    bass *= 0.05 * 10 ** (s.bass_gain_db / 20) / max(rms(bass), 1e-12) if np.any(bass) else 1
    drums *= 0.06 / max(rms(drums), 1e-12)
    stems = {"vocals": vocals, "other": other, "bass": bass, "drums": drums}
    stems = {k: (v * 0.45).astype(np.float32) for k, v in stems.items()}
    mix = sum(stems.values()).astype(np.float32)
    beats = [bt(k) for k in range(int(n_beats))]
    gt = {"cid": s.cid, "condition": s.condition, "variant": s.variant, "split": "dev" if s.variant == 1 else "eval",
          "tempo": s.tempo, "tuning_cents": tun, "bass_timbre": s.bass_timbre, "bass_gain_db": s.bass_gain_db,
          "beat_times_s": beats, "duration_s": n / SR,
          "chords": [{"start_s": bt(b), "end_s": bt(b + d), "root": r, "quality": q, "pcs": sorted((r + iv) % 12 for iv in Q[q])}
                     for b, d, r, q in s.chords],
          "bass_notes": notes}
    return stems, mix, gt


def main():
    import soundfile as sf
    import torch
    from separation import separate
    OUT.mkdir(parents=True, exist_ok=True)
    for s in specs():
        d = OUT / s.cid
        d.mkdir(exist_ok=True)
        stems, mix, gt = render(s)
        for k, v in stems.items():
            sf.write(str(d / f"{k}.wav"), v, SR, subtype="FLOAT")
        sf.write(str(d / "full_mix.wav"), mix, SR, subtype="FLOAT")
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        st = separate(str(d / "full_mix.wav"))
        dd = d / "demucs"; dd.mkdir(exist_ok=True)
        for k, v in (("vocals", st.vocals), ("other", st.other), ("bass", st.bass), ("drums", st.percussive)):
            sf.write(str(dd / f"{k}.wav"), v, st.sample_rate, subtype="FLOAT")
        json.dump(gt, open(d / "ground_truth.json", "w"), indent=1)
        print(s.cid, len(gt["bass_notes"]), "bass notes", flush=True)


if __name__ == "__main__":
    main()
