"""
Melodic-context audit: symbolic phrases with known chords, an independent textbook non-chord-tone
classifier (Kostka & Payne definitions, exact pitches, no H thresholds), experiment 2's context_adjust
(unchanged, imported), and the revised rules of variant D.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "axis1_chord_compatibility"))
sys.path.insert(0, str(HERE))
import chord_model as M  # noqa: E402
import compat_rules as CR  # noqa: E402

GAP = M.CTX["neighbor_gap_s"]
SUP = M.CTX["supported"]
CAND = M.CTX["candidate_below"]
LIFT = M.CTX["lift_to"]
KEYS = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}
DEGREES = {"major": [(0, "maj"), (2, "min"), (4, "min"), (5, "maj"), (7, "maj"), (7, "dom7"), (9, "min")],
           "minor": [(0, "min"), (3, "maj"), (5, "min"), (7, "maj"), (7, "dom7"), (8, "maj"), (10, "maj")]}

# ------------------------------------------------------------------ phrases


def chord_pcs(root: int, q: str) -> set:
    return {(root + i) % 12 for i in M.QUALITIES[q]}


def make_phrase(rng, p_emb: float = 0.45) -> Dict:
    tonic = int(rng.integers(12))
    mode = "major" if rng.random() < 0.6 else "minor"
    scale = {(tonic + i) % 12 for i in KEYS[mode]}
    if mode == "minor":
        scale_v = scale | {(tonic + 11) % 12}
    else:
        scale_v = scale
    tempo = float(rng.uniform(70, 130))
    beat = 60.0 / tempo
    n_ch = int(rng.integers(4, 9))
    degs = DEGREES[mode]
    seq = [degs[0]]
    while len(seq) < n_ch:
        d = degs[int(rng.integers(len(degs)))]
        if d != seq[-1]:
            seq.append(d)
    chords = []
    for i, (deg, q) in enumerate(seq):
        chords.append((i * 2 * beat, (i + 1) * 2 * beat, (tonic + deg) % 12, q))
    # skeleton: one chord tone per beat, smooth voice leading
    skel = []
    prev = int(rng.integers(62, 70))
    for b in range(2 * n_ch):
        root, q = chords[b // 2][2], chords[b // 2][3]
        pcs = chord_pcs(root, q)
        cands = sorted([m for m in range(57, 78) if m % 12 in pcs], key=lambda m: abs(m - prev))
        m = cands[int(rng.integers(min(2, len(cands))))]
        skel.append(m)
        prev = m

    def chord_at(t):
        for a, b_, r, q in chords:
            if a - 1e-9 <= t < b_ - 1e-9:
                return r, q
        return chords[-1][2], chords[-1][3]

    def sc_for(t):
        r, q = chord_at(t)
        return scale_v if (mode == "minor" and (r - tonic) % 12 == 7) else scale

    notes: List[List] = []                      # [start, end, midi, label]
    b = 0
    while b < len(skel):
        t0 = b * beat
        m = skel[b]
        nxt = skel[b + 1] if b + 1 < len(skel) else None
        chord_change = nxt is not None and (b + 1) % 2 == 0
        r1, q1 = chord_at(t0)
        pcs1 = chord_pcs(r1, q1)
        S = sc_for(t0)
        options = []
        if nxt is not None:
            between = [x for x in range(min(m, nxt) + 1, max(m, nxt)) if x % 12 in S and x % 12 not in pcs1]
            if 3 <= abs(nxt - m) <= 4 and len(between) == 1:
                options.append(("PT", between[0]))
            if nxt == m:
                nb = [x for x in (m + 1, m + 2, m - 1, m - 2) if x % 12 in S and x % 12 not in pcs1]
                if nb:
                    options.append(("NT", nb[int(rng.integers(len(nb)))]))
            if chord_change:
                r2, q2 = chord_at((b + 1) * beat)
                pcs2 = chord_pcs(r2, q2)
                if nxt % 12 not in pcs1:
                    options.append(("ANT", nxt))
                stepd = [x for x in (m - 1, m - 2) if x % 12 in sc_for((b + 1) * beat)]
                if m % 12 not in pcs2 and stepd and stepd[0] % 12 in pcs2:
                    options.append(("SUS", stepd[0]))
            esc = [x for x in ((m + 1, m + 2) if nxt < m else (m - 1, m - 2)) if x % 12 in S and x % 12 not in pcs1 and abs(nxt - x) >= 3]
            if esc:
                options.append(("ESC", esc[0]))
            if b + 1 < len(skel):
                r2, q2 = chord_at((b + 1) * beat)
                pcs2 = chord_pcs(r2, q2)
                app = [x for x in (nxt + 1, nxt + 2, nxt - 1, nxt - 2) if x % 12 in sc_for((b + 1) * beat) and x % 12 not in pcs2 and abs(x - m) >= 3
                       and np.sign(nxt - x) != np.sign(x - m)]
                if app:
                    options.append(("APP", app[0]))
        if options and rng.random() < p_emb:
            kind, x = options[int(rng.integers(len(options)))]
            h = beat / 2
            if kind in ("PT", "NT", "ANT", "ESC"):
                notes.append([t0, t0 + h, m, "CT"])
                notes.append([t0 + h, t0 + beat, x, kind])
                b += 1
                continue
            if kind == "SUS":
                notes.append([t0, t0 + beat, m, "CT"])
                notes.append([t0 + beat, t0 + beat + h, m, "SUS"])
                notes.append([t0 + beat + h, t0 + 2 * beat, x, "CT"])
                b += 2
                continue
            if kind == "APP":
                notes.append([t0, t0 + beat, m, "CT"])
                notes.append([t0 + beat, t0 + beat + h, x, "APP"])
                notes.append([t0 + beat + h, t0 + 2 * beat, nxt, "CT"])
                b += 2
                continue
        notes.append([t0, t0 + beat, m, "CT"])
        b += 1
    return {"tonic": tonic, "mode": mode, "tempo": tempo, "beat": beat, "chords": chords, "notes": notes}


# ------------------------------------------------------------------ textbook classifier (independent of H)


def textbook(notes: Sequence[Tuple[float, float, int]], chords, i: int, midi_i: Optional[int] = None) -> str:
    """Classify note i (optionally with substituted pitch midi_i): CT, PT, NT, SUS, RET, APP, ESC, ANT or UNEXPLAINED."""
    def chord_at(t):
        for a, b, r, q in chords:
            if a - 1e-9 <= t < b - 1e-9:
                return (r, q)
        return (chords[-1][2], chords[-1][3])

    def is_ct(m, t):
        r, q = chord_at(t)
        return m % 12 in chord_pcs(r, q)

    s, e, m0 = notes[i][:3]
    m = m0 if midi_i is None else midi_i
    mid = 0.5 * (s + e)
    if is_ct(m, mid):
        return "CT"
    prev = notes[i - 1] if i > 0 and s - notes[i - 1][1] <= GAP + 1e-9 else None
    nxt = notes[i + 1] if i + 1 < len(notes) and notes[i + 1][0] - e <= GAP + 1e-9 else None
    pct = prev is not None and is_ct(prev[2], 0.5 * (prev[0] + prev[1]))
    nct = nxt is not None and is_ct(nxt[2], 0.5 * (nxt[0] + nxt[1]))
    dp = None if prev is None else m - prev[2]
    dn = None if nxt is None else nxt[2] - m
    step = lambda d: d is not None and 1 <= abs(d) <= 2  # noqa: E731
    leap = lambda d: d is not None and abs(d) >= 3  # noqa: E731
    if pct and nct and step(dp) and step(dn) and np.sign(dp) == np.sign(dn):
        return "PT"
    if pct and nct and step(dp) and step(dn) and nxt[2] == prev[2]:
        return "NT"
    if prev is not None and pct and prev[2] == m and chord_at(0.5 * (prev[0] + prev[1])) != chord_at(mid) and nct and step(dn):
        return "SUS" if dn < 0 else "RET"
    if nxt is not None and nxt[2] == m and nct and chord_at(0.5 * (nxt[0] + nxt[1])) != chord_at(mid):
        return "ANT"
    if leap(dp) and nct and step(dn) and np.sign(dn) != np.sign(dp):
        return "APP"
    if pct and step(dp) and nct and leap(dn) and np.sign(dn) != np.sign(dp):
        return "ESC"
    return "UNEXPLAINED"


# ------------------------------------------------------------------ H windows from known chords


def window_H(chords, a: np.ndarray, b: np.ndarray, idx) -> np.ndarray:
    """Overlap-weighted tier vectors of known chords over [a, b) per note; idx = tier-index table."""
    out = np.zeros((len(a), 12))
    for i, (x, y) in enumerate(zip(a, b)):
        tot = 0.0
        for c0, c1, r, q in chords:
            o = min(y, c1) - max(x, c0)
            if o > 0:
                out[i] += o * CR.tier_vec(idx, q, r)
                tot += o
        if tot > 0:
            out[i] /= tot
        else:            # outside the chord timeline: nearest chord
            j = int(np.argmin([min(abs(x - c0), abs(x - c1)) for c0, c1, _, _ in chords]))
            out[i] = CR.tier_vec(idx, chords[j][3], chords[j][2])
    return out


def windows(chords, st, en, idx):
    mid = 0.5 * (st + en)
    cw = M.CTX["context_window_s"]
    W = {"inst": window_H(chords, st, en, idx), "before": window_H(chords, st - cw, st, idx), "after": window_H(chords, en, en + cw, idx),
         "half1": window_H(chords, st, mid, idx), "half2": window_H(chords, mid, en, idx)}

    def top(a, b):
        res = []
        for x, y in zip(a, b):
            best, bo = None, 0
            for c0, c1, r, q in chords:
                o = min(y, c1) - max(x, c0)
                if o > bo:
                    best, bo = (r, q), o
            res.append(best)
        return res
    t1, t2 = top(st, mid), top(mid, en)
    W["crosses"] = np.array([p != q for p, q in zip(t1, t2)])
    return W


def existing_rules(st, en, midi, W) -> Tuple[np.ndarray, np.ndarray]:
    return M.context_adjust(st, en, np.asarray(midi, int), W["inst"], W["before"], W["after"], W["half1"], W["half2"], W["crosses"])


def cand_midi(m: int) -> np.ndarray:
    pcs = np.arange(12)
    return m + ((pcs - (m % 12) + 6) % 12 - 6)


def revised_rules(st, en, midi, W) -> Tuple[np.ndarray, np.ndarray]:
    """Variant D's context rules (protocol.md). Same candidate threshold, duration limits and lift as experiment 2."""
    n = len(st)
    midi = np.asarray(midi, int)
    H = W["inst"]
    Hc = H.copy()
    code = np.full((n, 12), "", dtype=object)
    sung_H = H[np.arange(n), midi % 12]
    C = M.CTX
    for i in range(n):
        dur = en[i] - st[i]
        hp = i > 0 and st[i] - en[i - 1] <= C["neighbor_gap_s"]
        hn = i < n - 1 and st[i + 1] - en[i] <= C["neighbor_gap_s"]
        cm = cand_midi(int(midi[i]))
        for c in range(12):
            h = H[i, c]
            if h >= CAND:
                continue
            m = int(cm[c])
            dp = m - midi[i - 1] if hp else None
            dn = midi[i + 1] - m if hn else None
            pok = hp and sung_H[i - 1] >= SUP
            nok = hn and sung_H[i + 1] >= SUP
            step = lambda d: d is not None and 1 <= abs(d) <= 2  # noqa: E731
            tag = ""
            if dur <= C["short_embellish_s"] and pok and nok and step(dp) and step(dn) and np.sign(dp) == np.sign(dn):
                tag = "PASSING"
            elif dur <= C["short_embellish_s"] and pok and nok and step(dp) and step(dn) and midi[i + 1] == midi[i - 1]:
                tag = "NEIGHBOR"
            elif dur <= C["resolution_max_s"] and hp and midi[i - 1] == m and pok and nok and step(dn) and dn < 0:
                tag = "SUSPENSION"
            elif dur <= C["resolution_max_s"] and nok and step(dn) and ((not hp) or (abs(dp) >= 3 and np.sign(dn) != np.sign(dp))):
                tag = "APPOGGIATURA"
            elif dur <= C["anticipation_max_s"] and hn and midi[i + 1] == m and nok and W["after"][i, c] >= SUP:
                tag = "ANTICIPATION"
            if tag:
                Hc[i, c] = max(h, LIFT)
                code[i, c] = tag
    return Hc, code
