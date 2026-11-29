"""
Minimal standard-MIDI-file reader for POP909-CL (no third-party MIDI library; the dataset is only read).

Returns per piece: ppq, track names, notes per track (tick on/off, pitch, velocity), and track-0 meta
events (tempo, time signature, key signature, markers). Timing conventions (README): one POP909 beat
= 480 ticks = 0.6 s in every file; ticks / ppq = quarter notes.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

POP909_BEAT_TICKS = 480
POP909_BEAT_S = 0.6
SHARPS_TO_MAJOR = {-7: 11, -6: 6, -5: 1, -4: 8, -3: 3, -2: 10, -1: 5, 0: 0, 1: 7, 2: 2, 3: 9, 4: 4, 5: 11, 6: 6, 7: 1}


@dataclass
class Track:
    name: str = ""
    notes: List[Tuple[int, int, int, int]] = field(default_factory=list)   # (on_tick, off_tick, pitch, velocity)
    unmatched_offs: int = 0
    dangling_ons: int = 0


@dataclass
class Midi:
    ppq: int
    tracks: List[Track]
    tempos: List[Tuple[int, int]]            # (tick, microseconds per quarter)
    time_sigs: List[Tuple[int, int, int]]    # (tick, numerator, denominator)
    keys: List[Tuple[int, int, int]]         # (tick, tonic pc, mode 0 major / 1 minor)
    markers: List[Tuple[int, str]]


def _vlq(b: bytes, i: int) -> Tuple[int, int]:
    v = 0
    while True:
        c = b[i]
        i += 1
        v = (v << 7) | (c & 0x7F)
        if not c & 0x80:
            return v, i


def read_midi(path: Path) -> Midi:
    b = Path(path).read_bytes()
    if b[:4] != b"MThd":
        raise ValueError(f"{path}: not a MIDI file")
    hlen = struct.unpack(">I", b[4:8])[0]
    fmt, ntrk, div = struct.unpack(">HHH", b[8:14])
    if div & 0x8000:
        raise ValueError(f"{path}: SMPTE timing not supported")
    i = 8 + hlen
    tracks, tempos, tsigs, keys, markers = [], [], [], [], []
    for _ in range(ntrk):
        if b[i:i + 4] != b"MTrk":
            raise ValueError(f"{path}: bad track chunk")
        tl = struct.unpack(">I", b[i + 4:i + 8])[0]
        j, end = i + 8, i + 8 + tl
        tick, status = 0, 0
        tr = Track()
        open_: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        while j < end:
            dt, j = _vlq(b, j)
            tick += dt
            c = b[j]
            if c == 0xFF:
                typ = b[j + 1]
                ln, j = _vlq(b, j + 2)
                data = b[j:j + ln]
                j += ln
                if typ == 0x03:
                    tr.name = data.decode("utf-8", "replace")
                elif typ == 0x51:
                    tempos.append((tick, int.from_bytes(data, "big")))
                elif typ == 0x58:
                    tsigs.append((tick, data[0], 2 ** data[1]))
                elif typ == 0x59:
                    sf = struct.unpack("b", data[:1])[0]
                    mi = data[1]
                    maj = SHARPS_TO_MAJOR[sf]
                    keys.append((tick, (maj + 9) % 12 if mi else maj, mi))
                elif typ == 0x06:
                    markers.append((tick, data.decode("utf-8", "replace")))
                continue
            if c in (0xF0, 0xF7):
                ln, j = _vlq(b, j + 1)
                j += ln
                continue
            if c & 0x80:
                status = c
                j += 1
            hi = status & 0xF0
            if hi in (0xC0, 0xD0):
                j += 1
                continue
            d1, d2 = b[j], b[j + 1]
            j += 2
            ch = status & 0x0F
            if hi == 0x90 and d2 > 0:
                open_.setdefault((ch, d1), []).append((tick, d2))
            elif hi == 0x80 or (hi == 0x90 and d2 == 0):
                st = open_.get((ch, d1))
                if st:
                    on, vel = st.pop(0)
                    tr.notes.append((on, tick, d1, vel))
                else:
                    tr.unmatched_offs += 1
        tr.dangling_ons = sum(len(v) for v in open_.values())
        tr.notes.sort()
        tracks.append(tr)
        i = end
    return Midi(div, tracks, sorted(tempos), sorted(tsigs), sorted(keys), sorted(markers))
