"""
Synthetic stems and pitch tracks for backend tests (no copyrighted audio, no data/).

Only Demucs (`separate`) and CREPE (`detect_pitch`) are replaced (and the Gemini report
stubbed). Everything after them -- tuning, CENS chroma, accompaniment guard, beat tracking,
canonical segmentation, pYIN bass, Axis 1, the frozen Axis 2 model, the response -- runs the real
production code on these signals.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from preprocess import PitchTrack
from separation import Stems

SR = 44100
CHORDS: Sequence[Tuple[float, float, Tuple[int, ...]]] = (
    (0.0, 3.0, (0, 4, 7)),     # C
    (3.0, 6.0, (5, 9, 0)),     # F
    (6.0, 9.0, (7, 11, 2)),    # G
    (9.0, 12.0, (0, 4, 7)),    # C
)
# (start, end, midi) -- chord tones of the chord sounding at the time
MELODY: Sequence[Tuple[float, float, int]] = (
    (0.2, 0.9, 64), (1.1, 1.8, 67), (2.0, 2.8, 72),
    (3.2, 3.9, 65), (4.1, 4.8, 69), (5.0, 5.8, 72),
    (6.2, 6.9, 67), (7.1, 7.8, 71), (8.0, 8.8, 74),
    (9.2, 9.9, 72), (10.1, 10.8, 67), (11.0, 11.8, 64),
)


def midi_hz(m: float) -> float:
    return 440.0 * 2.0 ** ((m - 69.0) / 12.0)


def chord_audio(duration: float = 12.0, chords=CHORDS, level: float = 0.15, seed: int = 0) -> np.ndarray:
    t = np.arange(int(duration * SR)) / SR
    y = np.zeros_like(t)
    for a, b, pcs in chords:
        mk = (t >= a) & (t < b)
        env = np.minimum(1.0, np.minimum(t[mk] - a, b - t[mk]) / 0.02)
        for pc in pcs:
            for octave in (48, 60):
                f = midi_hz(octave + pc)
                for k, amp in ((1, 1.0), (2, 0.4), (3, 0.2)):
                    y[mk] += level * amp * env * np.sin(2 * np.pi * f * k * t[mk])
    y += 1e-4 * np.random.default_rng(seed).standard_normal(t.size)
    return y.astype(np.float32)


def click_track(duration: float = 12.0, bpm: float = 120.0) -> np.ndarray:
    y = np.zeros(int(duration * SR), dtype=np.float32)
    n = int(0.01 * SR)
    burst = (np.random.default_rng(1).standard_normal(n) * np.exp(-np.arange(n) / (0.002 * SR))).astype(np.float32)
    for tb in np.arange(0.0, duration, 60.0 / bpm):
        i = int(tb * SR)
        y[i:i + n] += 0.8 * burst[: max(0, min(n, y.size - i))]
    return y


def vocal_audio(duration: float = 12.0, melody=MELODY) -> np.ndarray:
    t = np.arange(int(duration * SR)) / SR
    y = np.zeros_like(t)
    for a, b, m in melody:
        mk = (t >= a) & (t < b)
        y[mk] += 0.3 * np.sin(2 * np.pi * midi_hz(m) * t[mk])
    return y.astype(np.float32)


def bass_audio(duration: float = 12.0, chords=CHORDS, level: float = 0.25, root_offset: int = 0) -> np.ndarray:
    """A sustained sawtooth-like bass on each chord's first listed pitch class (+ root_offset semitones), C2 octave."""
    t = np.arange(int(duration * SR)) / SR
    y = np.zeros_like(t)
    for a, b, pcs in chords:
        mk = (t >= a) & (t < b)
        env = np.minimum(1.0, np.minimum(t[mk] - a, b - t[mk]) / 0.02)
        f = midi_hz(36 + (pcs[0] + root_offset) % 12)
        for k in range(1, 7):
            y[mk] += level / k * env * np.sin(2 * np.pi * f * k * t[mk])
    return y.astype(np.float32)


def make_stems(accompaniment: bool = True, duration: float = 12.0, chords=CHORDS, level_db: float = 0.0,
               bass: bool = False, bass_chords=None, other_silent: bool = False) -> Stems:
    other = (chord_audio(duration, chords) * np.float32(10 ** (level_db / 20)) if accompaniment and not other_silent
             else (1e-5 * np.random.default_rng(2).standard_normal(int(duration * SR))).astype(np.float32))
    perc = click_track(duration) if accompaniment else np.zeros(int(duration * SR), dtype=np.float32)
    bs = bass_audio(duration, bass_chords or chords) if bass else np.zeros_like(other)
    return Stems(vocals=vocal_audio(duration), other=other, bass=bs, percussive=perc, sample_rate=SR)


def make_pitch_track(duration: float = 12.0, melody=MELODY, cents: float = 0.0) -> PitchTrack:
    t = np.arange(0.0, duration, 0.02)
    f = np.full(t.size, np.nan)
    for a, b, m in melody:
        mk = (t >= a) & (t < b)
        f[mk] = midi_hz(m + cents / 100.0)
    conf = np.where(np.isfinite(f), 0.9, 0.1)
    return PitchTrack(time=t, frequency=f, confidence=conf, coverage=float(np.mean(np.isfinite(f))))


def patch_backend(main_module, accompaniment: bool = True, report: str = "REPORT", *, chords=CHORDS, level_db: float = 0.0,
                  melody=MELODY, cents: float = 0.0, bass: bool = False, bass_chords=None, other_silent: bool = False,
                  duration: float = 12.0) -> List:
    """Replace separate / detect_pitch / generate_report / probe_audio on the given `main` module. Returns undo list."""
    from audio_input import AudioInfo
    saved = [(main_module, n, getattr(main_module, n)) for n in ("separate", "detect_pitch", "generate_report", "probe_audio")]
    main_module.separate = lambda path: make_stems(accompaniment, duration=duration, chords=chords, level_db=level_db, bass=bass,
                                                   bass_chords=bass_chords, other_silent=other_silent)
    main_module.probe_audio = lambda path: AudioInfo(False, None, None, None, None)
    main_module.detect_pitch = lambda y, sr: make_pitch_track(duration=duration, melody=melody, cents=cents)
    main_module.generate_report = lambda result: report
    return saved


def unpatch(saved) -> None:
    for mod, name, val in saved:
        setattr(mod, name, val)
