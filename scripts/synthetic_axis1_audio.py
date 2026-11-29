"""
Original synthetic recordings for Axis 1 end-to-end validation.

Everything here is generated from a symbolic score (chords, melody, drums, tempo,
tuning); the same score is written out as ground truth. No external audio, no
samples, no copyrighted material.

Timbres (all additive / subtractive synthesis, deterministic seeds):
  other  : struck "piano" (inharmonic partials, per-partial decay) re-struck on beats,
           plus a sustained detuned "pad" (sawtooth-like partials, slow attack)
  bass   : plucked low tone, partials 1..8, on beats 1 and 3
  drums  : kick (pitch-swept sine), snare (tone + noise), closed hi-hat (differenced noise)
  vocals : formant voice (v2) -- coherent harmonic source with spectral tilt, 3 vowel
           formants per note (cycling a/e/o/i/a/u, raised 15%) plus a singer's-formant peak,
           onset scoop, delayed 5-6 Hz vibrato of +-55 c on held notes, 8 c slow jitter,
           shimmer, breath noise, a 60 ms fricative at every onset, attack/release
           envelopes, rests between phrases, and a small-room reverb on the vocal stem.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SR = 44100
GENERATOR_VERSION = "2.0.0"

QUALITY_IV = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dom7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10),
}
PC = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SUFFIX = {"maj": "", "min": "m", "dom7": "7", "maj7": "maj7", "min7": "m7"}
VOWELS = {  # F1..F3 (Hz), bandwidths (Hz); classic average adult values
    "a": ((730, 1090, 2440), (90, 110, 160)), "e": ((530, 1840, 2480), (70, 120, 160)),
    "i": ((300, 2290, 3010), (60, 120, 180)), "o": ((570, 840, 2410), (80, 90, 160)),
    "u": ((330, 870, 2240), (60, 90, 160)),
}
VOWEL_CYCLE = "aeoiau"


def midi_hz(m: float, tuning_cents: float = 0.0) -> float:
    return 440.0 * 2.0 ** ((m - 69.0 + tuning_cents / 100.0) / 12.0)


# ================================================================ score description


@dataclass
class Note:
    start_beat: float
    dur_beats: float
    midi: int
    labels: Tuple[str, ...] = ()          # design intent, e.g. ("passing",), ("pass_B", "clash")
    detune_cents: float = 0.0             # deliberate per-note offset (small, realistic)


@dataclass
class Chord:
    start_beat: float
    dur_beats: float
    root: int
    quality: str


@dataclass
class Case:
    case_id: str
    title: str
    tests: Tuple[str, ...]
    tempo: float
    chords: List[Chord]
    melody: List[Note]
    drum_beats: Optional[Tuple[float, float]] = None   # [start_beat, end_beat) with drums; None = whole song
    no_drums: bool = False
    tuning_cents: float = 0.0
    accompaniment_gain: float = 1.0                     # 0 -> a cappella
    accompaniment_span_beats: Optional[Tuple[float, float]] = None   # accompaniment (other/bass/drums) only inside this span
    doubling_only: bool = False                         # `other` doubles the melody (piano), no chords, no bass
    accompaniment_expectation: str = "present"          # present | quiet | absent | partial | ambiguous (test intent)
    lead_in_s: float = 0.4
    tail_s: float = 1.2
    seed: int = 0
    notes_md: str = ""
    articulation_gap_s: float = 0.06

    @property
    def spb(self) -> float:
        return 60.0 / self.tempo

    def beat_time(self, b: float) -> float:
        return self.lead_in_s + b * self.spb

    @property
    def n_beats(self) -> float:
        return max(c.start_beat + c.dur_beats for c in self.chords)

    @property
    def duration_s(self) -> float:
        return self.beat_time(self.n_beats) + self.tail_s

    def spec_hash(self) -> str:
        blob = json.dumps({"v": GENERATOR_VERSION, "case": _case_dict(self)}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()


def _case_dict(c: Case) -> Dict:
    d = dict(c.__dict__)
    d["chords"] = [ch.__dict__ for ch in c.chords]
    d["melody"] = [n.__dict__ for n in c.melody]
    return d


# ================================================================ instruments


def _env_ar(n: int, attack: int, release: int) -> np.ndarray:
    e = np.ones(n)
    a = min(attack, n // 2)
    r = min(release, n - a)
    if a > 0:
        e[:a] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a))
    if r > 0:
        e[n - r:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, r))
    return e


def piano_tone(f: float, dur: float, rng) -> np.ndarray:
    n = int((dur + 0.4) * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    B = 0.0004
    for k in range(1, 11):
        fk = k * f * np.sqrt(1 + B * k * k)
        if fk > 9000:
            break
        y += (k ** -1.1) * np.exp(-t * (1.2 + 0.5 * k)) * np.sin(2 * np.pi * fk * t + rng.uniform(0, 2 * np.pi))
    rel = np.ones(n)
    off = int(dur * SR)
    rel[off:] = np.exp(-(t[off:] - dur) / 0.08)
    return y * rel * _env_ar(n, int(0.004 * SR), 0)


def pad_tone(f: float, dur: float, rng) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for det in (-5.0, 5.0):
        fd = f * 2 ** (det / 1200)
        for k in range(1, 9):
            if k * fd > 8000:
                break
            y += 0.5 * (k ** -1.0) * np.sin(2 * np.pi * k * fd * t + rng.uniform(0, 2 * np.pi))
    return y * _env_ar(n, int(0.15 * SR), int(0.2 * SR))


def bass_tone(f: float, dur: float, rng) -> np.ndarray:
    n = int((dur + 0.15) * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for k in range(1, 9):
        y += (k ** -1.4) * np.exp(-t * (1.0 + 0.8 * k)) * np.sin(2 * np.pi * k * f * t + rng.uniform(0, 2 * np.pi))
    rel = np.ones(n)
    off = int(dur * SR)
    rel[off:] = np.exp(-(t[off:] - dur) / 0.05)
    return y * rel * _env_ar(n, int(0.006 * SR), 0)


def kick(rng) -> np.ndarray:
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    f = 45 + 75 * np.exp(-t / 0.04)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.12)


def snare(rng) -> np.ndarray:
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    noise = np.diff(noise, prepend=0.0) * 0.5
    return 0.6 * noise * np.exp(-t / 0.06) + 0.5 * np.sin(2 * np.pi * 185 * t) * np.exp(-t / 0.05)


def hat(rng) -> np.ndarray:
    n = int(0.06 * SR)
    t = np.arange(n) / SR
    noise = np.diff(np.diff(rng.standard_normal(n), prepend=0.0), prepend=0.0)
    return 0.25 * noise * np.exp(-t / 0.012)


def add(buf: np.ndarray, x: np.ndarray, t: float, gain: float = 1.0) -> None:
    i = int(round(t * SR))
    if i >= buf.size:
        return
    j = min(buf.size, i + x.size)
    buf[i:j] += gain * x[: j - i]


def voicing(root: int, quality: str) -> List[int]:
    pcs = [(root + iv) % 12 for iv in QUALITY_IV[quality]]
    upper = sorted(55 + ((p - 55) % 12) for p in pcs)           # close voicing in 55..66
    return [48 + (root % 12)] + upper


# ================================================================ vocal


def formant_gain(freqs: np.ndarray, vowel: str) -> np.ndarray:
    F, Bw = VOWELS[vowel]
    g = np.full_like(freqs, 0.015, dtype=float)
    for Fj, bj, aj in zip(F, Bw, (1.0, 0.55, 0.3)):
        g += aj / (1.0 + ((freqs - Fj) / (bj / 2.0)) ** 2)
    return g


# Voice model v2. Voice v1 (formants only, +-22 c vibrato, 3 c jitter) was NOT separated by
# Demucs htdemucs: ~99% of it was assigned to the `other` stem (recorded in
# ml/experiments/axis1_synthetic_audio_validation/). A separation-only probe on case 01 found
# vibrato depth to be the dominant cue (+-22 c: vocal SDR 0.3 dB; +-40 c: 5 dB; +-55 c: 11 dB),
# with consonant onsets, jitter, shimmer, reverb and slightly raised formants adding a little.
# +-55 c at 5-6 Hz is within the range of real sung vibrato. Only the test signal changed.
VOICE_VERSION = "2"
VIBRATO_CENTS = 55.0
JITTER_CENTS = 8.0
SHIMMER = 0.08
BREATH = 0.08
TILT = -0.3
FORMANT_SCALE = 1.15
SINGER_FORMANT = (3000.0, 250.0, 0.35)
CONSONANT_RMS = 0.6
REVERB_DIRECT = 8.0


def vocal_note(f_target: float, dur: float, vowel: str, rng, vibrato: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Return (signal, f0 contour) for one sung note, dur seconds (unit RMS before the envelope)."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    cents = np.zeros(n)
    scoop = min(0.06, 0.25 * dur)
    cents += -35.0 * np.clip(1.0 - t / scoop, 0.0, 1.0) ** 2               # onset scoop from -35 c
    if vibrato:
        ramp = np.clip((t - 0.18) / 0.25, 0.0, 1.0)
        cents += VIBRATO_CENTS * ramp * np.sin(2 * np.pi * rng.uniform(5.0, 6.0) * t + rng.uniform(0, 2 * np.pi))
    k = max(1, int(0.05 * SR))
    jit = np.convolve(rng.standard_normal(n + k), np.ones(k) / k, mode="same")[:n]
    jit_sd = max(np.std(jit), 1e-9)
    cents += JITTER_CENTS * jit / jit_sd
    f0 = f_target * 2 ** (cents / 1200.0)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    K = int(min(60, 9000 // f_target))
    kk = np.arange(1, K + 1)
    fr = kk * f_target
    F, Bw = VOWELS[vowel]
    g = np.full(K, 0.01)
    for Fj, bj, aj in zip(F, Bw, (1.0, 0.55, 0.3)):
        g += aj / (1.0 + ((fr - Fj * FORMANT_SCALE) / (bj / 2.0)) ** 2)
    Fs_, Bs_, As_ = SINGER_FORMANT
    g += As_ / (1.0 + ((fr - Fs_) / Bs_) ** 2)
    g *= kk ** TILT
    shim = 1.0 + SHIMMER * np.convolve(rng.standard_normal(n + k), np.ones(k) / k, mode="same")[:n] / jit_sd
    y = np.zeros(n)
    for k_, gk in zip(kk, g):
        y += gk * np.sin(k_ * phase)
    y *= shim
    y = y / max(np.sqrt(np.mean(y ** 2)), 1e-9) + BREATH * np.diff(rng.standard_normal(n), prepend=0.0)
    env = _env_ar(n, int(0.035 * SR), int(0.06 * SR))
    return y * env, f0


def consonant(rng) -> np.ndarray:
    """60 ms band-passed (3.5-9 kHz) fricative, centred on the note onset."""
    from scipy.signal import butter, lfilter
    cl = int(0.06 * SR)
    b, a = butter(4, [3500 / (SR / 2), 9000 / (SR / 2)], "band")
    x = lfilter(b, a, rng.standard_normal(cl)) * np.hanning(cl)
    return CONSONANT_RMS * x / max(np.sqrt(np.mean(x ** 2)), 1e-12)


def room(y: np.ndarray, rng) -> np.ndarray:
    """Small room: direct sound plus a 0.6 s exponentially decaying noise tail (RT ~0.12 s time constant)."""
    from scipy.signal import fftconvolve
    L = int(0.6 * SR)
    ir = rng.standard_normal(L) * np.exp(-np.arange(L) / (0.12 * SR))
    ir[0] = 1.0 / REVERB_DIRECT
    return fftconvolve(y, ir)[: y.size]


# ================================================================ render


@dataclass
class Rendered:
    stems: Dict[str, np.ndarray]
    ground_truth: Dict


def render(case: Case) -> Rendered:
    rng = np.random.default_rng(1000 + case.seed)
    n = int(case.duration_s * SR)
    other, bass, drums, vocals = (np.zeros(n) for _ in range(4))
    tun = case.tuning_cents

    # ---- accompaniment
    for ch in ([] if case.doubling_only else case.chords):
        t0, t1 = case.beat_time(ch.start_beat), case.beat_time(ch.start_beat + ch.dur_beats)
        for m in voicing(ch.root, ch.quality):
            add(other, pad_tone(midi_hz(m, tun), t1 - t0, rng), t0, 0.35)
        b = ch.start_beat
        while b < ch.start_beat + ch.dur_beats - 1e-9:
            for m in voicing(ch.root, ch.quality)[1:]:
                add(other, piano_tone(midi_hz(m, tun), case.spb * 0.9, rng), case.beat_time(b), 0.5)
            b += 1.0
        b = ch.start_beat
        while b < ch.start_beat + ch.dur_beats - 1e-9:
            add(bass, bass_tone(midi_hz(36 + ch.root % 12, tun), case.spb * 1.8, rng), case.beat_time(b), 1.0)
            b += 2.0

    if case.doubling_only:
        for nt in case.melody:
            add(other, piano_tone(midi_hz(nt.midi, tun), nt.dur_beats * case.spb * 0.95, rng), case.beat_time(nt.start_beat), 1.0)

    # ---- drums
    if not case.no_drums:
        lo, hi = case.drum_beats if case.drum_beats else (0.0, case.n_beats)
        b = lo
        while b < hi - 1e-9:
            pos = b % 4
            if pos in (0.0, 2.0):
                add(drums, kick(rng), case.beat_time(b), 1.0)
            if pos in (1.0, 3.0):
                add(drums, snare(rng), case.beat_time(b), 0.8)
            add(drums, hat(rng), case.beat_time(b), 1.0)
            add(drums, hat(rng), case.beat_time(b + 0.5), 0.7)
            b += 1.0

    # ---- vocal
    gt_notes = []
    for i, nt in enumerate(case.melody):
        t0 = case.beat_time(nt.start_beat)
        dur = nt.dur_beats * case.spb - case.articulation_gap_s
        vowel = VOWEL_CYCLE[i % len(VOWEL_CYCLE)]
        f = midi_hz(nt.midi + nt.detune_cents / 100.0, tun)
        y, _ = vocal_note(f, dur, vowel, rng, vibrato=dur >= 0.45)
        add(vocals, y, t0, 1.0)
        add(vocals, consonant(rng), max(t0 - 0.03, 0.0), 1.0)
        gt_notes.append({"index": i, "start_s": t0, "end_s": t0 + dur, "duration_s": dur, "midi": nt.midi, "pitch_class": nt.midi % 12,
                         "pitch_name": f"{PC[nt.midi % 12]}{nt.midi // 12 - 1}", "frequency_hz": f, "detune_cents": nt.detune_cents,
                         "vowel": vowel, "vibrato": bool(dur >= 0.45), "vibrato_depth_cents": VIBRATO_CENTS if dur >= 0.45 else 0.0,
                         "onset_scoop_cents": -35.0, "consonant_onset": True, "design_labels": list(nt.labels)})

    if np.any(vocals):
        vocals = room(vocals, rng)

    # ---- levels: vocal RMS (over sung time) 0.10; other 0.07; bass 0.05; drums 0.06 (before global peak scaling)
    def rms(x, mask=None):
        x = x if mask is None else x[mask]
        return float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    sung = np.zeros(n, bool)
    for x in gt_notes:
        sung[int(x["start_s"] * SR):int(x["end_s"] * SR)] = True
    vocals *= 0.10 / max(rms(vocals, sung), 1e-12)
    g = case.accompaniment_gain
    other *= g * 0.07 / max(rms(other), 1e-12)
    bass *= g * 0.05 / max(rms(bass), 1e-12)
    if np.any(drums):
        # level set over the drummed span only, so a drumless intro does not inflate the drums
        if case.drum_beats:
            lo_s, hi_s = case.beat_time(case.drum_beats[0]), case.beat_time(case.drum_beats[1])
        else:
            lo_s, hi_s = 0.0, case.duration_s
        span = drums[int(lo_s * SR):int(hi_s * SR)]
        drums *= g * 0.06 / max(rms(span), 1e-12)
    if case.accompaniment_span_beats:
        a_s, b_s = (case.beat_time(x) for x in case.accompaniment_span_beats)
        gate = np.zeros(n)
        i0, i1 = int(a_s * SR), min(n, int(b_s * SR))
        gate[i0:i1] = 1.0
        f = int(0.02 * SR)
        gate[i0:i0 + f] = np.linspace(0, 1, f)[: max(0, min(f, n - i0))]
        other, bass, drums = other * gate, bass * gate, drums * gate
    stems = {"vocals": vocals, "other": other, "bass": bass, "drums": drums}
    mix = vocals + other + bass + drums
    peak = float(np.max(np.abs(mix)))
    scale = 0.89 / peak if peak > 0.89 else 1.0
    stems = {k: (v * scale).astype(np.float32) for k, v in stems.items()}
    mix32 = (stems["vocals"].astype(np.float64) + stems["other"] + stems["bass"] + stems["drums"]).astype(np.float32)
    stems["full_mix"] = mix32

    # ---- ground truth
    gt_chords = []
    for ch in case.chords:
        pcs = sorted((ch.root + iv) % 12 for iv in QUALITY_IV[ch.quality])
        gt_chords.append({"start_s": case.beat_time(ch.start_beat), "end_s": case.beat_time(ch.start_beat + ch.dur_beats),
                          "root": ch.root, "root_name": PC[ch.root], "quality": ch.quality, "name": PC[ch.root] + SUFFIX[ch.quality],
                          "pitch_classes": pcs, "voicing_midi": voicing(ch.root, ch.quality), "bass_midi": 36 + ch.root % 12})
    beats = [case.beat_time(b) for b in np.arange(0, case.n_beats, 1.0)]
    dlo, dhi = (case.drum_beats if case.drum_beats else (0.0, case.n_beats)) if not case.no_drums else (None, None)
    gt = {
        "case_id": case.case_id, "title": case.title, "tests": list(case.tests), "notes": case.notes_md,
        "generator_version": GENERATOR_VERSION, "voice_version": VOICE_VERSION, "spec_sha256": case.spec_hash(), "seed": case.seed,
        "sample_rate": SR, "duration_s": n / SR, "n_samples": n,
        "tempo_bpm": case.tempo, "beats_per_bar": 4, "beat_times_s": beats,
        "downbeat_times_s": beats[::4],
        "drums_present_s": None if dlo is None else [case.beat_time(dlo), case.beat_time(dhi)],
        "tuning_offset_cents": tun, "accompaniment_gain": case.accompaniment_gain,
        "accompaniment_span_s": None if not case.accompaniment_span_beats else [case.beat_time(x) for x in case.accompaniment_span_beats],
        "doubling_only": case.doubling_only, "accompaniment_expectation": case.accompaniment_expectation,
        "level_scale": scale, "peak_full_mix": float(np.max(np.abs(mix32))),
        "chords": gt_chords, "vocal_notes": gt_notes,
    }
    return Rendered(stems, gt)
