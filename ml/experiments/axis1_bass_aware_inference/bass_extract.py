"""
Bass-extraction candidates for a (Demucs) bass stem. Research only.

Every extractor returns frame times (s), f0 (Hz; NaN = unvoiced or not provided), confidence in [0, 1], and a
12-bin pitch-class evidence matrix (frames x 12), all on its own hop. Pitch classes use the SHARED tuning offset
(estimated from the accompaniment, as production does for chroma and notes).

  cqt_chroma   low-band CQT (B0..B3 by default) folded to 12 pitch classes; f0 not provided
  crepe        CREPE on the bass stem resampled to 16 kHz, NO high-pass (the vocal 85 Hz filter would remove E1..E2)
  pyin / yin   librosa pYIN (voiced probability) / YIN (RMS-based confidence)
  hsum         harmonic summation on a low-frequency log-frequency CQT (subharmonic-summation style)
  combined     tracker pitch class where its confidence is high, low-band chroma elsewhere
"""
from __future__ import annotations

import time
from typing import Dict

import librosa
import numpy as np

SR22 = 22050
HOP = 220                      # 10 ms at 22.05 kHz
FMIN, FMAX = 30.0, 400.0


def _res(y, sr, target):
    return np.ascontiguousarray(librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=target) if sr != target else y, dtype=np.float32)


def pc_from_f0(f0, tuning_semitones):
    m = 69 + 12 * np.log2(np.where(np.isfinite(f0) & (f0 > 0), f0, np.nan) / 440.0) - tuning_semitones
    return np.where(np.isfinite(m), np.round(m) % 12, -1).astype(int), m


def onehot(pc, conf):
    P = np.zeros((len(pc), 12))
    ok = pc >= 0
    P[np.flatnonzero(ok), pc[ok]] = conf[ok]
    return P


def cqt_chroma(y, sr, tuning, fmin_note="B0", octaves=3, norm=True):
    y = _res(y, sr, SR22)
    fmin = librosa.note_to_hz(fmin_note)
    X = np.abs(librosa.cqt(y, sr=SR22, hop_length=256, fmin=fmin, n_bins=36 * octaves, bins_per_octave=36,
                           tuning=tuning * 3.0))           # tuning in CQT-bin units (36 per octave)
    # fold: bin k is pitch class of fmin + k/3 semitones (centre bin of each semitone at k % 3 == 0)
    base_pc = int(round(librosa.hz_to_midi(fmin))) % 12
    Cm = np.zeros((12, X.shape[1]))
    for k in range(X.shape[0]):
        Cm[(base_pc + int(round(k / 3))) % 12] += X[k] ** 2
    e = Cm.sum(0)
    t = librosa.frames_to_time(np.arange(X.shape[1]), sr=SR22, hop_length=256)
    P = Cm.T / np.clip(e[:, None], 1e-12, None) if norm else Cm.T
    conf = np.clip(np.sqrt(e) / max(np.percentile(np.sqrt(e), 95), 1e-12), 0, 1)
    return {"t": t, "f0": np.full(len(t), np.nan), "conf": conf, "P": P, "pc": np.where(e > 0, P.argmax(1), -1)}


def crepe_track(y, sr, tuning, capacity="full", step_ms=10):
    import crepe
    y16 = _res(y, sr, 16000)
    t, f, c, _ = crepe.predict(y16, 16000, step_size=step_ms, viterbi=True, model_capacity=capacity, verbose=0)
    f = np.where((f >= FMIN) & (f <= FMAX), f, np.nan)
    c = np.where(np.isfinite(f), c, 0.0)
    pc, _ = pc_from_f0(f, tuning)
    return {"t": np.asarray(t, float), "f0": f, "conf": np.asarray(c, float), "P": onehot(pc, c), "pc": pc}


def pyin_track(y, sr, tuning):
    y = _res(y, sr, SR22)
    f, vflag, vprob = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=SR22, frame_length=4096, hop_length=HOP)
    t = librosa.frames_to_time(np.arange(len(f)), sr=SR22, hop_length=HOP)
    c = np.nan_to_num(vprob)
    f = np.where(vflag, f, np.nan)
    pc, _ = pc_from_f0(f, tuning)
    return {"t": t, "f0": f, "conf": c, "P": onehot(pc, c), "pc": pc}


def yin_track(y, sr, tuning):
    y = _res(y, sr, SR22)
    f = librosa.yin(y, fmin=FMIN, fmax=FMAX, sr=SR22, frame_length=4096, hop_length=HOP)
    rms = librosa.feature.rms(y=y, frame_length=4096, hop_length=HOP)[0][: len(f)]
    c = np.clip(rms / max(np.percentile(rms, 95), 1e-12), 0, 1)
    t = librosa.frames_to_time(np.arange(len(f)), sr=SR22, hop_length=HOP)
    f = np.where(c > 0.05, f, np.nan)
    pc, _ = pc_from_f0(f, tuning)
    return {"t": t, "f0": f, "conf": c, "P": onehot(pc, c), "pc": pc}


def hsum_track(y, sr, tuning, n_harm=6, decay=0.85):
    y = _res(y, sr, SR22)
    fmin = 27.5
    bpo = 36
    n_bins = bpo * 6                                  # 27.5 Hz .. 1760 Hz
    X = np.abs(librosa.cqt(y, sr=SR22, hop_length=256, fmin=fmin, n_bins=n_bins, bins_per_octave=bpo, tuning=tuning * 3.0))
    cand = np.arange(int(np.ceil(bpo * np.log2(FMIN / fmin))), int(bpo * np.log2(FMAX / fmin)) + 1)
    S = np.zeros((len(cand), X.shape[1]))
    for h in range(1, n_harm + 1):
        off = int(round(bpo * np.log2(h)))
        idx = np.clip(cand + off, 0, n_bins - 1)
        S += decay ** (h - 1) * X[idx]
    k = S.argmax(0)
    f = fmin * 2 ** (cand[k] / bpo)
    peak = S.max(0)
    conf = np.clip(peak / max(np.percentile(peak, 95), 1e-12), 0, 1)
    f = np.where(conf > 0.05, f, np.nan)
    t = librosa.frames_to_time(np.arange(X.shape[1]), sr=SR22, hop_length=256)
    pc, _ = pc_from_f0(f, tuning)
    return {"t": t, "f0": f, "conf": conf, "P": onehot(pc, conf), "pc": pc}


def combined(track, chroma, conf_hi=0.5):
    """Tracker pitch class where its confidence >= conf_hi, otherwise the chroma distribution (resampled to the
    tracker's frames), scaled by the chroma's own confidence."""
    idx = np.clip(np.searchsorted(chroma["t"], track["t"]), 0, len(chroma["t"]) - 1)
    Pc = chroma["P"][idx] * chroma["conf"][idx, None]
    hi = track["conf"] >= conf_hi
    P = np.where(hi[:, None], track["P"], Pc)
    conf = np.where(hi, track["conf"], chroma["conf"][idx])
    return {"t": track["t"], "f0": np.where(hi, track["f0"], np.nan), "conf": conf, "P": P,
            "pc": np.where(P.sum(1) > 0, P.argmax(1), -1)}


EXTRACTORS = {
    "cqt_chroma": lambda y, sr, tun: cqt_chroma(y, sr, tun),
    "cqt_chroma_narrow": lambda y, sr, tun: cqt_chroma(y, sr, tun, octaves=2),
    "crepe_full": lambda y, sr, tun: crepe_track(y, sr, tun, "full"),
    "crepe_tiny": lambda y, sr, tun: crepe_track(y, sr, tun, "tiny"),
    "pyin": pyin_track,
    "yin": yin_track,
    "hsum": hsum_track,
}


def run_all(y, sr, tuning, which=None) -> Dict[str, Dict]:
    out = {}
    for name, fn in EXTRACTORS.items():
        if which and name not in which:
            continue
        t0 = time.perf_counter()
        out[name] = fn(y, sr, tuning)
        out[name]["seconds"] = time.perf_counter() - t0
    if "crepe_full" in out and "cqt_chroma" in out:
        out["combined_crepe_chroma"] = combined(out["crepe_full"], out["cqt_chroma"])
        out["combined_crepe_chroma"]["seconds"] = out["crepe_full"]["seconds"] + out["cqt_chroma"]["seconds"]
    if "crepe_tiny" in out and "cqt_chroma" in out:
        out["combined_tinycrepe_chroma"] = combined(out["crepe_tiny"], out["cqt_chroma"])
        out["combined_tinycrepe_chroma"]["seconds"] = out["crepe_tiny"]["seconds"] + out["cqt_chroma"]["seconds"]
    if "pyin" in out and "cqt_chroma" in out:
        out["combined_pyin_chroma"] = combined(out["pyin"], out["cqt_chroma"])
        out["combined_pyin_chroma"]["seconds"] = out["pyin"]["seconds"] + out["cqt_chroma"]["seconds"]
    return out
