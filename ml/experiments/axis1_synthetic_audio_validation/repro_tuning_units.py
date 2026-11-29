"""
Minimal reproduction: production CENS applies only 1/3 of the estimated tuning correction.

harmony.build_harmonic_context does
    tuning = librosa.estimate_tuning(y=y, sr=sr)                # fractions of a 12-TET semitone
    librosa.feature.chroma_cens(y=y, ..., tuning=tuning)        # forwarded to chroma_cqt(bins_per_octave=36)
and librosa's CQT interprets `tuning` in fractions of ITS bin (fmin * 2**(tuning / bins_per_octave)),
i.e. 1/36 octave. So a +0.40 semitone estimate shifts the analysis grid by only +13.3 cents.
note_segmentation.hz_to_midi_float subtracts the full offset, so vocal pitch classes and chroma
end up on grids that differ by 2/3 of the tuning offset.

Signal: a C major triad (C4 E4 G4 + C5, 6 harmonics each) detuned by -40 / 0 / +40 cents.
Prints the tuning estimate and the normalized mean chroma: production (as called), and with the
tuning given in CQT-bin units (tuning * 3), which is the candidate fix (NOT applied in production).
"""

from __future__ import annotations

import sys
from pathlib import Path

import librosa
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "backend"))
import harmony  # noqa: E402

SR = 22050
PCN = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def triad(cents: float, dur: float = 4.0) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for m in (60, 64, 67, 72):
        f = 440 * 2 ** ((m - 69 + cents / 100) / 12)
        for k in range(1, 7):
            y += 0.6 ** (k - 1) * np.sin(2 * np.pi * k * f * t)
    return (0.1 * y / np.max(np.abs(y))).astype(np.float32)


def show(label: str, c: np.ndarray) -> str:
    m = c.mean(axis=1)
    m = m / m.max()
    top = ", ".join(f"{PCN[i]} {m[i]:.2f}" for i in np.argsort(-m)[:5])
    leak = float(np.sum(np.delete(m, [0, 4, 7])))
    return f"{label:<38} top5: {top}   non-chord-tone mass {leak:.2f}"


def main() -> int:
    for cents in (-40.0, 0.0, 40.0):
        y = triad(cents)
        ctx = harmony.build_harmonic_context(y, np.zeros(0, np.float32), SR)
        print(f"detune {cents:+.0f} c: estimate_tuning = {ctx.tuning_semitones:+.3f} semitone "
              f"(= {ctx.tuning_cents:+.1f} c); applied to CENS: {ctx.tuning_cents / 3:+.1f} c")
        print("   " + show("production CENS (tuning as passed)", ctx.salience))
        fixed = librosa.feature.chroma_cens(y=y, sr=SR, hop_length=harmony.CHROMA_HOP, tuning=ctx.tuning_semitones * 3.0)
        print("   " + show("candidate fix (tuning * 3, CQT-bin units)", fixed))
        auto = librosa.feature.chroma_cens(y=y, sr=SR, hop_length=harmony.CHROMA_HOP)
        print("   " + show("librosa auto-estimate (tuning=None)", auto))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
