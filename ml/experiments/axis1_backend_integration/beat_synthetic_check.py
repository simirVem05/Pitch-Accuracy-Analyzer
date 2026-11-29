"""
Fresh-analysis beat-tracking behaviour on synthetic audio, through the unmodified
production harmony.build_harmonic_context (librosa.beat.beat_track on the drums stem).

Cases: drums throughout; drums entering half way; drums leaving half way; a silent
drums stem (Demucs always returns one, so production's harmony fallback never runs);
and click tempi of 60 / 90 / 120 / 180 BPM to probe tempo quantization and octave
choice. Synthetic audio only -- this demonstrates mechanisms, not real-song rates.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "backend"), str(REPO / "backend" / "tests")]
import harmony  # noqa: E402
import synthetic as SYN  # noqa: E402

DUR = 24.0
CHORDS = [(a, a + 3.0, pcs) for a, pcs in zip(np.arange(0, DUR, 3.0), [(0, 4, 7), (5, 9, 0), (7, 11, 2), (0, 4, 7)] * 2)]


def run(perc, label, true_bpm=None, onset=0.0, offset=DUR):
    other = SYN.chord_audio(DUR, chords=CHORDS)
    ctx = harmony.build_harmonic_context(other, perc, SYN.SR, vocals=SYN.vocal_audio(DUR))
    b = ctx.beat_times
    out = {"case": label, "n_beats": int(b.size), "first_beat_s": float(b[0]) if b.size else None,
           "last_beat_s": float(b[-1]) if b.size else None, "tempo_bpm": round(float(ctx.tempo_bpm), 2),
           "drums_span_s": [onset, offset]}
    if true_bpm:
        out["true_bpm"] = true_bpm
        out["tempo_ratio"] = round(float(ctx.tempo_bpm) / true_bpm, 4)
    if b.size >= 2:
        out["mean_ibi_bpm"] = round(60.0 / float((b[-1] - b[0]) / (b.size - 1)), 2)
    return out


def main() -> int:
    n = int(DUR * SYN.SR)
    full = SYN.click_track(DUR, 120.0)
    half_in = full.copy()
    half_in[: n // 2] = 0.0
    half_out = full.copy()
    half_out[n // 2:] = 0.0
    res = [run(full, "drums throughout, 120 BPM", 120.0),
           run(half_in, "drums enter at 12 s", 120.0, onset=12.0),
           run(half_out, "drums stop at 12 s", 120.0, offset=12.0),
           run(np.zeros(n, np.float32), "silent drums stem", None, onset=None, offset=None),
           run((1e-4 * np.random.default_rng(0).standard_normal(n)).astype(np.float32), "drums stem = faint noise (separation residue)", None, onset=None, offset=None)]
    for bpm in (60.0, 90.0, 120.0, 180.0):
        res.append(run(SYN.click_track(DUR, bpm), f"clicks {bpm:.0f} BPM", bpm))
    (HERE / "beat_synthetic_results.json").write_text(json.dumps(res, indent=1))
    for r in res:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
