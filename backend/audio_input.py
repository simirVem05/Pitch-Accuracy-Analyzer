"""
Stage 1 -- audio ingestion: probe the uploaded file before the minutes-long separation runs, and check the
separated stems afterwards.

  probe_audio(path)   duration, sample rate and channels from the container header (soundfile/libsndfile:
                      WAV, FLAC, OGG/Opus, AIFF, MP3). Formats libsndfile cannot read (M4A/AAC) are left to
                      Demucs's own decoder (ffmpeg) and are checked after separation instead.
  check_stems(stems)  the decoded audio is long enough, within the processing limit, and not silent.

Every failure is a ValueError with a user-facing message (API 422); nothing is scored from a file that
could not be decoded.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np

# Shorter than this cannot hold a beat grid or a note sequence worth scoring.
MIN_DURATION_S = 2.0
# Separation is minutes of CPU per song and the request is synchronous (no job queue); 20 minutes keeps
# a single request within practical limits. Longer recordings are rejected, not truncated.
MAX_DURATION_S = 20 * 60.0
# Peak amplitude below which the separated mix is treated as digital silence.
SILENCE_PEAK = 1e-6


@dataclass(frozen=True)
class AudioInfo:
    probed: bool                         # header read before separation
    container: Optional[str]
    duration_s: Optional[float]
    sample_rate: Optional[int]
    channels: Optional[int]
    decoded_duration_s: Optional[float] = None    # from the separated stems
    decoded_sample_rate: Optional[int] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _check_duration(d: float) -> None:
    if d < MIN_DURATION_S:
        raise ValueError(f"The audio is too short to analyse ({d:.1f} s; at least {MIN_DURATION_S:.0f} s is needed).")
    if d > MAX_DURATION_S:
        raise ValueError(f"The audio is too long to analyse ({d / 60:.1f} min; the limit is {MAX_DURATION_S / 60:.0f} min).")


def probe_audio(path: str) -> AudioInfo:
    """Read the header. Raises ValueError for a readable header that describes unusable audio."""
    import soundfile as sf
    try:
        info = sf.info(path)
    except Exception:                    # not a libsndfile format (or corrupt): Demucs decides after
        return AudioInfo(False, None, None, None, None)
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError("The uploaded file contains no audio.")
    d = float(info.frames) / float(info.samplerate)
    _check_duration(d)
    return AudioInfo(True, str(info.format), d, int(info.samplerate), int(info.channels))


def check_stems(stems, info: AudioInfo) -> AudioInfo:
    """Duration limits and digital silence on the decoded, separated audio."""
    d = stems.duration_s
    _check_duration(d)
    peak = max(float(np.max(np.abs(x))) if x.size else 0.0 for x in (stems.vocals, stems.other, stems.bass, stems.percussive))
    if peak < SILENCE_PEAK:
        raise ValueError("The audio is silent.")
    return AudioInfo(info.probed, info.container, info.duration_s, info.sample_rate, info.channels, d, int(stems.sample_rate))
