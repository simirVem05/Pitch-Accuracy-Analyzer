from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


VOCAL_STEM = "vocals"
REQUIRED_STEMS = ("vocals", "other", "bass")


@dataclass(frozen=True)
class Stems:
    """
    Mono float32 waveforms at `sample_rate`. `other` (pitched accompaniment without bass) is
    the harmonic reference; `bass` is separated but deliberately not mixed into the chroma
    (see harmony.py); `percussive` (drums) is used only for beat tracking.
    """

    vocals: np.ndarray
    other: np.ndarray
    bass: np.ndarray
    percussive: np.ndarray
    sample_rate: int

    @property
    def duration_s(self) -> float:
        return float(len(self.vocals)) / float(self.sample_rate)


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _to_mono(wav: torch.Tensor) -> np.ndarray:
    if wav.ndim == 2:
        wav = wav.mean(dim=0)
    return wav.detach().to("cpu", torch.float32).numpy()


def separate(audio_path: str, model_name: Optional[str] = None) -> Stems:
    """
    Split a full mix into vocals / other / bass / drums with Demucs (default `htdemucs`).
    Raises ValueError for a file Demucs cannot decode as audio.
    """
    from demucs import api

    model_name = model_name or os.getenv("DEMUCS_MODEL", "htdemucs")
    device = os.getenv("DEMUCS_DEVICE") or _pick_device()

    separator = api.Separator(model=model_name, device=device, progress=False)
    try:
        _origin, sources = separator.separate_audio_file(audio_path)
    except api.LoadAudioError as e:
        raise ValueError("The uploaded file could not be decoded as audio.") from e

    missing = [s for s in REQUIRED_STEMS if s not in sources]
    if missing:
        raise RuntimeError(
            f"Demucs model '{model_name}' did not return required stems: {missing}. "
            f"Got: {sorted(sources)}"
        )

    return Stems(
        vocals=_to_mono(sources[VOCAL_STEM]),
        other=_to_mono(sources["other"]),
        bass=_to_mono(sources["bass"]),
        percussive=_to_mono(sources["drums"]) if "drums" in sources else np.zeros(0, dtype=np.float32),
        sample_rate=int(separator.samplerate),
    )
