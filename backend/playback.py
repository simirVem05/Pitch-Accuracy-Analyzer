"""
Temporary playback stems for the dashboard (vocals, instrumental), written from the stems the analysis already
separated -- Demucs is never run again for playback. Opt-in per request (`stems=true` on POST /analyze).

Lifecycle, all bounded so an abandoned browser tab cannot fill the disk:
  * one directory per analysis under STORE_DIR, named by an unguessable random id;
  * written to a staging directory and renamed into place, so a reader never sees a partial set;
  * deleted by DELETE /playback/{id} (the frontend calls it when the user analyses another recording or
    leaves the page), or by the sweep once older than TTL_S, or when more than MAX_STORED sets exist;
  * the sweep runs at startup, before every new set is written, and on every read.

The files are 16-bit PCM WAV at the separation rate. They are derived from the user's upload and are never
retained beyond the TTL. Nothing here reads or changes any analysis output.
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from separation import Stems

# Long enough to review one recording; short enough that an abandoned session is cleaned up within the hour.
TTL_S = 60 * 60
# At most this many stored analyses; the oldest are removed first. Bounds disk use under repeated uploads
# (a 20-minute song is about 2 x 106 MB at 44.1 kHz mono 16-bit).
MAX_STORED = 4
STEM_NAMES = ("vocals", "instrumental")
STORE_DIR = Path(os.getenv("PLAYBACK_STEMS_DIR") or (Path(tempfile.gettempdir()) / "pitch-accuracy-analyzer-playback"))
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{20,64}$")
_STAGING_PREFIX = ".staging-"


def _store() -> Path:
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    return STORE_DIR


def valid_id(stems_id: str) -> bool:
    return bool(_ID_RE.fullmatch(stems_id or ""))


def _to_pcm16(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)


def sweep(now: Optional[float] = None) -> None:
    """Delete expired sets, abandoned staging directories, and every set beyond the newest MAX_STORED."""
    now = time.time() if now is None else now
    root = _store()
    sets = []
    for p in root.iterdir():
        if not p.is_dir():
            continue
        try:
            age = now - p.stat().st_mtime
        except FileNotFoundError:
            continue
        if p.name.startswith(_STAGING_PREFIX):
            if age > TTL_S:
                shutil.rmtree(p, ignore_errors=True)
            continue
        if age > TTL_S or not valid_id(p.name):
            shutil.rmtree(p, ignore_errors=True)
        else:
            sets.append((p.stat().st_mtime, p))
    for _, p in sorted(sets, reverse=True)[MAX_STORED:]:
        shutil.rmtree(p, ignore_errors=True)


def write_stems(stems: Stems) -> Dict[str, object]:
    """Write vocals and the instrumental (other + bass + drums) and return the playback descriptor."""
    from scipy.io import wavfile

    sweep()
    stems_id = secrets.token_urlsafe(24)
    staging = Path(tempfile.mkdtemp(prefix=_STAGING_PREFIX, dir=_store()))
    try:
        n = min(len(stems.vocals), len(stems.other), len(stems.bass), len(stems.percussive))
        instrumental = stems.other[:n] + stems.bass[:n] + stems.percussive[:n]
        wavfile.write(staging / "vocals.wav", int(stems.sample_rate), _to_pcm16(stems.vocals[:n]))
        wavfile.write(staging / "instrumental.wav", int(stems.sample_rate), _to_pcm16(instrumental))
        os.replace(staging, _store() / stems_id)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"stems_id": stems_id, "stems": list(STEM_NAMES), "sample_rate": int(stems.sample_rate),
            "format": "audio/wav", "expires_in_s": TTL_S}


def stem_path(stems_id: str, name: str) -> Optional[Path]:
    """Path of a stored stem, or None if the id/name is invalid, unknown or expired."""
    if not valid_id(stems_id) or name not in STEM_NAMES:
        return None
    sweep()
    p = _store() / stems_id / f"{name}.wav"
    return p if p.is_file() else None


def delete(stems_id: str) -> bool:
    if not valid_id(stems_id):
        return False
    p = _store() / stems_id
    existed = p.is_dir()
    shutil.rmtree(p, ignore_errors=True)
    return existed
