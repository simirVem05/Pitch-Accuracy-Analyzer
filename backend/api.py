from __future__ import annotations

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

import playback
from axis2_model import MODEL_VERSION, Axis2ModelUnavailable, load_model
from chord_hmm import TRANSITIONS_VERSION, Axis1ModelUnavailable, load_transitions
from main import SCHEMA_VERSION, run_analysis

log = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 60 * 1024 * 1024
ALLOWED_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".aiff", ".aif"}
COPY_CHUNK = 1024 * 1024


class AnalyzeResponse(BaseModel):
    schema_version: str
    axis1: Dict[str, Any]
    axis2: Dict[str, Any]
    audio_diagnostics: Dict[str, Any]
    notes: List[Dict[str, Any]]
    visualizations: Dict[str, Any]
    report: Optional[str] = None
    diagnostics: Optional[Dict[str, Any]] = None
    # API-only (not part of the analysis schema): temporary playback stems, present only when requested.
    playback: Optional[Dict[str, Any]] = None


_model_error: Optional[str] = None
_axis1_error: Optional[str] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load and hash-verify the frozen artifacts (Axis 2 model, Axis 1 chord transitions) once at
    # startup, so the first request does not pay for them and a missing artifact is visible on /health
    # immediately. A failure is recorded, not fatal: /analyze then answers 503 rather than scoring
    # without it (there is no fallback scorer for either axis).
    global _model_error, _axis1_error
    try:
        load_model()
        _model_error = None
    except Axis2ModelUnavailable as e:
        _model_error = str(e)
        log.error("Axis 2 model unavailable: %s", e)
    try:
        load_transitions()
        _axis1_error = None
    except Axis1ModelUnavailable as e:
        _axis1_error = str(e)
        log.error("Axis 1 chord transitions unavailable: %s", e)
    try:
        playback.sweep()                     # stems left over from a previous process
    except OSError as e:
        log.warning("Playback stem sweep failed: %s", e)
    yield


app = FastAPI(title="Pitch Accuracy Analyzer API", version=SCHEMA_VERSION, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, Any]:
    ok = _model_error is None and _axis1_error is None
    return {"status": "ok" if ok else "degraded", "schema_version": SCHEMA_VERSION,
            "axis2_model": MODEL_VERSION if _model_error is None else None, "axis2_model_error": _model_error,
            "axis1_transitions": TRANSITIONS_VERSION if _axis1_error is None else None, "axis1_transitions_error": _axis1_error}


# Deliberately sync: separation and pitch tracking are minutes of blocking CPU work, so this
# must run on the threadpool rather than the event loop.
@app.post("/analyze", response_model=AnalyzeResponse, response_model_exclude_none=False)
def analyze(
    file: UploadFile = File(...),
    # Optional: include chord hypotheses, full chord distributions and Axis 2 feature vectors.
    diagnostics: bool = Form(False),
    # Optional: keep temporary vocal / instrumental playback copies of the stems this analysis separated
    # (see playback.py). Off by default, so the default behaviour still persists nothing.
    stems: bool = Form(False),
    # Optional: the external-LLM written report. On by default (unchanged behaviour); the dashboard turns it
    # off because it presents its own metric layer and must not wait on an external service.
    report: bool = Form(True),
) -> AnalyzeResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    suffix = os.path.splitext(file.filename)[1].lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(ALLOWED_SUFFIXES))}",
        )

    tmp_path = None
    stored: Dict[str, Any] = {}
    try:
        size = 0
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            # Size is enforced while streaming, so an oversized upload is never fully written.
            while chunk := file.file.read(COPY_CHUNK):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
                tmp.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        on_stems = (lambda st: stored.update(playback.write_stems(st))) if stems else None
        result = run_analysis(tmp_path, include_diagnostics=diagnostics, with_report=report, on_stems=on_stems)
        return AnalyzeResponse(**result, playback=stored or None)

    except HTTPException:
        _discard(stored)
        raise
    except Axis2ModelUnavailable as e:
        _discard(stored)
        log.error("Axis 2 model unavailable: %s", e)
        raise HTTPException(status_code=503, detail="The intonation model is not available on this server.")
    except Axis1ModelUnavailable as e:
        _discard(stored)
        log.error("Axis 1 chord transitions unavailable: %s", e)
        raise HTTPException(status_code=503, detail="The harmonic-fit model is not available on this server.")
    except ValueError as e:
        _discard(stored)
        raise HTTPException(status_code=422, detail=str(e))
    except Exception:
        _discard(stored)
        log.exception("Analysis failed")
        raise HTTPException(status_code=500, detail="Analysis failed. See server logs for details.")
    finally:
        file.file.close()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def _discard(stored: Dict[str, Any]) -> None:
    """A failed analysis keeps no playback stems."""
    if stored.get("stems_id"):
        playback.delete(stored["stems_id"])


@app.get("/playback/{stems_id}/{stem}")
def get_stem(stems_id: str, stem: str) -> FileResponse:
    path = playback.stem_path(stems_id, stem)
    if path is None:
        raise HTTPException(status_code=404, detail="Playback stem not found or expired.")
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.delete("/playback/{stems_id}", status_code=204)
def delete_stems(stems_id: str) -> Response:
    playback.delete(stems_id)                # idempotent: unknown or expired ids are already gone
    return Response(status_code=204)
