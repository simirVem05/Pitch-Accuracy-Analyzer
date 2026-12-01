from __future__ import annotations

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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

        result = run_analysis(tmp_path, include_diagnostics=diagnostics)
        return AnalyzeResponse(**result)

    except HTTPException:
        raise
    except Axis2ModelUnavailable as e:
        log.error("Axis 2 model unavailable: %s", e)
        raise HTTPException(status_code=503, detail="The intonation model is not available on this server.")
    except Axis1ModelUnavailable as e:
        log.error("Axis 1 chord transitions unavailable: %s", e)
        raise HTTPException(status_code=503, detail="The harmonic-fit model is not available on this server.")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception:
        log.exception("Analysis failed")
        raise HTTPException(status_code=500, detail="Analysis failed. See server logs for details.")
    finally:
        file.file.close()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
