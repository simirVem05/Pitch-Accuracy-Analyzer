#!/usr/bin/env python3
"""
Stage-by-stage runtime and peak memory of the production pipeline on Paradise (3.6 min), run alone on an idle
machine. Every stage calls the production function; nothing is mocked. Demucs is timed on the mp3, the rest on the
resulting stems. -> results/performance.json
"""
from __future__ import annotations

import json
import platform
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "backend"))
MP3 = REPO / "data/real_audio_validation/Sade - Paradise - Official - 1988.mp3"


def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def main():
    import librosa
    import torch
    import accompaniment as ACC
    import axis1_chord as AX
    import axis2_features as F
    import axis2_model as M
    import chord_hmm as CH
    import harmony as HM
    from audio_input import check_stems, probe_audio
    from bass import aggregate_longest, extract_bass_track
    from chord_evidence import beat_segments, segment_mean_chroma
    from note_segmentation import segment_notes
    from preprocess import detect_pitch
    from separation import separate
    T, mem = {}, {}

    def lap(name, fn, *a, **k):
        t0 = time.perf_counter()
        out = fn(*a, **k)
        T[name] = time.perf_counter() - t0
        mem[name] = rss_mb()
        return out

    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    model = lap("load_axis2_model", M.load_model)
    lap("load_axis1_transitions", CH.load_transitions)
    info = lap("probe_audio", probe_audio, str(MP3))
    stems = lap("demucs_separation", separate, str(MP3))
    lap("check_stems", check_stems, stems, info)
    sr = stems.sample_rate
    y = lap("resample_other", HM._resample, stems.other, sr)
    tun = lap("tuning_estimate", HM.estimate_tuning_semitones, y, HM.CHROMA_SR)
    lap("cens_chroma", HM._cens, y, tun)
    v22 = HM._resample(stems.vocals, sr)
    sal = HM._cens(y, tun)
    ft = librosa.frames_to_time(np.arange(sal.shape[1]), sr=HM.CHROMA_SR, hop_length=HM.CHROMA_HOP)
    lap("accompaniment_guard", ACC.assess_accompaniment, y, v22, HM.CHROMA_SR, sal, ft)
    lap("beat_tracking", HM._track_beats, HM._resample(stems.percussive, sr), HM.CHROMA_SR)
    ctx = lap("harmonic_context_total", HM.build_harmonic_context, stems.other, stems.percussive, sr, vocals=stems.vocals)
    track = lap("crepe_vocal", detect_pitch, stems.vocals, sr)
    notes = lap("note_segmentation", segment_notes, track.time, track.frequency, ctx.tuning_semitones, confidence=track.confidence)
    mask, _ = lap("local_reference_mask", HM.local_reference_mask, notes, ctx)
    bt = lap("pyin_bass", extract_bass_track, stems.bass, sr, ctx.tuning_semitones)
    edges = beat_segments(ctx.frame_times, ctx.beat_times)
    V = segment_mean_chroma(ctx.salience, ctx.frame_times, edges)
    b, q = lap("bass_aggregation", aggregate_longest, bt, edges)
    silent = AX.silent_segments(ctx.accompaniment_band_energy, ctx.frame_times, edges)
    lap("chord_inference_hmm", CH.infer, V, b, q, silent=silent)
    lap("axis1_total", AX.score_harmonic_fit, notes, ctx.salience, ctx.frame_times, ctx.beat_times, bt, tempo_bpm=ctx.tempo_bpm,
        tuning_cents=ctx.tuning_cents, has_accompaniment=ctx.has_accompaniment, note_reference_mask=mask,
        accompaniment_band_energy=ctx.accompaniment_band_energy)
    lap("axis2_features_only", F.extract, notes)
    lap("axis2_total", M.score_notes, notes, model, tuning_source=ctx.tuning_source)
    dur = stems.duration_s
    stage_keys = ["probe_audio", "demucs_separation", "check_stems", "harmonic_context_total", "crepe_vocal", "note_segmentation",
                  "local_reference_mask", "pyin_bass", "axis1_total", "axis2_total"]
    out = {"audio_duration_s": dur, "platform": {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version(),
                                                 "torch_mps": bool(torch.backends.mps.is_available())},
           "seconds": T, "seconds_per_audio_minute": {k: v / dur * 60 for k, v in T.items()},
           "pipeline_total_s": sum(T[k] for k in stage_keys), "peak_rss_mb_after_stage": mem,
           "segments": int(len(edges) - 1), "notes": len(notes)}
    p = Path(__file__).resolve().parent / "results" / "performance.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
