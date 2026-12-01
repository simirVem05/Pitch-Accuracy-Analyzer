#!/usr/bin/env python3
"""
Research-to-production parity for the bass-aware Axis 1 (backend finalization, 2026-12-01).

Compares the PRODUCTION modules (backend/bass.py, chord_hmm.py, axis1_chord.py) with the reference outputs
the frozen research implementation wrote (research_reference.py, run from the pre-migration revision):

  A  inference   176 fixtures (BS suite + P2, dev + eval, clean + Demucs): identical inputs (segment chroma,
                 informativeness, cached research pYIN track) -> bass aggregation b, q; cosine scores; bass
                 log-likelihood; logits; forward-backward weights; set weights; compatibility H
  B  extraction  fresh float64 pYIN on 88 stems (production extract_bass_track vs research pyin_track) and
                 the aggregated b, q on the research beat edges
  C  transitions production artifact vs research switch matrix
  D  Paradise    production chord inference + production note scoring on the saved stems vs the research
                 Paradise run (index, context-adjusted index, per-note H, top-chord shares)

These recordings were used in the research (dev, eval, diagnostic). This is an implementation check, not
new evidence of performance. -> ml/experiments/backend_finalization/results/axis1_parity.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "backend"))
import bass as BS  # noqa: E402
import chord_hmm as CH  # noqa: E402

REF = REPO / "data/experiment_archives/backend_finalization/research_reference"
OUT = Path(__file__).resolve().parent / "results"


def maxdiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float("inf")
    both_nan = np.isnan(a) & np.isnan(b)
    if np.any(np.isnan(a) ^ np.isnan(b)):
        return float("inf")
    d = np.abs(np.where(both_nan, 0, a) - np.where(both_nan, 0, b))
    return float(d.max()) if d.size else 0.0


def part_inference():
    keys = ("b", "q", "A", "B", "g", "Wi", "Ws", "H")
    worst = {k: 0.0 for k in keys}
    worst_other: dict = {}
    abst_changes = []
    n = 0
    files = sorted((REF / "inference").glob("*.npz"))
    for f in files:
        z = np.load(f)
        tr = BS.BassTrack(z["t"].astype(float), z["f0"].astype(float), z["conf"].astype(float), z["pc"].astype(int),
                          float(z["tuning"]))
        b, q = BS.aggregate_longest(tr, z["edges"])
        ci = CH.infer(z["V"], b, q)
        g = np.where(z["abst"][:, None], 0.0, ci.cosine / CH.COSINE_TAU + CH.BASS_BETA * ci.bass_ll)
        got = {"b": b, "q": q, "A": ci.cosine, "B": ci.bass_ll, "g": g, "Wi": ci.weights, "Ws": ci.set_weights, "H": ci.H}
        diff_rows = ci.abstained != z["abst"]
        if diff_rows.any():
            # integration correction: all-zero chroma is uninformative in production (research: Ic = 1)
            assert np.all(z["V"][diff_rows].sum(1) == 0), f.name
            abst_changes.append({"fixture": f.stem, "segments": int(diff_rows.sum()),
                                 "bass_q": [float(x) for x in z["q"][diff_rows]]})
        keep = ~diff_rows
        for k in keys:
            if k in ("Wi", "Ws", "H"):
                worst_other[k] = max(worst_other.get(k, 0.0), maxdiff(got[k][keep], z[k][keep]))
            worst[k] = max(worst[k], maxdiff(got[k][keep] if k in ("Wi", "Ws", "H") else got[k], z[k][keep] if k in ("Wi", "Ws", "H") else z[k]))
        n += 1
    g_note = "g compared after masking: production sets all-zero-chroma rows to the flat emission"
    return {"fixtures": n, "max_abs_diff": worst, "all_within_1e-12": all(v <= 1e-12 for v in worst.values()),
            "abstention_changes": abst_changes, "note": g_note}


def part_extraction():
    import soundfile as sf
    worst = {"f0_hz": 0.0, "voiced_prob": 0.0, "pc_mismatch_frames": 0, "b": 0.0, "q": 0.0}
    n, secs, audio = 0, 0.0, 0.0
    for f in sorted((REF / "extraction").glob("*.npz")):
        z = np.load(f)
        y, sr = sf.read(str(z["wav"]), dtype="float32")
        tr = BS.extract_bass_track(y, sr, float(z["tuning"]))
        secs += tr.seconds
        audio += len(y) / sr
        worst["f0_hz"] = max(worst["f0_hz"], maxdiff(tr.f0_hz, z["f0"]))
        worst["voiced_prob"] = max(worst["voiced_prob"], maxdiff(tr.voiced_prob, z["conf"]))
        worst["pc_mismatch_frames"] += int(np.sum(tr.pitch_class != z["pc"]))
        b, q = BS.aggregate_longest(tr, z["edges"])
        worst["b"] = max(worst["b"], maxdiff(b, z["b"]))
        worst["q"] = max(worst["q"], maxdiff(q, z["q"]))
        n += 1
    return {"stems": n, "max_abs_diff": worst, "pyin_seconds_per_audio_minute": secs / max(audio, 1e-9) * 60}


def part_transitions():
    A = CH.load_transitions()
    R = np.load(REF / "transitions.npz")["A"]
    return {"bitwise_equal": bool(np.array_equal(A, R)), "max_abs_diff": maxdiff(A, R), "info": CH.transitions_info()}


def part_paradise():
    import axis1_chord as AX
    import soundfile as sf
    import harmony
    D = REPO / "data/real_audio_validation/paradise_consolidated"
    z = np.load(REF / "paradise.npz")
    ref = json.load(open(REF / "paradise.json"))
    notes = json.load(open(D / "notes.json"))
    st = {k: sf.read(str(D / "stems" / f"{k}.wav"), dtype="float32") for k in ("vocals", "other", "drums", "bass")}
    sr = st["other"][1]
    ctx = harmony.build_harmonic_context(st["other"][0], st["drums"][0], sr, vocals=st["vocals"][0])
    yb = st["bass"][0]
    tr = BS.extract_bass_track(yb, st["bass"][1], ctx.tuning_semitones)
    segs = [{"start": x["start_s"], "end": x["end_s"], "pitch_class": x["pitch_class"], "target_note": x["target_midi"],
             "duration_s": x["end_s"] - x["start_s"], "core_median_cents": x.get("raw_core_deviation_cents")} for x in notes]
    local = [x["axis1"]["local_harmonic_reference"] for x in notes]
    a1 = AX.score_harmonic_fit(segs, ctx.salience, ctx.frame_times, ctx.beat_times, tr, tempo_bpm=ctx.tempo_bpm,
                               tuning_cents=ctx.tuning_cents, has_accompaniment=ctx.has_accompaniment,
                               note_reference_mask=local, include_debug=True, return_arrays=True)
    # with the integration correction (silent-accompaniment segments abstain), as production runs it
    a1c = AX.score_harmonic_fit(segs, ctx.salience, ctx.frame_times, ctx.beat_times, tr, tempo_bpm=ctx.tempo_bpm,
                                tuning_cents=ctx.tuning_cents, has_accompaniment=ctx.has_accompaniment,
                                note_reference_mask=local, accompaniment_band_energy=ctx.accompaniment_band_energy)
    H = np.array([np.nan if n["harmonic_compatibility"] is None else n["harmonic_compatibility"]
                  for n in sorted(a1["notes"], key=lambda r: r["index"])])
    tl = a1["chord_timeline"]
    seg = np.array([t["end_s"] - t["start_s"] for t in tl])
    top = [t["top"]["chord"] if t["top"] else None for t in tl]
    sc = np.array([t is not None for t in top])
    share = lambda f: float(seg[[t is not None and f(t) for t in top]].sum() / seg[sc].sum())  # noqa: E731
    roots = [t["top"]["root"] if t["top"] else None for t in tl]
    rshare = lambda r: float(seg[[x == r for x in roots]].sum() / seg[sc].sum())  # noqa: E731
    s = a1["summary"]
    return {
        "production": {"harmonic_fit_index": s["harmonic_compatibility_index"], "context_adjusted_index": s["context_adjusted_index"],
                       "notes_scored": s["notes_scored"], "F5_share": share(lambda t: t == "F5"), "F_rooted_share": rshare("F"),
                       "Bb_rooted_share": rshare("A#")},
        "research": ref,
        "per_note_H_max_abs_diff": maxdiff(H, z["per_note_H"]),
        "bass_q_max_abs_diff": maxdiff(a1["arrays"]["bass_q"], z["q"]),
        "weights_max_abs_diff": maxdiff(a1["arrays"]["weights"], z["Wi"]),
        "H_segments_max_abs_diff": maxdiff(a1["arrays"]["H"], z["H"]),
        "edges_equal": bool(np.array_equal(a1["arrays"]["edges"], z["edges"])),
        "bass_pyin_seconds": tr.seconds,
        "with_silent_segment_correction": {
            "harmonic_fit_index": a1c["summary"]["harmonic_compatibility_index"],
            "context_adjusted_index": a1c["summary"]["context_adjusted_index"],
            "notes_scored": a1c["summary"]["notes_scored"],
            "silent_segments": a1c["diagnostics"]["segments"]["abstained_silent_accompaniment"],
            "segments": a1c["diagnostics"]["segments"]["n"]},
    }


def main():
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    res = {"transitions": part_transitions()}
    print("transitions", res["transitions"]["bitwise_equal"], flush=True)
    res["inference"] = part_inference()
    print("inference", res["inference"], flush=True)
    res["paradise"] = part_paradise()
    print("paradise", json.dumps(res["paradise"], default=str)[:600], flush=True)
    if "--no-extraction" not in sys.argv:
        res["extraction"] = part_extraction()
        print("extraction", res["extraction"], flush=True)
    res["seconds"] = time.time() - t0
    (OUT / "axis1_parity.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
