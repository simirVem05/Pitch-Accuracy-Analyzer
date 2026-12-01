#!/usr/bin/env python3
"""
Regression / integration check of the production Axis 1 on the controlled bass suite (BS; 20 conditions x 2
variants, clean stems and real Demucs stems; data/experiment_archives/axis1_bass_aware_inference/suite/).

Runs the PRODUCTION path from the stems: harmony.build_harmonic_context (tuning, CENS, guard, beats) ->
bass.extract_bass_track (pYIN) -> chord_hmm.infer (with the silent-segment correction). Per beat segment, the
compatibility vector H is compared with the generated chord's own Table B row (supported reference), and the
top interpretation's root with the generated root. A second run with the bass reliability forced to 0 shows the
bass contribution. BS eval was consumed by the research evaluation; this is NOT new evidence and nothing is
tuned on it. -> results/bass_suite_regression.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "backend"))
import axis1_chord as AX  # noqa: E402
import bass as BS  # noqa: E402
import chord_hmm as CH  # noqa: E402
import harmony  # noqa: E402
from chord_evidence import beat_segments, segment_mean_chroma  # noqa: E402
from chord_vocabulary import INTERPRETATIONS, QUALITY_NAMES, ROOT, ROWS  # noqa: E402

SUITE = REPO / "data/experiment_archives/axis1_bass_aware_inference/suite"


def evaluate(ci, edges, gt):
    rows = []
    for j in range(len(edges) - 1):
        a, b = edges[j], edges[j + 1]
        ov = [(min(b, c["end_s"]) - max(a, c["start_s"]), c) for c in gt["chords"]]
        o, ch = max(ov, key=lambda x: x[0])
        if o <= 0 or ci.abstained[j]:
            continue
        ref = ROWS[QUALITY_NAMES.index(ch["quality"]) * 12 + ch["root"]]
        top = int(np.argmax(ci.weights[j]))
        dur_beats = (ch["end_s"] - ch["start_s"]) / (60.0 / gt["tempo"])
        rows.append((o, float(np.mean(np.abs(ci.H[j] - ref))), ROOT[top] == ch["root"],
                     INTERPRETATIONS[top] == (ch["quality"], ch["root"]), dur_beats <= 1.01))
    if not rows:
        return None
    w = np.array([r[0] for r in rows])
    f = lambda k, m=None: float(np.average([r[k] for r in rows], weights=w)) if m is None else (  # noqa: E731
        float(np.average([r[k] for r, mm in zip(rows, m) if mm], weights=w[m])) if np.any(m) else None)
    one = np.array([r[4] for r in rows])
    return {"compat_mae": f(1), "root_accuracy": f(2), "exact_interpretation": f(3), "one_beat_compat_mae": f(1, one),
            "scored_time_s": float(w.sum())}


def main():
    out, by = {}, defaultdict(lambda: defaultdict(list))
    for d in sorted(SUITE.iterdir()):
        if not (d / "ground_truth.json").exists():
            continue
        gt = json.load(open(d / "ground_truth.json"))
        for cond in ("clean", "demucs"):
            import soundfile as sf
            sub = d if cond == "clean" else d / "demucs"
            st = {k: sf.read(str(sub / f"{k}.wav"), dtype="float32") for k in ("vocals", "other", "drums", "bass")}
            sr = st["other"][1]
            ctx = harmony.build_harmonic_context(st["other"][0], st["drums"][0], sr, vocals=st["vocals"][0])
            edges = beat_segments(ctx.frame_times, ctx.beat_times)
            v = segment_mean_chroma(ctx.salience, ctx.frame_times, edges)
            tr = BS.extract_bass_track(st["bass"][0], st["bass"][1], ctx.tuning_semitones)
            b, q = BS.aggregate_longest(tr, edges)
            silent = AX.silent_segments(ctx.accompaniment_band_energy, ctx.frame_times, edges)
            r_bass = evaluate(CH.infer(v, b, q, silent=silent), edges, gt)
            r_none = evaluate(CH.infer(v, b, np.zeros_like(q), silent=silent), edges, gt)
            rec = {"condition": gt["condition"], "variant": gt["variant"], "split": gt["split"], "cond": cond,
                   "trusted": bool(ctx.has_accompaniment), "with_bass": r_bass, "bass_reliability_zero": r_none,
                   "bass_reliable_share": float(np.mean(q >= 0.5)), "pyin_seconds": tr.seconds}
            out[f"{gt['cid']}__{cond}"] = rec
            for k in ("with_bass", "bass_reliability_zero"):
                if rec[k]:
                    for m in ("compat_mae", "root_accuracy", "exact_interpretation"):
                        by[(cond, k)][m].append(rec[k][m])
            print(gt["cid"], cond, {k: (round(rec[k]["compat_mae"], 4), round(rec[k]["root_accuracy"], 3)) if rec[k] else None
                                    for k in ("with_bass", "bass_reliability_zero")}, flush=True)
    summ = {f"{c}|{k}": {m: float(np.mean(v)) for m, v in d.items()} for (c, k), d in by.items()}
    p = Path(__file__).resolve().parent / "results" / "bass_suite_regression.json"
    p.write_text(json.dumps({"summary_mean_over_recordings": summ, "per_recording": out}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
