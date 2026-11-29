"""
Run the real production pipeline with the experimental chord_v1 Axis 1 on one audio file
and write diagnostics. Intended for a recording you place in data/real_audio_validation/.

  python scripts/analyze_real_audio_chord_v1.py data/real_audio_validation/<file>.mp3 [--save-stems] [--with-report] [--harmonic-profile v2|v1_historical]

Pipeline (nothing mocked): Demucs -> CENS chroma -> beat tracking -> CREPE -> v1 segmentation
-> legacy Axis 1 + chord_v1 + Axis 2. Production functions are only wrapped to *record*
the harmonic context so the per-beat chord timeline can be written. The Gemini report is
off unless --with-report is given (that sends the numeric metrics to Google's API).

Outputs (default: data/real_audio_validation/<file stem>_chord_v1/):
  metrics.json          full metrics incl. metrics["axis1_chord_v1"] with per-note debug hypotheses
  chord_timeline.json   per beat segment: time span, tracked/extrapolated, evidence status, top-3 chords
  graph_points.json     the Axis 2 chart points
  summary.txt           the printed summary
  stems/*.wav           Demucs stems (only with --save-stems)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message=r".*encountered in matmul")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--save-stems", action="store_true")
    ap.add_argument("--with-report", action="store_true", help="also generate the Gemini report (network call)")
    ap.add_argument("--harmonic-profile", default="v2", choices=("v2", "v1_historical"))
    args = ap.parse_args()
    audio = Path(args.audio).resolve()
    if not audio.is_file():
        print(f"Audio file not found: {audio}\nPlace a recording in data/real_audio_validation/ first.", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else REPO / "data" / "real_audio_validation" / f"{audio.stem}_chord_v1"
    out.mkdir(parents=True, exist_ok=True)

    import main as M
    import axis1_chord as AX
    rec = {}
    orig_ctx, orig_sep = M.build_harmonic_context, M.separate

    def rec_ctx(*a, **k):
        rec["ctx"] = orig_ctx(*a, **k)
        return rec["ctx"]

    def rec_sep(p):
        rec["stems"] = orig_sep(p)
        return rec["stems"]

    M.build_harmonic_context, M.separate = rec_ctx, rec_sep
    random.seed(0)
    np.random.seed(0)
    try:
        import torch
        torch.manual_seed(0)
    except Exception:
        pass
    t0 = time.perf_counter()
    try:
        graph, metrics, report = M.run_backend(str(audio), with_report=args.with_report, axis1_method="chord_v1", axis1_debug=True,
                                             harmonic_profile=args.harmonic_profile)
    finally:
        M.build_harmonic_context, M.separate = orig_ctx, orig_sep
    runtime = time.perf_counter() - t0

    ctx = rec["ctx"]
    edges = AX.beat_segments(ctx.frame_times, ctx.beat_times)
    v = AX.segment_mean_chroma(ctx.salience, ctx.frame_times, edges)
    st = AX.segment_state(v)
    b = ctx.beat_times
    timeline = []
    for j in range(len(edges) - 1):
        W = st.weights[j]
        top = []
        if np.isfinite(W[0]):
            for k in np.argsort(-W, kind="stable")[:3]:
                top.append({"chord": AX.VOCAB.names[k], "weight": float(W[k]), "pearson_fit": float(st.r[j, k]),
                            "excess_fit": float(st.c[j, k]), "eligible": bool(st.S[j, k])})
        tracked = bool(b.size >= 2 and edges[j] >= b[0] - 1e-9 and edges[j + 1] <= b[-1] + 1e-9)
        timeline.append({"start_s": float(edges[j]), "end_s": float(edges[j + 1]), "beat_grid": "tracked" if tracked else "extrapolated",
                         "status": str(st.status[j]), "top3": top,
                         "weight_kind": "excess-fit share" if st.status[j] == AX.STATUS_CHORD else
                                        "softmax(fit/0.02) weight, NOT a probability" if st.status[j] == AX.STATUS_LOW else None})
    (out / "metrics.json").write_text(json.dumps(M._to_jsonable(metrics), indent=1, allow_nan=False))
    (out / "chord_timeline.json").write_text(json.dumps(timeline, indent=1))
    (out / "graph_points.json").write_text(json.dumps(M._to_jsonable(graph)))
    if args.with_report:
        (out / "report.txt").write_text(report)
    if args.save_stems:
        import soundfile as sf
        sd = out / "stems"
        sd.mkdir(exist_ok=True)
        s_ = rec["stems"]
        for name, y in (("vocals", s_.vocals), ("other", s_.other), ("bass", s_.bass), ("drums", s_.percussive)):
            sf.write(str(sd / f"{name}.wav"), y, s_.sample_rate, subtype="FLOAT")

    c = metrics["axis1_chord_v1"]
    sm, bd, td = c["summary"], c["diagnostics"]["beats"], c["diagnostics"]["tuning"]
    fmt = lambda x, d=3: "n/a" if x is None else f"{x:.{d}f}"  # noqa: E731
    lines = [f"file                      {audio.name}", f"runtime                   {runtime:.0f} s",
             "--- Axis 1 (experimental chord_v1; ordinal 0-1, NOT a percentage, not listener-validated)",
             f"status                    {sm['status']}",
             f"harmonic compat. index    {fmt(sm['harmonic_compatibility_index'])}",
             f"rule band of the index    [{fmt(sm['rule_band_index'][0]) if sm.get('rule_band_index') else 'n/a'}, {fmt(sm['rule_band_index'][1]) if sm.get('rule_band_index') else 'n/a'}]",
             f"mean identity spread      {fmt(sm.get('mean_chord_identity_spread'))}",
             f"context-adjusted index    {fmt(sm.get('context_adjusted_index'))}  (rules: {', '.join(sm.get('context_rules') or [])}; lifted {sm.get('notes_context_lifted')})",
             f"notes scored              {sm['notes_scored']} / {sm['notes_total']}  (scored note time {fmt(sm['scored_note_time_share'])})",
             f"note time by evidence     {json.dumps({k: (round(v, 3) if v is not None else None) for k, v in (sm.get('note_time_share_by_status') or {}).items()})}",
             f"song time by evidence     {json.dumps({k: round(v, 3) for k, v in (sm.get('song_time_share_by_status') or {}).items()})}",
             f"unscored reason           {sm.get('unscored_reason')}" if sm.get('unscored_reason') else "unscored reason           -",
             "--- harmonic reference (v2 profile)",
             f"accompaniment             {(metrics.get('harmonic_reference') or {}).get('accompaniment_status')}  trusted={(metrics.get('harmonic_reference') or {}).get('accompaniment_trusted')}  "
             f"band level {fmt((metrics.get('harmonic_reference') or {}).get('level_ratio_band'), 4)}  chord-evidence share {fmt((metrics.get('harmonic_reference') or {}).get('chord_evidence_share'))}  "
             f"local low-level share {fmt((metrics.get('harmonic_reference') or {}).get('local_low_level_share'))}",
             f"tuning                    source {(metrics.get('harmonic_reference') or {}).get('tuning_source')}  estimate {fmt((metrics.get('harmonic_reference') or {}).get('tuning_estimate_cents'), 1)} c  "
             f"used {fmt((metrics.get('harmonic_reference') or {}).get('tuning_used_cents'), 1)} c  chroma {(metrics.get('harmonic_reference') or {}).get('chroma_version')}",
             "--- legacy Axis 1 and Axis 2 (production fields, unchanged)",
             f"key_compliance (legacy)   {fmt(metrics['key_compliance'])}",
             f"intonation_accuracy       {fmt(metrics['intonation_accuracy'])}   median |dev| {metrics['median_cents_deviation']:.1f} c   voiced coverage {metrics['voiced_coverage']:.2f}",
             "--- diagnostics"]
    if bd:
        lines += [f"beats tracked             {bd['n_tracked_beats']}  span {bd.get('tracked_span_s')}  share {fmt(bd.get('tracked_span_share'))}",
                  f"extrapolated note time    {fmt(bd.get('extrapolated_note_time_share'))}",
                  f"tempo reported / mean-IBI {fmt(bd.get('tempo_bpm_reported'), 1)} / {fmt(bd.get('tempo_bpm_from_mean_ibi'), 1)} BPM  outside 70-170: {bd.get('tempo_outside_typical_range')}"]
    lines += [f"tuning offset             {td['tuning_offset_cents']:+.1f} c  near quarter tone: {td['near_quarter_tone']}  note time >40 c off-grid: {fmt(td.get('note_time_share_near_half_semitone'))}",
              "--- chord timeline (top chord per run of beats; see chord_timeline.json)"]
    run = None
    for seg in timeline:
        name = seg["top3"][0]["chord"] if seg["top3"] else "-"
        key = (name, seg["status"])
        if run and run[0] == key:
            run[2] = seg["end_s"]
        else:
            if run:
                lines.append(f"  {run[1]:7.2f}-{run[2]:7.2f}  {run[0][0]:<12} {run[0][1]}")
            run = [key, seg["start_s"], seg["end_s"]]
    if run:
        lines.append(f"  {run[1]:7.2f}-{run[2]:7.2f}  {run[0][0]:<12} {run[0][1]}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text if len(lines) < 80 else "\n".join(lines[:60] + [f"  ... ({len(lines) - 60} more lines in summary.txt)"]))
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
