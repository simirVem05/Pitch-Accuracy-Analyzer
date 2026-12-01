"""
Run the canonical production pipeline on one real recording and write diagnostics. Intended for
a recording you place in data/real_audio_validation/ (Git-ignored).

  python scripts/analyze_real_audio.py data/real_audio_validation/<file>.mp3 [--out DIR] [--save-stems]
                                       [--stems-dir DIR] [--with-report]

Pipeline (nothing mocked): Demucs -> tuning / CENS chroma / accompaniment guard / beats -> CREPE ->
canonical note segmentation -> pYIN bass -> Axis 1 (chord_v2) -> frozen Axis 2 V3 model. `separate` is wrapped
only to *record* the stems. Python/numpy/torch RNGs are seeded so Demucs' random time shift is
reproducible. With --stems-dir, previously saved stems (vocals/other/bass/drums.wav) are used
instead of running Demucs, and the run is labelled as such. The Gemini report is off unless
--with-report is given (that sends the numeric results to Google's API).

Outputs (default: data/real_audio_validation/<file stem>_final/; earlier runs in *_consolidated/ are records):
  metrics.json          the response without per-note lists: axis1, axis2, audio_diagnostics
  notes.json            per-note records shared by both axes (same ids)
  chord_timeline.json   per beat segment: span, tracked/extrapolated, scored, top interpretations with cosine and
                        bass log-likelihood, root weights, bass pitch class and reliability, excess-fit diagnostic
  graph_points.json     visualizations (intonation and harmonic-fit timelines)
  axis2_features.json   per note: the 24 RF and 71 natural-offset features, expert predictions, gate weight
  axis1_hypotheses.json per note: dominant segment and its top chord interpretations
  chord_distributions.json  all 132 interpretation weights per beat segment (relative plausibilities)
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


def _seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


def _read_stems(d: Path):
    import soundfile as sf
    from separation import Stems
    ys = {}
    sr = None
    for k in ("vocals", "other", "bass", "drums"):
        y, sr = sf.read(str(d / f"{k}.wav"), dtype="float32")
        ys[k] = y if y.ndim == 1 else y.mean(axis=1)
    return Stems(vocals=ys["vocals"], other=ys["other"], bass=ys["bass"], percussive=ys["drums"], sample_rate=int(sr))


def summary_lines(r, audio_name: str, runtime: float, stems_source: str):
    a1, a2, ad = r["axis1"], r["axis2"], r["audio_diagnostics"]
    f = lambda x, d=3: "n/a" if x is None else f"{x:.{d}f}"  # noqa: E731
    band = a1.get("rule_uncertainty_band") or [None, None]
    cov = a1.get("harmonic_reference_coverage") or {}
    bass = ad.get("bass") or {}
    pt = ad.get("processing_seconds") or {}
    acc, bd, tg = ad["accompaniment"], ad.get("beats") or {}, ad.get("tuning_grid") or {}
    dd = (a2.get("deviation_distribution") or {})
    raw = a2.get("raw_target_deviation") or {}
    wc = a1.get("weighting_check") or {}
    L = [f"file                      {audio_name}", f"runtime                   {runtime:.0f} s   stems: {stems_source}",
         "--- Axis 1 harmonic fit (chord_v2; ordinal 0-1, NOT a percentage, not listener-validated)",
         f"status                    {a1['status']}" + (f"  ({a1['unscored_reason']})" if a1.get("unscored_reason") else ""),
         f"harmonic fit index        {f(a1['harmonic_fit_index'])}",
         f"rule uncertainty band     [{f(band[0])}, {f(band[1])}]",
         f"mean identity spread      {f((a1.get('chord_identity_uncertainty') or {}).get('mean_spread'))}",
         f"context-adjusted index    {f(a1.get('context_adjusted_index'))}  (rules: {', '.join(a1.get('context_rules') or [])}; lifted {a1.get('notes_context_lifted')})",
         f"notes scored              {a1['notes_scored']} / {a1['notes_total']}  (scored note time {f(a1['scored_note_coverage'])})",
         f"harmonic reference        song time with scored segments {f(cov.get('song_time_share_scored_segments'))}; "
         f"scored note time {f(cov.get('note_time_share_scored'))}",
         f"mean dominant root weight {f(a1.get('mean_dominant_root_weight'))}  (relative plausibility, not a probability)",
         f"bass                      extracted {bass.get('extracted')}; voiced frames {f(bass.get('voiced_frame_share'))}; "
         f"reliable (q>=0.5) on {f(bass.get('scored_segment_time_share_reliable'))} of scored beats; median q {f(bass.get('median_reliability_scored_segments'))}",
         f"reliable bass vs top chord {json.dumps({k: round(v, 3) for k, v in (bass.get('reliable_bass_relation_to_top_chord') or {}).items()})}",
         f"voiced-time weighted idx  {f(wc.get('index_voiced_duration_weighted'))}  (span-weighted {f(wc.get('index_note_span_weighted'))}; "
         f"scored span {f(wc.get('scored_note_span_s'), 1)} s vs voiced {f(wc.get('scored_voiced_s'), 1)} s)",
         "--- Axis 2 intonation (frozen V3 model; predicted pitch-center deviation)",
         f"status                    {a2['status']}   model {a2['model_version']}",
         f"mean |predicted| (dur-w)  {f(a2['mean_absolute_predicted_deviation_cents'], 2)} c",
         f"median |predicted|        {f(a2['median_absolute_predicted_deviation_cents'], 2)} c",
         f"mean signed predicted     {f(a2['mean_signed_predicted_deviation_cents'], 2)} c",
         f"|predicted| percentiles   {json.dumps({k: round(v, 2) for k, v in (dd.get('percentiles_abs_unweighted') or {}).items()})}",
         f"note time by |predicted|  {json.dumps({k: round(v, 3) for k, v in (dd.get('note_time_share_abs') or {}).items()})}",
         f"provisional index         {f(a2['intonation_index'])}  ({a2['intonation_index_status']}: {a2['intonation_index_definition']})",
         f"notes scored              {a2['notes_scored']} / {a2['notes_total']}  (scored note time {f(a2['scored_note_coverage'])}); "
         f"flagged {a2.get('notes_with_applicability_flags')}; warnings {a2.get('applicability_warnings')}",
         f"mean gate weight on RF    {f(a2.get('mean_gate_weight_rf'))}",
         f"raw |core| from 12-TET    median {f(raw.get('median_abs_cents'), 2)} c, duration-weighted mean {f(raw.get('mean_abs_cents_duration_weighted'), 2)} c  (different measurement)",
         "--- audio diagnostics",
         f"accompaniment             {acc['status']}  trusted={acc['trusted']}  band level {f(acc.get('level_ratio_band'), 4)}  "
         f"chord-evidence share {f(acc.get('chord_evidence_share'))}  local low-level share {f(acc.get('local_low_level_share'))}",
         f"tuning                    used {ad['tuning_offset_cents']:+.1f} c  estimate {f(ad.get('tuning_estimate_cents'), 1)} c  source {ad['tuning_source']}  chroma {ad['chroma_version']}",
         f"voiced coverage           {f(ad['voiced_coverage'])}",
         f"notes detected            {ad['notes_detected']}  (span total {f(ad['note_span_total_s'], 1)} s, voiced total {f(ad['voiced_note_total_s'], 1)} s, "
         f"without local harmonic reference {ad['notes_without_local_harmonic_reference']})"]
    if bd:
        L += [f"beats tracked             {bd.get('n_tracked_beats')}  span {bd.get('tracked_span_s')}  share {f(bd.get('tracked_span_share'))}",
              f"extrapolated note time    {f(bd.get('extrapolated_note_time_share'))}",
              f"tempo reported / mean-IBI {f(bd.get('tempo_bpm_reported'), 1)} / {f(bd.get('tempo_bpm_from_mean_ibi'), 1)} BPM  outside 70-170: {bd.get('tempo_outside_typical_range')}"]
    L += [f"tuning grid               near quarter tone: {tg.get('near_quarter_tone')}  note time >40 c off-grid: {f(tg.get('note_time_share_near_half_semitone'))}",
          "--- processing time (s)",
          "  " + "  ".join(f"{k[:-2] if k.endswith('_s') else k} {v:.1f}" for k, v in pt.items()),
          "--- chord timeline (top interpretation per run of beats; see chord_timeline.json)"]
    run = None
    for seg in r["visualizations"]["chord_timeline"]:
        name = seg["top"]["chord"] if seg["top"] else "-"
        key = (name, "scored" if seg["scored"] else "abstained")
        if run and run[0] == key:
            run[2] = seg["end_s"]
        else:
            if run:
                L.append(f"  {run[1]:7.2f}-{run[2]:7.2f}  {run[0][0]:<12} {run[0][1]}")
            run = [key, seg["start_s"], seg["end_s"]]
    if run:
        L.append(f"  {run[1]:7.2f}-{run[2]:7.2f}  {run[0][0]:<12} {run[0][1]}")
    return L


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--save-stems", action="store_true")
    ap.add_argument("--stems-dir", help="use these saved stems instead of running Demucs")
    ap.add_argument("--with-report", action="store_true", help="also generate the Gemini report (network call)")
    args = ap.parse_args()
    audio = Path(args.audio).resolve()
    if not audio.is_file():
        print(f"Audio file not found: {audio}\nPlace a recording in data/real_audio_validation/ first.", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else REPO / "data" / "real_audio_validation" / f"{audio.stem}_final"
    out.mkdir(parents=True, exist_ok=True)

    import main as M
    rec = {}
    orig_sep = M.separate
    stems_source = "demucs (this run)"
    if args.stems_dir:
        stems_source = f"saved stems from {args.stems_dir}"
        M.separate = lambda p: rec.setdefault("stems", _read_stems(Path(args.stems_dir)))
    else:
        def rec_sep(p):
            rec["stems"] = orig_sep(p)
            return rec["stems"]
        M.separate = rec_sep
    _seed(0)
    t0 = time.perf_counter()
    try:
        r = M.run_analysis(str(audio), with_report=args.with_report, include_diagnostics=True)
    finally:
        M.separate = orig_sep
    runtime = time.perf_counter() - t0

    d = r["diagnostics"]
    metrics = {k: v for k, v in r.items() if k not in ("notes", "visualizations", "diagnostics")}
    metrics["run"] = {"runtime_s": runtime, "stems_source": stems_source, "input": audio.name}
    dump = lambda name, obj: (out / name).write_text(json.dumps(obj, indent=1, allow_nan=False))  # noqa: E731
    dump("metrics.json", metrics)
    dump("notes.json", r["notes"])
    dump("chord_timeline.json", r["visualizations"]["chord_timeline"])
    dump("chord_distributions.json", d["chord_distributions"])
    dump("graph_points.json", r["visualizations"])
    dump("axis2_features.json", d["axis2"])
    dump("axis1_hypotheses.json", {"config": d["axis1_config"], "segments": d["axis1_segments"], "per_note": d["axis1_note_hypotheses"]})
    if args.with_report and r.get("report"):
        (out / "report.txt").write_text(r["report"])
    if args.save_stems and not args.stems_dir:
        import soundfile as sf
        sd = out / "stems"
        sd.mkdir(exist_ok=True)
        s_ = rec["stems"]
        for name, y in (("vocals", s_.vocals), ("other", s_.other), ("bass", s_.bass), ("drums", s_.percussive)):
            sf.write(str(sd / f"{name}.wav"), y, s_.sample_rate, subtype="FLOAT")

    lines = summary_lines(r, audio.name, runtime, stems_source)
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
