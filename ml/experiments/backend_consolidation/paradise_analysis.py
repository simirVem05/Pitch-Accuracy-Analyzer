#!/usr/bin/env python3
"""
Paradise (Sade): compare the consolidated run with the previous diagnostic run and audit each
audio-processing stage on this one real recording. Reads only Git-ignored data under
data/real_audio_validation/ and writes paradise_analysis.json there too (paradise_consolidated/).

  python ml/experiments/backend_consolidation/paradise_analysis.py

The previous run's v1 notes are re-derived exactly: CREPE is re-run on the previous run's saved
vocal stem (the same stem the new run's controlled replay used) and segmented with the
pre-consolidation v1 algorithm from git revision REF; the result is checked against the 238
notes stored in the previous metrics.json before anything is compared.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "backend"))
import axis1_chord as AX  # noqa: E402
from note_segmentation import segment_notes  # noqa: E402
from preprocess import detect_pitch  # noqa: E402

REF = "6f15b546"
RV = REPO / "data" / "real_audio_validation"
AUDIO = RV / "Sade - Paradise - Official - 1988.mp3"
OLD = RV / "Sade - Paradise - Official - 1988_chord_v1"
NEW = RV / "paradise_consolidated"
OUT = NEW / "paradise_analysis.json"   # Git-ignored: per-note detail of a commercial recording
PC = AX.PC_NAMES
FS = 6                                   # F#/Gb


def load_v1():
    src = subprocess.run(["git", "show", f"{REF}:backend/note_segmentation.py"], cwd=REPO, capture_output=True, text=True, check=True).stdout
    p = Path(tempfile.mkdtemp()) / "note_segmentation_v1.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("note_segmentation_v1", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["note_segmentation_v1"] = mod
    spec.loader.exec_module(mod)
    return mod


def read(stem_dir, name):
    import soundfile as sf
    y, sr = sf.read(str(stem_dir / f"{name}.wav"), dtype="float32")
    return (y if y.ndim == 1 else y.mean(axis=1)), sr


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def stats(v):
    v = np.asarray(v, float)
    return None if not v.size else {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
                                     "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)), "max": float(v.max())}


def main() -> int:
    old_m = json.loads((OLD / "metrics.json").read_text())
    new_m = json.loads((NEW / "metrics.json").read_text())
    new_notes = json.loads((NEW / "notes.json").read_text())
    timeline = json.loads((NEW / "chord_timeline.json").read_text())
    hyp = json.loads((NEW / "axis1_hypotheses.json").read_text())["per_note"]
    feats = json.loads((NEW / "axis2_features.json").read_text())
    tuning = new_m["audio_diagnostics"]["tuning_offset_cents"] / 100.0

    # ---------------- re-derive the CREPE track and both segmentations from the same vocal stem
    voc, sr = read(OLD / "stems", "vocals")
    track = detect_pitch(voc, sr)
    V1 = load_v1()
    v1_segs, v1_idx = V1.segment_notes_with_frame_indices(track.time, track.frequency, tuning)
    old_notes = sorted(old_m["axis1_chord_v1"]["notes"], key=lambda x: x["index"])
    v1_check = {"n_rederived": len(v1_segs), "n_stored": len(old_notes),
                "max_start_end_diff_s": float(max(max(abs(s["start"] - o["start_s"]), abs(s["end"] - o["end_s"])) for s, o in zip(v1_segs, old_notes)))
                if len(v1_segs) == len(old_notes) else None,
                "pitch_classes_identical": [s["pitch_class"] for s in v1_segs] == [o["pitch_class"] for o in old_notes]}
    v2 = segment_notes(track.time, track.frequency, tuning, confidence=track.confidence)
    v2_check = {"n_rederived": len(v2), "n_new_run": len(new_notes),
                "identical_to_new_run": len(v2) == len(new_notes) and all(abs(a["start"] - b["start_s"]) < 1e-12 and abs(a["end"] - b["end_s"]) < 1e-12
                                                                          and a["target_note"] == b["target_midi"] for a, b in zip(v2, new_notes))}
    hop = 0.02
    for s, idx in zip(v1_segs, v1_idx):
        s["voiced_s"] = idx.size * hop
        gaps = np.diff(track.time[idx])
        s["max_internal_gap_s"] = float(gaps.max()) if gaps.size else 0.0
        s["hc"] = None
    for s, o in zip(v1_segs, old_notes):
        s["hc"] = o["harmonic_compatibility"]
        s["evidence"] = o["evidence_status"]
        s["top"] = ((o.get("debug") or {}).get("top_hypotheses") or [{}])[0].get("chord")

    span_old = sum(s["duration_s"] for s in v1_segs)
    voiced_old = sum(s["voiced_s"] for s in v1_segs)
    span_new = sum(n["duration_s"] for n in new_notes)
    voiced_new = sum(n["voiced_duration_s"] for n in new_notes)
    long_old = sorted(v1_segs, key=lambda s: -s["duration_s"])[:10]
    long_new = sorted(new_notes, key=lambda n: -n["duration_s"])[:10]
    seg_cmp = {
        "v1_rederivation_check": v1_check, "v2_rederivation_check": v2_check,
        "notes": {"previous_v1": len(v1_segs), "consolidated_v2": len(new_notes)},
        "note_span_total_s": {"previous_v1": span_old, "consolidated_v2": span_new},
        "voiced_in_notes_total_s": {"previous_v1": voiced_old, "consolidated_v2": voiced_new},
        "span_minus_voiced_s": {"previous_v1": span_old - voiced_old, "consolidated_v2": span_new - voiced_new},
        "voiced_frames_total_s": float(np.isfinite(track.frequency).sum() * hop),
        "v1_notes_bridging_gap_gt_0_5_s": int(sum(1 for s in v1_segs if s["max_internal_gap_s"] > 0.5)),
        "v2_notes_bridging_gap_gt_0_5_s": int(sum(1 for n, s in zip(new_notes, v2) if np.diff(s["frame_times"]).max(initial=0) > 0.5)),
        "v1_longest_notes": [{"start_s": s["start"], "span_s": s["duration_s"], "voiced_s": s["voiced_s"], "max_gap_s": s["max_internal_gap_s"],
                              "pitch": PC[s["pitch_class"]], "harmonic_fit": s["hc"]} for s in long_old],
        "v2_longest_notes": [{"start_s": n["start_s"], "span_s": n["duration_s"], "voiced_s": n["voiced_duration_s"], "pitch": n["pitch_name"],
                              "harmonic_fit": n["axis1"]["harmonic_fit"]} for n in long_new],
        "duration_stats": {"previous_v1_span": stats([s["duration_s"] for s in v1_segs]), "consolidated_v2_span": stats([n["duration_s"] for n in new_notes])},
    }

    # ---------------- per-note mapping: each v2 note -> v1 note with the largest time overlap
    mapping = []
    for n in new_notes:
        best, bo = None, 0.0
        for j, s in enumerate(v1_segs):
            o = overlap(n["start_s"], n["end_s"], s["start"], s["end"])
            if o > bo:
                best, bo = j, o
        mapping.append((best, bo))
    same_pc = sum(1 for n, (j, _o) in zip(new_notes, mapping) if j is not None and v1_segs[j]["pitch_class"] == n["pitch_class"])
    v1_split = Counter(j for j, _ in mapping if j is not None)
    pc_cmp = {"v2_notes_mapped": sum(1 for j, _ in mapping if j is not None),
              "v2_notes_same_pitch_class_as_overlapping_v1": same_pc,
              "v1_notes_split_into_several_v2_notes": int(sum(1 for c in v1_split.values() if c > 1)),
              "v1_notes_without_any_v2_note": int(len(v1_segs) - len(v1_split))}

    # ---------------- F#/Gb notes
    def fs_block(notes, span_key, voiced_key, hc_key, top_key, core_key=None):
        sel = [x for x in notes if x["pc"] == FS]
        return {"count": len(sel), "span_s": float(sum(x[span_key] for x in sel)), "voiced_s": float(sum(x[voiced_key] for x in sel)),
                "mean_harmonic_fit": float(np.mean([x[hc_key] for x in sel if x[hc_key] is not None])) if sel else None,
                "top_chords": Counter(x[top_key] for x in sel).most_common(6),
                "core_deviation_cents": stats([x[core_key] for x in sel]) if core_key else None}
    old_fs = fs_block([dict(pc=s["pitch_class"], span=s["duration_s"], voiced=s["voiced_s"], hc=s["hc"], top=s["top"], core=s["core_median_cents"]) for s in v1_segs],
                      "span", "voiced", "hc", "top", "core")
    new_rows = []
    for n, h in zip(new_notes, hyp):
        top = ((h or {}).get("top_hypotheses") or [{}])[0].get("chord") if h else None
        new_rows.append(dict(pc=n["pitch_class"], span=n["duration_s"], voiced=n["voiced_duration_s"], hc=n["axis1"]["harmonic_fit"],
                             top=top, core=n["raw_core_deviation_cents"], midi=n["target_midi"], start=n["start_s"],
                             conf=None, pred=n["axis2"]["predicted_deviation_cents"]))
    new_fs = fs_block(new_rows, "span", "voiced", "hc", "top", "core")
    fs_new_notes = [r for r in new_rows if r["pc"] == FS]
    # CREPE confidence and neighbouring-semitone check on the F# notes' frames
    fs_frames = [s for s in v2 if s["pitch_class"] == FS]
    fs_detail = {
        "octaves": Counter(int(r["midi"]) // 12 - 1 for r in fs_new_notes).most_common(),
        "frame_confidence": stats(np.concatenate([s["confidence"] for s in fs_frames])) if fs_frames else None,
        "share_frames_within_50c_of_F#": float(np.mean(np.abs(np.concatenate([s["cents"] for s in fs_frames])) <= 50)) if fs_frames else None,
        "share_notes_core_beyond_35c": float(np.mean([abs(r["core"]) > 35 for r in fs_new_notes])) if fs_new_notes else None,
        "time_span_s": [float(min(r["start"] for r in fs_new_notes)), float(max(r["start"] for r in fs_new_notes))] if fs_new_notes else None,
        "harmonic_fit_by_dominant_chord": {c: float(np.mean([r["hc"] for r in fs_new_notes if r["top"] == c and r["hc"] is not None]))
                                           for c, _k in Counter(r["top"] for r in fs_new_notes).most_common(6) if c is not None},
        "mean_predicted_abs_deviation_cents": float(np.mean([abs(r["pred"]) for r in fs_new_notes])) if fs_new_notes else None,
        "notes": [{"start_s": r["start"], "midi": r["midi"], "span_s": r["span"], "core_cents": r["core"], "harmonic_fit": r["hc"], "chord": r["top"]}
                  for r in fs_new_notes],
    }
    fs_ctx = []
    for i, n in enumerate(new_notes):
        if n["pitch_class"] != FS:
            continue
        p_ = new_notes[i - 1] if i > 0 else None
        q_ = new_notes[i + 1] if i + 1 < len(new_notes) else None
        fs_ctx.append({"prev_interval": (n["target_midi"] - p_["target_midi"]) if p_ else None,
                       "next_interval": (q_["target_midi"] - n["target_midi"]) if q_ else None,
                       "gap_before_s": (n["start_s"] - p_["end_s"]) if p_ else None, "gap_after_s": (q_["start_s"] - n["end_s"]) if q_ else None,
                       "prev_pitch": p_["pitch_name"] if p_ else None, "next_pitch": q_["pitch_name"] if q_ else None,
                       "context_rule": n["axis1"]["context_rule"]})
    fs_detail["neighbour_patterns"] = Counter(f"{c['prev_pitch'][:-1] if c['prev_pitch'] else '-'}>F#>{c['next_pitch'][:-1] if c['next_pitch'] else '-'}" for c in fs_ctx).most_common(10)
    fs_detail["stepwise_between_neighbours_share"] = float(np.mean([c["prev_interval"] is not None and c["next_interval"] is not None
                                                                    and abs(c["prev_interval"]) <= 2 and abs(c["next_interval"]) <= 2 for c in fs_ctx]))
    fs_detail["gaps_le_0_30_s_both_sides_share"] = float(np.mean([c["gap_before_s"] is not None and c["gap_after_s"] is not None
                                                                  and c["gap_before_s"] <= 0.3 and c["gap_after_s"] <= 0.3 for c in fs_ctx]))
    fs_detail["context_rules_fired"] = Counter(c["context_rule"] for c in fs_ctx).most_common()
    fs_detail["duration_s"] = stats([r["span"] for r in fs_new_notes])
    pc_time = Counter()
    for r in new_rows:
        pc_time[PC[r["pc"]]] += r["span"]
    pc_time_old = Counter()
    for s in v1_segs:
        pc_time_old[PC[s["pitch_class"]]] += s["duration_s"]

    # ---------------- chord hypotheses
    tops = Counter(seg["top"][0]["chord"] for seg in timeline if seg["top"])
    status = Counter(seg["status"] for seg in timeline)
    fm_bb = {}
    for seg in timeline:
        if not seg["top"]:
            continue
        names = [t["chord"] for t in seg["top"]]
        if names[0] in ("A#", "A#7"):
            other = "A#7" if names[0] == "A#" else "A#"
            fm_bb.setdefault(names[0], {"segments": 0, "other_in_top3": 0, "weight_ratio": []})
            d = fm_bb[names[0]]
            d["segments"] += 1
            if other in names:
                d["other_in_top3"] += 1
                d["weight_ratio"].append(seg["top"][names.index(other)]["weight"] / seg["top"][0]["weight"])
    for d in fm_bb.values():
        d["median_weight_ratio_second_to_first"] = float(np.median(d.pop("weight_ratio"))) if d.get("weight_ratio") else None
    labels = [seg["top"][0]["chord"] if seg["top"] else None for seg in timeline]
    one_beat_flips = sum(1 for i in range(1, len(labels) - 1) if labels[i] != labels[i - 1] and labels[i - 1] == labels[i + 1])
    roots = Counter((seg["top"][0]["chord"].rstrip("m7+5susdimaj24") if seg["top"] else None) for seg in timeline)
    chords = {"segments": len(timeline), "status_counts": dict(status), "top_chord_counts": tops.most_common(15),
              "bb_vs_bb7": fm_bb, "one_beat_A_B_A_flips": one_beat_flips, "root_counts_approx": roots.most_common(8),
              "segment_s": stats([seg["end_s"] - seg["start_s"] for seg in timeline])}

    # ---------------- Demucs / stems
    import librosa
    mix, msr = librosa.load(str(AUDIO), sr=None, mono=True)
    stems = {k: read(NEW / "stems", k)[0] for k in ("vocals", "other", "bass", "drums")}
    n = min(mix.size, *(v.size for v in stems.values()))
    ssum = sum(v[:n] for v in stems.values())
    # MP3 decoders differ in encoder-delay handling (librosa/audioread vs Demucs' ffmpeg loader), so
    # align by cross-correlation before measuring how well the stems sum back to the mix.
    seg = slice(int(30 * msr), int(90 * msr))
    a, b = mix[seg], ssum[seg]
    lags = np.arange(-4000, 4001)
    sub = slice(4000, a.size - 4000)
    cc = np.array([np.dot(a[sub], np.roll(b, L)[sub]) for L in lags[::8]])
    coarse = int(lags[::8][np.argmax(cc)])
    fine = np.arange(coarse - 8, coarse + 9)
    lag = int(fine[np.argmax([np.dot(a[sub], np.roll(b, L)[sub]) for L in fine])])
    sh = np.roll(ssum, lag)
    core_ = slice(abs(lag) + msr, n - abs(lag) - msr)
    resid = float(np.sqrt(np.mean((mix[core_] - sh[core_]) ** 2)) / np.sqrt(np.mean(mix[core_] ** 2)))
    resid_unaligned = float(np.sqrt(np.mean((mix[:n] - ssum) ** 2)) / np.sqrt(np.mean(mix[:n] ** 2)))
    # vocal-stem energy where CREPE finds no voice (instrumental bleed into the vocal stem, or unvoiced vocal sound)
    frame = int(0.02 * sr)
    nf = min(track.time.size, stems["vocals"].size // frame)
    rms = np.sqrt(np.mean(stems["vocals"][: nf * frame].reshape(nf, frame) ** 2, axis=1))
    voiced = np.isfinite(track.frequency)[:nf]
    act = rms > 0.05 * np.percentile(rms, 95)
    # bleed of the vocal into `other`: correlation of 20 ms envelopes while the voice is voiced
    orms = np.sqrt(np.mean(stems["other"][: nf * frame].reshape(nf, frame) ** 2, axis=1))
    demucs = {"mix_vs_sum_of_stems_relative_rms_residual_aligned": resid, "unaligned_residual": resid_unaligned,
              "decoder_alignment_lag_samples": lag, "stem_sample_rate": sr,
              "vocal_stem_energy_share_in_unvoiced_frames": float(np.sum(rms[~voiced] ** 2) / np.sum(rms ** 2)),
              "vocal_active_but_unvoiced_share_of_active_frames": float(np.mean(~voiced[act])),
              "vocal_stem_active_share_of_song": float(np.mean(act)),
              "vocal_vs_other_envelope_corr_while_voiced": float(np.corrcoef(rms[voiced], orms[voiced])[0, 1]),
              "fresh_vs_saved_stem_max_abs_diff": float(max(np.max(np.abs(read(NEW / 'stems', k)[0] - read(OLD / 'stems', k)[0])) for k in ("vocals", "other", "bass", "drums"))),
              "level_ratio_band": new_m["audio_diagnostics"]["accompaniment"]["level_ratio_band"]}

    # ---------------- CREPE
    f = track.frequency
    vfull = np.isfinite(f)
    conf_v = track.confidence[vfull]
    midi = 69 + 12 * np.log2(f[vfull] / 440.0)
    seq = [s["target_note"] for s in v2]
    octave_jumps = sum(1 for a, b in zip(seq[:-1], seq[1:]) if abs(a - b) == 12)
    near_octave = sum(1 for i in range(1, len(v2) - 1) if abs(v2[i]["target_note"] - v2[i - 1]["target_note"]) >= 11
                      and abs(v2[i + 1]["target_note"] - v2[i - 1]["target_note"]) <= 1 and v2[i]["duration_s"] < 0.25)
    within_std = [float(np.std(s["cents"])) for s in v2]
    crepe = {"frames": int(f.size), "voiced_frames": int(vfull.sum()), "coverage": float(vfull.mean()),
             "voiced_confidence": stats(conf_v), "raw_conf_ge_0_6_share": float(np.mean(track.confidence >= 0.6)),
             "voiced_pitch_midi": stats(midi), "voiced_frames_while_vocal_stem_silent": int(np.sum(voiced & ~act)),
             "adjacent_note_octave_jumps": octave_jumps, "short_octave_excursions_A_B_A": near_octave,
             "within_note_cents_std": stats(within_std), "frames_beyond_50c_from_note_target_share":
                 float(np.mean(np.abs(np.concatenate([s["cents"] for s in v2])) > 50))}

    # ---------------- segmentation audit (v2)
    vib_split = sum(1 for i in range(1, len(v2) - 1)
                    if v2[i]["duration_s"] < 0.15 and abs(v2[i]["target_note"] - v2[i - 1]["target_note"]) in (1, 2)
                    and v2[i + 1]["target_note"] == v2[i - 1]["target_note"]
                    and v2[i]["start"] - v2[i - 1]["end"] <= 0.03 and v2[i + 1]["start"] - v2[i]["end"] <= 0.03)
    same_pitch_tail = sum(1 for i in range(1, len(v2)) if v2[i]["target_note"] == v2[i - 1]["target_note"] and v2[i]["start"] - v2[i - 1]["end"] <= 0.5)
    segmentation = {"possible_vibrato_or_ornament_A_B_A_splits": vib_split, "adjacent_same_pitch_notes_gap_le_0_5_s": same_pitch_tail,
                    "notes_lt_0_1_s": int(sum(1 for s in v2 if s["duration_s"] < 0.1)),
                    "note_time_lt_0_1_s_share": float(sum(s["duration_s"] for s in v2 if s["duration_s"] < 0.1) / span_new)}

    # ---------------- Axis 2 detail
    per = feats["per_note"]
    rf = np.array([p["rf_prediction"] for p in per if p]); nat = np.array([p["natural_prediction"] for p in per if p])
    w = np.array([p["gate_weight_rf"] for p in per if p])
    final = np.array([n["axis2"]["predicted_deviation_cents"] for n in new_notes if n["axis2"]["scored"]])
    raw = np.array([n["raw_core_deviation_cents"] for n in new_notes if n["axis2"]["scored"]])
    durs = np.array([n["duration_s"] for n in new_notes if n["axis2"]["scored"]])
    axis2 = {"rf": stats(np.abs(rf)), "natural": stats(np.abs(nat)), "final_abs": stats(np.abs(final)), "final_signed": stats(final),
             "gate_weight_rf": stats(w), "corr_final_vs_raw_core": float(np.corrcoef(final, raw)[0, 1]),
             "share_same_sign_as_raw_core": float(np.mean(np.sign(final) == np.sign(raw))),
             "slope_final_on_raw_core": float(np.polyfit(raw, final, 1)[0]),
             "abs_final_by_duration": {k: float(np.mean(np.abs(final[m]))) for k, m in
                                       (("lt_0_2_s", durs < 0.2), ("0_2_to_0_6_s", (durs >= 0.2) & (durs < 0.6)), ("ge_0_6_s", durs >= 0.6)) if m.any()},
             "flags": Counter(fl for n in new_notes for fl in n["axis2"]["applicability_flags"]).most_common()}

    prev = {"harmonic_compatibility_index": old_m["axis1_chord_v1"]["summary"]["harmonic_compatibility_index"],
            "context_adjusted_index": old_m["axis1_chord_v1"]["summary"]["context_adjusted_index"],
            "rule_band_index": old_m["axis1_chord_v1"]["summary"]["rule_band_index"],
            "note_time_share_by_status": old_m["axis1_chord_v1"]["summary"]["note_time_share_by_status"],
            "notes_total": old_m["total_notes_analyzed"], "notes_scored": old_m["axis1_chord_v1"]["summary"]["notes_scored"],
            "scored_note_time_share": old_m["axis1_chord_v1"]["summary"]["scored_note_time_share"],
            "old_handcrafted_intonation_score": old_m["intonation_accuracy"], "median_abs_core_cents_v1": old_m["median_cents_deviation"],
            "voiced_coverage": old_m["voiced_coverage"], "tuning_cents": old_m["tuning_offset_cents"], "tempo_bpm": old_m["tempo_bpm"]}
    cur = {"harmonic_fit_index": new_m["axis1"]["harmonic_fit_index"], "context_adjusted_index": new_m["axis1"]["context_adjusted_index"],
           "rule_uncertainty_band": new_m["axis1"]["rule_uncertainty_band"],
           "note_time_share_by_status": new_m["axis1"]["evidence_distribution"]["note_time_share_by_status"],
           "notes_total": new_m["axis1"]["notes_total"], "notes_scored": new_m["axis1"]["notes_scored"],
           "scored_note_time_share": new_m["axis1"]["scored_note_coverage"], "voiced_coverage": new_m["audio_diagnostics"]["voiced_coverage"],
           "tuning_cents": new_m["audio_diagnostics"]["tuning_offset_cents"], "tempo_bpm": new_m["audio_diagnostics"]["tempo_bpm"],
           "median_abs_core_cents_v2": new_m["axis2"]["raw_target_deviation"]["median_abs_cents"],
           "axis2_mean_abs_predicted": new_m["axis2"]["mean_absolute_predicted_deviation_cents"],
           "axis2_median_abs_predicted": new_m["axis2"]["median_absolute_predicted_deviation_cents"],
           "axis2_intonation_index_provisional": new_m["axis2"]["intonation_index"],
           "axis1_voiced_weighted_index": new_m["axis1"]["weighting_check"]["index_voiced_duration_weighted"]}
    # isolate the segmentation effect: v1 notes scored by the consolidated Axis 1 on the new run's chroma is the old run by construction
    out = {"previous": prev, "consolidated": cur, "segmentation_comparison": seg_cmp, "pitch_class_comparison": pc_cmp,
           "f_sharp": {"previous_v1": old_fs, "consolidated_v2": new_fs, "consolidated_detail": fs_detail},
           "pitch_class_time_s": {"previous_v1": dict(pc_time_old.most_common()), "consolidated_v2": dict(pc_time.most_common())},
           "chords": chords, "demucs": demucs, "crepe": crepe, "segmentation_v2": segmentation, "axis2": axis2}
    OUT.write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps({k: out[k] for k in ("previous", "consolidated")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
