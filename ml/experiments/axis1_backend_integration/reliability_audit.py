"""
Beat-tracking and tuning reliability audit on the 63 saved songs (no audio available).

1. Beat coverage: where the saved librosa beat track (production _track_beats on the
   drums stem) starts and stops, internal gaps, IBI regularity, tempo quantization.
2. Extrapolation self-consistency: hide the first / last H tracked beats, extrapolate
   from the remaining ones (as beat_segments does), and measure how far the
   extrapolated grid lands from the hidden tracked beats. Steps compared: median IBI
   (current, frozen) and mean IBI over the visible span (candidate). The tracked beats
   are not ground truth either; this measures agreement with the tracker where it did
   track, under the steady-tempo assumption extrapolation makes anyway.
3. chord_v1 behaviour in tracked vs extrapolated note time.
4. Tuning: offset distribution; signed vocal core deviation per song; and a grid
   consistency check -- re-score each song's notes with the vocal pitch class moved
   +-1 semitone relative to the chroma. If the shared tuning offset put vocal and
   chroma on the same grid, the unshifted score should be the highest.

Writes reliability_results.json here and per-song rows to the Git-ignored archive.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message=r".*encountered in matmul")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "backend"))
import axis1_chord as AX  # noqa: E402

MAIN = REPO / "data" / "main_data"
ARCH = REPO / "data" / "experiment_archives" / "axis1_backend_integration"
HOP = 512 / 22050
HIDE = (16, 32, 64)


def load(song):
    with np.load(MAIN / song / "harmony.npz", allow_pickle=False) as z:
        h = {k: z[k] for k in z.files}
    with np.load(MAIN / song / "notes.npz", allow_pickle=False) as z:
        n = {k: z[k] for k in z.files}
    return h, n


def segs(n, shift=0):
    return [{"start": float(a), "end": float(b), "target_note": int(m) + shift, "pitch_class": (int(m) + shift) % 12,
             "duration_s": float(b - a), "core_median_cents": float(c)}
            for a, b, m, c in zip(n["start_time_s"], n["end_time_s"], n["target_midi_note"], n["core_median_cents_deviation"])]


def beat_segments_mean_ibi(frame_times, beat_times):
    """Candidate (NOT in the backend): AX.beat_segments with the mean IBI over the tracked span as extrapolation step."""
    t0, t1 = float(frame_times[0]), float(frame_times[-1]) + 1e-6
    b = np.asarray(beat_times, dtype=float)
    b = b[(b > t0) & (b < t1)]
    if b.size < 2:
        return AX.beat_segments(frame_times, beat_times)
    step = float((b[-1] - b[0]) / (b.size - 1))
    pre = np.arange(b[0] - step, t0 - step, -step)[::-1]
    post = np.arange(b[-1] + step, t1 + step, step)
    edges = np.concatenate([pre, b, post])
    edges = np.concatenate([[t0], edges[(edges > t0) & (edges < t1)], [t1]])
    return np.unique(edges)


def candidate_note_H(h, n, edges_fn):
    t = h["chroma_frame_times_s"].astype(float)
    edges = edges_fn(t, h["beat_times_s"].astype(float))
    v = AX.segment_mean_chroma(h["other_chroma_cens"].astype(float), t, edges)
    comp = AX.segment_compatibility(AX.segment_state(v))
    st, en = n["start_time_s"].astype(float), n["end_time_s"].astype(float)
    H = AX.aggregate(comp["H"], AX.note_overlaps(edges, st, en), len(st))
    return H[np.arange(len(st)), n["pitch_class"].astype(int)]


def grid_error(hidden, anchor, step, direction):
    """distance (in IBIs) from each hidden beat to the nearest point of a grid anchored at `anchor`."""
    k = np.round((hidden - anchor) / step)
    return np.abs(hidden - (anchor + k * step)) / step, np.abs(k)


def main() -> int:
    ARCH.mkdir(parents=True, exist_ok=True)
    songs = sorted(json.loads((REPO / "data" / "dataset_selections.json").read_text())["songs"])
    rows = []
    extr = {f"{side}_{h}": {"median": [], "mean": [], "dist": []} for side in ("lead", "tail") for h in HIDE}
    cand = {"dH": [], "w": [], "extra": [], "idx_cur": [], "idx_cand": []}
    region = {"tracked": {"w": [], "H": [], "status_insuff": [], "status_low": []}, "extrapolated": {"w": [], "H": [], "status_insuff": [], "status_low": []}}
    for s in songs:
        h, n = load(s)
        t = h["chroma_frame_times_s"].astype(float)
        b = h["beat_times_s"].astype(float)
        T = float(t[-1])
        ibi = np.diff(b)
        med = float(np.median(ibi))
        mean_ibi = float((b[-1] - b[0]) / (len(b) - 1))
        frames_ibi = ibi / HOP
        tempo = float(h["estimated_tempo_bpm"])
        # 2. extrapolation self-consistency
        for hcount in HIDE:
            if len(b) < hcount + 32:
                continue
            for side in ("lead", "tail"):
                vis = b[hcount:] if side == "lead" else b[:-hcount]
                hid = b[:hcount] if side == "lead" else b[-hcount:]
                anchor = vis[0] if side == "lead" else vis[-1]
                st_med = float(np.median(np.diff(vis)))
                st_mean = float((vis[-1] - vis[0]) / (len(vis) - 1))
                e_med, k = grid_error(hid, anchor, st_med, side)
                e_mean, _ = grid_error(hid, anchor, st_mean, side)
                d = extr[f"{side}_{hcount}"]
                d["median"].append(e_med)
                d["mean"].append(e_mean)
                d["dist"].append(k)
        # 3. chord_v1 in tracked vs extrapolated note time
        out = AX.score_chord_v1(segs(n), h["other_chroma_cens"], t, b, tempo_bpm=tempo, tuning_cents=float(h["tuning_offset_cents"]))
        for x in out["notes"]:
            e = x["beat_extrapolated_share"]
            if e is None:
                continue
            reg = "extrapolated" if e >= 0.5 else "tracked"
            region[reg]["w"].append(x["duration_s"])
            region[reg]["H"].append(np.nan if x["harmonic_compatibility"] is None else x["harmonic_compatibility"])
            region[reg]["status_insuff"].append(x["evidence_status"] == "INSUFFICIENT")
            region[reg]["status_low"].append(x["evidence_status"] == "LOW_EVIDENCE")
        # 5. effect of the mean-IBI candidate on chord_v1 (current edges reproduce the backend exactly)
        Hc = candidate_note_H(h, n, AX.beat_segments)
        Hm = candidate_note_H(h, n, beat_segments_mean_ibi)
        assert np.allclose(Hc, [np.nan if x["harmonic_compatibility"] is None else x["harmonic_compatibility"] for x in sorted(out["notes"], key=lambda x: x["index"])], equal_nan=True)
        dd = n["duration_s"].astype(float)
        cand["dH"].append(np.abs(np.nan_to_num(Hm, nan=-1) - np.nan_to_num(Hc, nan=-1)))
        cand["w"].append(dd)
        cand["extra"].append(np.array([x["beat_extrapolated_share"] for x in sorted(out["notes"], key=lambda x: x["index"])], float))
        ok_c, ok_m = np.isfinite(Hc), np.isfinite(Hm)
        cand["idx_cur"].append(float(np.sum(Hc[ok_c] * dd[ok_c]) / np.sum(dd[ok_c])))
        cand["idx_cand"].append(float(np.sum(Hm[ok_m] * dd[ok_m]) / np.sum(dd[ok_m])))
        # 4. grid consistency: vocal pitch class shifted against the chroma
        idx = {sh: AX.score_chord_v1(segs(n, sh), h["other_chroma_cens"], t, b, tempo_bpm=tempo,
                                     context=AX.ContextConfig(enabled=False))["summary"]["harmonic_compatibility_index"]
               for sh in (-1, 0, 1)}
        core = n["core_median_cents_deviation"].astype(float)
        d = n["duration_s"].astype(float)
        bd = out["diagnostics"]["beats"]
        rows.append({
            "song": s, "duration_s": T, "n_beats": int(len(b)), "first_beat_s": float(b[0]), "last_beat_s": float(b[-1]),
            "tracked_span_share": bd["tracked_span_share"], "untracked_lead_s": bd["untracked_lead_s"], "untracked_tail_s": bd["untracked_tail_s"],
            "extrapolated_note_time_share": bd["extrapolated_note_time_share"], "internal_gaps": bd["internal_gaps"], "ibi_cv": bd["ibi_cv"],
            "tempo_bpm": tempo, "median_ibi_s": med, "mean_ibi_s": mean_ibi, "median_ibi_frames": float(np.median(frames_ibi)),
            "ibi_all_integer_frames": bool(np.allclose(frames_ibi, np.round(frames_ibi), atol=1e-3)),
            "tempo_equals_60_over_median_ibi": bool(abs(60.0 / med - tempo) < 1e-6 * tempo + 1e-9),
            "tempo_flag": bd["tempo_outside_typical_range"],
            "tuning_cents": float(h["tuning_offset_cents"]),
            "vocal_core_cents_median": float(np.median(core)),
            "vocal_core_cents_weighted_mean": float(np.sum(core * d) / np.sum(d)),
            "vocal_time_share_abs_core_gt_40": float(np.sum(d[np.abs(core) > 40]) / np.sum(d)),
            "index_shift_minus1": idx[-1], "index_unshifted": idx[0], "index_shift_plus1": idx[1],
            "notes_insufficient_time_share": out["summary"]["note_time_share_by_status"]["INSUFFICIENT"],
            "index": out["summary"]["harmonic_compatibility_index"],
        })
        print(f"  {s}", flush=True)
    (ARCH / "reliability_per_song.json").write_text(json.dumps(rows, indent=1))

    R = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0] if k != "song"}
    res = {"songs": len(rows)}
    cov = R["tracked_span_share"]
    lead, tail = R["untracked_lead_s"], R["untracked_tail_s"]
    res["coverage"] = {
        "tracked_span_share": {"median": float(np.median(cov)), "min": float(cov.min()), "songs_lt_0.9": int(np.sum(cov < 0.9)),
                               "songs_lt_0.75": int(np.sum(cov < 0.75)), "songs_lt_0.5": int(np.sum(cov < 0.5))},
        "untracked_lead_s": {"median": float(np.median(lead)), "p90": float(np.percentile(lead, 90)), "max": float(lead.max()),
                             "songs_gt_10s": int(np.sum(lead > 10))},
        "untracked_tail_s": {"median": float(np.median(tail)), "p90": float(np.percentile(tail, 90)), "max": float(tail.max()),
                             "songs_gt_10s": int(np.sum(tail > 10))},
        "lead_share_of_untracked_time": float(lead.sum() / (lead + tail).sum()),
        "songs_with_internal_gaps": int(np.sum(R["internal_gaps"] > 0)),
        "ibi_cv": {"median": float(np.median(R["ibi_cv"])), "max": float(R["ibi_cv"].max())},
        "extrapolated_note_time_share": {"mean": float(np.mean(R["extrapolated_note_time_share"])), "median": float(np.median(R["extrapolated_note_time_share"])),
                                         "max": float(R["extrapolated_note_time_share"].max()), "songs_gt_0.2": int(np.sum(R["extrapolated_note_time_share"] > 0.2))},
        "worst_songs": sorted(({"song": r["song"], "tracked_span_share": round(r["tracked_span_share"], 3), "first_beat_s": round(r["first_beat_s"], 1),
                                "duration_s": round(r["duration_s"], 1)} for r in rows), key=lambda x: x["tracked_span_share"])[:8],
    }
    res["tempo"] = {
        "songs_ibi_integer_frames": int(np.sum(R["ibi_all_integer_frames"])),
        "songs_tempo_equals_60_over_median_ibi": int(np.sum(R["tempo_equals_60_over_median_ibi"])),
        "distinct_tempi": sorted({round(float(x), 2) for x in R["tempo_bpm"]}),
        "median_minus_mean_ibi_ms": {"median_abs": float(np.median(np.abs(R["median_ibi_s"] - R["mean_ibi_s"]) * 1000)),
                                     "max_abs": float(np.max(np.abs(R["median_ibi_s"] - R["mean_ibi_s"]) * 1000))},
        "songs_flagged_outside_70_170": [r["song"] for r in rows if r["tempo_flag"]],
    }
    ex = {}
    for k, d in extr.items():
        if not d["median"]:
            continue
        em, en_, dist = np.concatenate(d["median"]), np.concatenate(d["mean"]), np.concatenate(d["dist"])
        far = dist > np.percentile(dist, 50)
        ex[k] = {"songs": len(d["median"]), "beats": int(em.size),
                 "median_ibi_step": {"median_err_ibi": float(np.median(em)), "share_within_0.1_ibi": float(np.mean(em <= 0.1)),
                                     "share_within_0.25_ibi": float(np.mean(em <= 0.25)), "far_half_within_0.1": float(np.mean(em[far] <= 0.1))},
                 "mean_ibi_step": {"median_err_ibi": float(np.median(en_)), "share_within_0.1_ibi": float(np.mean(en_ <= 0.1)),
                                   "share_within_0.25_ibi": float(np.mean(en_ <= 0.25)), "far_half_within_0.1": float(np.mean(en_[far] <= 0.1))},
                 "songs_mean_better": int(sum(np.mean(b_ <= 0.1) > np.mean(a_ <= 0.1) for a_, b_ in zip(d["median"], d["mean"]))),
                 "songs_median_better": int(sum(np.mean(b_ <= 0.1) < np.mean(a_ <= 0.1) for a_, b_ in zip(d["median"], d["mean"])))}
    res["extrapolation_self_consistency"] = ex
    reg = {}
    for k, d in region.items():
        w, H = np.array(d["w"]), np.array(d["H"])
        ok = np.isfinite(H)
        reg[k] = {"notes": int(len(w)), "note_time_s": float(w.sum()), "mean_H": float(np.sum(H[ok] * w[ok]) / np.sum(w[ok])),
                  "insufficient_time_share": float(np.sum(w[np.array(d["status_insuff"])]) / w.sum()),
                  "low_evidence_time_share": float(np.sum(w[np.array(d["status_low"])]) / w.sum())}
    res["chord_v1_by_beat_region"] = reg
    dH, w, xs = np.concatenate(cand["dH"]), np.concatenate(cand["w"]), np.concatenate(cand["extra"])
    ex_mk = xs >= 0.5
    ic, im = np.array(cand["idx_cur"]), np.array(cand["idx_cand"])
    res["mean_ibi_candidate_effect"] = {
        "note_time_share_dH_gt_0.1": float(np.sum(w[dH > 0.1]) / w.sum()),
        "extrapolated_note_time_share_dH_gt_0.1": float(np.sum(w[ex_mk & (dH > 0.1)]) / np.sum(w[ex_mk])),
        "tracked_note_time_share_dH_gt_0.1": float(np.sum(w[~ex_mk & (dH > 0.1)]) / np.sum(w[~ex_mk])),
        "song_index_abs_change": {"mean": float(np.mean(np.abs(im - ic))), "max": float(np.max(np.abs(im - ic)))},
        "note": "change only; no ground truth says which grid gives better chords",
    }
    tc = R["tuning_cents"]
    res["tuning"] = {
        "offset_cents": {"median": float(np.median(tc)), "min": float(tc.min()), "max": float(tc.max()),
                         "songs_abs_ge_40": [r["song"] for r in rows if abs(r["tuning_cents"]) >= 40],
                         "songs_abs_ge_30": int(np.sum(np.abs(tc) >= 30))},
        "vocal_core_cents_median": {"median": float(np.median(R["vocal_core_cents_median"])), "min": float(R["vocal_core_cents_median"].min()),
                                    "max": float(R["vocal_core_cents_median"].max())},
        "vocal_time_share_abs_core_gt_40": {"median": float(np.median(R["vocal_time_share_abs_core_gt_40"])), "max": float(R["vocal_time_share_abs_core_gt_40"].max())},
        "grid_consistency": {"songs_unshifted_best": int(np.sum((R["index_unshifted"] > R["index_shift_minus1"]) & (R["index_unshifted"] > R["index_shift_plus1"]))),
                             "min_margin_over_shift": float(np.min(R["index_unshifted"] - np.maximum(R["index_shift_minus1"], R["index_shift_plus1"]))),
                             "median_margin_over_shift": float(np.median(R["index_unshifted"] - np.maximum(R["index_shift_minus1"], R["index_shift_plus1"])))},
        "near_quarter_tone_songs_detail": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                                            if k in ("song", "tuning_cents", "vocal_core_cents_median", "vocal_time_share_abs_core_gt_40",
                                                     "index_shift_minus1", "index_unshifted", "index_shift_plus1")}
                                           for r in rows if abs(r["tuning_cents"]) >= 30],
        "corr_tuning_vs_vocal_core_median": float(np.corrcoef(tc, R["vocal_core_cents_median"])[0, 1]),
    }
    ins = R["notes_insufficient_time_share"]
    res["insufficient"] = {"median": float(np.median(ins)), "max": float(ins.max()),
                           "worst": sorted(({"song": r["song"], "insufficient_time_share": round(r["notes_insufficient_time_share"], 3)} for r in rows),
                                           key=lambda x: -x["insufficient_time_share"])[:5]}
    (HERE / "reliability_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
