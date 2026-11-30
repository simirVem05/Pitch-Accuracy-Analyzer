#!/usr/bin/env python3
"""
Bass-extraction comparison against frame-level ground truth (10 ms grid).

Sources (clean bass stem and real Demucs bass stem where available):
  suite      new controlled suite (exact bass note events)              -> dev/eval by variant
  synth27    the 27 existing synthetic recordings (root-position bass)   -> previously examined (follow-up)
  guitarset  60 comp excerpts; reference = lowest sounding string (a guitar, not a bass instrument)
Shared tuning: estimated from the accompaniment (`other`, or the guitar itself for GuitarSet) as production does.
Writes results/extraction_<source>.json; per-recording rows in the archive.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import bass_extract as BX
import cb

C = cb.C
import harmony  # noqa: E402

GRID = 0.01


def ref_frames(notes, dur, tuning):
    t = np.arange(0, dur, GRID)
    f0 = np.full(t.size, np.nan)
    for n in sorted(notes, key=lambda x: -x["midi"]):           # lowest note wins
        m = (t >= n["onset_s"]) & (t < n["offset_s"])
        f0[m] = n["f0_hz"]
    pc, _ = BX.pc_from_f0(f0, tuning)
    return t, f0, pc


def onsets_from_pc(t, pc, min_frames=3):
    out, prev, run = [], -1, 0
    for i, p in enumerate(pc):
        if p >= 0 and p != prev:
            run = 1
            start = t[i]
        elif p >= 0:
            run += 1
            if run == min_frames:
                out.append(start)
        prev = p
    return np.array(out)


def onset_f1(ref, est, tol=0.05):
    if not len(ref) or not len(est):
        return float("nan")
    used = np.zeros(len(est), bool); tp = 0
    for r in ref:
        d = np.abs(est - r); d[used] = np.inf
        k = int(np.argmin(d))
        if d[k] <= tol:
            used[k] = True; tp += 1
    p, r = tp / len(est), tp / len(ref)
    return 2 * p * r / (p + r) if p + r else 0.0


def evaluate(ex, t_ref, f0_ref, pc_ref, ref_onsets, conf_thr=0.5):
    idx = np.clip(np.searchsorted(ex["t"], t_ref), 0, len(ex["t"]) - 1)
    pc = ex["pc"][idx]; conf = ex["conf"][idx]; f0 = ex["f0"][idx]
    est_v = (pc >= 0) & (conf >= conf_thr)
    ref_v = pc_ref >= 0
    both = est_v & ref_v
    out = {"voicing_recall": float(np.mean(est_v[ref_v])) if ref_v.any() else np.nan,
           "voicing_precision": float(np.mean(ref_v[est_v])) if est_v.any() else np.nan,
           "pc_accuracy_on_ref_voiced": float(np.mean((pc == pc_ref)[ref_v])) if ref_v.any() else np.nan,
           "pc_accuracy_when_both_voiced": float(np.mean((pc == pc_ref)[both])) if both.any() else np.nan,
           "seconds": ex["seconds"]}
    if np.isfinite(ex["f0"]).any():
        c = 1200 * np.log2(f0 / f0_ref)
        ok = both & np.isfinite(c)
        if ok.any():
            out["f0_within_50c"] = float(np.mean(np.abs(c[ok]) <= 50))
            out["octave_error_share"] = float(np.mean((np.abs(c[ok]) > 600) & ((pc == pc_ref)[ok])))
            out["median_abs_cents_when_pc_correct"] = float(np.median(np.abs(c[ok & (pc == pc_ref)]))) if (ok & (pc == pc_ref)).any() else np.nan
    # confidence reliability: AUROC of conf for pc-correct among ref-voiced frames with an estimate
    m = ref_v & (pc >= 0)
    if m.any() and 0 < np.mean(pc[m] == pc_ref[m]) < 1:
        sys.path.insert(0, str(cb.PREV))
        import evalm as E
        out["conf_auroc_pc_correct"] = E.auroc(conf[m], pc[m] == pc_ref[m])
    out["onset_f1_50ms"] = onset_f1(ref_onsets, onsets_from_pc(t_ref, np.where(est_v, pc, -1)))
    # voicing at several confidence thresholds (the threshold is chosen per extractor on dev when aggregating)
    for thr in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
        ev = (pc >= 0) & (conf >= thr)
        tp = float(np.sum(ev & ref_v)); fp = float(np.sum(ev & ~ref_v)); fn = float(np.sum(~ev & ref_v))
        out[f"voicing_f1@{thr}"] = 2 * tp / max(2 * tp + fp + fn, 1)
        out[f"pc_acc_overall@{thr}"] = float(np.mean(np.where(ref_v, ev & (pc == pc_ref), ~ev)))   # MIREX-style overall
        out[f"onset_f1@{thr}"] = onset_f1(ref_onsets, onsets_from_pc(t_ref, np.where(ev, pc, -1)))
    return out


def suite_items():
    for d in sorted((cb.ARCHIVE / "suite").iterdir()):
        if not (d / "ground_truth.json").exists():
            continue
        gt = json.load(open(d / "ground_truth.json"))
        for cond in ("clean", "demucs"):
            sub = d if cond == "clean" else d / "demucs"
            yield {"id": gt["cid"], "group": gt["condition"], "split": gt["split"], "cond": cond, "bass": sub / "bass.wav",
                   "other": sub / "other.wav", "notes": gt["bass_notes"], "dur": gt["duration_s"], "condition": gt["condition"],
                   "timbre": gt["bass_timbre"]}


def synth27_items():
    for d in sorted((cb.REPO / "data/synthetic_axis1_validation").iterdir()):
        if not (d / "ground_truth.json").exists() or d.name.startswith("_"):
            continue
        gt = json.load(open(d / "ground_truth.json"))
        if gt.get("accompaniment_gain", 1) <= 0 or gt.get("doubling_only"):
            continue
        spb = 60.0 / gt["tempo_bpm"]
        span = gt.get("accompaniment_span_s")
        notes = []
        for ch in gt["chords"]:
            x = ch["start_s"]
            while x < ch["end_s"] - 1e-6:
                if not span or (span[0] <= x < span[1]):
                    m = ch["bass_midi"]
                    notes.append({"onset_s": x, "offset_s": x + 1.8 * spb, "midi": m, "f0_hz": 440 * 2 ** ((m - 69 + gt["tuning_offset_cents"] / 100) / 12)})
                x += 2 * spb
        for cond in ("clean", "demucs"):
            sub = d if cond == "clean" else d / "demucs"
            if (sub / "bass.wav").exists():
                yield {"id": gt["case_id"], "group": gt["case_id"], "split": "followup", "cond": cond, "bass": sub / "bass.wav",
                       "other": sub / "other.wav", "notes": notes, "dur": gt["duration_s"], "condition": gt["case_id"], "timbre": "electric"}


def guitarset_items(n=60):
    man = json.load(open(C.ARCHIVE / "guitarset/manifest.json"))
    names = sorted(man, key=lambda k: C.stable_hash01("gsbass:" + k))[:n]
    for k in names:
        j = json.load(open(C.GUITARSET / "annotation" / f"{k}.jams"))
        notes = [{"onset_s": d["time"], "offset_s": d["time"] + d["duration"], "midi": d["value"], "f0_hz": 440 * 2 ** ((d["value"] - 69) / 12)}
                 for a in j["annotations"] if a["namespace"] == "note_midi" for d in a["data"]]
        wav = C.GUITARSET / "audio_mono-mic" / f"{k}_mic.wav"
        yield {"id": k, "group": man[k]["progression"], "split": man[k]["split"], "cond": "guitar_mic", "bass": wav, "other": wav,
               "notes": notes, "dur": man[k]["duration_s"], "condition": man[k]["progression"][:-1], "timbre": "guitar"}


def p2_items():
    for d in sorted((cb.ARCHIVE / "p2").iterdir()):
        if not (d / "ground_truth.json").exists():
            continue
        gt = json.load(open(d / "ground_truth.json"))
        for cond in ("clean", "demucs"):
            sub = d if cond == "clean" else d / "demucs"
            yield {"id": gt["pid"], "group": gt["pid"], "split": gt["split"], "cond": cond, "bass": sub / "bass.wav",
                   "other": sub / "other.wav", "notes": gt["bass_notes"], "dur": gt["duration_s"], "condition": "pop909",
                   "timbre": gt["timbre"]}


def main():
    import soundfile as sf
    import pickle
    source = sys.argv[1]
    items = {"suite": suite_items, "synth27": synth27_items, "guitarset": guitarset_items, "p2": p2_items}[source]()
    cache = cb.ARCHIVE / "extraction" / source
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    shard = sys.argv[2] if len(sys.argv) > 2 else None          # "k/n": process every n-th item only (parallel runs)
    for j, it in enumerate(items):
        cf = cache / f"{it['id']}__{it['cond']}.pkl"
        if shard and not cf.exists() and j % int(shard.split("/")[1]) != int(shard.split("/")[0]):
            continue
        if cf.exists():
            rows += pickle.load(open(cf, "rb"))["rows"]
            continue
        y, sr = sf.read(str(it["bass"]), dtype="float32")
        y = y if y.ndim == 1 else y.mean(1)
        o, so = sf.read(str(it["other"]), dtype="float32")
        o = o if o.ndim == 1 else o.mean(1)
        tun = harmony.estimate_tuning_semitones(harmony._resample(o, so), harmony.CHROMA_SR)
        # CREPE full (~35 s CPU per minute of audio) exceeds the protocol's cost limit: reference only, BS dev only
        which = None if (source == "suite" and it["split"] == "dev") else [k for k in BX.EXTRACTORS if k != "crepe_full"]
        exs = BX.run_all(y, sr, tun, which)
        t, f0, pc = ref_frames(it["notes"], it["dur"], tun)
        ons = np.array(sorted({round(n["onset_s"], 3) for n in it["notes"]}))
        for name, ex in exs.items():
            r = {"source": source, "id": it["id"], "group": it["group"], "split": it["split"], "cond": it["cond"],
                 "condition": it["condition"], "timbre": it["timbre"], "extractor": name, "audio_s": len(y) / sr, "tuning_cents": tun * 100}
            r.update(evaluate(ex, t, f0, pc, ons))
            rows.append(r)
        tracks = {k: {kk: (vv.astype(np.float32) if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in exs.items()}
        pickle.dump({"rows": rows[-len(exs):], "tracks": tracks, "tuning": tun}, open(cf, "wb"))
        print(it["id"], it["cond"], {n: round(r_["pc_accuracy_on_ref_voiced"], 3) for n, r_ in
                                     ((rr["extractor"], rr) for rr in rows[-len(exs):])}, flush=True)
    if not shard:
        clean = [{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()} for r in rows]
        out = cb.ARCHIVE / "results_full"; out.mkdir(parents=True, exist_ok=True)    # bulky: Git-ignored archive
        (out / f"extraction_{source}_rows.json").write_text(json.dumps(clean))


if __name__ == "__main__":
    main()
