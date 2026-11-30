#!/usr/bin/env python3
"""
GuitarSet (Xi et al. 2018) comp takes -> research cache (Git-ignored).

Per excerpt: real mono-mic audio; beats from the beat_position annotation (a beat-tracker stand-in); two chord
references kept separate: 'instructed' (lead sheet) and 'performed' (semi-automatic transcription of what was
played, manually verified); per-string note_midi -> sounding pitch-class durations and the lowest sounding pitch class.

Representations (frame level, hop 512 @ 22050 Hz): cens (production: estimated tuning, converted to CQT bins),
cqt (chroma_cqt, same tuning), stft (chroma_stft), hpss_cqt (chroma_cqt of the HPSS harmonic part),
cqt_log_raw (unnormalized chroma_cqt, log1p(10x)). Windows: half-beat, beat, two beats, bar (4 beats), fixed 0.1 s.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import common as C
sys.path.insert(0, str(C.REPO / "backend"))
import harmony  # noqa: E402

OUT = C.ARCHIVE / "guitarset"
ANN = C.GUITARSET / "annotation"
AUD = C.GUITARSET / "audio_mono-mic"
REPS = ("cens", "cqt", "stft", "hpss_cqt", "cqt_log_raw")


def chord_tracks(j):
    ch = [a for a in j["annotations"] if a["namespace"] == "chord"]
    instr = [a for a in ch if not a["annotation_metadata"].get("data_source")][0]
    perf = [a for a in ch if a["annotation_metadata"].get("data_source")][0]
    f = lambda a: [(d["time"], d["time"] + d["duration"], d["value"]) for d in a["data"]]  # noqa: E731
    return f(instr), f(perf)


def notes(j):
    out = []
    for a in j["annotations"]:
        if a["namespace"] == "note_midi":
            out += [(d["time"], d["time"] + d["duration"], d["value"]) for d in a["data"]]
    return out


def refs_for(edges, track):
    labs, pur = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        cov = {}
        for s, e, l in track:
            o = min(b, e) - max(a, s)
            if o > 0:
                cov[l] = cov.get(l, 0) + o
        if not cov:
            labs.append("N"); pur.append(0.0); continue
        l = max(cov, key=cov.get); labs.append(l); pur.append(cov[l] / (b - a))
    return labs, np.array(pur)


def sym(edges, nts):
    V = np.zeros((len(edges) - 1, 12)); B = np.zeros_like(V)
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        grid = np.linspace(a, b, 9)[:-1] + (b - a) / 16
        lo = np.full(grid.size, 999.0)
        for s, e, p in nts:
            o = min(b, e) - max(a, s)
            if o > 0:
                V[k, int(round(p)) % 12] += o
                m = (grid >= s) & (grid < e)
                lo[m] = np.minimum(lo[m], p)
        for p in lo[lo < 999]:
            B[k, int(round(p)) % 12] += 1 / 8
    return V, B


def features(y, sr):
    import librosa
    y22 = harmony._resample(y, sr)
    tun = harmony.estimate_tuning_semitones(y22, harmony.CHROMA_SR)
    tb = harmony.tuning_semitones_to_cqt_bins(tun)
    F = {"cens": harmony._cens(y22, tun)}
    F["cqt"] = librosa.feature.chroma_cqt(y=y22, sr=22050, hop_length=512, bins_per_octave=36, tuning=tb)
    F["stft"] = librosa.feature.chroma_stft(y=y22, sr=22050, hop_length=512, tuning=tun)
    yh = librosa.effects.harmonic(y22)
    F["hpss_cqt"] = librosa.feature.chroma_cqt(y=yh, sr=22050, hop_length=512, bins_per_octave=36, tuning=tb)
    raw = librosa.feature.chroma_cqt(y=y22, sr=22050, hop_length=512, bins_per_octave=36, tuning=tb, norm=None)
    F["cqt_log_raw"] = np.log1p(10 * raw / max(raw.max(), 1e-9))
    n = min(x.shape[1] for x in F.values())
    F = {k: np.asarray(v[:, :n], float) for k, v in F.items()}
    return F, np.arange(n) * 512 / 22050, float(tun * 100)


def main():
    import soundfile as sf
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for f in sorted(ANN.glob("*_comp.jams")):
        name = f.stem
        j = json.load(open(f))
        beats = np.array([d["time"] for a in j["annotations"] if a["namespace"] == "beat_position" for d in a["data"]])
        beats.sort()
        y, sr = sf.read(str(AUD / f"{name}_mic.wav"), dtype="float32")
        y = y if y.ndim == 1 else y.mean(1)
        F, ft, tun = features(y, sr)
        ibi = float(np.median(np.diff(beats)))
        dur = len(y) / sr
        beat_edges = np.concatenate([beats, [beats[-1] + ibi]])
        beat_edges = beat_edges[beat_edges <= dur + 1e-6]
        wins = {"beat": beat_edges,
                "half_beat": np.sort(np.concatenate([beat_edges, (beat_edges[:-1] + beat_edges[1:]) / 2])),
                "two_beats": beat_edges[::2], "bar": beat_edges[::4], "fixed_0.1s": np.arange(beat_edges[0], beat_edges[-1], 0.1)}
        instr, perf = chord_tracks(j)
        nts = notes(j)
        rec = {"tuning_cents": np.array(tun)}
        for w, e in wins.items():
            if len(e) < 3:
                continue
            for rep in REPS:
                rec[f"{rep}|{w}"] = C.AX.segment_mean_chroma(F[rep], ft, e)
            rec[f"edges|{w}"] = e
            li, pi_ = refs_for(e, instr)
            lp, pp = refs_for(e, perf)
            rec[f"ref_instructed|{w}"] = np.array(li); rec[f"pur_instructed|{w}"] = pi_
            rec[f"ref_performed|{w}"] = np.array(lp); rec[f"pur_performed|{w}"] = pp
            sv, sb = sym(e, nts)
            rec[f"sym|{w}"] = sv; rec[f"symbass|{w}"] = sb
        np.savez_compressed(OUT / f"{name}.npz", **rec)
        prog = name.split("_")[1].split("-")[0]           # e.g. BN1, Funk3
        manifest[name] = {"player": name[:2], "progression": prog, "split": "heldout" if prog.endswith("3") else "dev",
                          "tuning_cents": tun, "duration_s": dur}
    json.dump(manifest, open(OUT / "manifest.json", "w"), indent=1)
    from collections import Counter
    print(len(manifest), Counter(m["split"] for m in manifest.values()))


if __name__ == "__main__":
    main()
