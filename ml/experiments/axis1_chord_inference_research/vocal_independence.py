#!/usr/bin/env python3
"""
Vocal independence of chord inference (research only). New original synthetic recordings: the instrumental
(other / bass / drums) is IDENTICAL across variants (asserted bit for bit); only the vocal changes.

Variants per progression: chord_tones, extensions, dissonant, low_register, high_register, loud (+6 dB),
quiet (-12 dB), none.

Level 1  clean stems: the production harmonic context is built from the clean `other` stem (+ the variant's vocal,
         which only the accompaniment guard reads); chord weights must be identical.
Level 2  full mixture through real Demucs (htdemucs, seeded): chord weights per beat compared with the no-vocal
         run (JSD, top-1 changes, compatibility-vector change), and the bias test: does leakage raise the
         compatibility of the pitch classes actually sung?
Methods: production baseline and candidate families (cosine sharp, + uniform HMM, + key prior, + repetition, + learned
transitions); context components learned from Billboard dev chord labels (symbolic, feature-free).
Outputs: results/vocal_independence.json; audio + stems in the Git-ignored archive.
"""
from __future__ import annotations

import json
import random
import sys

import numpy as np

import common as C
import harness as Hn

sys.path.insert(0, str(C.REPO / "scripts"))
import synthetic_axis1_audio as S  # noqa: E402
import harmony  # noqa: E402

OUT = C.ARCHIVE / "vocal_independence"
PROGS = {
    "pop_I_vi_IV_V": [(0, "maj"), (9, "min7"), (5, "maj7"), (7, "dom7")],
    "minor_i_iv_V": [(9, "min"), (2, "min7"), (4, "dom7"), (9, "min")],
}
TONES = {  # interval choices above the root for each variant (melody pitch classes)
    "chord_tones": {"maj": [4, 7, 0, 4], "min": [3, 7, 0, 3], "min7": [3, 7, 10, 3], "maj7": [4, 11, 7, 4], "dom7": [4, 10, 7, 4]},
    "extensions": {"maj": [2, 9, 2, 9], "min": [2, 5, 2, 10], "min7": [2, 5, 2, 5], "maj7": [2, 9, 6, 2], "dom7": [2, 9, 2, 9]},
    "dissonant": {"maj": [1, 6, 1, 3], "min": [1, 4, 1, 6], "min7": [1, 4, 6, 1], "maj7": [1, 10, 1, 3], "dom7": [1, 11, 1, 6]},
}
VARIANTS = ("chord_tones", "extensions", "dissonant", "low_register", "high_register", "loud", "quiet", "none")
METHODS = {
    "baseline_prod": {"score": "prod"},
    "cosine_sharp": {"score": "cosine", "tau": 0.02},
    "cosine_hmm_uniform": {"score": "cosine", "tau": 0.02, "hmm_pstay": 0.97},
    "cosine_hmm_learned": {"score": "cosine", "tau": 0.02, "hmm_pstay": 0.97, "hmm_learned": True},
    "cosine_key": {"score": "cosine", "tau": 0.02, "key_lambda": 2.0},
    "cosine_repetition": {"score": "cosine", "tau": 0.02, "rep_alpha": 1.0},
    "pearson_calibrated": {"score": "pearson", "tau": 0.15},
}


def case(prog, variant):
    chords, melody = [], []
    for bar in range(8):
        r, q = PROGS[prog][bar % 4]
        chords.append(S.Chord(bar * 4.0, 4.0, r, q))
        kind = variant if variant in TONES else "chord_tones"
        base = {"low_register": 48, "high_register": 72}.get(variant, 60)
        for b, iv in enumerate(TONES[kind][q]):
            melody.append(S.Note(bar * 4.0 + b, 1.0, base + (r + iv) % 12))
    return S.Case(case_id=f"vi_{prog}_{variant}", title=variant, tests=("vocal_independence",), tempo=100.0, chords=chords,
                  melody=melody if variant != "none" else [S.Note(0, 0.25, 60)], seed=7)


_INSTR = {}


def render(prog, variant):
    """Instrumental from ONE render per progression (bit-identical across variants by construction);
    vocal from the variant's render, at the variant's gain. Fixed output gain (no per-mix peak scaling)."""
    if prog not in _INSTR:
        r0 = S.render(case(prog, "none"))
        sc0 = r0.ground_truth["level_scale"]
        _INSTR[prog] = {k: r0.stems[k].astype(np.float64) / sc0 for k in ("other", "bass", "drums")}
    r = S.render(case(prog, variant))
    st = dict(_INSTR[prog])
    g = {"loud": 10 ** (6 / 20), "quiet": 10 ** (-12 / 20), "none": 0.0}.get(variant, 1.0)
    st["vocals"] = r.stems["vocals"].astype(np.float64) / r.ground_truth["level_scale"] * g
    mix = (st["vocals"] + st["other"] + st["bass"] + st["drums"]) * 0.45
    return {k: (v * 0.45).astype(np.float32) for k, v in st.items()}, mix.astype(np.float32), r.ground_truth


def beat_chroma(other, vocals, sr, beats):
    ctx = harmony.build_harmonic_context(other, np.zeros(0, np.float32), sr, vocals=vocals)
    edges = np.concatenate([beats, [beats[-1] + (beats[1] - beats[0])]])
    V = C.AX.segment_mean_chroma(ctx.salience, ctx.frame_times, edges)
    return V, ctx


def jsd(a, b):
    m = 0.5 * (a + b)
    kl = lambda x, y: np.sum(np.where(x > 0, x * np.log(np.where(x > 0, x, 1) / np.clip(y, 1e-12, None)), 0), 1)  # noqa: E731
    return 0.5 * kl(a, m) + 0.5 * kl(b, m)


def main():
    import soundfile as sf
    from billboard_experiments import load_split
    OUT.mkdir(parents=True, exist_ok=True)
    fit = Hn.fit_components(load_split("dev"))           # symbolic components (transitions, key table) only are used
    res = {"level1": {}, "level2": {}}
    for prog in PROGS:
        rendered = {v: render(prog, v) for v in VARIANTS}
        ref_other = rendered["none"][0]["other"]
        for v in VARIANTS:
            for k in ("other", "bass", "drums"):
                assert np.array_equal(rendered[v][0][k], rendered["none"][0][k]), f"instrumental differs: {prog} {v} {k}"
        beats = np.array(rendered["none"][2]["beat_times_s"])
        sung = {v: [n["pitch_class"] for n in rendered[v][2]["vocal_notes"]] for v in VARIANTS if v != "none"}
        # ---------- level 1: clean stems
        W1, status1 = {}, {}
        for v in VARIANTS:
            st = rendered[v][0]
            V, ctx = beat_chroma(st["other"], st["vocals"] if v != "none" else None, S.SR, beats)
            song = {"id": v, "V": V, "B": None, "dur": np.full(len(V), 0.6), "refs": None}
            pre = Hn.Pre(song, fit)
            W1[v] = {m: Hn.weights(pre, cfg) for m, cfg in METHODS.items()}
            status1[v] = ctx.accompaniment["status"]
        res["level1"][prog] = {"chord_weights_identical_across_vocal_variants": {
            m: bool(all(np.array_equal(np.nan_to_num(W1[v][m]), np.nan_to_num(W1["none"][m])) for v in VARIANTS)) for m in METHODS},
            "accompaniment_status_by_variant": status1}
        # ---------- level 2: Demucs
        import torch
        from separation import separate
        W2 = {}
        for v in VARIANTS:
            path = OUT / f"{prog}_{v}.wav"
            sf.write(str(path), rendered[v][1], S.SR, subtype="FLOAT")
            random.seed(0); np.random.seed(0); torch.manual_seed(0)
            stems = separate(str(path))
            V, ctx = beat_chroma(stems.other, stems.vocals, stems.sample_rate, beats)
            pre = Hn.Pre({"id": v, "V": V, "B": None, "dur": np.full(len(V), 0.6), "refs": None}, fit)
            W2[v] = {m: Hn.weights(pre, cfg) for m, cfg in METHODS.items()}
            W2[v]["_status"] = ctx.accompaniment["status"]
            W2[v]["_vocal_leak"] = float(np.sqrt(np.mean(stems.other.astype(float) ** 2)))
        rows = {}
        for m in METHODS:
            r = {}
            base = np.nan_to_num(W2["none"][m])
            Hb = C.compat_from_weights(base)
            for v in VARIANTS:
                if v == "none":
                    continue
                W = np.nan_to_num(W2[v][m])
                H = C.compat_from_weights(W)
                n = min(len(W), len(base))
                pcs = sung[v]
                # sung pitch class per beat (one melody note per beat by construction)
                idx = np.arange(min(n, len(pcs)))
                bias = float(np.mean(H[idx, np.array(pcs)[idx]] - Hb[idx, np.array(pcs)[idx]]))
                r[v] = {"jsd_vs_no_vocal": float(np.mean(jsd(W[:n], base[:n]))),
                        "top1_changed_share": float(np.mean(W[:n].argmax(1) != base[:n].argmax(1))),
                        "compat_vector_mae_vs_no_vocal": float(np.mean(np.abs(H[:n] - Hb[:n]))),
                        "sung_pc_compat_shift": bias}
            r["mean_over_vocal_variants"] = {k: float(np.mean([r[v][k] for v in r])) for k in next(iter(r.values()))}
            rows[m] = r
        res["level2"][prog] = {"methods": rows, "accompaniment_status": {v: W2[v]["_status"] for v in VARIANTS}}
        for m in METHODS:
            mm = rows[m]["mean_over_vocal_variants"]
            print(prog, f"{m:22s} JSD {mm['jsd_vs_no_vocal']:.4f} top1chg {mm['top1_changed_share']:.3f} "
                  f"dH {mm['compat_vector_mae_vs_no_vocal']:.4f} sung-pc shift {mm['sung_pc_compat_shift']:+.4f}", flush=True)
    C.dump("vocal_independence.json", res)


if __name__ == "__main__":
    main()
