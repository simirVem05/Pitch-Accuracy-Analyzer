#!/usr/bin/env python3
"""
Vocal independence with bass evidence (research only).

The instrumental (other / bass / drums) is identical across variants (the previous investigation's renderer, reused
read-only); only the vocal changes. Variants: the previous eight (chord_tones, extensions, dissonant, low_register,
high_register, loud, quiet, none) plus three new ones: timbre (bright 'i' vowel throughout), doubling (the melody plus
an octave-lower double at -6 dB, the closest a vocal gets to the bass register), reverb (1.5 s exponential-noise
tail, 50 % wet).

  python vocal_independence_bass.py render     mixes + seeded Demucs -> archive/vocal_independence/<prog>_<variant>/
  python vocal_independence_bass.py analyze    frozen configurations on every variant vs the 'none' variant

Level 1 (clean stems): chord inference reads other / bass / drums only, so weights must be bit-identical; checked.
Level 2 (Demucs): JSD of interpretation weights, top-1 changes, compatibility change, and the bias test -- does vocal
leakage raise the compatibility of the pitch classes actually sung? Bass evidence from the Demucs bass stem.
"""
from __future__ import annotations

import json
import random
import sys

import numpy as np

import cb

C, AX = cb.C, cb.AX
sys.path.insert(0, str(cb.PREV))
OUT = cb.ARCHIVE / "vocal_independence"
NEW = ("timbre", "doubling", "reverb")


def variants():
    import vocal_independence as VI
    return VI, list(VI.VARIANTS) + list(NEW)


def make(VI, prog, variant):
    import synthetic_axis1_audio as S
    if variant not in NEW:
        return VI.render(prog, variant)
    st, _, gt = VI.render(prog, "chord_tones")
    st = {k: v.astype(np.float64) / 0.45 for k, v in st.items()}
    rng = np.random.default_rng(11)
    cs = VI.case(prog, "chord_tones")
    spb = 60.0 / cs.tempo
    n = len(st["other"])
    voc = np.zeros(n)
    lead = cs.lead_in_s
    ref_rms = float(np.sqrt(np.mean(st["vocals"][np.abs(st["vocals"]) > 1e-9] ** 2)))
    for i, nt in enumerate(cs.melody):
        f = S.midi_hz(nt.midi)
        vowel = "i" if variant == "timbre" else S.VOWEL_CYCLE[i % len(S.VOWEL_CYCLE)]
        y, _ = S.vocal_note(f, nt.dur_beats * spb, vowel, rng, vibrato=nt.dur_beats * spb >= 0.45)
        S.add(voc, y, lead + nt.start_beat * spb, 1.0)
        if variant == "doubling":
            y2, _ = S.vocal_note(f / 2, nt.dur_beats * spb, vowel, rng, vibrato=nt.dur_beats * spb >= 0.45)
            S.add(voc, y2, lead + nt.start_beat * spb, 0.5)
    if variant == "reverb":
        L = int(1.5 * S.SR)
        ir = rng.standard_normal(L) * np.exp(-np.arange(L) / (0.35 * S.SR))
        ir /= np.sqrt(np.sum(ir ** 2))
        from scipy.signal import fftconvolve
        wet = fftconvolve(voc, ir)[:n]
        voc = 0.5 * voc / max(np.sqrt(np.mean(voc ** 2)), 1e-12) + 0.5 * wet / max(np.sqrt(np.mean(wet ** 2)), 1e-12)
    voc *= ref_rms / max(float(np.sqrt(np.mean(voc[np.abs(voc) > 1e-9] ** 2))), 1e-12)
    st["vocals"] = voc
    mix = sum(st.values()) * 0.45
    return {k: (v * 0.45).astype(np.float32) for k, v in st.items()}, mix.astype(np.float32), gt


def render_all():
    import soundfile as sf
    import torch
    from separation import separate
    VI, vs = variants()
    import synthetic_axis1_audio as S
    for prog in VI.PROGS:
        for v in vs:
            d = OUT / f"{prog}_{v}"
            if (d / "demucs" / "bass.wav").exists():
                continue
            (d / "demucs").mkdir(parents=True, exist_ok=True)
            st, mix, gt = make(VI, prog, v)
            for k, x in st.items():
                sf.write(str(d / f"{k}.wav"), x, S.SR, subtype="FLOAT")
            sf.write(str(d / "full_mix.wav"), mix, S.SR, subtype="FLOAT")
            random.seed(0); np.random.seed(0); torch.manual_seed(0)
            s2 = separate(str(d / "full_mix.wav"))
            for k, x in (("vocals", s2.vocals), ("other", s2.other), ("bass", s2.bass), ("drums", s2.percussive)):
                sf.write(str(d / "demucs" / f"{k}.wav"), x, s2.sample_rate, subtype="FLOAT")
            cs = VI.case(prog, "chord_tones" if v in NEW else v)
            json.dump({"prog": prog, "variant": v, "tempo": cs.tempo, "lead_in_s": cs.lead_in_s,
                       "sung_pcs_per_beat": [int(nt.midi % 12) for nt in cs.melody] if v != "none" else [],
                       "chords": [{"start_beat": c.start_beat, "dur_beats": c.dur_beats, "root": c.root, "quality": c.quality} for c in cs.chords]},
                      open(d / "meta.json", "w"), indent=1)
            print(prog, v, flush=True)


def analyze():
    import soundfile as sf
    import bass_extract as BX
    import bassagg as BA
    import exp as X
    import eval_frozen as EF
    import harmony
    VI, vs = variants()
    frozen, fit = EF.fit_for("audio")
    fams = frozen["compat_mae"]
    extra = {f"{crit}:{f}": cfg for crit in ("compat_mse", "nll_interp") for f, cfg in frozen[crit].items() if f in ("D", "F", "F_pyin")}
    methods = {**{f"compat_mae:{f}": c for f, c in fams.items()}, **extra}
    res = {}
    for prog in VI.PROGS:
        recs = {}
        for v in vs:
            d = OUT / f"{prog}_{v}"
            meta = json.load(open(d / "meta.json"))
            spb = 60.0 / meta["tempo"]
            n_beats = 32
            beats = meta["lead_in_s"] + np.arange(n_beats) * spb
            edges = np.r_[beats, beats[-1] + spb]
            for level, sub in (("clean", d), ("demucs", d / "demucs")):
                st = {k: sf.read(str(sub / f"{k}.wav"), dtype="float32") for k in ("vocals", "other", "bass", "drums")}
                sr = st["other"][1]
                ctx = harmony.build_harmonic_context(st["other"][0], st["drums"][0], sr, vocals=st["vocals"][0])
                V = AX.segment_mean_chroma(ctx.salience, ctx.frame_times, edges)
                S_ = AX.segment_state(V)
                yb = st["bass"][0]
                tracks = BX.run_all(yb if yb.ndim == 1 else yb.mean(1), st["bass"][1], ctx.tuning_semitones,
                                    which=["pyin", "crepe_tiny", "cqt_chroma", "hsum"])
                labels = []
                for c in meta["chords"]:
                    labels += [f"{['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'][c['root']]}:" +
                               {"maj": "maj", "min": "min", "dom7": "7", "maj7": "maj7", "min7": "min7"}[c["quality"]]] * int(c["dur_beats"])
                r = {"id": f"{prog}_{v}_{level}", "source": "vi", "V": V, "dur": np.diff(edges), "Ic": S_.Ic, "prod_W": S_.weights,
                     "edges": edges, "labels": labels[:n_beats], "tracks": tracks, "bass_cache": {}, "purity": np.ones(n_beats),
                     "sung": meta["sung_pcs_per_beat"]}
                r["refs"] = X._refs(r["labels"], V)
                recs[(v, level)] = r
        for name, cfg in methods.items():
            for level in ("clean", "demucs"):
                base = X.run(recs[("none", level)], cfg, fit)
                for v in vs:
                    r = recs[(v, level)]
                    o = X.run(r, cfg, fit)
                    Wa, Wb = np.nan_to_num(base["Wi"]), np.nan_to_num(o["Wi"])
                    m = 0.5 * (Wa + Wb)
                    kl = lambda x, y: np.sum(np.where(x > 0, x * np.log(np.where(x > 0, x, 1) / np.clip(y, 1e-12, None)), 0), 1)  # noqa: E731
                    jsd = 0.5 * kl(Wa, m) + 0.5 * kl(Wb, m)
                    dH = np.abs(np.nan_to_num(o["H"]) - np.nan_to_num(base["H"]))
                    rec = {"max_jsd": float(jsd.max()), "mean_jsd": float(jsd.mean()),
                           "top1_changes": int(np.sum(Wa.argmax(1) != Wb.argmax(1))), "max_compat_change": float(dH.max()),
                           "mean_compat_change": float(dH.mean()), "compat_mae": X.metrics(o, r)["compat_mae"]}
                    if r["sung"]:
                        idx = np.arange(min(len(r["sung"]), len(o["H"])))
                        sp = np.array(r["sung"])[idx]
                        rec["sung_pc_compat_shift"] = float(np.mean(np.nan_to_num(o["H"])[idx, sp] - np.nan_to_num(base["H"])[idx, sp]))
                    res.setdefault(name, {}).setdefault(level, {})[f"{prog}:{v}"] = rec
    # summary
    summ = {}
    for name, lv in res.items():
        for level, cases in lv.items():
            vals = list(cases.values())
            summ.setdefault(name, {})[level] = {
                "max_jsd": max(x["max_jsd"] for x in vals), "max_compat_change": max(x["max_compat_change"] for x in vals),
                "total_top1_changes": sum(x["top1_changes"] for x in vals),
                "mean_sung_pc_shift": float(np.mean([x["sung_pc_compat_shift"] for x in vals if "sung_pc_compat_shift" in x])),
                "max_sung_pc_shift": float(np.max([x["sung_pc_compat_shift"] for x in vals if "sung_pc_compat_shift" in x]))}
    cb.dump("vocal_independence_bass.json", {"summary": summ, "cases": res, "n_beats_per_case": 32,
                                             "variants": vs, "progressions": list(VI.PROGS)})
    for name, lv in summ.items():
        print(name, {lvl: {k: round(v, 4) for k, v in s.items()} for lvl, s in lv.items()})


if __name__ == "__main__":
    {"render": render_all, "analyze": analyze}[sys.argv[1]]()
