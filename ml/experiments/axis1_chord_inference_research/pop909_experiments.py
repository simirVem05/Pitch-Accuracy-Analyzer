#!/usr/bin/env python3
"""
POP909-CL accompaniment-only chord inference.

  python pop909_experiments.py analyze          symbolic upper-bound analyses (chord tones present / absent / extra,
                                                bass, accompaniment-only ambiguity; MELODY used ONLY as a diagnostic)
  python pop909_experiments.py select <cond>    dev selection for cond in sym_piano | sym_both | aud_cens
  python pop909_experiments.py heldout <cond>   frozen configurations on the holdout (once)
"""
from __future__ import annotations

import json
import sys

import numpy as np

import bb_stage as BS
import common as C
import evalm as E
import harness as Hn

PP = C.ARCHIVE / "pop909"


def load(split: str, cond: str):
    man = json.load(open(PP / "manifest.json"))
    songs = []
    for pid, m in sorted(man.items()):
        if m["split"] != split:
            continue
        z = np.load(PP / f"{pid}.npz")
        if cond not in z.files:
            continue
        V = z[cond].astype(float)
        refs = E.prepare_refs(list(z["ref"]))
        refs["chord"] &= V.sum(1) > 0
        tonic = int(z["key_tonic"][0]) if z["key_tonic"][0] >= 0 else None
        songs.append({"id": pid, "V": V, "B": z["sym_bass"].astype(float), "dur": np.full(len(V), 0.6), "refs": refs,
                      "purity": z["purity"], "tonic": tonic})
    return songs


def select(cond: str):
    dev = load("dev", cond)
    fit = Hn.fit_components(dev)
    pres = [Hn.Pre(s, fit) for s in dev]
    out = {"cond": cond, "n_songs": len(dev), "baseline": Hn.agg1(Hn.evaluate(pres, {"score": "prod"})), "stage1": {}, "stage1b": {}, "stage2": {}}
    print(cond, "baseline", {k: round(out["baseline"][k], 4) for k in ("compat_mae", "nll", "exact", "root")}, flush=True)
    frozen = {"baseline": {"score": "prod"}}
    for crit, tag in (("nll", "opNLL"), ("compat_mae", "opMAE")):
        cands = {sc: Hn.grid_search(pres, {"score": sc}, {"tau": t}, crit) for sc, t in BS.TAUS.items()}
        cands["gated_low_tau"] = Hn.grid_search(pres, {"score": "gated"}, {"tau": [0.01, 0.02, 0.04, 0.08, 0.15, 0.3]}, crit)
        out["stage1"][crit] = {k: v["best"] for k, v in cands.items()}
        ac = min((v["best"] for k, v in cands.items() if not k.startswith("gated")), key=lambda r: r[crit])
        frozen[f"acoustic_{tag}"] = ac["cfg"]
        frozen[f"gated_low_tau_{tag}"] = cands["gated_low_tau"]["best"]["cfg"]
        out["stage1b"][crit] = {}
        ctx = dict(BS.CONTEXT, quality_placebo={"qual_lambda": [0.25, 0.5, 1.0, 2.0, 3.0]},
                   key={"key_lambda": [0.25, 0.5, 1.0, 2.0, 3.0, 4.0]})
        for name, gr in ctx.items():
            g = Hn.grid_search(pres, dict(ac["cfg"]), gr, crit)
            out["stage1b"][crit][name] = {"best": g["best"], "gain": g["best"][crit] - ac[crit]}
            frozen[f"{name}_{tag}"] = g["best"]["cfg"]
            print(cond, crit, name, g["best"]["cfg"], round(g["best"][crit], 4), "gain", round(g["best"][crit] - ac[crit], 4), flush=True)
        helpful = sorted((v["gain"], k) for k, v in out["stage1b"][crit].items() if v["gain"] < 0 and k != "quality_placebo")
        cfg, cur, used_hmm = dict(ac["cfg"]), ac[crit], False
        for gain, name in helpful:
            if name.startswith("hmm") and used_hmm:
                continue
            g = Hn.grid_search(pres, dict(cfg), ctx[name], crit)
            if g["best"][crit] < cur - 1e-4:
                cfg, cur = g["best"]["cfg"], g["best"][crit]
                used_hmm |= name.startswith("hmm")
        frozen[f"combined_{tag}"] = cfg
        out["stage2"][crit] = {"final_cfg": cfg, "final": cur}
        print(cond, crit, "combined", cfg, round(cur, 4), flush=True)
    dflt = lambda o: list(o) if isinstance(o, tuple) else float(o)  # noqa: E731
    json.dump(out, open(C.RESULTS / f"pop909_select_{cond}.json", "w"), indent=1, default=dflt)
    json.dump(frozen, open(C.RESULTS / f"pop909_frozen_{cond}.json", "w"), indent=1, default=dflt)


def heldout(cond: str):
    outp = C.RESULTS / f"pop909_heldout_{cond}.json"
    if outp.exists():
        raise SystemExit(f"{outp} exists: evaluated once")
    frozen = json.load(open(C.RESULTS / f"pop909_frozen_{cond}.json"))
    fit = Hn.fit_components(load("dev", cond))
    pres = [Hn.Pre(s, fit) for s in load("holdout", cond)]
    res, per = {"cond": cond, "n_songs": len(pres), "configs": {}}, {}
    for name, cfg in frozen.items():
        if cfg.get("smooth"):
            cfg["smooth"] = tuple(cfg["smooth"])
        per[name] = Hn.evaluate(pres, cfg)
        res["configs"][name] = {"cfg": cfg, "agg": E.aggregate(per[name])}
    for name in frozen:
        if name != "baseline":
            res["configs"][name]["paired_vs_baseline"] = {k: E.paired(per["baseline"], per[name], k) for k in
                                                          ("compat_mae", "compat_mse", "severe_err_share", "exact", "root", "nll")}
    json.dump(res, open(outp, "w"), indent=1, default=lambda o: list(o) if isinstance(o, tuple) else float(o))
    for name, r in res["configs"].items():
        a = r["agg"]
        print(f"{name:26s} mae {a['compat_mae']['mean']:.4f} exact {a['exact']['mean']:.3f} root {a['root']['mean']:.3f} nll {a['nll']['mean']:.2f}",
              r.get("paired_vs_baseline", {}).get("compat_mae", {}))


def analyze():
    """Symbolic upper-bound analyses on dev + holdout (descriptive; no selection)."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(C.REPO / "ml/experiments/axis1_pop909_compatibility"))
    import pop909_io as IO
    man = json.load(open(PP / "manifest.json"))
    acc = {k: 0.0 for k in ("beats", "all_tones_piano", "all_tones_both", "third_missing_both", "extra_mass_share_both",
                            "bass_is_root", "bass_is_annotated_bass", "missing_tone_in_melody", "beats_with_missing_tone")}
    for pid, m in sorted(man.items()):
        z = np.load(PP / f"{pid}.npz")
        mel = None
        for i, lab in enumerate(z["ref"]):
            c = C.parse(lab)
            if not c.is_chord or len(c.pcs) < 3:
                continue
            vp, vb, bb = z["sym_piano"][i], z["sym_both"][i], z["sym_bass"][i]
            if vb.sum() == 0:
                continue
            acc["beats"] += 1
            present_p = {p for p in range(12) if vp[p] > 0.1}
            present_b = {p for p in range(12) if vb[p] > 0.1}
            acc["all_tones_piano"] += c.pcs <= present_p
            acc["all_tones_both"] += c.pcs <= present_b
            thirds = {(c.root + 3) % 12, (c.root + 4) % 12} & c.pcs
            acc["third_missing_both"] += bool(thirds) and not (thirds & present_b)
            acc["extra_mass_share_both"] += vb[[p for p in range(12) if p not in c.pcs]].sum() / vb.sum()
            if bb.sum() > 0:
                low = int(np.argmax(bb))
                acc["bass_is_root"] += low == c.root
                acc["bass_is_annotated_bass"] += low == c.bass
            missing = c.pcs - present_b
            if missing:
                acc["beats_with_missing_tone"] += 1
                if mel is None:
                    mm = IO.read_midi(C.POP909 / f"{pid}.mid")
                    tr = {t.name: t for t in mm.tracks}
                    mel = tr["MELODY"].notes
                mpcs = {p % 12 for on, off, p, v in mel if on / 480 < i + 1 and off / 480 > i}
                acc["missing_tone_in_melody"] += bool(missing & mpcs)
    b = acc["beats"]
    out = {"beats_with_chords_ge_3_tones_and_accompaniment": int(b),
           "all_annotated_tones_present_piano_only": acc["all_tones_piano"] / b,
           "all_annotated_tones_present_piano_plus_bridge": acc["all_tones_both"] / b,
           "annotated_third_absent_from_accompaniment": acc["third_missing_both"] / b,
           "mean_accompaniment_duration_share_on_non_chord_tones": acc["extra_mass_share_both"] / b,
           "lowest_accompaniment_pc_is_root": acc["bass_is_root"] / b,
           "lowest_accompaniment_pc_is_annotated_bass": acc["bass_is_annotated_bass"] / b,
           "beats_with_some_chord_tone_absent": acc["beats_with_missing_tone"] / b,
           "of_those_supplied_by_melody_DIAGNOSTIC_ONLY": acc["missing_tone_in_melody"] / max(acc["beats_with_missing_tone"], 1)}
    C.dump("pop909_symbolic_analysis.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "analyze":
        analyze()
    else:
        {"select": select, "heldout": heldout}[cmd](sys.argv[2])
