#!/usr/bin/env python3
"""
GuitarSet comp takes: what chroma preserves, representation x window comparison, incomplete chords.

  python guitarset_experiments.py fidelity          chroma vs sounding notes (all excerpts, descriptive)
  python guitarset_experiments.py select            dev: representation x window x scoring (both operating points)
  python guitarset_experiments.py heldout           frozen choices on held-out progressions (once)
References: 'performed' (what was played) is primary; 'instructed' (lead sheet) reported separately.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import common as C
import evalm as E
import harness as Hn

GS = C.ARCHIVE / "guitarset"
REPS = ("cens", "cqt", "stft", "hpss_cqt", "cqt_log_raw")
WINDOWS = ("half_beat", "beat", "two_beats", "bar", "fixed_0.1s")


def load(split, rep, win, ref="performed"):
    man = json.load(open(GS / "manifest.json"))
    out = []
    for name, m in sorted(man.items()):
        if split != "all" and m["split"] != split:
            continue
        z = np.load(GS / f"{name}.npz")
        if f"{rep}|{win}" not in z.files:
            continue
        V = z[f"{rep}|{win}"].astype(float)
        refs = E.prepare_refs(list(z[f"ref_{ref}|{win}"]))
        refs["chord"] &= V.sum(1) > 0
        out.append({"id": name, "V": V, "B": z[f"symbass|{win}"], "dur": np.diff(z[f"edges|{win}"]), "refs": refs,
                    "purity": z[f"pur_{ref}|{win}"], "sym": z[f"sym|{win}"], "group": m["progression"]})
    return out


def fidelity():
    out = {}
    for rep in REPS:
        acc = {k: [] for k in ("pearson", "sounding_represented", "spurious_mass", "spurious_harmonic_pc_mass_per_pc",
                               "spurious_other_pc_mass_per_pc", "argmax_is_lowest_string", "sym_argmax_is_lowest_string",
                               "played_tone_weak_in_chroma")}
        for s in load("all", rep, "beat"):
            for v, sv, b, lab in zip(s["V"], s["sym"], s["B"], [None] * len(s["V"])):
                if sv.sum() <= 0 or v.sum() <= 0:
                    continue
                vn = np.clip(v, 0, None) / max(v.max(), 1e-12)
                sounding = sv > 0.1 * sv.max()
                acc["pearson"].append(np.corrcoef(v, sv)[0, 1] if np.std(v) > 0 and np.std(sv) > 0 else np.nan)
                acc["sounding_represented"].append(np.mean(vn[sounding] >= 0.3))
                mass = vn / vn.sum()
                acc["spurious_mass"].append(mass[~sounding].sum())
                harm = np.zeros(12, bool)
                for p in np.flatnonzero(sounding):
                    harm[(p + 7) % 12] = harm[(p + 4) % 12] = True
                hm, om = harm & ~sounding, ~harm & ~sounding
                if hm.any():
                    acc["spurious_harmonic_pc_mass_per_pc"].append(mass[hm].mean())
                if om.any():
                    acc["spurious_other_pc_mass_per_pc"].append(mass[om].mean())
                if b.sum() > 0:
                    low = int(np.argmax(b))
                    acc["argmax_is_lowest_string"].append(int(np.argmax(v)) == low)
                    acc["sym_argmax_is_lowest_string"].append(int(np.argmax(sv)) == low)
            # played chord tone weak: performed chord tone sounding in notes but < 0.3 max in chroma
            for v, sv, i in zip(s["V"], s["sym"], range(len(s["V"]))):
                lab = s["refs"]["pcs"][i]
                if not s["refs"]["chord"][i] or v.sum() <= 0 or sv.sum() <= 0:
                    continue
                vn = v / max(v.max(), 1e-12)
                played = [p for p in lab if sv[p] > 0.1 * sv.max()]
                if played:
                    acc["played_tone_weak_in_chroma"].append(np.mean([vn[p] < 0.3 for p in played]))
        out[rep] = {k: float(np.nanmean(v)) for k, v in acc.items()}
    # performed vs instructed omissions (annotation-level)
    om = {"beats": 0, "instructed_triad_third_omitted_in_performance": 0, "performed_adds_tones": 0, "performed_omits_tones": 0}
    for s_p, s_i in zip(load("all", "cens", "beat", "performed"), load("all", "cens", "beat", "instructed")):
        for i in range(len(s_p["V"])):
            pp, pi = s_p["refs"]["pcs"][i], s_i["refs"]["pcs"][i]
            if not (s_p["refs"]["chord"][i] and s_i["refs"]["chord"][i]):
                continue
            om["beats"] += 1
            r = s_i["refs"]["root"][i]
            third = {(r + 3) % 12, (r + 4) % 12} & pi
            om["instructed_triad_third_omitted_in_performance"] += bool(third) and not (third & pp)
            om["performed_adds_tones"] += bool(pp - pi)
            om["performed_omits_tones"] += bool(pi - pp)
    out["performed_vs_instructed"] = {k: (v / om["beats"] if k != "beats" else v) for k, v in om.items()}
    C.dump("guitarset_fidelity.json", out)
    print(json.dumps(out, indent=1))


CFG_TAUS = {"cosine": [0.003, 0.006, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15], "pearson": [0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.25],
            "learned": [0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.25]}


def select():
    res = {"grid": {}, "frozen": {}}
    for rep in REPS:
        for win in WINDOWS:
            dev = load("dev", rep, win)
            if not dev:
                continue
            fit = Hn.fit_components(dev)
            pres = [Hn.Pre(s, fit) for s in dev]
            row = {"baseline_prod": Hn.agg1(Hn.evaluate(pres, {"score": "prod"}))}
            for crit in ("nll", "compat_mae"):
                for sc, taus in CFG_TAUS.items():
                    row[f"{sc}_{crit}"] = Hn.grid_search(pres, {"score": sc}, {"tau": taus}, crit)["best"]
            res["grid"][f"{rep}|{win}"] = row
            print(rep, win, "prod mae %.4f exact %.3f" % (row["baseline_prod"]["compat_mae"], row["baseline_prod"]["exact"]),
                  "| best MAE", min((row[k] for k in row if k.endswith("compat_mae")), key=lambda r: r["compat_mae"])["compat_mae"], flush=True)
    # frozen: baseline (cens, beat, prod); best production-recognizer representation/window by dev MAE;
    # best overall (rep, window, score, tau) by dev MAE and by dev NLL
    g = res["grid"]
    best_prod = min(g, key=lambda k: g[k]["baseline_prod"]["compat_mae"])
    cand = [(k, kk, v) for k, row in g.items() for kk, v in row.items() if kk != "baseline_prod"]
    best_mae = min((c for c in cand if c[1].endswith("compat_mae")), key=lambda c: c[2]["compat_mae"])
    best_nll = min((c for c in cand if c[1].endswith("nll")), key=lambda c: c[2]["nll"])
    cens_beat_mae = min((c for c in cand if c[0] == "cens|beat" and c[1].endswith("compat_mae")), key=lambda c: c[2]["compat_mae"])
    res["frozen"] = {"baseline": {"repwin": "cens|beat", "cfg": {"score": "prod"}},
                     "prod_best_repwin": {"repwin": best_prod, "cfg": {"score": "prod"}},
                     "cens_beat_best_scoring_opMAE": {"repwin": "cens|beat", "cfg": cens_beat_mae[2]["cfg"]},
                     "best_overall_opMAE": {"repwin": best_mae[0], "cfg": best_mae[2]["cfg"]},
                     "best_overall_opNLL": {"repwin": best_nll[0], "cfg": best_nll[2]["cfg"]}}
    json.dump(res, open(C.RESULTS / "guitarset_select.json", "w"), indent=1, default=float)
    print(json.dumps(res["frozen"], indent=1))


_BB = {}


def heldout():
    outp = C.RESULTS / "guitarset_heldout.json"
    if outp.exists():
        raise SystemExit("evaluated once")
    fr = json.load(open(C.RESULTS / "guitarset_select.json"))["frozen"]
    res, per = {"configs": {}}, {}
    for ref in ("performed", "instructed"):
        for name, f in fr.items():
            rep, win = f["repwin"].split("|")
            fit = Hn.fit_components(load("dev", rep, win))
            if name.startswith("cens_beat_"):
                from billboard_experiments import load_split
                bb = _BB.setdefault("fit", Hn.fit_components(load_split("dev")))
                fit = dict(fit, A_switch=bb["A_switch"], key_table=bb["key_table"], qual_logp=bb["qual_logp"])
            if f["cfg"].get("fill"):
                f["cfg"]["fill"] = tuple(f["cfg"]["fill"])
            pres = [Hn.Pre(s, fit) for s in load("heldout", rep, win, ref)]
            per[(ref, name)] = Hn.evaluate(pres, f["cfg"])
            res["configs"][f"{ref}:{name}"] = {"repwin": f["repwin"], "cfg": f["cfg"], "agg": E.aggregate(per[(ref, name)])}
        # paired comparisons need the same segments: only valid when windows match the baseline's
        for name, f in fr.items():
            if name != "baseline" and f["repwin"].split("|")[1] == "beat":
                res["configs"][f"{ref}:{name}"]["paired_vs_baseline"] = {k: E.paired(per[(ref, "baseline")], per[(ref, name)], k)
                                                                          for k in ("compat_mae", "exact", "root", "nll")}
    json.dump(res, open(outp, "w"), indent=1, default=float)
    for k, v in res["configs"].items():
        a = v["agg"]
        print(f"{k:42s} {v['repwin']:18s} mae {a['compat_mae']['mean']:.4f} {a['compat_mae']['ci']} exact {a['exact']['mean']:.3f} root {a['root']['mean']:.3f}")


if __name__ == "__main__":
    {"fidelity": fidelity, "select": select, "heldout": heldout}[sys.argv[1]]()
