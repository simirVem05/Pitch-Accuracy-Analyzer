"""Generate the markdown reports from results.json (no computation beyond formatting)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text())
BETAS = R["settings"]["betas"]
PRIM = R["primary_beta"]
PRIORS_MAIN = ["key", "vocab", "vocab_rep", "section"]
ABL = ["section_W8", "section_W32", "section_key", "vocab_R0", "key_shift"]
PARENT = {"section_W8": "section", "section_W32": "section", "section_key": "section", "vocab_R0": "vocab", "key_shift": "key",
          "vocab_other": "vocab", "quality": "vocab"}
LABEL = {"local": "M1 local (baseline)", "key": "M2 key", "vocab": "M3 vocab", "vocab_rep": "M3r repetition", "section": "M4 section",
         "section_W8": "M4 W=8", "section_W32": "M4 W=32", "section_key": "M4 section key", "vocab_R0": "M3 no exclusion (R0)",
         "key_shift": "placebo: wrong key", "vocab_other": "placebo: other song's vocab", "quality": "placebo: corpus quality",
         "nnls": "M6 sparse NNLS", "interval_huron": "M5a interval (Huron)", "tonnetz": "M5b Tonnetz", "prod_calibrated": "production"}


def lab(m: str) -> str:
    if "_b" in m and m.rsplit("_b", 1)[0] in LABEL:
        p, b = m.rsplit("_b", 1)
        return f"{LABEL[p]} β={b}"
    return LABEL.get(m, m)


def f(x, d=3):
    if x is None:
        return "—"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def ci(t, d=3):
    if t is None or t[0] is None:
        return "—"
    return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"


def table(header: List[str], rows: List[List[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def prim(p: str) -> str:
    return f"{p}_b{PRIM[PARENT.get(p, p)] if p in PARENT else PRIM[p]}"


MAIN_SYN = ["local"] + [prim(p) for p in PRIORS_MAIN] + [prim(p) for p in ABL] + ["nnls"]
MAIN_REAL = ["local"] + [prim(p) for p in PRIORS_MAIN] + [prim(p) for p in ABL] + [f"{p}_b{PRIM[PARENT[p]]}" for p in ("vocab_other", "quality")] + ["nnls", "interval_huron", "tonnetz", "prod_calibrated"]


def synthetic_md() -> str:
    S = R["synthetic"]
    by = S["by"]
    cal = R["calibration"]
    L = ["# Synthetic tests (generated from results.json)", "",
         "Truth is known here. Layer **S** = synthetic audio through the production CENS call; layer **T** = idealized chroma. Beat-level evaluation; "
         "`ambiguous` = beats of deliberately degraded chord instances (dyad, 0 dB noise, foreign tone, bleed), truth still the intended chord.", ""]
    L += ["## Calibration (synthetic frames only)", "",
          f"M5 affine maps (fit on experiment 2 set A clean): " + ", ".join(f"`{k}`: a={v[0]:.4f}, b={v[1]:.4f}" for k, v in cal["affine"].items()), ""]
    rows = []
    for m, d in cal["kernel_check"].items():
        rows.append([lab(m)] + [f(d[s]["tier_concordance"]) for s in ("B_clean", "B_degraded")] + [f(d[s]["tier_MAE"]) for s in ("B_clean", "B_degraded")])
    L += [table(["method", "concordance B clean", "concordance B degraded", "tier MAE B clean", "tier MAE B degraded"], rows), ""]
    lc = cal["kernel_check"]["local"]
    L += [f"Local estimator top-1 on these frames: B clean {f(lc['B_clean']['top1'])}, B degraded {f(lc['B_degraded']['top1'])}.", ""]
    rows = [[r["lam"], r["pf_single"], f(r["A_clean_top1"]), f(r["A_degraded_seed102_top1"]), f(r["B_clean_top1"]), f(r["B_degraded_top1"]),
             f(r["B_degraded_mean_nonzero_chords"], 2), f(r["B_degraded_single_atom_mass"])] for r in cal["nnls_grid"]]
    L += ["NNLS grid (every 3rd frame; top-1 = argmax chord coefficient):", "",
          table(["λ", "pf_single", "A clean", "A degraded (102)", "B clean", "B degraded", "nonzero chords (B deg.)", "single-atom mass (B deg.)"], rows), "",
          f"Selected: λ = {cal['nnls']['lam']}, pf_single = {cal['nnls']['pf_single']} ({cal['nnls']['rule']}). Full-set top-1: B clean "
          f"{f(cal['nnls_eval_full']['B_clean'])}, B degraded {f(cal['nnls_eval_full']['B_degraded'])}. FISTA 400 vs 2000 iterations: max |Δcode| "
          f"{cal['nnls_convergence_max_abs_code_diff_400_vs_2000']:.2e}, top-1 agreement {f(cal['nnls_convergence_top1_agreement'])}.", ""]
    L += ["## Primary β per prior (pre-registered rule, audio layer)", ""]
    rows = []
    for p, d in S["primary_beta"].items():
        for c in d["candidates"]:
            rows.append([LABEL[p], c["beta"], "**yes**" if c["admissible"] else "no", f(c["max_clean_harm"]), f(c["min_nondiatonic_retention"]), f(c["net_ambiguous_S"], 4),
                         "← primary" if c["beta"] == d["beta"] else ""])
    L += [table(["prior", "β", "admissible", "max clean harm (≤ .01)", "min non-diatonic retention (≥ .98)", "net fix, ambiguous F1–F4", ""], rows), ""]
    fams = ["F1", "F2", "F2o", "F3", "F4", "F5", "F1-F4"]
    for layer in ("S", "T"):
        for cls in ("ambiguous", "clean"):
            L += [f"## Layer {layer} — {cls} beats: top-1 (net vs M1)", ""]
            hdr = ["method"] + [f"{fm} (n={by.get(f'{layer}|{fm}|{cls}', {}).get('beats', '—')})" for fm in fams]
            rows = []
            for m in MAIN_SYN + [f"{p}_b{b}" for p in PRIORS_MAIN for b in BETAS if f"{p}_b{b}" not in MAIN_SYN]:
                row = [lab(m)]
                for fm in fams:
                    e = by.get(f"{layer}|{fm}|{cls}", {}).get("methods", {}).get(m)
                    row.append("—" if not e or "top1" not in e else (f"{e['top1']:.3f}" if m == "local" else f"{e['top1']:.3f} ({e['net']:+.3f})"))
                rows.append(row)
            L += [table(hdr, rows), ""]
    L += ["## Compatibility against the truth tiers (layer S, F1–F4 pooled)", "",
          "Concordance = share of differently-tiered pitch-class pairs ordered correctly (scale-free; 0.5 = chance). H by truth tier = mean H at the true chord's T1/T2/T3/T4 pitch classes. "
          "The tier table is the chord methods' own, which favours them over M5 by construction.", ""]
    for cls in ("ambiguous", "clean"):
        e0 = by[f"S|F1-F4|{cls}"]["methods"]
        rows = [[lab(m), f(e0[m]["concordance"]), f(e0[m]["tier_MAE"]), " / ".join(f(x, 2) for x in e0[m]["H_by_truth_tier"])]
                for m in MAIN_SYN + ["interval_huron", "tonnetz"] if m in e0]
        L += [f"**{cls}**", "", table(["method", "concordance", "tier MAE", "H at T1 / T2 / T3 / T4"], rows), ""]
    L += ["## Diatonic bias (layer S, F1–F4 pooled, ambiguous beats)", "",
          "Fixes and harms relative to M1, split by whether the truth chord is diatonic to its section key.", ""]
    e0 = by["S|F1-F4|ambiguous"]["methods"]
    rows = [[lab(m), f(e0[m].get("fix_diatonic")), f(e0[m].get("harm_diatonic")), f(e0[m].get("fix_non_diatonic")), f(e0[m].get("harm_non_diatonic"))]
            for m in MAIN_SYN[1:] + [f"{p}_b{b}" for p in PRIORS_MAIN for b in BETAS if f"{p}_b{b}" not in MAIN_SYN]]
    nd, nn = e0["local"].get("n_diatonic"), e0["local"].get("n_non_diatonic")
    L += [table(["method", f"fix diatonic (n={nd})", "harm diatonic", f"fix non-diatonic (n={nn})", "harm non-diatonic"], rows), ""]
    L += ["## Song-level net fix on ambiguous beats (layer S, F1–F4; song-cluster bootstrap 95% CI)", ""]
    rows = [[lab(m), ci(S["net_fix_song_bootstrap"][m], 4)] for m in sorted(S["net_fix_song_bootstrap"], key=lambda x: (x.split("_b")[0], x))]
    L += [table(["method", "mean net fix [95% CI]"], rows), ""]
    L += ["## Noise beats (F5; truth = no chord)", ""]
    for layer in ("S", "T"):
        d = by.get(f"{layer}|F5|noise")
        if not d:
            continue
        L += [f"Layer {layer}: {d['beats']} beats; local status shares " + ", ".join(f"{k} {v:.3f}" for k, v in d["status_share"].items()), ""]
        rows = [[lab(m), f(e.get("entropy_bits_mean"), 2), f(e.get("top_mass_mean")), f(e.get("share_top_mass_ge_0.9")), f(e.get("key_likeness_mean"))]
                for m, e in d["methods"].items() if m in MAIN_SYN + ["interval_huron", "tonnetz"]]
        L += [table(["method", "entropy (bits)", "top mass", "share top mass ≥ 0.9", "key-likeness"], rows), ""]
    L += ["## Explicit cases", ""]
    for layer, cases in R["explicit_cases"].items():
        L += [f"### Layer {layer}", ""]
        for name, c in cases.items():
            L.append(f"**{name}** — target beats {c.get('target_beats')}; local status {c.get('local_status_counts')}")
            if "retention" in c:
                L.append(f"- local accuracy on target beats: {f(c['local_accuracy_on_targets'])}")
                bad = [m for m, ok in c["pass"].items() if not ok]
                L.append(f"- retention pass: {sum(c['pass'].values())}/{len(c['pass'])} methods" + (f"; fails: {', '.join(lab(m) for m in bad)}" if bad else ""))
            else:
                L.append(f"- truth {c.get('truth')}; local status {c.get('local_status')}; local margin {c.get('local_margin')}")
                show = ["local", "nnls"] + [f"{p}_b{b}" for p in PRIORS_MAIN + ["section_key"] for b in BETAS]
                L.append("- top chords: " + "; ".join(f"{lab(m)}: {', '.join(c['top_chords'][m])}" for m in show if m in c["top_chords"]))
                if "pass" in c:
                    L.append(f"- requirement: {c['pass']}")
                if "top_mass" in c:
                    L.append("- top mass: " + "; ".join(f"{lab(m)} {c['top_mass'][m]}" for m in ["local"] + [prim(p) for p in PRIORS_MAIN]))
                    L.append("- key-likeness: " + "; ".join(f"{lab(m)} {c['key_likeness'][m]}" for m in ["local"] + [prim(p) for p in PRIORS_MAIN]))
            L.append("")
    B = R["battery"]
    L += ["## Experiment 3 battery (17 checks per layer; imported unmodified)", "",
          f"M1 vs experiment 3's Dchord_Bfb inside the battery: max |ΔH| = {B['local_vs_exp3_Dchord_Bfb_max_abs_diff']:.2e}, abstention mismatches {B['local_vs_exp3_nan_mismatch']}.", ""]
    rows = [[lab(m), v["T"], v["S"], ", ".join(B["failures"].get(m, []))] for m, v in B["passed"].items()
            if m in MAIN_SYN + ["interval_huron", "tonnetz", "Dchord_Bfb_ref"] or m.endswith(tuple(f"_b{b}" for b in BETAS))]
    L += [table(["method", "T", "S", "failed cases"], rows), ""]
    return "\n".join(L) + "\n"


def real_md() -> str:
    Re = R["real"]
    v = R["verification"]
    L = ["# Method comparison — real songs (generated from results.json)", "",
         f"{Re['songs']} songs, {Re['notes']:,} notes. No chord labels exist: everything here is descriptive or a label-free proxy.", "",
         f"Verification: sources unchanged = {v['source_files_unchanged']} ({v['source_files']} files); M1 vs experiment 3 Dchord_Bfb max |ΔH| "
         f"{v['real']['max_abs_diff_local_vs_exp3']:.2e}, abstention mismatches {v['real']['nan_mismatch']}; prior flips at beats with local margin ≥ β: "
         f"{v['real']['flips_with_margin_ge_beta']} (guarantee: 0).", "",
         "Beat status shares (local; identical for M1–M4): " + ", ".join(f"{k} {x:.3f}" for k, x in Re["segment_status_share"].items()), "",
         "Local fit-margin (r_best − r_second) bucket shares: " + ", ".join(f"{k} {x:.3f}" for k, x in Re["margin_bucket_share"].items()), ""]
    for st, d in Re["margin_bucket_share_by_status"].items():
        L.append(f"- {st}: " + ", ".join(f"{k} {x:.3f}" for k, x in d.items()))
    L.append("")
    M_ = Re["methods"]
    st = Re["stability"]
    rows = []
    for m in MAIN_REAL:
        e = M_[m]
        rows.append([lab(m), f(e["coverage"]), f(e["breadth_ge_0.75"], 2), f(e["breadth_ge_0.5"], 2), f(e["share_notes_ge10_pcs_ge_0.5"]), f(e["graded_share_in_0.25_0.75"], 2),
                     " / ".join(f(e.get(k), 2) for k in ("mean_H_T1_chord_tone", "mean_H_T2_extension", "mean_H_T3_tension", "mean_H_T4_clash")),
                     f(st["noise"].get(m, {}).get("mean_abs_dH"), 4), f(st["note_shift"].get(m, {}).get("mean_abs_dH"), 4), f(st["beat_shift"].get(m, {}).get("mean_abs_dH"), 4),
                     f(e.get("mean_abs_dH_vs_local"), 4), f(e.get("share_notes_sung_dH_gt_0.1_vs_local")),
                     f"{e['mean_H_sung']:.2f}/{e['mean_H_alternatives']:.2f}, {e['win_rate_sung_vs_alt']:.3f}"])
    L += ["## Main comparison (primary β)", "",
          "H by reference tier uses the dominant beat's best-fitting template (the same for every method; circular for chord methods). Stability = mean |ΔH| under CENS noise σ=0.1 / ±50 ms note shift / +50 ms beat grid.", "",
          table(["method", "coverage", "pcs ≥.75", "pcs ≥.5", "≥10 share", "graded", "H T1/T2/T3/T4", "noise", "note shift", "beat shift", "|ΔH| vs M1", "sung ΔH>0.1", "secondary: sung/alt, win"], rows), ""]
    rows = []
    for p in PRIORS_MAIN + ABL + ["vocab_other", "quality"]:
        for b in BETAS:
            m = f"{p}_b{b}"
            if m not in M_:
                continue
            e, sg = M_[m], Re["segments"][m]
            rows.append([lab(m), f(sg["change_rate_vs_local"]), f(sg["change_rate_by_status"]["CHORD"]), f(sg["change_rate_by_status"]["LOW_EVIDENCE"]),
                         f(e["mean_abs_dH_vs_local"], 4), f(e["breadth_ge_0.5"], 2), f(e.get("mean_H_T4_clash"), 3), f(sg["diatonic_share_top"]),
                         f"{sg['changes_to_more_diatonic']}/{sg['changes_to_less_diatonic']}", f(st["noise"][m]["mean_abs_dH"], 4)])
    L += ["## β sweep (beat-level top-chord changes vs M1)", "",
          table(["method", "change rate", "in CHORD beats", "in LOW beats", "|ΔH| vs M1", "pcs ≥.5", "H at T4", "diatonic share of top", "changes → more / less diatonic", "noise |ΔH|"], rows), "",
          f"M1 diatonic share of top chords: {f(Re['segments']['local']['diatonic_share_top'])}.", ""]
    rows = []
    for m in MAIN_REAL[:-1]:
        sg = Re["segments"].get(m)
        if not sg:
            continue
        rows.append([lab(m)] + [f(x) for x in sg["change_rate_by_margin"].values()] + [f(sg["switch_per_beat"]), f(sg["flicker_per_beat"]), f(sg["LOW_entropy_bits"], 2),
                                                                                        f(sg["LOW_key_likeness"]), f(sg["CHORD_key_likeness"])])
    hdr = ["method"] + [f"change, margin {k}" for k in Re["segments"]["local"]["change_rate_by_margin"]] + ["switches/beat", "flicker/beat", "LOW entropy", "LOW key-likeness", "CHORD key-likeness"]
    L += ["## Where the priors act (by local margin) and what low-evidence beats look like", "", table(hdr, rows), ""]
    rows = []
    for m in ("local", prim("key"), prim("vocab"), prim("section"), "nnls"):
        rows.append([lab(m), ", ".join(f"{q} {x:.2f}" for q, x in Re["segments"][m]["quality_share"].items())])
    L += ["Quality mix of top chords:", "", table(["method", "quality shares"], rows), ""]
    mod = sorted(Re["modulation"].items(), key=lambda kv: -kv[1]["section_vs_global_scale_disagree"])
    rows = [[s, f(d["section_vs_global_key_MAP_disagree"]), f(d["section_vs_global_scale_disagree"]), d["global_key_MAP_mode"]] for s, d in mod[:12]]
    L += ["## Modulation indicator (section-window key MAP vs whole-song key MAP)", "", table(["song", "key MAP disagree", "scale disagree", "global key (modal MAP)"], rows), "",
          f"Median scale disagreement across songs: {f(sorted(d['section_vs_global_scale_disagree'] for d in Re['modulation'].values())[len(Re['modulation']) // 2])}.", ""]
    rows = []
    for g, d in Re["by_group"].items():
        for m in ("local", prim("key"), prim("vocab"), prim("section"), "nnls", "interval_huron", "prod_calibrated"):
            e = d[m]
            rows.append([g, lab(m), f(e["breadth_ge_0.5"], 2), f(e["graded_share_in_0.25_0.75"], 2), f(e["mean_H_sung"]), f(e["mean_H_alternatives"]), f(e["win_rate_sung_vs_alt"])])
    L += ["## By group", "", table(["group", "method", "pcs ≥.5", "graded", "H sung", "H alt", "win rate"], rows), ""]
    rows = []
    for bucket, d in Re["by_duration"].items():
        rows.append([bucket, d["local"]["notes"]] + [f(d[m]["mean_H_sung"]) for m in ("local", prim("key"), prim("vocab"), prim("section"), "nnls", "interval_huron", "tonnetz", "prod_calibrated")])
    L += ["## By duration (mean H of the sung pitch class)", "", table(["duration (s)", "notes"] + [lab(m) for m in ("local", prim("key"), prim("vocab"), prim("section"), "nnls", "interval_huron", "tonnetz", "prod_calibrated")], rows), ""]
    tm = Re["timing_mean_per_song"]
    rows = [[k, f(x, 4)] for k, x in tm.items() if k not in ("segments", "notes")]
    L += ["## Cost per song (seconds, mean; excludes Demucs/CREPE)", "", f"Mean {tm['segments']:.0f} beat segments and {tm['notes']:.0f} notes per song.", "", table(["step", "seconds"], rows), ""]
    return "\n".join(L) + "\n"


def recovery_md() -> str:
    rp = R["real"]["recovery"]
    L = ["# Real-song recovery proxy (generated from results.json)", "",
         f"{rp['beats']} confidently-estimated real beats (CHORD, c_best ≥ 0.15) from {rp['songs_with_items']} songs, each degraded 4 ways → {rp['items']} items. "
         f"Pseudo-label = M1's chord on the clean beat (not ground truth). Diatonic share of pseudo-labels: {f(rp['label_diatonic_share'])}. "
         "Degraded-item local status: " + ", ".join(f"{k} {x:.3f}" for k, x in rp["degraded_status_share"].items()), "",
         "Priors come from the rest of the song with beats j±2 excluded, except the R0 ablation.", ""]
    M_ = rp["methods"]
    order = ["local"] + [f"{p}_b{b}" for p in PRIORS_MAIN + ["section_W8", "section_W32", "section_key", "vocab_R0", "key_shift", "vocab_other", "quality"] for b in BETAS] + ["nnls", "interval_huron", "tonnetz"]
    rows = []
    for m in order:
        if m not in M_:
            continue
        e = M_[m]
        rows.append([lab(m)] + [f(e[s]["top1"]) if m not in ("interval_huron", "tonnetz") else "—" for s in ("all", "diatonic", "non_diatonic")]
                    + [f(e[s].get("fix")) + " / " + f(e[s].get("harm")) if "fix" in e[s] and m not in ("interval_huron", "tonnetz") else "—" for s in ("all", "non_diatonic")]
                    + [f(e["all"]["concordance"])])
    L += ["## Recovery of the pseudo-label", "",
          table(["method", "top-1 all", "top-1 diatonic", "top-1 non-diatonic", "fix / harm all", "fix / harm non-diatonic", "tier concordance"], rows), ""]
    rows = []
    for m, con in rp["contrasts"].items():
        row = [lab(m), ci(con["all"]["vs_local_top1"]), ci(con["non_diatonic"]["vs_local_top1"])]
        pl = [k for k in con["all"] if k.startswith("vs_") and k not in ("vs_local_top1", "vs_local_concordance")]
        row.append("; ".join(f"{k[3:-5]}: {ci(con['all'][k])}" for k in pl))
        row.append(ci(con["all"]["vs_local_concordance"]))
        rows.append(row)
    L += ["## Contrasts (song-cluster bootstrap, 95% CI; per-song means)", "",
          table(["method", "Δ top-1 vs M1 (all)", "Δ top-1 vs M1 (non-diatonic)", "Δ top-1 vs placebo (all)", "Δ concordance vs M1"], rows), ""]
    rows = []
    for m in ["local", prim("key"), prim("vocab"), prim("vocab_rep"), prim("section"), prim("vocab_R0"), f"quality_b{PRIM['vocab']}", f"vocab_other_b{PRIM['vocab']}", "nnls"]:
        e = M_[m]
        rows.append([lab(m)] + [f(e[f"degr:{k}"]["top1"]) for k in ("drop_tone", "foreign_tone", "noise", "mix_other_beat")] + [f(e["status:CHORD"]["top1"]), f(e["status:LOW"]["top1"])])
    L += ["## By degradation and by degraded-item status (top-1)", "", table(["method", "drop tone", "foreign tone", "noise σ=.6", "mix other beat", "still CHORD", "LOW_EVIDENCE"], rows), ""]
    return "\n".join(L) + "\n"


def failure_md() -> str:
    ex = R["real"]["examples"]
    L = ["# Failure analysis and real-song examples (generated from results.json)", "", "Times in seconds. H values are for the sung pitch class.", ""]
    for k, rows in ex.items():
        if not rows:
            continue
        L += [f"## {k}", ""]
        keys = list(rows[0].keys())
        L += [table(keys, [[r.get(c) for c in keys] for r in rows[:24]]), ""]
    return "\n".join(L) + "\n"


def main() -> int:
    (HERE / "synthetic_tests.md").write_text(synthetic_md())
    (HERE / "method_comparison.md").write_text(real_md())
    (HERE / "recovery_proxy.md").write_text(recovery_md())
    (HERE / "failure_analysis.md").write_text(failure_md())
    print("wrote synthetic_tests.md, method_comparison.md, recovery_proxy.md, failure_analysis.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
