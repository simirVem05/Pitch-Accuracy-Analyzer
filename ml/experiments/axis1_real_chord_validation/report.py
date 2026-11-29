"""Generate markdown reports from results.json, alignment.json and posthoc_checks.json (formatting only)."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text())
AL = json.loads((HERE / "alignment.json").read_text())
PH = json.loads((HERE / "posthoc_checks.json").read_text()) if (HERE / "posthoc_checks.json").exists() else None
NOTE = ("**Reference = Hooktheory crowd-sourced human annotations**: independent of this project, aligned by vocal melody only, "
        "**not expert-verified**. Every accuracy below is agreement with those labels.")


def f(x, d=3):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def ci(t, d=3):
    return "—" if not t or t[0] is None else f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"


def table(h, rows):
    return "\n".join(["| " + " | ".join(h) + " |", "|" + "|".join("---" for _ in h) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def alignment_md():
    L = ["# Alignment audit (generated)", "",
         "Tabs were aligned to our recordings using **only** the saved vocal CREPE track against each tab's melody (no instrumental chroma). "
         f"Acceptance (pre-registered): best transposition 0; score ≥ {AL['criteria']['min_score']}; peak ≥ {AL['criteria']['distinct_ratio']}× any offset ≥ 0.5 s away; "
         f"half-tab offsets within {AL['criteria']['drift_max_s']} s. Offset search range from durations only (± {AL['criteria']['range_pad_s']} s pad).", ""]
    rows = []
    n_tab = n_acc = 0
    for s, A in AL["songs"].items():
        for t, i in A["tabs"].items():
            n_tab += 1
            n_acc += bool(i.get("accepted"))
            g = A["groups"].get(i.get("youtube") or "", {})
            rows.append([s, t, i.get("alignment_kind", "—"), f(i.get("tab_score")), i.get("best_transposition", "—"), f(g.get("delta_star"), 2) if i.get("checks") else "—",
                         f(g.get("distinct_ratio"), 2) if i.get("checks") else "—", f(i.get("drift_s"), 2), f(i.get("tab_beat_period_s"), 3), f(i.get("our_beat_period_s"), 3),
                         "**accepted**" if i.get("accepted") else (i.get("reason") or i.get("excluded_before_alignment") or "")])
    L += [f"{n_tab} tabs considered, **{n_acc} accepted** in {len({s for s, A in AL['songs'].items() if any(i.get('accepted') for i in A['tabs'].values())})} songs. "
          f"Output: `{AL['output_csv']['path']}` ({AL['output_csv']['rows']} chord rows, SHA-256 `{AL['output_csv']['sha256'][:16]}…`).", "",
          table(["song", "tab", "alignment", "melody match", "best transp.", "δ* (s)", "peak ratio", "drift (s)", "tab beat (s)", "our beat (s)", "decision"], rows), ""]
    ea = R["edge_audit"]
    L += ["## Label boundaries vs our beat segments (accepted songs)", "",
          "Our segments come from the saved beat track; where it does not cover the song, `beat_segments` extrapolates a median-interval grid. "
          "Several tracks cover only part of the song, and some run at half or double the tab's beat rate.", "",
          table(["song", "label boundaries", "median distance to segment edge (s)", "share ≤ 0.1 s", "saved beats", "beat-tracked span (s)", "median segment (s)"],
                [[s, e["label_boundaries"], f(e["median_dist_to_segment_edge_s"]), f(e["share_within_0.1s"], 2), e["beats_saved"],
                  "—" if not e["beat_span_s"] else f"{e['beat_span_s'][0]:.1f}–{e['beat_span_s'][1]:.1f}", f(e["median_segment_s"])] for s, e in ea.items()]), ""]
    if PH:
        L += ["## Post-hoc diagnostic: label time shift (not pre-registered; uses chroma; changes nothing)", "",
              "Method A exact-set accuracy with every label shifted by Δ. A vocal alignment that was off by a beat would peak away from 0.", "",
              table(["Δ (s)"] + list(PH["time_shift"]), [["exact set"] + [f(v["exact_set"]) for v in PH["time_shift"].values()], ["root"] + [f(v["root"]) for v in PH["time_shift"].values()]]), "",
              "Beat-track coverage (post hoc): " + "; ".join(f"{k}: {v['seconds']:.0f} s labelled, accuracy {f(v['accuracy'])}" for k, v in PH["beat_span"].items()), ""]
    return "\n".join(L) + "\n"


def accuracy_md():
    M = R["methods"]
    lb = R["labelled"]
    L = ["# Chord accuracy (generated)", "", NOTE, "",
         f"Labelled: **{lb['songs']} songs, {lb['segments']} beat segments, {lb['seconds']:.0f} s** (excerpts, not whole songs). "
         f"Pitch set in our vocabulary: {lb['set_in_vocab_segments']}; out of vocabulary: {lb['oov_segments']}; boundary segments excluded: "
         f"{R['segment_label_status'].get('boundary', {}).get('segments', 0)}; disputed: {R['inter_annotation']['disputed_segments']}. "
         f"Inter-annotation agreement: **not measurable** ({R['inter_annotation']['segments_with_2plus_tabs']} segments covered by two accepted tabs). "
         f"No-chord: {R['no_chord']}.", "",
         "Label time by quality (s): " + ", ".join(f"{k} {v:.0f}" for k, v in sorted(lb["label_quality_seconds"].items(), key=lambda kv: -kv[1])), "",
         "Duration-weighted unless marked. Exact = predicted pitch set equals the annotated set (in-vocabulary labels); name = (root, quality) match; "
         "root = any interpretation of the predicted (possibly merged) set has the annotated root; strict = first interpretation. Abstentions count as wrong.", ""]
    rows = []
    for m in ("A", "B0", "B", "rep_b0.01", "rep_b0.02", "rep_b0.08", "vocab_b0.04", "section_b0.04", "key_b0.01"):
        e = M[m]
        rows.append([m, f(e["coverage"]), f(e["exact_set"]), f(e["exact_set_unweighted"]), f(e["exact_name"]), f(e["root_any"]), f(e["root_strict"]),
                     f(e["jaccard_mean"]), f(e["jaccard_ge_0.5"]), f(e["top3"]), f(e["top5"])])
    L += [table(["method", "coverage", "exact set", "exact (per beat)", "exact name", "root", "root strict", "Jaccard", "Jaccard ≥ .5", "top-3", "top-5"], rows), "",
          "A = local baseline; B = repetition prior β = 0.04; B0 = repetition code path at β = 0 (equals A). Other rows are secondary/descriptive.", "",
          f"Song-mean exact (A): {ci(M['A']['exact_set_song_bootstrap'])}; (B): {ci(M['B']['exact_set_song_bootstrap'])} (song bootstrap; values are means, not differences).", ""]
    rows = []
    for s, d in R["per_song"].items():
        a, b = d["A"], d["B"]
        te = R["confusion"]["A"]["per_song_top_error"][s]
        rows.append([s, a["segments"], f(a["seconds"], 0), f(a["exact_set"], 2), f(b["exact_set"], 2), f(a["root_any"], 2), f(a["jaccard_mean"], 2), f(a["top3"], 2), f(a["top5"], 2),
                     f"{te[0]} ({te[1]:.2f})", f"{PH['tuning_cents'][s]:+.0f}" if PH else "—"])
    L += ["## Per song", "", table(["song", "beats", "s", "exact A", "exact B", "root", "Jaccard", "top-3", "top-5", "largest error type (A, share)", "tuning ¢"], rows), ""]
    rows = [[q, d["A"]["segments"], f(d["A"]["exact_set"]), f(d["B"]["exact_set"]), f(d["A"]["root_any"]), f(d["A"]["jaccard_mean"]), f(d["A"]["top3"]), f(d["A"]["top5"])]
            for q, d in R["by_label_quality"].items()]
    L += ["## By annotated quality", "", table(["label quality", "beats", "exact A", "exact B", "root", "Jaccard", "top-3", "top-5"], rows), ""]
    rows = [[q, f"{sum(d.values()):.0f}"] + [", ".join(f"{k} {v / sum(d.values()):.2f}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])[:6])] for q, d in R["quality_confusion_A_seconds"].items()]
    L += ["## Annotated quality → predicted quality (method A, share of time)", "", table(["label", "s", "predicted"], rows), ""]
    L += ["## Confusion categories (share of evaluable time; pre-registered, first match wins)", "",
          table(["category", "A", "B"], [[k, f(v), f(R["confusion"]["B"]["share_of_time"].get(k))] for k, v in R["confusion"]["A"]["share_of_time"].items()]), ""]
    if PH:
        L += ["**Post hoc split of `triad_vs_seventh`** (the pre-registered rule also catches power ↔ triad), as share of all evaluable time:", "",
              table(["kind", "A", "B"], [[k, f(v), f(PH["one_tone_split"]["B"].get(k))] for k, v in PH["one_tone_split"]["A"].items()]), "",
              "Most common label → prediction pairs per song (post hoc, seconds):", "",
              table(["song", "pairs"], [[s, "; ".join(f"{k} ({v:.1f})" for k, v in p.items())] for s, p in PH["pairs"].items()]), ""]
    return "\n".join(L) + "\n"


def confidence_md():
    C = R["confidence"]
    L = ["# Confidence and evidence (generated)", "", NOTE, "",
         f"{C['segments']} labelled beats with in-vocabulary sets; method A exact-set accuracy {f(C['base_accuracy'])}. "
         "Posterior = softmax(r/0.02) weight of the top chord (relative, not verified confidence).", "",
         "## Gate thresholds (accepted = c_best ≥ γ; duration-weighted)", "",
         table(["γ", "coverage", "exact | accepted", "exact | rejected", "Jaccard ≥ .5 | accepted", "Jaccard ≥ .5 | rejected", "beats acc./rej."],
               [[g["gamma"], f(g["coverage_time"]), f(g["acc_accepted"]), f(g["acc_rejected"]), f(g["jaccard_ge_0.5_accepted"]), f(g["jaccard_ge_0.5_rejected"]),
                 f"{g['n_accepted']}/{g['n_rejected']}"] for g in C["gates"]]), "",
         "## Which quantity ranks correct predictions above incorrect ones (AUROC; song-cluster bootstrap 95% CI)", "",
         table(["feature", "AUROC exact", "95% CI", "AUROC Jaccard ≥ .5"], [[k, f(v["exact"]), f"[{v['exact_ci'][0]:.3f}, {v['exact_ci'][1]:.3f}]", f(v["jaccard_ge_0.5"])] for k, v in C["auroc"].items()]), "",
         "## Reliability by excess fit", "",
         table(["c_best bin", "beats", "s", "accuracy"], [[f"[{b['bin'][0]}, {b['bin'][1]})", b["n"], f(b["seconds"], 0), f(b["accuracy"])] for b in C["reliability_c_best"]]), "",
         "## Coverage–accuracy (ordered by c_best)", "",
         table(["coverage"] + [str(c["coverage"]) for c in C["curve"]], [["accuracy"] + [f(c["accuracy"]) for c in C["curve"]], ["c_best at cut"] + [f(c["c_best_threshold"]) for c in C["curve"]]]), "",
         "## Overconfidence", ""]
    o = C["overconfidence"]
    L += [f"Time with posterior ≥ 0.9: {f(o['share_time_post_ge_0.9'])}; accuracy there {f(o['accuracy_post_ge_0.9'])}; share of all errors made with posterior ≥ 0.9: "
          f"{f(o['wrong_with_post_ge_0.9_share_of_errors'])}.", "",
          table(["status", "s", "accuracy", "median posterior"], [[k, f(v["seconds"], 0), f(v["accuracy"]), f(v["post_top_median"])] for k, v in o["by_status"].items()]), "",
          "## Leave-one-song-out calibration of P(correct | c_best, margin)", "",
          f"**{C['loso_calibration']['note']}.** Brier {f(C['loso_calibration']['brier'])} vs {f(C['loso_calibration']['brier_constant_base_rate'])} for a constant base rate.", "",
          table(["predicted bin", "beats", "mean predicted", "observed"], [[f"[{b['bin'][0]}, {b['bin'][1]})", b["n"], f(b["mean_pred"]), f(b["observed"])] for b in C["loso_calibration"]["reliability"]]), ""]
    return "\n".join(L) + "\n"


def prior_md():
    P = R["prior"]
    L = ["# Repetition-aligned prior (generated)", "", NOTE, "",
         f"{P['segments']} labelled beats (in-vocabulary sets). Net = duration-weighted exact-set accuracy change vs A; CI = song-cluster bootstrap of per-song net.", "",
         table(["method", "beats changed", "changed time share", "fixes", "harms", "changed, both wrong", "net (time)", "per-song net [95% CI]"],
               [[m, d["changed_segments"], f(d["changed_share_time"]), d["fixes"], d["harms"], d["changed_neither_right"], f(d["net_accuracy_time"], 4), ci(d["net_song_bootstrap"], 4)]
                for m, d in P["by_beta"].items()]), "",
         "β sweep rows (0.01, 0.02, 0.08) and other priors are **descriptive**; β was not re-selected on these labels.", "",
         "## B (β = 0.04) by condition", "",
         table(["split", "beats", "s", "acc A", "acc B", "changed", "fixes", "harms"],
               [[k, d["segments"], f(d.get("seconds"), 0), f(d.get("acc_A")), f(d.get("acc_B")), d.get("changed", 0), d.get("fixes", 0), d.get("harms", 0)] for k, d in P["splits"].items()]), "",
         "One-off = set in ≤ 2 labelled beats and ≤ 3% of the song's labelled beats; recurring = ≥ 10%. Borrowed = not in the annotated key's scale (raised 7th added in minor). "
         "Near key change: only `tame_impala_let_it_happen` has accepted tabs in two keys (A lydian / E♭ minor); no accepted tab contains a key change, so this split is one song.", ""]
    return "\n".join(L) + "\n"


def examples_md():
    ex = R["examples"]
    L = ["# Failure examples (generated; commentary in failure_analysis.md)", "", NOTE, ""]
    for k, rows in ex.items():
        if not rows:
            continue
        L += [f"## {k}", ""]
        keys = list(rows[0].keys())
        L += [table(keys, [[json.dumps(r.get(c)) if isinstance(r.get(c), list) else r.get(c) for c in keys] for r in rows]), ""]
    co = R["compatibility"]
    L += ["## Compatibility effect summary", "", f"Notes ≥ 80% inside in-vocabulary labelled time: {co['notes']} ({co['seconds']:.0f} s). Sung-note tier under the annotated chord: "
          + ", ".join(f"{k} {v:.2f}" for k, v in co["sung_note_reference_tier_share"].items()), "",
          table(["method", "mean abs ΔH sung", "≥ 1/3", "≥ 2/3", "mean abs ΔH 12 pcs", "corr", "chord right & close", "chord wrong & close (<0.1)", "chord wrong & off", "chord wrong & ≥ 1/3"],
                [[m, f(co[m]["mean_abs_dH_sung"]), f(co[m]["share_ge_1/3"]), f(co[m]["share_ge_2/3"]), f(co[m]["mean_abs_dH_12pcs"]), f(co[m]["corr_sung"]),
                  f(co[m]["crosstab_time_share"]["chord_right_score_close"]), f(co[m]["crosstab_time_share"]["chord_wrong_score_close(<0.1)"]),
                  f(co[m]["crosstab_time_share"]["chord_wrong_score_off(>=0.1)"]), f(co[m]["crosstab_time_share"]["chord_wrong_score_material(>=1/3)"])] for m in ("A", "B")]), "",
          f"Production (calibrated) vs the same reference: mean abs ΔH {f(co['production']['mean_abs_dH_sung'])}, ≥ 1/3 {f(co['production']['share_ge_1/3'])}, corr {f(co['production']['corr_sung'])}. "
          "The reference uses the chord methods' own tier rules, which favours A/B over production by construction.", ""]
    return "\n".join(L) + "\n"


for name, fn in (("alignment_audit.md", alignment_md), ("chord_accuracy.md", accuracy_md), ("confidence_analysis.md", confidence_md),
                 ("repetition_prior_analysis.md", prior_md), ("failure_examples.md", examples_md)):
    (HERE / name).write_text(fn())
print("reports written")
