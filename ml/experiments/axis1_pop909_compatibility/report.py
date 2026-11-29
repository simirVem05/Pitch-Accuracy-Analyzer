"""Generate the data-heavy markdown reports from results.json and posthoc_checks.json (formatting only)."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text())
PH = json.loads((HERE / "posthoc_checks.json").read_text())
QUALS = ["maj", "min", "min7", "dom7", "maj7", "sus2", "sus4", "dim", "hdim7", "aug", "power"]
NOTE = ("Composer melody notes are **observations, not compatibility labels**: frequency is never read as compatibility. "
        "Structural indices (textbook class, SR) describe how notes are used. POP909 durations are sounding durations in POP909 beats.")


def f(x, d=3):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def table(h, rows):
    return "\n".join(["| " + " | ".join(h) + " |", "|" + "|".join("---" for _ in h) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def patterns_md():
    L = ["# Melody–chord patterns (generated)", "", NOTE, "",
         "Per (quality, interval above the bass-informed root): occurrences, share of melody time over that quality, **key-controlled lift** "
         "(observed share ÷ share expected from the local key's scale-degree distribution alone), median sounding duration, share ≥ 1 beat, "
         "textbook-explained share (PT/NT/SUS/RET/ANT/APP/ESC) and **SR** = P(≥ 1 beat and unexplained) ÷ P(≥ 1 beat | chord tones of that quality). "
         "Dev split (634 pieces); the holdout column repeats share and SR.", ""]
    for q in QUALS:
        rows = []
        for iv in range(12):
            c = R["cells"]["dev"].get(f"{q}|{iv}")
            if not c:
                continue
            h = R["cells"]["holdout"].get(f"{q}|{iv}")
            if c["chord_tone"]:
                rows.append([iv, c["name"], "chord tone", "", "", c["n"], f(c["time_share_in_quality"]), f(c["key_lift"], 2), f(c["dur_median"], 2), f(c["share_dur_ge_1"], 2), "", "", f(h["time_share_in_quality"]) if h else "—", ""])
            else:
                rows.append([iv, c["name"], c["A"], c["B"], c["cst"], c["n"], f(c["time_share_in_quality"]), f(c["key_lift"], 2), f(c["dur_median"], 2), f(c["share_dur_ge_1"], 2),
                             f(c["explained_share"], 2), f(c["SR"], 2), f(h["time_share_in_quality"]) if h else "—", f(h.get("SR"), 2) if h else "—"])
        L += [f"## {q}", "", table(["iv", "name", "A", "B", "CST", "n", "time share", "key lift", "median dur", "≥1 beat", "explained", "SR", "holdout share", "holdout SR"], rows), ""]
    return "\n".join(L) + "\n"


def ext_md():
    L = ["# Extensions, tensions and harmonic function (generated)", "", NOTE, "",
         "Each cell split by the chord root's degree in the local key (key-signature events). `D_key` = experiment 6's key-conditioned reading for that function. "
         "Rows with ≥ 20 occurrences.", ""]
    for g in ("dev", "holdout"):
        L += [f"## {g}", ""]
        for cell, d in R["function"][g].items():
            rows = [[k, v["n"], v["pieces"], f(v["time_share_in_function"]), f(v["explained_share"], 2), f(v["SR"], 2), f(v["share_dur_ge_1"], 2), v["D_key_tier"]]
                    for k, v in sorted(d["by_function"].items(), key=lambda kv: -kv[1]["n"])]
            if rows:
                L += [f"**{cell}** — B {d['band'] and d['B']}, CST band {d['band']}", "", table(["function", "n", "pieces", "share in function", "explained", "SR", "≥1 beat", "D_key"], rows), ""]
    L += ["## Experiment 6's six corrections (post hoc tabulation)", "",
          table(["cell", "split", "A", "B", "n", "pieces", "explained", "SR", "≥1 beat"],
                [[c, g, v["A"], v["B"], v["n"], v["pieces"], f(v["explained_share"], 2), f(v["SR"], 2), f(v["share_dur_ge_1"], 2)] if isinstance(v, dict) else [c, g, "", "", 0, "", "", "", ""]
                 for c, d in PH["exp6_corrections"].items() for g, v in d.items()]), ""]
    return "\n".join(L) + "\n"


def context_md():
    L = ["# Melodic context and duration (generated)", "", NOTE, ""]
    for g in ("dev", "holdout"):
        mv = R["movement"][g]
        L += [f"## {g}: textbook classes of melody non-chord tones", "", f"{mv['melody_notes']} melody notes; chord-tone share {f(mv['chord_tone_share'])}.", "",
              table(["", *mv["nct_class_share"].keys()], [["all NCTs", *[f(v) for v in mv["nct_class_share"].values()]]]
                    + [[f"B {t} (n={d['n']})", *[f(d[k]) for k in mv["nct_class_share"]]] for t, d in mv["by_B_tier"].items()]), "",
              "Share whose next note is a stepwise chord tone, by B tier: " + ", ".join(f"{k} {f(v)}" for k, v in mv["next_is_stepwise_chord_tone"].items()), ""]
        du = R["durations"][g]
        L += [table(["B tier", "n", "p10", "p25", "p50", "p75", "p90", "≥ 1 beat"], [[t, d["n"], f(d.get("p10"), 2), f(d.get("p25"), 2), f(d.get("p50"), 2), f(d.get("p75"), 2), f(d.get("p90"), 2), f(d["share_ge_1"])] for t, d in du["by_B_tier"].items()]), "",
              table(["textbook class", "n", "p10", "p50", "p90"], [[t, d["n"], f(d.get("p10"), 2), f(d.get("p50"), 2), f(d.get("p90"), 2)] for t, d in du["by_textbook"].items()]), "",
              "Share of textbook PT/NT within a duration limit: " + "; ".join(f"{k}: {f(v)}" for k, v in du["PT_NT_share_within"].items()), ""]
    L += ["## Context rules on POP909 melodies (known chords; candidates = pcs with H_B < 0.5)", "",
          "recall = share of textbook-explained sung NCTs lifted; forgiveness = share of textbook-UNEXPLAINED alternatives lifted; precision vs the strict textbook.", ""]
    for g in ("dev", "holdout"):
        rows = [[k, f(v["recall_sung_explained_NCT"]), f(v["forgiveness_unexplained_alternatives"], 4), f(v["precision_vs_textbook"]), f(v["lift_sung_unexplained"]),
                 f(v["sung_alt_ratio"], 2), f"{v['song_recall_bootstrap'][0]:.3f} [{v['song_recall_bootstrap'][1]:.3f}, {v['song_recall_bootstrap'][2]:.3f}]"] for k, v in R["context_eval"][g].items()]
        L += [f"**{g}**", "", table(["variant", "recall", "forgiveness", "precision", "lift of unexplained sung NCTs", "sung/alt ratio", "song-mean recall [95% CI]"], rows), ""]
    br = R["context_eval"]["dev"]["D@100BPM"]["by_rule"]
    L += ["Per rule (dev, D at 100 BPM): " + "; ".join(f"{k}: fired {v['fired']}, precision {f(v['precision'])}, FP on unexplained alternatives {f(v['fp_rate_unexplained_alt'], 4)}, sung/alt {f(v['sung_alt_ratio'], 2)}" for k, v in br.items()), "",
          "ESCAPE (candidate): " + "; ".join(f"θ={k.split('theta')[1].split('+')[0]}: precision {f(v['by_rule']['ESCAPE']['precision'])}, FP {f(v['by_rule']['ESCAPE']['fp_rate_unexplained_alt'], 4)}, sung/alt {f(v['by_rule']['ESCAPE']['sung_alt_ratio'], 2)}"
                                             for k, v in R["context_eval"]["dev"].items() if k.endswith("+ESC")), "",
          "**Post hoc:** PASSING/NEIGHBOR firings the strict textbook calls unexplained that are valid once a stable extension may support: "
          + "; ".join(f"{g} {k} {v['valid_with_extension_support']}/{v['textbook_unexplained_fires']}" for g, d in PH["passing_neighbor_extension_support"].items() for k, v in d.items()), "",
          "**Tempo robustness (post hoc, dev):** " + "; ".join(f"{k}: recall {f(v['recall'])}, forgiveness {f(v['forgiveness'], 4)}" for k, v in PH["tempo_robustness_dev"].items()), "",
          "## Synthetic phrases (experiment 6 generator; FP criterion ≤ 2%)", "",
          table(["variant", "fired", "precision", "FP on unexplained", "recall"], [[k, v["fired"], f(v["precision_vs_textbook"]), f(v["fp_rate_on_unexplained"], 4), f(v["recall_on_valid"])] for k, v in R["synthetic_phrases"].items()]), "",
          "## 63 songs (predicted chords): lift of sung low-tier notes vs alternatives", "",
          table(["variant", "sung", "alternatives", "ratio", "sung ≤ ½ beat", "sung ½–1 beat", "sung > 1 beat"],
                [[k, f(v["sung_lift"]), f(v["alt_lift"]), f(v["ratio"], 2), *[f(x) for x in v["sung_lift_by_duration"].values()]] for k, v in R["audio_63"].items()]), ""]
    return "\n".join(L) + "\n"


def rules_md():
    L = ["# Rule comparison (generated)", "", NOTE, "", "## Static tables on known chords", ""]
    for g in ("dev", "holdout"):
        S = R["static_eval"][g]
        L += [f"**{g}** (Spearman over {S['cells_used_for_spearman']} cells with ≥ 50 occurrences)", "",
              table(["method", "explained NCTs ≥ 2/3", "unexplained alternatives ≥ 2/3", "breadth (pcs ≥ 2/3)", "Spearman(tier, SR)", "sustained unexplained NCTs: T2 / T3 / T4"],
                    [[m, f(S[m]["explained_NCT_static_ge_2/3"]), f(S[m]["unexplained_alternatives_ge_2/3"]), f(S[m]["breadth_pcs_ge_2/3"], 2), f(S[m].get("spearman_tier_vs_SR")),
                      " / ".join(f(S[m]["sustained_unexplained_NCT_tiers"][t]) for t in ("T2", "T3", "T4")) if S[m]["sustained_unexplained_NCT_tiers"] else "—"] for m in ("CTO", "A", "B")]), ""]
    L += ["## SR by B tier (post hoc validity check of the pre-registered index)", "",
          table(["split", "tier", "cells", "median SR", "IQR"], [[g, t, d["cells"], f(d["median"]), f"{d['iqr'][0]:.2f}–{d['iqr'][1]:.2f}"] for g, x in PH["SR_by_tier"].items() for t, d in x.items()]), "",
          "## C bands vs observed variation across chord functions (dev)", "",
          table(["cell", "band", "band width (tiers)", "SR range across functions", "functions"], [[k, v["band"], v["band_width_tiers"], "—" if not v["SR_range_across_functions"] else f"{v['SR_range_across_functions'][0]:.2f}–{v['SR_range_across_functions'][1]:.2f}", v["n_functions"]] for k, v in R["bands_eval"].items()]), "",
          "## Pre-registered tier-change scan", "", f"Tier medians of SR — dev {R['tier_selection']['tier_medians_dev']}; holdout {R['tier_selection']['tier_medians_holdout']}.", "",
          table(["cell", "from→to", "dev SR", "dev thr", "holdout SR", "holdout thr", "(i) dev", "(ii) holdout", "(iii) CST", "(iv) pieces", "pieces ≥5", "n dev"],
                [[t["cell"] + " " + t["name"], f"{t['from']}→{t['to']}", f(t["dev_SR"]), f(t["dev_threshold"]), f(t["holdout_SR"]), f(t["holdout_threshold"]), f(t["i_dev"]), f(t["ii_holdout"]), f(t["iii_cst"]),
                  f(t["iv_majority_pieces"]), t["pieces_with_5plus"], t["n_dev"]] for t in R["tier_selection"]["tested"]]), "",
          f"Cells passing (i)–(iv): {[t['cell'] for t in R['tier_selection']['passing_i_to_iv']]}. Joint scenario check (v): {R['tier_selection'].get('scenario_check_v')}.", ""]
    return "\n".join(L) + "\n"


for n, fn in (("melody_chord_patterns.md", patterns_md), ("extension_tension_analysis.md", ext_md), ("melodic_context_analysis.md", context_md), ("rule_comparison.md", rules_md)):
    (HERE / n).write_text(fn())
print("reports written")
