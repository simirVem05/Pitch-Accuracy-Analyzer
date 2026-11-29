"""Generate markdown reports from results.json and posthoc_checks.json (formatting only)."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text())
PH = json.loads((HERE / "posthoc_checks.json").read_text())


def f(x, d=3):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "✓" if x else "✗"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def table(h, rows):
    return "\n".join(["| " + " | ".join(h) + " |", "|" + "|".join("---" for _ in h) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def audit_md():
    T = R["table_audit"]
    L = ["# Compatibility-table audit (generated)", "",
         "Every (quality, interval) cell of `chord_model.TIERS` (A) against the chord-scale-theory (CST) range derived in `compat_rules.py`: "
         "all scales that contain the chord (church modes, harmonic/melodic-minor modes, whole-tone, whole–half), tier per reading = chord tone T1, "
         "scale tone T2 unless a semitone above a chord tone (avoid, T3), non-scale tone T4 unless blues licence (T3). Range = harshest..most generous reading. "
         "This is one theory tradition's consensus, not perception data.", "",
         "Class counts: " + ", ".join(f"{k}: {v}" for k, v in T["class_counts"].items()), "",
         "## B revisions (cells outside their CST range, moved to the nearest bound)", "",
         table(["quality", "interval", "A", "B", "why (readings)"], [[c["quality"], c["name"], c["from"], c["to"], ", ".join(f"{k} {v}" for k, v in c["readings"].items())] for c in T["B_changes"]]), "",
         "## Readings per quality", "", table(["quality", "readings"], [[q, ", ".join(r)] for q, r in T["readings_per_quality"].items()]), "",
         "## Full matrix", "",
         table(["quality", "iv", "name", "A", "B", "CST range", "class", "in scale of", "blues", "avoid (½-step above CT)"],
               [[r["quality"], r["interval"], r["name"], r["A"], ("**" + r["B"] + "**") if r["B"] != r["A"] else r["B"], r["cst_range"], r["class"],
                 ", ".join(r["in_scale_of"]) or "—", f(r["blues_licence"]), f(r["avoid_semitone_above_chord_tone"])] for r in T["rows"]]), ""]
    return "\n".join(L) + "\n"


def variants_md():
    S = R["scenarios"]
    L = ["# Rule variants on known chords (generated)", "",
         "Scenarios (`scenarios.py`) state acceptable tiers from music theory, with context, **before** scoring. They are reasoned expectations, not listener judgements. "
         "Ambiguous cases (theories disagree) are not pass/fail for point tables; C 'flags' one if its band spans ≥ 2 acceptable tiers.", "",
         f"Definitive cases ({S['summary']['definitive']['n']}): A {S['summary']['definitive']['A']}, B {S['summary']['definitive']['B']}, D_key {S['summary']['definitive']['Dkey']} pass. "
         f"Ambiguous cases ({S['summary']['ambiguous']['n']}): point in acceptable set — A {S['summary']['ambiguous']['A']}, B {S['summary']['ambiguous']['B']}, D_key {S['summary']['ambiguous']['Dkey']}; "
         f"C flags the ambiguity in {S['summary']['ambiguous']['C_flags']}.", "",
         table(["category", "n (definitive)", "A", "B", "D_key"], [[c, d["n"], d["A"], d["B"], d["Dkey"]] for c, d in S["by_category"].items()]), "",
         table(["id", "chord", "key", "sung", "interval", "acceptable", "amb.", "A", "B", "C band", "D_key", "why"],
               [[c["id"], c["root_name"] + c["quality"], c["key_name"] or "—", c["sung_name"], c["interval"], "/".join(c["acceptable"]), "yes" if c["ambiguous"] else "",
                 c["A"] + ("" if c["pass_A"] else " ✗"), c["B"] + ("" if c["pass_B"] else " ✗"), "..".join(c["C_band"]) + (" (flags)" if c["C_flags_ambiguity"] else ""),
                 c["D_key"] + ("" if c["pass_Dkey"] else " ✗"), c["why"]] for c in S["cases"]]), "",
         "## Breadth (number of pcs at T1/T2)", "",
         table(["id", "variant", "count", "expected", "pass", "pcs"], [[b["id"], b["variant"], b["count_T1_T2"], f"{b['expected'][0]}–{b['expected'][1]}", f(b["pass"]), " ".join(b["pcs_T1_T2"])] for b in S["breadth"]]), "",
         "## Merged pitch sets (cells where interpretations disagree)", ""]
    ms = R["merged_sets"]
    rows = [[x["set"], x["pc"], "; ".join(f"{k}: {v}" for k, v in x["interpretations"].items()), f(x["A_mean"]), f(x["B_mean"]), f(x["B_spread"])] for x in ms["merged"] if x["set"].startswith(("Csus2", "C+"))]
    L += [f"{len(ms['merged'])} (set, pc) cells disagree across interpretations (all 12 transpositions of sus2/sus4 and 4 augmented sets); the C-rooted ones:", "",
          table(["set", "pc", "interpretations (A tier)", "A mean", "B mean", "B spread"], rows), "",
          "Unmodelled equivalents (the set is stored only under one quality): " + "; ".join(f"{x['pair']}: {x['pc']} is {x['as_modelled_quality']} as modelled, CST {x['cst_range_as_6_chord']} as a 6 chord" for x in ms["equivalent_unmodelled"]), "",
          "## Weighted chord hypotheses (variant B; rule band and identity spread reported separately)", ""]
    for w in R["weighted_hypotheses"]:
        if w["variant"] != "B":
            continue
        L += [f"**{w['case']}**", "", table(["", *w["H"].keys()], [["H (expected tier)", *[f(v, 2) for v in w["H"].values()]],
                                                                    ["rule band", *[f"{a:.2f}–{b:.2f}" for a, b in w["rule_band"].values()]],
                                                                    ["identity spread", *[f(v, 2) for v in w["identity_spread"].values()]]]), ""]
    return "\n".join(L) + "\n"


def context_md():
    P = R["phrases"]
    L = ["# Melodic-context rules (generated)", "",
         f"**Synthetic phrases:** {P['phrases']} seeded phrases (diatonic progressions, 2 beats/chord, 70–130 BPM, textbook non-chord tones inserted). "
         f"{P['candidates']} (note, pitch-class) candidates with H < 0.5 under B — the sung pitch and every substitution. Each is classified by an "
         "independent textbook classifier (exact pitches; chord tones only as support): " + ", ".join(f"{k} {v}" for k, v in P["textbook_class_counts"].items()) + ".", "",
         "Generator label → textbook label (sanity): " + ", ".join(f"{k} {v}" for k, v in P["generator_vs_textbook"].items()), "",
         "Retention criterion (pre-registered): precision vs textbook ≥ 0.90 and false-positive rate on unexplained dissonances ≤ 2%.", "",
         table(["rule", "fired", "precision", "FP rate on unexplained", "fires on unexplained", "retained?"],
               [[k, v["fired"], f(v["precision_vs_textbook"]), f(v["fp_rate_on_unexplained"], 4), v.get("fires_on_unexplained", "—"),
                 ("—" if k.endswith("ANY") or k.startswith("old") else ("yes" if (v["precision_vs_textbook"] or 0) >= 0.9 and v["fp_rate_on_unexplained"] <= 0.02 else "no"))]
                for k, v in P["rules"].items()]), "",
         "Recall by textbook type (any rule): " + "; ".join(f"{t}: old {f(d['old_any'], 2)}, new {f(d['new_any'], 2)} (n={d['n']})" for t, d in P["recall_by_type"].items()), "",
         "Unexplained dissonances by duration (lift rate): " + "; ".join(f"{k}: old {f(v['old_lift_rate'])}, new {f(v['new_lift_rate'])} (n={v['n']})" for k, v in P["duration"].items()), "",
         "**Post hoc** (`posthoc_checks.py`): PASSING's and NEIGHBOR's textbook-'unexplained' firings are all valid when a neighbour may be a stable extension (T2): "
         + "; ".join(f"{k} {v['valid_under_extension_support']}/{v['textbook_unexplained_fires']}" for k, v in PH["passing_neighbor_unexplained"].items())
         + f". Final D (PASSING, NEIGHBOR, revised SUSPENSION, revised ANTICIPATION): precision vs strict textbook {f(PH['final_D_synthetic']['precision_vs_strict_textbook'])}, "
         f"FP on unexplained {f(PH['final_D_synthetic']['fp_rate_on_unexplained'], 4)}, recall {f(PH['final_D_synthetic']['recall_on_valid'])}. "
         "All PASSING/NEIGHBOR misses of textbook PT/NT were notes longer than the 0.35 s limit.", "",
         "## Real excerpts (experiment 5 Hooktheory chords held fixed): lift rate of sung notes vs counterfactual pitch classes (candidates with H < 0.5)", "",
         "A weak specificity proxy: the singer is not assumed correct, but a rule that lifts arbitrary substitutions as often as sung notes is forgiveness, not detection.", ""]
    H = R["hooktheory"]
    rows = []
    for col in ("old", "new"):
        for r, x in H["lift_sung_vs_alt"][col].items():
            rows.append([f"{col}:{r}", f(x["sung"], 4), f(x["alt"], 4), f(x["ratio"], 2), f(x["fires_on_unexplained_share"])])
    L += [table(["rule", "sung lift", "alternative lift", "ratio", "share of its firings textbook-unexplained"], rows), "",
          f"Final D on excerpts (post hoc): sung {f(PH['final_D_hooktheory']['sung_lift'])}, alternatives {f(PH['final_D_hooktheory']['alt_lift'])}, ratio {f(PH['final_D_hooktheory']['ratio'], 2)}.", "",
          "## All 63 songs (predicted chords): lift of sung low-tier notes vs alternatives", "",
          table(["rule set", "sung", "alternatives", "ratio"], [[k, f(v["sung"]), f(v["alt"]), f(v["ratio"], 2)] for k, v in R["all_songs"]["context_lift_sung_vs_alt"].items()]
                + [["final D (post hoc)", f(PH["final_D_63_songs"]["sung_lift"]), f(PH["final_D_63_songs"]["alt_lift"]), f(PH["final_D_63_songs"]["ratio"], 2)]]), "",
          "`old` = all six experiment-2 rules; `oldPN` = PASSING + NEIGHBOR only (experiment 3's usage); `new` = all five revised rules incl. APPOGGIATURA.", ""]
    return "\n".join(L) + "\n"


def real_md():
    H, A = R["hooktheory"], R["all_songs"]
    L = ["# Real-song diagnostics (generated)", "",
         "## Experiment 5 excerpts with chord labels held fixed (Hooktheory, CC BY-NC-SA 3.0, unverified)", "",
         f"{H['notes']} sung notes ({H['seconds']:.0f} s) in {H['songs']} songs, ≥ 80% inside in-vocabulary labelled chords. "
         "These are **not** a test of whether B is right: tier references are generated by the rules being audited.", "",
         table(["", "T1", "T2", "T3", "T4"], [["A (time share)", *[f(H["sung_tier_share_A"][t]) for t in ("T1", "T2", "T3", "T4")]],
                                              ["B (time share)", *[f(H["sung_tier_share_B"][t]) for t in ("T1", "T2", "T3", "T4")]]]), "",
         f"Notes whose sung-note value changes A → B: {H['notes_changed_A_to_B']} ({f(H['time_share_changed'])} of time). C band width at the sung note: mean {f(H['mean_band_width_sung'])}; "
         f"{f(H['uncertain_share(band>=1/3)'])} of time has a band ≥ 1/3.", "",
         f"Sung low-tier notes (H_B < 0.5): {H['sung_dissonant_notes']['n']} ({H['sung_dissonant_notes']['seconds']:.0f} s). Textbook classes: "
         + ", ".join(f"{k} {v}" for k, v in H["sung_dissonant_notes"]["textbook"].items())
         + f". Lifted by the old rules: {H['sung_dissonant_notes']['old_lifted']} ({H['sung_dissonant_notes']['old_codes']}, crossings {H['sung_dissonant_notes']['old_crosses']}); "
         f"by the revised rules: {H['sung_dissonant_notes']['new_lifted']} ({H['sung_dissonant_notes']['new_codes']}).", "",
         "## All 63 songs (predicted M1 chord distributions)", "",
         f"{A['notes']} notes. Sung-note H: A mean {f(A['sung_H']['A']['mean'])}, B mean {f(A['sung_H']['B']['mean'])} (duration-weighted).", "",
         table(["change A → B", "value"], [[k, f(v, 4)] for k, v in A["sung_change"].items()]), "",
         table(["A-tier of sung pc under the top chord", "notes", "mean H A", "mean H B", "share changed"],
               [[k, v["notes"], f(v["mean_H_A"]), f(v["mean_H_B"]), f(v["changed"])] for k, v in A["by_A_tier_of_top_chord"].items()]), "",
         table(["top chord quality", "notes", "mean H A", "mean H B", "share changed", "mean C band width"],
               [[k, v["notes"], f(v["mean_H_A"]), f(v["mean_H_B"]), f(v["share_changed"]), f(v["mean_band_width"])] for k, v in A["by_top_quality"].items()]), "",
         table(["duration (s)", "notes", "mean H B", "share H_B ≤ 1/3", "old ctx lift (sung)", "PN-only lift", "revised lift"],
               [[k, v["notes"], f(v["mean_H_B"]), f(v["share_H_B_le_1/3"]), f(v["old_ctx_lift_sung"]), f(v["oldPN_lift_sung"]), f(v["new_ctx_lift_sung"])] for k, v in A["by_duration"].items()]), "",
         table(["breadth", "pcs ≥ .5", "pcs ≥ .75", "notes with ≥ 10 pcs ≥ .5", "notes with no pc ≤ 1/3"],
               [[k, f(v["pcs_ge_0.5"], 2), f(v["pcs_ge_0.75"], 2), f(v["share_notes_ge10_pcs_ge_0.5"], 4), f(v["share_notes_no_pc_le_1/3"], 4)] for k, v in A["breadth"].items()]), "",
         f"C band at the sung pc: mean width {f(A['C_band_sung']['mean_width'])}; ≥ 1/3 for {f(A['C_band_sung']['share_width_ge_1/3'])} of notes, ≥ 2/3 for {f(A['C_band_sung']['share_width_ge_2/3'])}.", "",
         f"Sustained (≥ 0.4 s) sung notes at H_B ≤ 1/3: {f(A['sustained_low_tier_sung']['share_notes'])} of notes. Random examples:", "",
         table(["song", "start", "dur", "sung", "top chord", "status", "H_B", "band"], [[e["song"], e["start"], e["dur"], e["sung"], e["top_chord_quality"], e["status"], e["H_B"], e["band"]]
                                                                                          for e in A["examples_sustained_low_tier"]]), "",
         "## Listening-study candidates (top 25 of " + str(H["listening_candidates_n"]) + "; full list in the archive)", "",
         "Selected by: an A→B tier change, a style/function-dependent cell on a note ≥ 0.3 s, a sustained low-tier note, or disagreement between old and revised context rules. "
         "Chord labels are Hooktheory (attribution: Hooktheory TheoryTab contributors; CC BY-NC-SA 3.0).", "",
         table(["song", "start", "end", "sung", "chord(s)", "A", "B", "band", "old ctx", "new ctx", "textbook", "reasons"],
               [[c["song"], f(c["start"], 2), f(c["end"], 2), c["sung"], c["chords"], f(c["H_A"], 2), f(c["H_B"], 2), f"{c['band_lo']:.2f}–{c['band_hi']:.2f}", c["old_code"] or "—",
                 c["new_code"] or "—", c["textbook"], "; ".join(c["reasons"])] for c in R["listening_candidates_top"]]), ""]
    return "\n".join(L) + "\n"


for n, fn in (("compatibility_table_audit.md", audit_md), ("variant_comparison.md", variants_md), ("melodic_context.md", context_md), ("real_song_diagnostics.md", real_md)):
    (HERE / n).write_text(fn())
print("reports written")
