"""
Post-hoc checks for axis1_compatibility_logic — written AFTER seeing results.json; not pre-registered.

1. Why do PASSING / NEIGHBOR miss the pre-registered precision bar? Hypothesis: every textbook-"unexplained"
   firing has a neighbour that is a stable extension (T2) rather than a triad tone, which the strict textbook
   classifier does not accept as support. Checked by re-classifying with "support = T1 or T2 under table B".
2. Metrics of the rule set that the retention outcome implies (final D = PASSING, NEIGHBOR (exact pitch),
   SUSPENSION (sung preparation), ANTICIPATION (same next pitch)), on the same synthetic candidates and on
   all 63 songs (sung vs counterfactual lift).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import axis1_compatibility_logic as RUN  # noqa: E402

MC, CR, M, G, HM, X2 = RUN.MC, RUN.CR, RUN.M, RUN.G, RUN.HM, RUN.X2
FINAL = ("PASSING", "NEIGHBOR", "SUSPENSION", "ANTICIPATION")


def relaxed_textbook(notes, chords, i, m, idx):
    """PT/NT with neighbours supported at T1/T2 (instead of chord tones only)."""
    def H_at(midi, t):
        for a, b, r, q in chords:
            if a - 1e-9 <= t < b - 1e-9:
                return CR.tier_vec(idx, q, r)[midi % 12]
        return CR.tier_vec(idx, chords[-1][3], chords[-1][2])[midi % 12]
    s, e = notes[i][:2]
    prev = notes[i - 1] if i > 0 and s - notes[i - 1][1] <= MC.GAP + 1e-9 else None
    nxt = notes[i + 1] if i + 1 < len(notes) and notes[i + 1][0] - e <= MC.GAP + 1e-9 else None
    if prev is None or nxt is None:
        return "none"
    ps = H_at(prev[2], 0.5 * (prev[0] + prev[1])) >= 2 / 3 - 1e-9
    ns = H_at(nxt[2], 0.5 * (nxt[0] + nxt[1])) >= 2 / 3 - 1e-9
    dp, dn = m - prev[2], nxt[2] - m
    st = lambda d: 1 <= abs(d) <= 2  # noqa: E731
    if ps and ns and st(dp) and st(dn) and np.sign(dp) == np.sign(dn):
        return "PT"
    if ps and ns and st(dp) and st(dn) and nxt[2] == prev[2]:
        return "NT"
    return "none"


def main() -> int:
    rng = np.random.default_rng(RUN.SEED)
    out = {"note": "post hoc; not pre-registered", "passing_neighbor_unexplained": {}, "final_D_synthetic": {}}
    tally = {"PASSING": [0, 0, 0], "NEIGHBOR": [0, 0, 0]}          # [unexplained fires, of which relaxed-valid, of which a neighbour is T2-not-T1]
    fin_valid = fin_fire = fin_unexpl = n_unexpl = n_valid = fin_on_valid = 0
    for _ in range(300):
        P = MC.make_phrase(rng)
        notes = P["notes"]
        st = np.array([x[0] for x in notes])
        en = np.array([x[1] for x in notes])
        mi = np.array([x[2] for x in notes])
        Wb = MC.windows(P["chords"], st, en, CR.B_IDX)
        _, new = MC.revised_rules(st, en, mi, Wb)
        tup = [(a, b, m) for a, b, m, _ in notes]
        for i in range(len(notes)):
            cm = MC.cand_midi(int(mi[i]))
            for c in range(12):
                if Wb["inst"][i, c] >= MC.CAND:
                    continue
                tb = MC.textbook(tup, P["chords"], i, int(cm[c]))
                code = new[i, c]
                unex = tb == "UNEXPLAINED"
                valid = tb not in ("UNEXPLAINED", "CT")
                n_unexpl += unex
                n_valid += valid
                if code in FINAL:
                    fin_fire += 1
                    fin_valid += valid
                    fin_unexpl += unex
                    fin_on_valid += valid
                if code in tally and unex:
                    tally[code][0] += 1
                    rel = relaxed_textbook(tup, P["chords"], i, int(cm[c]), CR.B_IDX)
                    tally[code][1] += rel in ("PT", "NT")
    for k, (a, b, _) in tally.items():
        out["passing_neighbor_unexplained"][k] = {"textbook_unexplained_fires": a, "valid_under_extension_support": b, "share": b / a if a else None}
    out["final_D_synthetic"] = {"fired": fin_fire, "precision_vs_strict_textbook": fin_valid / fin_fire, "fp_rate_on_unexplained": fin_unexpl / n_unexpl,
                                "recall_on_valid": fin_on_valid / n_valid}
    # all 63 songs: final D lift for sung vs alternatives, and CROSSES_CHANGE alone
    sel = json.loads((RUN.REPO / "data" / "dataset_selections.json").read_text())["songs"]
    TB = CR.vocab_matrices(RUN.VOC, CR.B_IDX)
    sung_l, alt_l = [], []
    for s in sorted(sel):
        h, n = X2.load_song(s)
        t = h["chroma_frame_times_s"].astype(float)
        edges = M.beat_segments(t, h["beat_times_s"].astype(float))
        v = M.segment_mean_chroma(h["other_chroma_cens"].astype(float), t, edges)
        L = G.local_state(v)
        W0 = G.chord_weights(L)
        st, en = n["start_time_s"].astype(float), n["end_time_s"].astype(float)
        mi = n["target_midi_note"].astype(int)
        nn = len(mi)
        seg = np.nan_to_num(W0) @ TB
        seg[np.isnan(W0[:, 0])] = np.nan
        ag = lambda a, b: HM.aggregate(seg, HM.note_weights(edges, a, b), nn)  # noqa: E731
        HB = ag(st, en)
        cw = M.CTX["context_window_s"]
        mid = 0.5 * (st + en)
        Wd = {"inst": np.nan_to_num(HB), "before": np.nan_to_num(ag(st - cw, st)), "after": np.nan_to_num(ag(en, en + cw)),
              "half1": np.nan_to_num(ag(st, mid)), "half2": np.nan_to_num(ag(mid, en)), "crosses": np.zeros(nn, bool)}
        _, new = MC.revised_rules(st, en, mi, Wd)
        ok = ~np.isnan(HB[:, 0])
        cand = (HB < MC.CAND) & ok[:, None]
        fired = np.isin(new, FINAL)
        sm = np.zeros_like(cand)
        sm[np.arange(nn), mi % 12] = True
        sung_l.append(fired[cand & sm])
        alt_l.append(fired[cand & ~sm])
    a_, b_ = np.concatenate(sung_l), np.concatenate(alt_l)
    out["final_D_63_songs"] = {"sung_lift": float(a_.mean()), "alt_lift": float(b_.mean()), "ratio": float(a_.mean() / max(b_.mean(), 1e-9)),
                               "sung_candidates": int(a_.size), "alt_candidates": int(b_.size)}
    R = json.loads((HERE / "results.json").read_text())
    hk = R["hooktheory"]["lift_sung_vs_alt"]["new"]
    out["final_D_hooktheory"] = {"sung_lift": sum(hk[k]["sung"] for k in FINAL if k in hk), "alt_lift": sum(hk[k]["alt"] for k in FINAL if k in hk)}
    out["final_D_hooktheory"]["ratio"] = out["final_D_hooktheory"]["sung_lift"] / max(out["final_D_hooktheory"]["alt_lift"], 1e-9)
    (HERE / "posthoc_checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
