#!/usr/bin/env python3
"""
McGill Billboard harmonic structure (descriptive; annotation only; one entry per (title, artist) group).
Writes results/billboard_harmony_stats.json.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

import numpy as np

import common as C

MAJOR = {0, 2, 4, 5, 7, 9, 11}
MINOR_NAT = {0, 2, 3, 5, 7, 8, 10}


def main():
    man = json.load(open(C.ARCHIVE / "billboard/manifest.json"))["songs"]
    seen, ids = set(), []
    for k, m in sorted(man.items(), key=lambda kv: int(kv[0])):
        if m["group"] not in seen:
            seen.add(m["group"]); ids.append(int(k))
    qual_t, short_t, fam_t = Counter(), Counter(), Counter()
    tot, n_time, sup_t, red_t, inv_t = 0.0, 0.0, 0.0, 0.0, 0.0
    durs_s, durs_beats, changes_per_min = [], [], []
    root_iv, qual_tr, trig = Counter(), Counter(), Counter()
    sec_dom, dom_total, borrowed, in_key = 0.0, 0.0, 0.0, 0.0
    multi_tonic, sections_rep, sections_rep_same = 0, 0, 0
    for sid in ids:
        z = np.load(C.ARCHIVE / f"billboard/{sid:04d}.npz")
        lab = list(zip(z["lab_start"], z["lab_end"], z["lab_label"]))
        ibi = float(np.median(np.diff(z["edges"])))
        txt = open(C.BILLBOARD / f"{sid:04d}" / "salami_chords.txt").read()
        tonics = re.findall(r"# tonic:\s*(\S+)", txt)
        tonic = C.note_pc(tonics[0]) if tonics else None
        multi_tonic += len(set(tonics)) > 1
        song_dur = float(lab[-1][1] - lab[0][0])
        seq = []
        prev = None
        for a, b, l in lab:
            d = b - a
            c = C.parse(l)
            tot += d
            if not c.is_chord:
                n_time += d; prev = None; continue
            q = C.frozen_quality(c)
            short_t[c.shorthand or "maj"] += d
            fam_t[C.family(c)] += d
            if q:
                sup_t += d; qual_t[q] += d
            elif C.reduced_chord(c) is not None:
                red_t += d
            inv_t += d * (c.bass != c.root)
            if prev is None or prev.label != c.label:
                durs_s.append(d); durs_beats.append(d / ibi)
                if prev is not None and prev.label != c.label:
                    root_iv[(c.root - prev.root) % 12] += 1
                    qa = C.frozen_quality(prev) or "other"; qb = q or "other"
                    qual_tr[(qa, (c.root - prev.root) % 12, qb)] += 1
                seq.append(c)
            else:
                durs_s[-1] += d; durs_beats[-1] += d / ibi
            prev = c
            if tonic is not None:
                rel = {(p - tonic) % 12 for p in c.pcs}
                if rel <= MAJOR or rel <= MINOR_NAT:
                    in_key += d
                else:
                    borrowed += d
                if q == "dom7":
                    dom_total += d
                    if (c.root - tonic) % 12 != 7:
                        sec_dom += d
        changes_per_min.append(len(seq) / (song_dur / 60))
        if tonic is not None:
            rn = [((c.root - tonic) % 12, C.family(c)) for c in seq]
            for a, b, c3 in zip(rn, rn[1:], rn[2:]):
                trig[(a, b, c3)] += 1
        # sections: letters at line starts, e.g. "A, intro," ; compare chord content of repeated letters
        sec = defaultdict(list)
        cur = None
        for line in txt.splitlines():
            if line.startswith("#") or "\t" not in line:
                continue
            content = line.split("\t", 1)[1]
            m = re.match(r"\s*([A-Z]'*),", content)
            if m:
                cur = (m.group(1), len(sec[m.group(1)]))
                sec[m.group(1)].append([])
            if cur and "|" in content:
                sec[cur[0]][cur[1]] += re.findall(r"[A-G][#b]?:[^\s|,)]*|[A-G][#b]?(?=[\s|])", content)
        for letter, inst in sec.items():
            for k in range(1, len(inst)):
                if inst[k]:
                    sections_rep += 1
                    sections_rep_same += inst[k] == inst[0]
    chord_t = tot - n_time
    pcname = lambda i: ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"][i]  # noqa: E731
    out = {
        "songs_deduplicated": len(ids),
        "hours": tot / 3600,
        "no_chord_share": n_time / tot,
        "chord_time_by_frozen_quality": {k: v / chord_t for k, v in qual_t.most_common()},
        "supported_by_11_frozen_qualities": sup_t / chord_t,
        "unsupported_but_reducible": red_t / chord_t,
        "unsupported_not_reducible": 1 - (sup_t + red_t) / chord_t,
        "top_shorthands": {k: v / chord_t for k, v in short_t.most_common(20)},
        "family_shares": {k: v / chord_t for k, v in fam_t.most_common()},
        "inversion_share": inv_t / chord_t,
        "chord_duration_s": {"median": float(np.median(durs_s)), "p10": float(np.percentile(durs_s, 10)), "p90": float(np.percentile(durs_s, 90))},
        "chord_duration_beats": {"median": float(np.median(durs_beats)), "p10": float(np.percentile(durs_beats, 10)), "p90": float(np.percentile(durs_beats, 90)),
                                 "share_le_1_beat": float(np.mean(np.array(durs_beats) <= 1.05)), "share_ge_4_beats": float(np.mean(np.array(durs_beats) >= 3.95))},
        "chord_changes_per_minute_median": float(np.median(changes_per_min)),
        "root_motion_at_changes": {pcname(k): v / sum(root_iv.values()) for k, v in root_iv.most_common()},
        "top_quality_transitions": {f"{a}->+{iv}->{b}": v / sum(qual_tr.values()) for (a, iv, b), v in qual_tr.most_common(15)},
        "top_three_chord_progressions_rel_tonic": {" ".join(f"{pcname(r)}{'' if f == 'maj' else ':' + f}" for r, f in k): v
                                                    for k, v in trig.most_common(15)},
        "songs_with_tonic_change": multi_tonic,
        "chord_time_in_diatonic_major_or_natural_minor_of_tonic": in_key / (in_key + borrowed),
        "dominant_sevenths_not_on_V": sec_dom / max(dom_total, 1e-9),
        "repeated_section_instances": sections_rep,
        "repeated_sections_with_identical_chords": sections_rep_same / max(sections_rep, 1),
    }
    C.dump("billboard_harmony_stats.json", out)
    print(json.dumps(out, indent=1)[:5000])


if __name__ == "__main__":
    main()
