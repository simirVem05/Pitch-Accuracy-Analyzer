#!/usr/bin/env python3
"""
How many beat segments and vocal notes change their scorable status between chord_v1 and chord_v2?

  chord_v1  a segment abstained (INSUFFICIENT) when NO pitch-class set reached excess fit GAMMA AND
            informativeness < KAPPA
  chord_v2  a segment abstains when informativeness < KAPPA (the gamma gate no longer weights chords), when
            the chroma is all zero (integration correction 1), or when the accompaniment band amplitude is
            below 1 % of the song median (integration correction 3; needs the stems, so it is counted only on
            Paradise and the BS / P2 recordings, whose stems are on disk)

Data: the 63-song feature store (data/main_data/*/harmony.npz CENS + beats, notes.npz notes; historical-profile
chroma, used here only to count abstention changes, not to score) and Paradise. The local-reference mask is
ignored (it is upstream and unchanged). -> results/abstention_changes.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "backend"))
import axis1_chord as AX  # noqa: E402
from chord_evidence import KAPPA, beat_segments, evidence_gate, informativeness, segment_mean_chroma  # noqa: E402


def old_informativeness(v):
    p = v / np.clip(v.sum(axis=1, keepdims=True), 1e-300, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=1)
    return 1.0 - h / np.log(12.0)


def note_scorable(edges, abst, st, en):
    coo = AX.note_overlaps(edges, st, en)
    vals = np.where(abst, np.nan, 1.0)
    return np.isfinite(AX.aggregate(vals, coo, len(st)))


def main():
    rows = []
    tot = {"segments": 0, "seg_v1_abstain": 0, "seg_v2_abstain": 0, "seg_newly_abstain": 0, "seg_newly_scored": 0,
           "notes": 0, "notes_newly_unscorable": 0, "notes_newly_scorable": 0}
    for d in sorted((REPO / "data/main_data").iterdir()):
        h, n = d / "harmony.npz", d / "notes.npz"
        if not (h.exists() and n.exists()):
            continue
        z, zn = np.load(h), np.load(n)
        c, t, beats = z["other_chroma_cens"].astype(float), z["chroma_frame_times_s"].astype(float), z["beat_times_s"].astype(float)
        edges = beat_segments(t, beats)
        v = segment_mean_chroma(c, t, edges)
        a1 = (~evidence_gate(v)) & (old_informativeness(v) < KAPPA)
        a2 = informativeness(v) < KAPPA
        st, en = zn["start_time_s"].astype(float), zn["end_time_s"].astype(float)
        s1, s2 = note_scorable(edges, a1, st, en), note_scorable(edges, a2, st, en)
        r = {"song": d.name, "segments": len(v), "v1_abstain": int(a1.sum()), "v2_abstain": int(a2.sum()),
             "newly_abstain": int((a2 & ~a1).sum()), "newly_scored": int((a1 & ~a2).sum()),
             "notes": len(st), "notes_newly_unscorable": int((s1 & ~s2).sum()), "notes_newly_scorable": int((s2 & ~s1).sum())}
        rows.append(r)
        for k_src, k_dst in (("segments", "segments"), ("v1_abstain", "seg_v1_abstain"), ("v2_abstain", "seg_v2_abstain"),
                             ("newly_abstain", "seg_newly_abstain"), ("newly_scored", "seg_newly_scored"), ("notes", "notes"),
                             ("notes_newly_unscorable", "notes_newly_unscorable"), ("notes_newly_scorable", "notes_newly_scorable")):
            tot[k_dst] += r[k_src]
    out = {"store_63_songs": {"totals": tot, "songs_with_any_change": sum(1 for r in rows if r["newly_abstain"] or r["newly_scored"]),
                              "per_song": rows}}
    # Paradise with every correction (stems on disk)
    pp = REPO / "ml/experiments/backend_finalization/results/axis1_parity.json"
    if pp.exists():
        par = json.loads(pp.read_text())["paradise"]
        out["paradise"] = {"silent_accompaniment_segments": par["with_silent_segment_correction"]["silent_segments"],
                           "segments": par["with_silent_segment_correction"]["segments"],
                           "index_without_correction": par["production"]["harmonic_fit_index"],
                           "index_with_correction": par["with_silent_segment_correction"]["harmonic_fit_index"],
                           "notes_scored_without": par["production"]["notes_scored"],
                           "notes_scored_with": par["with_silent_segment_correction"]["notes_scored"]}
    p = Path(__file__).resolve().parent / "results" / "abstention_changes.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({"store_totals": tot, "songs_with_any_change": out["store_63_songs"]["songs_with_any_change"],
                      "paradise": out.get("paradise")}, indent=1))


if __name__ == "__main__":
    main()
