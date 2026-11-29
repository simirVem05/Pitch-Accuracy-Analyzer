"""
Numerical parity: backend/axis1_chord.py (chord_v1) vs the frozen experiment code,
on all 63 songs of the saved feature store, plus the end-to-end comparisons.

Reference pipeline (experiment code, imported read-only):
  beats/segments  experiment 2 chord_model.beat_segments / segment_mean_chroma
  evidence        experiment 4 global_context_model.local_state / chord_weights (beta=0) = M1
  Table B, bands  experiment 6 compat_rules.vocab_matrices(B_IDX) / vocab_bands
  aggregation     experiment 3 hybrid_model.note_weights / aggregate / dominant_segment
  context         experiment 7 rules.context(include_app=False) = final D (experiment 7 audio_63 wiring)
  identity spread experiment 6 weighted() rule (hypotheses with w >= 0.1), via compat_rules.tier_vec

Identical inputs are fed to both sides: saved CENS (float32 -> float64), frame times,
beat times, and v2 notes (notes.npz). Also runs: backend on v1 notes (notes_v1.npz) and
legacy production score_key_compliance on a HarmonicContext rebuilt from harmony.npz.

Writes parity_results.json (here) and per-note CSVs to
data/experiment_archives/axis1_backend_integration/.
"""

from __future__ import annotations

import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message=r".*encountered in matmul")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXP = REPO / "ml" / "experiments"
sys.path.insert(0, str(REPO / "backend"))
for d in ("axis1_chord_compatibility", "axis1_hybrid_chroma_chords", "axis1_global_context",
          "axis1_compatibility_logic", "axis1_pop909_compatibility"):
    sys.path.insert(0, str(EXP / d))

import axis1_chord as AX                     # noqa: E402  backend under test
import harmony                               # noqa: E402  production legacy
import chord_model as M                      # noqa: E402  exp 2
import hybrid_model as HM                    # noqa: E402  exp 3
import global_context_model as G             # noqa: E402  exp 4
import compat_rules as CR                    # noqa: E402  exp 6
import rules as RU                           # noqa: E402  exp 7

MAIN = REPO / "data" / "main_data"
ARCH = REPO / "data" / "experiment_archives" / "axis1_backend_integration"


def load(song: str, notes_file: str):
    with np.load(MAIN / song / "harmony.npz", allow_pickle=False) as z:
        h = {k: z[k] for k in z.files}
    with np.load(MAIN / song / notes_file, allow_pickle=False) as z:
        n = {k: z[k] for k in z.files}
    return h, n


def segments_from_notes(n) -> list:
    return [{"start": float(a), "end": float(b), "target_note": int(m), "pitch_class": int(p), "duration_s": float(d),
             "core_median_cents": float(c)}
            for a, b, m, p, d, c in zip(n["start_time_s"], n["end_time_s"], n["target_midi_note"], n["pitch_class"],
                                        n["duration_s"], n["core_median_cents_deviation"])]


def reference(h, n):
    """Frozen experiment pipeline. Returns per-note arrays and per-segment state."""
    t = h["chroma_frame_times_s"].astype(float)
    edges = M.beat_segments(t, h["beat_times_s"].astype(float))
    v = M.segment_mean_chroma(h["other_chroma_cens"].astype(float), t, edges)
    L = G.local_state(v)
    W0 = G.chord_weights(L)
    TB = CR.vocab_matrices(G.VOCAB, CR.B_IDX)
    lo_m, hi_m, _ = CR.vocab_bands(G.VOCAB, CR.B_IDX)
    valid = ~np.isnan(W0[:, 0])

    def seg(mat):
        x = np.nan_to_num(W0) @ mat
        x[~valid] = np.nan
        return x
    sB, sLo, sHi = seg(TB), seg(lo_m), seg(hi_m)
    # identity spread, experiment 6 weighted() rule, expanded to every interpretation of each strong set
    sSp = np.full((len(v), 12), np.nan)
    diffuse = np.zeros(len(v), bool)
    for j in np.flatnonzero(valid):
        strong = [k for k in range(G.K) if W0[j, k] >= 0.1]
        if not strong:
            strong = list(np.argsort(-W0[j], kind="stable")[:5])
            diffuse[j] = True
        pts = np.array([CR.tier_vec(CR.B_IDX, q, r) for k in strong for q, r in G.VOCAB.members[k]])
        sSp[j] = pts.max(0) - pts.min(0)
    st, en = n["start_time_s"].astype(float), n["end_time_s"].astype(float)
    mi = n["target_midi_note"].astype(int)
    nn = len(mi)
    coo = HM.note_weights(edges, st, en)
    HB, Lo, Hi, Sp = (HM.aggregate(x, coo, nn) for x in (sB, sLo, sHi, sSp))
    prev = np.array([i - 1 if i > 0 and st[i] - en[i - 1] <= 0.30 + 1e-9 else -1 for i in range(nn)])
    nxt = np.array([i + 1 if i + 1 < nn and st[i + 1] - en[i] <= 0.30 + 1e-9 else -1 for i in range(nn)])
    Haf = HM.aggregate(sB, HM.note_weights(edges, en, en + 0.5), nn)
    T = {"midi": mi, "prev": prev, "next": nxt, "dur": en - st}
    code = RU.context(T, HB, Haf, beat_s=1.0)
    return {"edges": edges, "L": L, "W": W0, "segB": sB, "segLo": sLo, "segHi": sHi, "segSp": sSp, "diffuse": diffuse,
            "HB": HB, "Lo": Lo, "Hi": Hi, "Sp": Sp, "code": code, "dom": HM.dominant_segment(coo, nn)}


def backend_internal(h, n):
    t = h["chroma_frame_times_s"].astype(float)
    edges = AX.beat_segments(t, h["beat_times_s"].astype(float))
    v = AX.segment_mean_chroma(h["other_chroma_cens"].astype(float), t, edges)
    S = AX.segment_state(v)
    comp = AX.segment_compatibility(S)
    return edges, S, comp


def maxdiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float("inf")
    na, nb = np.isnan(a), np.isnan(b)
    if not np.array_equal(na, nb):
        return float("inf")
    return float(np.max(np.abs(a[~na] - b[~na]))) if (~na).any() else 0.0


def legacy_score(h, n):
    sal = h["other_chroma_cens"].astype(float)
    rank = harmony._to_rank(sal)
    tempo = float(h["estimated_tempo_bpm"])
    gp = sal.mean(axis=1)
    ctx = harmony.HarmonicContext(rank=rank, global_profile=gp, global_rank=np.argsort(np.argsort(gp)).astype(float) / 11.0,
                                  salience=sal, frame_times=h["chroma_frame_times_s"].astype(float), hop_s=512 / 22050,
                                  tuning_semitones=float(h["tuning_offset_semitones"]), beat_times=h["beat_times_s"].astype(float),
                                  tempo_bpm=tempo, slack_s=60.0 / tempo if tempo > 0 else harmony.DEFAULT_SLACK_S,
                                  has_accompaniment=True)
    segs = harmony.score_key_compliance(segments_from_notes(n), ctx)
    kc = np.array([np.nan if s["key_compliance"] is None else s["key_compliance"] for s in segs])
    d = np.array([s["duration_s"] for s in segs])
    ok = np.isfinite(kc)
    return float(np.sum(kc[ok] * d[ok]) / np.sum(d[ok])), kc, float(np.max(np.abs(rank - h["other_chroma_rank"])))


def main() -> int:
    t0 = time.perf_counter()
    ARCH.mkdir(parents=True, exist_ok=True)
    songs = sorted(json.loads((REPO / "data" / "dataset_selections.json").read_text())["songs"])
    # static tables
    TB_ref = CR.vocab_matrices(G.VOCAB, CR.B_IDX)
    lo_ref, hi_ref, _ = CR.vocab_bands(G.VOCAB, CR.B_IDX)
    static = {
        "vocab_names_equal": AX.VOCAB.names == G.VOCAB.names,
        "vocab_members_equal": AX.VOCAB.members == G.VOCAB.members,
        "binary_templates_max_abs_diff": maxdiff(AX.VOCAB.binary, G.VOCAB.binary),
        "table_B_max_abs_diff": maxdiff(AX.VOCAB.tiers, TB_ref),
        "table_B_index_equal": all(tuple(int(x) for x in CR.B_IDX[q]) == AX.TABLE_B[q] for q in CR.QUALS),
        "band_index_equal": all((tuple(int(x) for x in CR.BAND[q][0]), tuple(int(x) for x in CR.BAND[q][1])) == AX.RULE_BAND[q] for q in CR.QUALS),
        "band_lo_max_abs_diff": maxdiff(AX.VOCAB.band_lo, lo_ref), "band_hi_max_abs_diff": maxdiff(AX.VOCAB.band_hi, hi_ref),
        "table_A_differs_from_B_cells": int(sum(int(CR.A_IDX[q][i] != CR.B_IDX[q][i]) for q in CR.QUALS for i in range(12))),
        "permutations_equal": bool(np.array_equal(AX.PERMS, HM.PERMS)),
        "constants": {"gamma": [AX.GAMMA, G.GAMMA], "kappa": [AX.KAPPA, G.KAPPA], "tau": [AX.TAU, G.TAU],
                      "ctx": [AX.CTX_SHORT_EMBELLISH_S, M.CTX["short_embellish_s"], AX.CTX_NEIGHBOR_GAP_S, M.CTX["neighbor_gap_s"],
                              AX.CTX_RESOLUTION_MAX_S, M.CTX["resolution_max_s"], AX.CTX_ANTICIPATION_MAX_S, M.CTX["anticipation_max_s"],
                              AX.CTX_SUPPORTED, M.CTX["supported"], AX.CTX_CANDIDATE_BELOW, M.CTX["candidate_below"]]},
    }
    per_song, worst = [], {}
    note_rows = []

    def upd(k, x):
        worst[k] = max(worst.get(k, 0.0), x)

    for s in songs:
        h, n = load(s, "notes.npz")
        assert np.array_equal(n["pitch_class"], n["target_midi_note"] % 12), s
        R = reference(h, n)
        edges, S, comp = backend_internal(h, n)
        upd("edges", maxdiff(edges, R["edges"]))
        upd("segment_chroma", maxdiff(S.v, R["L"].v))
        upd("pearson_r", maxdiff(S.r, R["L"].r))
        upd("excess_fit", maxdiff(S.c, R["L"].c))
        upd("informativeness", maxdiff(S.Ic, R["L"].Ic))
        upd("fit_margin", maxdiff(S.margin, R["L"].margin))
        st_ref = np.array([G.STATUS_NAMES[int(x)] for x in R["L"].status], dtype=object)
        status_mismatch = int(np.sum(S.status != st_ref))
        elig_mismatch = int(np.sum(S.S != R["L"].S))
        upd("status_mismatch_segments", status_mismatch)
        upd("eligibility_mismatch_cells", elig_mismatch)
        upd("weights", maxdiff(S.weights, R["W"]))
        for k, rk in (("H", "segB"), ("lo", "segLo"), ("hi", "segHi"), ("spread", "segSp")):
            upd(f"segment_{k}", maxdiff(comp[k], R[rk]))
        upd("diffuse_mismatch", int(np.sum(comp["diffuse"] != R["diffuse"])))

        segs = segments_from_notes(n)
        out = AX.score_chord_v1(segs, h["other_chroma_cens"], h["chroma_frame_times_s"], h["beat_times_s"],
                                tempo_bpm=float(h["estimated_tempo_bpm"]), tuning_cents=float(h["tuning_offset_cents"]),
                                include_debug=True)
        json.dumps(out, allow_nan=False)                                 # raises on any NaN/inf
        notes = sorted(out["notes"], key=lambda x: x["index"])
        pc = n["pitch_class"].astype(int)
        idx = np.arange(len(pc))
        nb = lambda key: np.array([np.nan if x[key] is None else x[key] for x in notes], float)  # noqa: E731
        Hn = nb("harmonic_compatibility")
        upd("note_H_sung", maxdiff(Hn, R["HB"][idx, pc]))
        Hall = np.array([[np.nan if v is None else v for v in x["debug"]["H_all_pitch_classes"]] for x in notes])
        upd("note_H_all12", maxdiff(Hall, R["HB"]))
        band = np.array([[np.nan, np.nan] if x["rule_band"] is None else x["rule_band"] for x in notes], float)
        upd("note_band_lo", maxdiff(band[:, 0], R["Lo"][idx, pc]))
        upd("note_band_hi", maxdiff(band[:, 1], R["Hi"][idx, pc]))
        upd("note_identity_spread", maxdiff(nb("chord_identity_spread"), R["Sp"][idx, pc]))
        rule = np.array([AX.CONTEXT_RULE_NAMES[int(c)] or "" for c in R["code"][idx, pc]])
        mine_rule = np.array([(x["context"] or {}).get("rule") or "" for x in notes])
        ctx_mismatch = int(np.sum(rule != mine_rule))
        upd("context_rule_mismatch_notes", ctx_mismatch)
        ref_ctx = np.where(R["code"][idx, pc] > 0, np.maximum(R["HB"][idx, pc], 2 / 3), R["HB"][idx, pc])
        upd("note_context_adjusted", maxdiff(np.array([np.nan if x["context"] is None else x["context"]["adjusted"] for x in notes], float), ref_ctx))
        dom_mismatch = int(np.sum(np.array([x["debug"]["dominant_segment"] for x in notes]) != R["dom"]))
        upd("dominant_segment_mismatch", dom_mismatch)
        d = n["duration_s"].astype(float)
        ok = np.isfinite(R["HB"][idx, pc])
        ref_index = float(np.sum(R["HB"][idx, pc][ok] * d[ok]) / np.sum(d[ok]))
        upd("song_index", abs(ref_index - out["summary"]["harmonic_compatibility_index"]))

        # v1 notes through the backend, legacy production on v2 and v1
        h1, n1 = load(s, "notes_v1.npz")
        out1 = AX.score_chord_v1(segments_from_notes(n1), h["other_chroma_cens"], h["chroma_frame_times_s"], h["beat_times_s"],
                                 tempo_bpm=float(h["estimated_tempo_bpm"]), tuning_cents=float(h["tuning_offset_cents"]))
        json.dumps(out1, allow_nan=False)
        leg2, kc2, rankdiff = legacy_score(h, n)
        leg1, _, _ = legacy_score(h, n1)
        upd("legacy_rank_rebuild_vs_saved", rankdiff)
        sm, sm1 = out["summary"], out1["summary"]
        bd = out["diagnostics"]["beats"]
        per_song.append({
            "song": s, "notes_v2": len(pc), "notes_v1": int(len(n1["pitch_class"])),
            "experimental_M1_B_v2": ref_index, "backend_v2": sm["harmonic_compatibility_index"],
            "backend_v2_context": sm["context_adjusted_index"], "backend_v1": sm1["harmonic_compatibility_index"],
            "backend_v1_context": sm1["context_adjusted_index"],
            "legacy_key_compliance_v2": leg2, "legacy_key_compliance_v1": leg1,
            "scored_share_v2": sm["scored_note_time_share"], "scored_share_v1": sm1["scored_note_time_share"],
            "status_note_time_v2": sm["note_time_share_by_status"], "band_v2": sm["rule_band_index"],
            "spread_v2": sm["mean_chord_identity_spread"], "lifted_v2": sm["notes_context_lifted"],
            "beat_tracked_span_share": bd["tracked_span_share"], "beat_extrapolated_note_time_share": bd["extrapolated_note_time_share"],
            "tempo_bpm": bd["tempo_bpm_reported"], "tempo_flag": bd["tempo_outside_typical_range"],
            "tuning_cents": out["diagnostics"]["tuning"]["tuning_offset_cents"],
            "identity_diffuse_segments": out["diagnostics"]["segments"]["identity_diffuse_segments"], "segments": out["diagnostics"]["segments"]["n"],
            "status_mismatch_segments": status_mismatch, "context_mismatch_notes": ctx_mismatch,
        })
        for x, kc in zip(notes, kc2):
            note_rows.append([s, x["index"], x["start_s"], x["end_s"], x["pitch_name"], x["scored"], x["evidence_status"],
                              x["harmonic_compatibility"], *(x["rule_band"] or [None, None]), x["chord_identity_spread"],
                              (x["context"] or {}).get("rule"), (x["context"] or {}).get("adjusted"), x["reason_code"],
                              x["beat_extrapolated_share"], None if not np.isfinite(kc) else float(kc),
                              (x["debug"]["top_hypotheses"] or [{}])[0].get("chord")])
        print(f"  {s}: ref {ref_index:.4f} backend {sm['harmonic_compatibility_index']:.4f} v1 {sm1['harmonic_compatibility_index']:.4f} legacy {leg2:.3f}", flush=True)

    with open(ARCH / "notes_v2_backend.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["song", "note_index", "start_s", "end_s", "pc", "scored", "status", "H", "band_lo", "band_hi", "identity_spread",
                    "context_rule", "context_H", "reason", "beat_extrapolated_share", "legacy_key_compliance", "top_chord"])
        w.writerows(note_rows)
    (ARCH / "per_song.json").write_text(json.dumps(per_song, indent=1))

    def agg(key):
        x = np.array([p[key] for p in per_song if p[key] is not None], float)
        return {"mean": float(x.mean()), "median": float(np.median(x)), "min": float(x.min()), "max": float(x.max())}
    b2, b1 = np.array([p["backend_v2"] for p in per_song]), np.array([p["backend_v1"] for p in per_song])
    l2 = np.array([p["legacy_key_compliance_v2"] for p in per_song])
    l1 = np.array([p["legacy_key_compliance_v1"] for p in per_song])
    from scipy.stats import spearmanr
    res = {
        "songs": len(per_song), "static": static, "max_abs_diff_over_songs": worst,
        "aggregates": {k: agg(k) for k in ("experimental_M1_B_v2", "backend_v2", "backend_v2_context", "backend_v1", "backend_v1_context",
                                            "legacy_key_compliance_v2", "legacy_key_compliance_v1", "scored_share_v2", "scored_share_v1", "spread_v2")},
        "v1_vs_v2_backend": {"mean_abs_diff": float(np.mean(np.abs(b2 - b1))), "max_abs_diff": float(np.max(np.abs(b2 - b1))),
                             "mean_signed_v2_minus_v1": float(np.mean(b2 - b1)), "spearman": float(spearmanr(b2, b1)[0]),
                             "songs_abs_diff_ge_0.02": int(np.sum(np.abs(b2 - b1) >= 0.02))},
        "legacy_vs_backend_v2": {"spearman_song_level": float(spearmanr(b2, l2)[0]), "legacy_v1_vs_v2_mean_abs_diff": float(np.mean(np.abs(l2 - l1)))},
        "runtime_s": time.perf_counter() - t0,
    }
    (HERE / "parity_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("static", "max_abs_diff_over_songs", "v1_vs_v2_backend", "legacy_vs_backend_v2", "runtime_s")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
