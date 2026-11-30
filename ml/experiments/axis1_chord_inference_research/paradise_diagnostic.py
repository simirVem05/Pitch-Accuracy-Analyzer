#!/usr/bin/env python3
"""
Paradise (Sade) diagnostic after selection: re-score the SAME 278 notes from the SAME saved stems with candidate chord
weights. Only the chord weights change; note aggregation, local-reference masking, informativeness abstention
(Ic < kappa), Table B and the context rules are the production functions. Never used for selection.

Validation: with production weights this reproduces the stored harmonic-fit index (0.7483) and context-adjusted
index (0.7606) before any candidate is run.
Candidates: results/paradise_candidates.json (written after the held-out evaluations).
Outputs: results/paradise_comparison.json (numbers only) and a Git-ignored per-beat timeline per candidate.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

import common as C
import harness as Hn

AX = C.AX
D = C.REPO / "data/real_audio_validation/paradise_consolidated"
OUT = C.ARCHIVE / "paradise"
F_FAMILY = {"F", "Fm", "Fm7", "F5", "F7", "Fmaj7", "Fsus2/Csus4", "Fsus4/A#sus2"}
BB_FAMILY = {"A#", "A#m", "A#7", "A#maj7", "A#5", "A#sus2/Fsus4", "A#m7", "A#sus4/D#sus2"}


def context():
    import soundfile as sf
    import harmony
    st = {k: sf.read(str(D / "stems" / f"{k}.wav"), dtype="float32") for k in ("vocals", "other", "drums")}
    sr = st["other"][1]
    ctx = harmony.build_harmonic_context(st["other"][0], st["drums"][0], sr, vocals=st["vocals"][0])
    edges = AX.beat_segments(ctx.frame_times, ctx.beat_times)
    V = AX.segment_mean_chroma(ctx.salience, ctx.frame_times, edges)
    return ctx, edges, V


def score_notes(notes, edges, W, local_mask):
    n = len(notes)
    st = np.array([x["start_s"] for x in notes]); en = np.array([x["end_s"] for x in notes])
    pc = np.array([x["pitch_class"] for x in notes]); midi = np.array([x["target_midi"] for x in notes])
    dur = np.clip(en - st, 0, None)
    comp = AX.segment_compatibility(SimpleNamespace(weights=W))
    coo = AX.note_overlaps(edges, st, en)
    H, LO, HI, SP = (AX.aggregate(comp[k], coo, n) for k in ("H", "lo", "hi", "spread"))
    H_after = AX.aggregate(comp["H"], AX.note_overlaps(edges, en, en + AX.CTX_AFTER_WINDOW_S), n)
    no_ref = ~np.asarray(local_mask)
    for a in (H, LO, HI, SP):
        a[no_ref] = np.nan
    prev, nxt = AX.melodic_neighbours(st, en)
    codes = AX.context_codes(midi, dur, prev, nxt, H, H_after, AX.ContextConfig())
    idx = np.arange(n)
    sH = H[idx, pc]
    ok = np.isfinite(sH)
    ctxH = np.where(codes[idx, pc] > 0, np.maximum(sH, AX.CTX_LIFT_TO), sH)
    wm = lambda v: float(np.sum(v[ok] * dur[ok]) / dur[ok].sum())  # noqa: E731
    return {"harmonic_fit_index": wm(sH), "context_adjusted_index": wm(ctxH), "rule_band": [wm(LO[idx, pc]), wm(HI[idx, pc])],
            "mean_identity_spread": wm(SP[idx, pc]), "notes_scored": int(ok.sum()), "per_note_H": sH, "H_all": H}


def timeline_stats(W, status, edges):
    names = AX.VOCAB.names
    top = [names[int(np.argmax(w))] if np.isfinite(w[0]) else None for w in W]
    seg = np.diff(edges)
    valid = np.array([t is not None for t in top])
    share = lambda S: float(seg[[t in S for t in top]].sum() / seg[valid].sum())  # noqa: E731
    flips = sum(1 for i in range(1, len(top) - 1) if top[i] != top[i - 1] and top[i - 1] == top[i + 1])
    changes = sum(1 for i in range(1, len(top)) if top[i] != top[i - 1])
    Wz = np.nan_to_num(W)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(Wz > 0, Wz * np.log(np.where(Wz > 0, Wz, 1)), 0).sum(1) / np.log(C.K)
    from collections import Counter
    return {"F5_share": share({"F5"}), "F_family_share": share(F_FAMILY), "Bb_family_share": share(BB_FAMILY),
            "Fm_or_Fm7_share": share({"Fm", "Fm7"}), "top_chords": Counter(t for t in top if t).most_common(8),
            "one_beat_flips": flips, "top_chord_changes": changes, "mean_max_weight": float(Wz.max(1)[valid].mean()),
            "mean_entropy": float(ent[valid].mean()),
            "status_share": {s: float(seg[status == s].sum() / seg.sum()) for s in np.unique(status.astype(str))}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    notes = json.load(open(D / "notes.json"))
    local = [x["axis1"]["local_harmonic_reference"] for x in notes]
    ctx, edges, V = context()
    st = AX.segment_state(V)
    stored = json.load(open(D / "metrics.json"))["axis1"]
    base = score_notes(notes, edges, st.weights, local)
    check = {"reproduced_index": base["harmonic_fit_index"], "stored_index": stored["harmonic_fit_index"],
             "reproduced_ctx": base["context_adjusted_index"], "stored_ctx": stored["context_adjusted_index"]}
    assert abs(check["reproduced_index"] - check["stored_index"]) < 1e-9, check
    assert abs(check["reproduced_ctx"] - check["stored_ctx"]) < 1e-9, check
    from billboard_experiments import load_split
    fit = Hn.fit_components(load_split("dev"))         # symbolic components: transitions, key table, quality prior
    cands = json.load(open(C.RESULTS / "paradise_candidates.json"))
    song = {"id": "paradise", "V": V, "B": None, "dur": np.diff(edges), "refs": None}
    pre = Hn.Pre(song, fit)
    res = {"validation": check, "candidates": {}}
    abstain = st.Ic < AX.KAPPA
    base_H = base["H_all"]
    for name, cfg in cands.items():
        if cfg.get("smooth"):
            cfg["smooth"] = tuple(cfg["smooth"])
        if cfg.get("fill"):
            cfg["fill"] = tuple(cfg["fill"])
        W = st.weights if cfg["score"] == "prod" else Hn.weights(pre, cfg)
        if cfg["score"] != "prod":
            W = W.copy(); W[abstain] = np.nan
        status = st.status if cfg["score"] == "prod" else np.where(abstain, "INSUFFICIENT", "SCORED").astype(object)
        sc = score_notes(notes, edges, W, local)
        dH = np.abs(sc["H_all"] - base_H)
        r = {"cfg": cfg, **{k: v for k, v in sc.items() if k not in ("per_note_H", "H_all")}, "timeline": timeline_stats(W, status, edges),
             "per_note_mean_abs_change_vs_baseline": float(np.nanmean(np.abs(sc["per_note_H"] - base["per_note_H"]))),
             "notes_changed_by_ge_1_3": int(np.nansum(np.abs(sc["per_note_H"] - base["per_note_H"]) >= 1 / 3 - 1e-9)),
             "all_pc_mean_abs_change_vs_baseline": float(np.nanmean(dH))}
        # per sung pitch class: mean H change
        pcs = np.array([x["pitch_class"] for x in notes])
        r["H_change_by_sung_pitch_class"] = {C.PC[p]: float(np.nanmean(sc["per_note_H"][pcs == p] - base["per_note_H"][pcs == p]))
                                             for p in np.unique(pcs)}
        res["candidates"][name] = r
        tl = [{"start_s": float(a), "end_s": float(b), "top": [(AX.VOCAB.names[k], float(w[k])) for k in np.argsort(-np.nan_to_num(w))[:3]]
               if np.isfinite(w[0]) else None} for a, b, w in zip(edges[:-1], edges[1:], W)]
        json.dump(tl, open(OUT / f"timeline_{name}.json", "w"))
        print(f"{name:28s} H {r['harmonic_fit_index']:.4f} ctx {r['context_adjusted_index']:.4f} F5 {r['timeline']['F5_share']:.3f} "
              f"Fm/Fm7 {r['timeline']['Fm_or_Fm7_share']:.3f} flips {r['timeline']['one_beat_flips']} maxw {r['timeline']['mean_max_weight']:.2f} "
              f"dNote {r['per_note_mean_abs_change_vs_baseline']:.3f}")
    C.dump("paradise_comparison.json", res)


if __name__ == "__main__":
    main()
